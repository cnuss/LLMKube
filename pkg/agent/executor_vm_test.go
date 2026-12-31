/*
Copyright 2026.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package agent

import (
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/defilantech/llmkube/internal/vz"
)

// fakeVMCommand writes an executable that runs script in place of the
// agent's vm subcommand, and returns it with a fake guest kernel.
func fakeVMCommand(t *testing.T, script string) (command string, kernel *vz.EmbeddedFile) {
	t.Helper()
	var buf bytes.Buffer
	w := gzip.NewWriter(&buf)
	if _, err := w.Write([]byte("Image")); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	kernel, err := vz.NewEmbeddedFile("llmkube-vm-kernel", 0o400, buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	command = filepath.Join(t.TempDir(), "llmkube-metal-agent")
	if err := os.WriteFile(command, []byte("#!/bin/sh\n"+script), 0o700); err != nil {
		t.Fatal(err)
	}
	return command, kernel
}

// vmExecutorFixture returns a VM executor whose vm subcommand runs script,
// over a model store that already holds the model file, the config of a VM
// service, and the VM's log path.
func vmExecutorFixture(t *testing.T, script string) (*VMExecutor, ExecutorConfig, string) {
	t.Helper()
	store := t.TempDir()
	if err := os.MkdirAll(filepath.Join(store, "m"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(store, "m", "model.gguf"), []byte("gguf"), 0o600); err != nil {
		t.Fatal(err)
	}
	command, kernel := fakeVMCommand(t, script)
	e := NewVMExecutor(command, kernel, filepath.Join(store, "state", "bin"), filepath.Join(store, "state", "vm"),
		NewMetalExecutor("", store, newNopLogger()), newNopLogger())
	cfg := ExecutorConfig{
		Name:        "isvc",
		Namespace:   "ns",
		ModelSource: "https://example.invalid/model.gguf",
		ModelName:   "m",
		VMEngine: &VMEngineSpec{
			Image:     "ghcr.io/example/llama-mtlv:1",
			Command:   []string{"/app/llama-server"},
			Env:       []string{"HF_HUB_OFFLINE=1", "A=b c"},
			CPUs:      6,
			MemoryMiB: 3072,
			MetalGPU:  true,
			Args: func(guestModelPath, _ string, _ attentionShape) ([]string, []error) {
				return []string{"--model", guestModelPath, "--host", "/run/llmkube-engine.sock"}, nil
			},
		},
	}
	return e, cfg, filepath.Join(store, "llmkube-vm-ns-isvc.log")
}

// TestVMStartProcess_CommandLine pins the agent's side of the vm subcommand's
// contract: the subcommand, every flag in order, then the engine's args after
// "--", and vz.ParseOptions reads back what the agent meant.
func TestVMStartProcess_CommandLine(t *testing.T) {
	argsFile := filepath.Join(t.TempDir(), "args")
	e, cfg, _ := vmExecutorFixture(t, recordCmd(`printf '%s\n' "$@"`, argsFile)+"exec sleep 60\n")
	port := healthyPort(t)
	e.allocatePort = func() (int, error) { return port, nil }

	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	t.Cleanup(func() { _ = e.StopProcess(proc.PID) })

	store := filepath.Dir(filepath.Dir(proc.ModelPath))
	want := []string{
		vz.Command,
		"--image-store", filepath.Join(store, "state", "vm", "images"),
		"--state", filepath.Join(store, "state", "vm", "services", "ns", "isvc"),
		"--kernel", filepath.Join(store, "state", "bin", "llmkube-vm-kernel-"+e.kernel.SHA256),
		"--image", "ghcr.io/example/llama-mtlv:1",
		"--listen", "127.0.0.1:" + strconv.Itoa(port),
		"--guest-socket", "/run/llmkube-engine.sock",
		"--read-only-share", filepath.Join(store, "m") + ":/models",
		"--hostname", "isvc",
		"--cpus", "6",
		"--memory-mib", "3072",
		"--metal-gpu",
		"--library-dir", filepath.Join(store, "state", "bin"),
		"--env", "HF_HUB_OFFLINE=1",
		"--env", "A=b c",
		"--command", "/app/llama-server",
		"--",
		"--model", "/models/model.gguf", "--host", "/run/llmkube-engine.sock",
	}
	got := strings.Split(strings.TrimSuffix(string(childFile(t, argsFile)), "\n"), "\n")
	if !slices.Equal(got, want) {
		t.Fatalf("vm argv:\ngot  %q\nwant %q", got, want)
	}
	opts, err := vz.ParseOptions(got[1:], io.Discard)
	if err != nil {
		t.Fatalf("vz.ParseOptions rejects the agent's command line: %v", err)
	}
	wantOpts := &vz.Options{
		ImageStore:      filepath.Join(store, "state", "vm", "images"),
		StateDir:        filepath.Join(store, "state", "vm", "services", "ns", "isvc"),
		Kernel:          filepath.Join(store, "state", "bin", "llmkube-vm-kernel-"+e.kernel.SHA256),
		Image:           "ghcr.io/example/llama-mtlv:1",
		ListenAddress:   "127.0.0.1:" + strconv.Itoa(port),
		GuestSocketPath: "/run/llmkube-engine.sock",
		Shares:          []vz.ReadOnlyShare{{HostPath: filepath.Join(store, "m"), GuestPath: "/models"}},
		CPUs:            6,
		MemoryMiB:       3072,
		MetalGPU:        true,
		LibraryDir:      filepath.Join(store, "state", "bin"),
		Env:             []string{"HF_HUB_OFFLINE=1", "A=b c"},
		EngineCommand:   []string{"/app/llama-server"},
		EngineArgs:      []string{"--model", "/models/model.gguf", "--host", "/run/llmkube-engine.sock"},
		Hostname:        "isvc",
	}
	if !reflect.DeepEqual(opts, wantOpts) {
		t.Fatalf("vz.ParseOptions of the agent's command line:\ngot  %+v\nwant %+v", opts, wantOpts)
	}
	if proc.Port != port || proc.ModelPath != filepath.Join(store, "m", "model.gguf") || !proc.Healthy {
		t.Errorf("process = %+v, want port %d, the host model path, healthy", proc, port)
	}
}

// TestVMStartProcess_SizesArgsFromTheModelHeader: the engine args are
// rendered for the shape in the staged model file's GGUF header.
func TestVMStartProcess_SizesArgsFromTheModelHeader(t *testing.T) {
	e, cfg, _ := vmExecutorFixture(t, "exec sleep 60\n")
	port := healthyPort(t)
	e.allocatePort = func() (int, error) { return port, nil }
	var rendered attentionShape
	cfg.VMEngine.Args = func(guestModelPath, _ string, modelShape attentionShape) ([]string, []error) {
		rendered = modelShape
		return []string{"--model", guestModelPath}, nil
	}
	writeTestGGUF(t, filepath.Join(e.models.modelStorePath, "m", "model.gguf"), qwen3_32BShape)

	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	t.Cleanup(func() { _ = e.StopProcess(proc.PID) })
	if rendered.LayerCount != 64 || rendered.EmbeddingSize != 5120 {
		t.Errorf("Args got shape %+v, want the header's 64 blocks of width 5120", rendered)
	}
}

// TestVMStartProcess_LegacyBindHostListensOnAllInterfaces: the VM listens
// where a native engine would bind, so --legacy-direct-endpoints reaches a VM
// engine too.
func TestVMStartProcess_LegacyBindHostListensOnAllInterfaces(t *testing.T) {
	argsFile := filepath.Join(t.TempDir(), "args")
	e, cfg, _ := vmExecutorFixture(t, recordCmd(`printf '%s\n' "$@"`, argsFile)+"exec sleep 60\n")
	port := healthyPort(t)
	e.allocatePort = func() (int, error) { return port, nil }
	cfg.BindHost = legacyBindHost

	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	t.Cleanup(func() { _ = e.StopProcess(proc.PID) })
	if got := string(childFile(t, argsFile)); !strings.Contains(got, "--listen\n0.0.0.0:"+strconv.Itoa(port)+"\n") {
		t.Fatalf("vm argv does not listen on 0.0.0.0:%d:\n%s", port, got)
	}
}

// TestVMStartProcess_HealthyThenStop: a VM that stays up becomes healthy, and
// StopProcess stops it with SIGTERM through the reaper, which is what makes
// the vm subcommand stop the engine and the VM.
func TestVMStartProcess_HealthyThenStop(t *testing.T) {
	e, cfg, logPath := vmExecutorFixture(t, "exec sleep 60\n")
	port := healthyPort(t)
	e.allocatePort = func() (int, error) { return port, nil }

	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess with a healthy VM: %v", err)
	}
	if _, err := os.Stat(logPath); err != nil {
		t.Errorf("VM log not created: %v", err)
	}
	exit := e.trackedChild(proc.PID)
	if exit == nil {
		t.Fatal("started VM is not tracked")
	}
	if err := e.StopProcess(proc.PID); err != nil {
		t.Fatalf("StopProcess: %v", err)
	}
	select {
	case <-exit.done:
	case <-time.After(5 * time.Second):
		t.Fatal("reaper did not observe the VM's exit")
	}
	if got := exit.status(); got != "signal: terminated" {
		t.Errorf("reaped status = %q, want %q", got, "signal: terminated")
	}
	if err := syscall.Kill(proc.PID, 0); err == nil {
		t.Errorf("pid %d still exists after StopProcess", proc.PID)
	}
}

// TestVMStartProcess_ExitFailsFast: a VM that refuses to start (an older
// macOS, a missing image) fails the start at once, with its exit status and
// the tail of its log, not a health timeout.
func TestVMStartProcess_ExitFailsFast(t *testing.T) {
	e, cfg, logPath := vmExecutorFixture(t,
		"echo 'llmkube-vm: the Metal GPU device needs macOS 27 or later' >&2\nexit 78\n")
	e.startupTimeout = 60 * time.Second

	start := time.Now()
	proc, err := e.StartProcess(context.Background(), cfg)
	if err == nil {
		t.Fatalf("StartProcess succeeded with a VM that exited; process: %+v", proc)
	}
	if elapsed := time.Since(start); elapsed > 10*time.Second {
		t.Errorf("StartProcess took %s against a 60s timeout; it waited on a dead VM", elapsed)
	}
	for _, want := range []string{"needs macOS 27 or later", "exit status 78", logPath} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error missing %q: %v", want, err)
		}
	}
	if strings.Contains(err.Error(), "timeout waiting for health check") {
		t.Errorf("error reports a health timeout: %v", err)
	}
}

func TestVMStartProcess_RefusesConfigWithoutVMEngine(t *testing.T) {
	e, cfg, _ := vmExecutorFixture(t, "exec sleep 60\n")
	cfg.VMEngine = nil
	if _, err := e.StartProcess(context.Background(), cfg); err == nil {
		t.Fatal("StartProcess started a VM for a config without a VM engine spec")
	}
}

// TestVMModelShare: a staged file set is shared from its staged directory, so
// split shards, a projector and subdirectories are all in the guest, at their
// paths under it; a single file is shared from the directory holding it.
func TestVMModelShare(t *testing.T) {
	dir := filepath.Join("/store", "m", "5fc57c3f1d2c9628")
	set := stagedModelFiles{
		Dir:         dir,
		PrimaryPath: filepath.Join(dir, "Q8_0", "model-00001-of-00002.gguf"),
		MmprojPath:  filepath.Join(dir, "mmproj-F16.gguf"),
	}
	share := vmModelShareFor(set)
	for host, guest := range map[string]string{
		set.PrimaryPath: "/models/Q8_0/model-00001-of-00002.gguf",
		filepath.Join(dir, "Q8_0", "model-00002-of-00002.gguf"): "/models/Q8_0/model-00002-of-00002.gguf",
		set.MmprojPath: "/models/mmproj-F16.gguf",
		set.ModelDir(): "/models",
		"":             "",
	} {
		if share.hostDir != dir || share.guestPath(host) != guest {
			t.Errorf("share %q: guestPath(%q) = %q, want %q", share.hostDir, host, share.guestPath(host), guest)
		}
	}
	file := filepath.Join("/store", "m", "model.gguf")
	single := vmModelShareFor(stagedModelFiles{PrimaryPath: file})
	if single.hostDir != filepath.Join("/store", "m") || single.guestPath(file) != "/models/model.gguf" {
		t.Errorf("single file share = %q, guest %q", single.hostDir, single.guestPath(file))
	}
}

// TestVMStartProcess_StagedFileSet: a VM serving a staged GGUF set shares the
// staged directory and is handed files[0] and the projector at their guest
// paths.
func TestVMStartProcess_StagedFileSet(t *testing.T) {
	argsFile := filepath.Join(t.TempDir(), "args")
	e, cfg, _ := vmExecutorFixture(t, recordCmd(`printf '%s\n' "$@"`, argsFile)+"exec sleep 60\n")
	port := healthyPort(t)
	e.allocatePort = func() (int, error) { return port, nil }
	model := fileSetModel("Qwen/Qwen3-0.6B-GGUF", "gguf",
		[]string{"Q8_0/Qwen3-0.6B-Q8_0-00001-of-00002.gguf", "Q8_0/Qwen3-0.6B-Q8_0-00002-of-00002.gguf"})
	model.Spec.Mmproj = "mmproj-F16.gguf"
	staged := buildExecutorConfig(refusalISVC("svc"), model, executorBaseConfig{})
	cfg.ModelSource, cfg.ModelFileSet = staged.ModelSource, staged.ModelFileSet
	dir := stagedModelDir(e.models.modelStorePath, cfg.ModelName, cfg.ModelFileSet.StagingKey)
	for _, name := range []string{
		"Q8_0/Qwen3-0.6B-Q8_0-00001-of-00002.gguf", "Q8_0/Qwen3-0.6B-Q8_0-00002-of-00002.gguf", "mmproj-F16.gguf",
	} {
		hostPath := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(hostPath), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(hostPath, []byte("staged"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	cfg.VMEngine.Args = func(guestModelPath, guestMmprojPath string, _ attentionShape) ([]string, []error) {
		return []string{"--model", guestModelPath, "--mmproj", guestMmprojPath}, nil
	}

	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	t.Cleanup(func() { _ = e.StopProcess(proc.PID) })
	got := strings.Split(strings.TrimSuffix(string(childFile(t, argsFile)), "\n"), "\n")
	share := slices.Index(got, "--read-only-share")
	if share < 0 || got[share+1] != dir+":/models" {
		t.Errorf("vm argv %q: want --read-only-share %s:/models", got, dir)
	}
	engine := got[slices.Index(got, "--")+1:]
	want := []string{"--model", "/models/Q8_0/Qwen3-0.6B-Q8_0-00001-of-00002.gguf", "--mmproj", "/models/mmproj-F16.gguf"}
	if !slices.Equal(engine, want) {
		t.Errorf("engine args = %q, want %q", engine, want)
	}
}

// TestVMStartProcess_ImageRefusal: a VM that refuses its image says why in
// its state directory, and the start fails with that reason rather than a
// bare exit status; a stale refusal from an earlier run is cleared first.
func TestVMStartProcess_ImageRefusal(t *testing.T) {
	script := `state=""
while [ $# -gt 0 ]; do
  if [ "$1" = "--state" ]; then state="$2"; fi
  shift
done
mkdir -p "$state"
printf 'image r is llama.cpp b1' > "$state/` + vz.ImageRefusalFileName + `"
exit 1
`
	e, cfg, _ := vmExecutorFixture(t, script)
	_, err := e.StartProcess(context.Background(), cfg)
	var refusal *VMImageRefusedError
	if !errors.As(err, &refusal) || refusal.Message != "image r is llama.cpp b1" {
		t.Fatalf("StartProcess = %v, want the VM's image refusal", err)
	}

	e, cfg, _ = vmExecutorFixture(t, "exit 1\n")
	stale := filepath.Join(e.serviceStateDir(cfg), vz.ImageRefusalFileName)
	if err := os.MkdirAll(filepath.Dir(stale), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(stale, []byte("stale"), 0o600); err != nil {
		t.Fatal(err)
	}
	_, err = e.StartProcess(context.Background(), cfg)
	if err == nil || errors.As(err, &refusal) {
		t.Fatalf("StartProcess after a stale refusal = %v, want a plain exit", err)
	}
}
