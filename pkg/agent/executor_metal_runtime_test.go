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
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"syscall"
	"testing"
	"time"

	"go.uber.org/zap"
	"go.uber.org/zap/zaptest/observer"
	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// writeProgram writes an executable shell script named name into dir, the
// $PATH of fakeProgramRules, and returns its path.
func writeProgram(t *testing.T, dir, name, body string) string {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte("#!/bin/sh\n"+body), 0o700); err != nil {
		t.Fatalf("write program %s: %v", name, err)
	}
	return path
}

// metalRuntimeFixture returns a MetalRuntime executor whose MetalRuntime,
// "fake", runs the program "fake-engine" with body, over a model store holding
// the model directory "qwen", the config that selects it, and the $PATH
// directory its programs are found in.
func metalRuntimeFixture(t *testing.T, body string) (*MetalRuntimeExecutor, ExecutorConfig, string) {
	t.Helper()
	store := t.TempDir()
	if err := os.MkdirAll(filepath.Join(store, "qwen"), 0o755); err != nil {
		t.Fatal(err)
	}
	rules, dir := fakeProgramRules(t)
	program := writeProgram(t, dir, "fake-engine", body)
	mr := testMetalRuntime("fake", "fake-engine", "serve", "--model", "{modelPath}", "--host", "{bindHost}",
		"--port={port}", "--alias", "{servedModel}", "--budget", "{memoryMiB}")
	mr.Spec.Env = []corev1.EnvVar{{Name: "FAKE_ENGINE_MODE", Value: "test"}}
	readiness := httpGetProbe("/ready")
	readiness.PeriodSeconds, readiness.FailureThreshold = 1, 10
	rt := resolvedMetalRuntime{Name: mr.Name, Spec: mr.Spec, Probes: metalRuntimeProbes{Readiness: readiness},
		ProgramPaths: map[string]string{"fake-engine": program}}
	e := NewMetalRuntimeExecutor(store, nil, rules, newNopLogger())
	cfg := ExecutorConfig{
		Name:                "isvc",
		Namespace:           "ns",
		ModelSource:         "qwen",
		ModelName:           "qwen-model",
		ServedModelName:     "qwen38",
		MetalRuntime:        &rt,
		AdmittedMemoryBytes: 1 << 30,
	}
	return e, cfg, dir
}

// execLifecycle is an exec lifecycle handler running command.
func execLifecycle(command ...string) *corev1.LifecycleHandler {
	return &corev1.LifecycleHandler{Exec: &corev1.ExecAction{Command: command}}
}

// readyPathPort serves 200 on /ready only, standing in for the fake engine's
// HTTP side.
func readyPathPort(t *testing.T) int {
	t.Helper()
	return healthServerPort(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/ready" {
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusNotFound)
	})
}

func TestMetalRuntimeStartProcess_HealthyChildThenStop(t *testing.T) {
	out := t.TempDir()
	argsFile := filepath.Join(out, "args")
	envFile := filepath.Join(out, "env")
	e, cfg, dir := metalRuntimeFixture(t,
		recordCmd(`for a in "$@"; do echo "$a"; done`, argsFile)+
			recordCmd(`echo "$FAKE_ENGINE_MODE"`, envFile)+
			"exec sleep 60\n")
	cfg.MetalRuntime.Spec.Routes = []inferencev1alpha1.MetalRuntimeRoute{{Method: "POST", Path: "/v1/systemone"}}
	program := filepath.Join(dir, "fake-engine")
	port := readyPathPort(t)
	e.allocatePort = func() (int, error) { return port, nil }
	var spawned SpawnedProcess
	cfg.OnSpawned = func(sp SpawnedProcess) error { spawned = sp; return nil }

	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess with a healthy child: %v", err)
	}
	modelPath := filepath.Join(e.modelStorePath, "qwen")
	if !proc.Healthy || proc.Port != port || proc.ModelPath != modelPath || proc.ModelID != "qwen38" ||
		proc.MetalRuntime == nil || proc.MetalRuntime.Name != "fake" || proc.MetalRuntime.Daemon {
		t.Errorf("process = %+v, want healthy on %d serving qwen38 from %s by MetalRuntime fake", proc, port, modelPath)
	}
	if len(proc.MetalRuntime.Routes) != 1 || proc.MetalRuntime.Routes[0].Path != "/v1/systemone" {
		t.Errorf("process routes = %+v, want the MetalRuntime's POST /v1/systemone", proc.MetalRuntime.Routes)
	}
	if proc.MetalRuntime.Probes.Readiness == nil || proc.MetalRuntime.Probes.Readiness.HTTPGet.Path != "/ready" ||
		proc.MetalRuntime.Digest != cfg.MetalRuntime.digest() {
		t.Errorf("process engine = %+v, want the MetalRuntime's readiness probe and digest", proc.MetalRuntime)
	}
	if spawned.MetalRuntime == nil || spawned.MetalRuntime.Name != "fake" || spawned.LaunchPath != program {
		t.Errorf("spawned = %+v, want MetalRuntime fake launched from %s", spawned, program)
	}
	requireOwnProcessGroup(t, proc.PID, spawned)
	logPath := filepath.Join(e.modelStorePath, "metalruntime-fake-ns-isvc.log")
	if _, err := os.Stat(logPath); err != nil {
		t.Errorf("per-process log not created: %v", err)
	}
	if proc.discardedOutput != nil || spawned.MetalRuntime.DiscardedOutputPipe != "" {
		t.Errorf("engine with no spec.output has a discarded output pipe %q", spawned.MetalRuntime.DiscardedOutputPipe)
	}
	if pipes, _ := filepath.Glob(filepath.Join(e.modelStorePath, "*.fifo")); len(pipes) != 0 {
		t.Errorf("engine with no spec.output made pipes %q", pipes)
	}
	wantArgs := []string{"serve", "--model", modelPath, "--host", "127.0.0.1",
		fmt.Sprintf("--port=%d", port), "--alias", "qwen38", "--budget", "1024"}
	if got := readLines(t, argsFile); !reflect.DeepEqual(got, wantArgs) {
		t.Errorf("child argv\n got %q\nwant %q", got, wantArgs)
	}
	if env := readLines(t, envFile); len(env) != 1 || env[0] != "test" {
		t.Errorf("child FAKE_ENGINE_MODE = %q, want the engine's env", env)
	}

	exit := e.trackedChild(proc.PID)
	if exit == nil {
		t.Fatal("started child is not tracked")
	}
	if err := e.StopProcess(proc.PID); err != nil {
		t.Fatalf("StopProcess: %v", err)
	}
	select {
	case <-exit.done:
	case <-time.After(5 * time.Second):
		t.Fatal("reaper did not observe the child's exit")
	}
}

// TestMetalRuntimeStartProcess_StartupWaitsForTheReadinessProbe: the start
// waits on the MetalRuntime's readiness path, not /health, and an override
// from the config replaces the MetalRuntime's probe.
func TestMetalRuntimeStartProcess_StartupWaitsForTheReadinessProbe(t *testing.T) {
	e, cfg, _ := metalRuntimeFixture(t, "exec sleep 60\n")
	healthOnly := healthyPort(t) // 200 on every path
	e.allocatePort = func() (int, error) { return healthOnly, nil }
	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	_ = e.StopProcess(proc.PID)

	notFound := healthServerPort(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusNotFound)
	})
	e.allocatePort = func() (int, error) { return notFound, nil }
	cfg.MetalRuntime.Probes.Readiness.FailureThreshold = 2
	if proc, err := e.StartProcess(context.Background(), cfg); err == nil {
		_ = e.StopProcess(proc.PID)
		t.Fatal("ready on /health although the engine's readiness probe is /ready")
	} else if !strings.Contains(err.Error(), "readiness probe") || !strings.Contains(err.Error(), "/ready") {
		t.Errorf("error = %v, want it to name the failed readiness probe", err)
	}

	override := metalRuntimeProbes{Readiness: httpGetProbe("/health")}
	override.Readiness.PeriodSeconds = 1
	cfg.MetalRuntimeProbes = &override
	proc, err = e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess with a /health readiness override: %v", err)
	}
	_ = e.StopProcess(proc.PID)
}

func TestMetalRuntimeStartProcess_ChildExitFailsFast(t *testing.T) {
	e, cfg, _ := metalRuntimeFixture(t, "echo 'error: no such model' >&2\nexit 3\n")
	port := closedPort(t) // nothing answers, as for an engine that dies before it binds
	e.allocatePort = func() (int, error) { return port, nil }
	cfg.MetalRuntime.Probes.Readiness.FailureThreshold = 60
	start := time.Now()
	_, err := e.StartProcess(context.Background(), cfg)
	if err == nil {
		t.Fatal("StartProcess succeeded with a child that exited")
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Errorf("StartProcess took %s; it waited on a dead child", elapsed)
	}
	for _, want := range []string{"no such model", "exit status 3", `MetalRuntime "fake" engine`} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error missing %q: %v", want, err)
		}
	}
	if len(e.children) != 0 {
		t.Errorf("exited child left tracked: %v", e.children)
	}
}

// TestMetalRuntimeStopProcess_StopsTheEngineGroup: an engine whose launcher
// spawns a supervisor and a server is stopped as a group.
func TestMetalRuntimeStopProcess_StopsTheEngineGroup(t *testing.T) {
	pidFile := filepath.Join(t.TempDir(), "grandchild.pid")
	e, cfg, _ := metalRuntimeFixture(t, "sleep 60 & echo $! > "+pidFile+"\nwait\n")
	e.allocatePort = func() (int, error) { return readyPathPort(t), nil }
	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	var grandchild int
	for i := 0; i < 50 && grandchild == 0; i++ {
		if b, err := os.ReadFile(pidFile); err == nil {
			_, _ = fmt.Sscanf(string(b), "%d", &grandchild)
		}
		time.Sleep(20 * time.Millisecond)
	}
	if grandchild == 0 {
		_ = e.StopProcess(proc.PID)
		t.Fatal("fake engine did not start its grandchild")
	}
	if err := e.StopProcess(proc.PID); err != nil {
		t.Fatalf("StopProcess: %v", err)
	}
	deadline := time.Now().Add(2 * time.Second)
	for syscall.Kill(grandchild, 0) == nil && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if err := syscall.Kill(grandchild, 0); !errors.Is(err, syscall.ESRCH) {
		_ = syscall.Kill(grandchild, syscall.SIGKILL)
		t.Fatalf("grandchild %d survived the engine stop: %v", grandchild, err)
	}
}

// TestMetalRuntimeStartProcess_PostStartRunsAfterTheSpawn: postStart runs
// once the engine process has started, with the service's placeholders and
// the MetalRuntime's env.
func TestMetalRuntimeStartProcess_PostStartRunsAfterTheSpawn(t *testing.T) {
	out := t.TempDir()
	started, hook := filepath.Join(out, "started"), filepath.Join(out, "hook")
	e, cfg, dir := metalRuntimeFixture(t, "touch '"+started+"'\nexec sleep 60\n")
	writeProgram(t, dir, "warm", `while [ ! -e '`+started+`' ]; do sleep 0.05; done
echo "$1 $FAKE_ENGINE_MODE" > '`+hook+`'
`)
	cfg.MetalRuntime.PostStart = execLifecycle("warm", "{servedModel}")
	cfg.MetalRuntime.ProgramPaths["warm"] = filepath.Join(dir, "warm")
	e.allocatePort = func() (int, error) { return readyPathPort(t), nil }
	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	defer func() { _ = e.StopProcess(proc.PID) }()
	if got := readLines(t, hook); len(got) != 1 || got[0] != "qwen38 test" {
		t.Errorf("postStart saw %q, want it to run after the spawn with {servedModel} and the env", got)
	}
}

// TestMetalRuntimeStartProcess_PostStartFailureStopsTheEngine: a failed
// postStart fails the start and stops the engine, as the kubelet kills a
// container whose postStart failed.
func TestMetalRuntimeStartProcess_PostStartFailureStopsTheEngine(t *testing.T) {
	e, cfg, dir := metalRuntimeFixture(t, "exec sleep 60\n")
	writeProgram(t, dir, "warm", "echo 'cannot warm the cache' >&2\nexit 4\n")
	cfg.MetalRuntime.PostStart = execLifecycle("warm")
	// A readiness probe that never passes: only postStart can end the start
	// in time.
	e.allocatePort = func() (int, error) { return closedPort(t), nil }
	var spawned SpawnedProcess
	cfg.OnSpawned = func(sp SpawnedProcess) error { spawned = sp; return nil }
	start := time.Now()
	_, err := e.StartProcess(context.Background(), cfg)
	if err == nil || !strings.Contains(err.Error(), "lifecycle.postStart") ||
		!strings.Contains(err.Error(), "cannot warm the cache") {
		t.Fatalf("StartProcess = %v, want the postStart failure", err)
	}
	if time.Since(start) > 5*time.Second {
		t.Errorf("the start took %s: a failed postStart did not end it", time.Since(start))
	}
	if err := syscall.Kill(spawned.PID, 0); !errors.Is(err, syscall.ESRCH) {
		_ = syscall.Kill(-spawned.PID, syscall.SIGKILL)
		t.Fatalf("engine %d still runs after its postStart failed: %v", spawned.PID, err)
	}
}

// daemonFixture returns a MetalRuntime executor whose daemon MetalRuntime,
// "daemon", serves on port and loads and unloads with the program "loader",
// which appends "load|unload <model>" to the returned log.
func daemonFixture(t *testing.T, port int, loaderExit int) (*MetalRuntimeExecutor, ExecutorConfig, string) {
	t.Helper()
	rules, dir := fakeProgramRules(t)
	log := filepath.Join(t.TempDir(), "loader.log")
	loader := writeProgram(t, dir, "loader", fmt.Sprintf("echo \"$1 $2\" >> '%s'\nexit %d\n", log, loaderExit))
	mr := testDaemonMetalRuntime("daemon", port, "/inference/v1")
	readiness := httpGetProbe("/ready")
	readiness.PeriodSeconds, readiness.FailureThreshold = 1, 2
	rt, err := newResolvedMetalRuntime(mr.Name, mr.Spec)
	if err != nil {
		t.Fatal(err)
	}
	rt.Probes = metalRuntimeProbes{Readiness: readiness}
	rt.ProgramPaths = map[string]string{"loader": loader}
	e := NewMetalRuntimeExecutor(t.TempDir(), nil, rules, newNopLogger())
	e.allocatePort = func() (int, error) { t.Fatal("a daemon start allocated a port"); return 0, nil }
	cfg := ExecutorConfig{Name: "isvc", Namespace: "ns", ModelSource: "pvc://not/resolved", ModelName: "m",
		ServedModelName: "glimmer", MetalRuntime: &rt}
	return e, cfg, log
}

// TestMetalRuntimeStartProcess_DaemonLoadsTheModel: a daemon start spawns
// nothing: postStart loads the model, the probes run on the daemon's port,
// and the process is the model in the daemon (PID 0) with preStop rendered
// to unload it. The model source is not resolved: no template uses
// {modelPath}.
func TestMetalRuntimeStartProcess_DaemonLoadsTheModel(t *testing.T) {
	e, cfg, log := daemonFixture(t, readyPathPort(t), 0)
	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	if proc.PID != 0 || proc.Port != int(cfg.MetalRuntime.Spec.Daemon.Port) || proc.ModelID != "glimmer" ||
		proc.MetalRuntime == nil || !proc.MetalRuntime.Daemon || proc.MetalRuntime.APIPrefix != "/inference/v1" {
		t.Fatalf("process = %+v (engine %+v), want the daemon's model glimmer with no PID", proc, proc.MetalRuntime)
	}
	if got := proc.MetalRuntime.PreStop.Exec.Command; !reflect.DeepEqual(got, []string{"loader", "unload", "glimmer"}) {
		t.Errorf("preStop = %q, want it rendered for glimmer", got)
	}
	if got := readLines(t, log); !reflect.DeepEqual(got, []string{"load glimmer"}) {
		t.Errorf("loader ran %q, want one load of glimmer", got)
	}
	if len(e.children) != 0 {
		t.Errorf("a daemon start tracked children: %v", e.children)
	}
}

// TestMetalRuntimeStartProcess_DaemonDownloadsNoHuggingFaceSource: the daemon
// pulls an hf:// model itself, so a daemon start downloads nothing.
func TestMetalRuntimeStartProcess_DaemonDownloadsNoHuggingFaceSource(t *testing.T) {
	e, cfg, _ := daemonFixture(t, readyPathPort(t), 0)
	downloader := &recordingDownloader{path: filepath.Join(t.TempDir(), "model.gguf")}
	e.downloader = downloader
	cfg.ModelSource = "hf://bartowski/Glimmer-GGUF/Glimmer-Q4_K_M.gguf"
	if _, err := e.StartProcess(context.Background(), cfg); err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	if len(downloader.sources) != 0 {
		t.Errorf("a daemon start downloaded %q", downloader.sources)
	}
}

func TestMetalRuntimeStartProcess_DaemonPostStartFailureFailsTheStart(t *testing.T) {
	e, cfg, _ := daemonFixture(t, readyPathPort(t), 5)
	if _, err := e.StartProcess(context.Background(), cfg); err == nil ||
		!strings.Contains(err.Error(), "failed its lifecycle.postStart, which loads model \"glimmer\"") {
		t.Fatalf("StartProcess = %v, want the load failure", err)
	}
}

// TestMetalRuntimeStartProcess_DaemonFailedProbeUnloads: a model that loads
// but fails its readiness probe within the budget is unloaded again.
func TestMetalRuntimeStartProcess_DaemonFailedProbeUnloads(t *testing.T) {
	e, cfg, log := daemonFixture(t, closedPort(t), 0)
	cfg.MetalRuntime.Probes.Startup = nil
	if _, err := e.StartProcess(context.Background(), cfg); err == nil {
		t.Fatal("StartProcess succeeded with a model that never got ready")
	}
	if got := readLines(t, log); !reflect.DeepEqual(got, []string{"load glimmer", "unload glimmer"}) {
		t.Errorf("loader ran %q, want the load and then the unload", got)
	}
}

// recordingDownloader stands in for MetalExecutor.ensureRecordedModel.
type recordingDownloader struct {
	path    string
	sources []string
}

func (d *recordingDownloader) ensureRecordedModel(_ context.Context, config ExecutorConfig) (stagedModelFiles, error) {
	d.sources = append(d.sources, config.ModelSource)
	return stagedModelFiles{PrimaryPath: d.path}, nil
}

// TestMetalRuntimeResolveModel_StagedFileSet: for a staged spec.files set a
// MetalRuntime gets files[0] as {modelPath} and the staged directory, with
// every staged file inside, as {modelDir}, whatever the format.
func TestMetalRuntimeResolveModel_StagedFileSet(t *testing.T) {
	// stagedConfig is cfg for model, staged by a downloader that fetches from
	// a stand-in for huggingface.co serving files of repo.
	stagedConfig := func(t *testing.T, repo string, files map[string]string,
		model *inferencev1alpha1.Model) (*MetalRuntimeExecutor, ExecutorConfig) {
		e, cfg, _ := metalRuntimeFixture(t, "exit 0\n")
		serveHFRepo(t, repo, files)
		e.downloader = hfTestExecutor(t, e.modelStorePath)
		staged := buildExecutorConfig(refusalISVC("svc"), model, executorBaseConfig{})
		cfg.ModelSource, cfg.ModelName, cfg.ModelFileSet = staged.ModelSource, staged.ModelName, staged.ModelFileSet
		return e, cfg
	}
	for _, tc := range []struct {
		name    string
		repo    string
		format  string
		files   map[string]string
		entries []string
	}{
		{
			name: "safetensors with nested files", repo: "example-org/classifier", format: "safetensors",
			files: map[string]string{ //nolint:gosec // G101: tokenizer file names, not credentials
				"model.safetensors": "weights", "config.json": "{}",
				"encoder/config.json": "{}", "tokenizer/tokenizer.json": "{}",
			},
			entries: []string{"model.safetensors", "config.json", "encoder/config.json", "tokenizer/tokenizer.json"},
		},
		{
			name: "gguf shards", repo: "Qwen/Qwen3-0.6B-GGUF", format: "gguf",
			files: map[string]string{
				"Qwen3-0.6B-Q8_0-00001-of-00002.gguf": "one", "Qwen3-0.6B-Q8_0-00002-of-00002.gguf": "two",
			},
			entries: []string{"Qwen3-0.6B-Q8_0-00001-of-00002.gguf", "Qwen3-0.6B-Q8_0-00002-of-00002.gguf"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := fileSetModel(tc.repo, tc.format, tc.entries)
			e, cfg := stagedConfig(t, tc.repo, tc.files, model)
			got, err := e.resolveModel(context.Background(), cfg)
			wantDir := stagedModelDir(e.modelStorePath, model.Name, cfg.ModelFileSet.StagingKey)
			wantPath := filepath.Join(wantDir, filepath.FromSlash(tc.entries[0]))
			if err != nil || got.Path != wantPath || got.Dir != wantDir {
				t.Fatalf("resolveModel = %+v, %v; want {modelPath} %q and {modelDir} %q", got, err, wantPath, wantDir)
			}
			for name := range tc.files {
				if _, err := os.Stat(filepath.Join(got.Dir, filepath.FromSlash(name))); err != nil {
					t.Errorf("%s is not in {modelDir}: %v", name, err)
				}
			}
		})
	}
}

func TestMetalRuntimeResolveModel(t *testing.T) {
	e, cfg, _ := metalRuntimeFixture(t, "exit 0\n")
	local := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(local, []byte("gguf"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(e.modelStorePath, "qwen-model"), 0o755); err != nil {
		t.Fatal(err)
	}
	downloaded := filepath.Join(e.modelStorePath, "qwen-model", "model.gguf")
	downloader := &recordingDownloader{path: downloaded}
	e.downloader = downloader
	tests := []struct {
		source  string
		want    string
		wantDir string
		wantErr string
	}{
		{source: "", want: filepath.Join(e.modelStorePath, "qwen-model"),
			wantDir: filepath.Join(e.modelStorePath, "qwen-model")},
		{source: "qwen", want: filepath.Join(e.modelStorePath, "qwen"), wantDir: filepath.Join(e.modelStorePath, "qwen")},
		{source: local, want: local, wantDir: filepath.Dir(local)},
		{source: "file://" + local, want: local, wantDir: filepath.Dir(local)},
		{source: "https://example.invalid/model.gguf", want: downloaded, wantDir: filepath.Dir(downloaded)},
		{source: "hf://org/repo/model.gguf", want: downloaded, wantDir: filepath.Dir(downloaded)},
		{source: "missing-dir", wantErr: "not found"},
		{source: "pvc://claim/model", wantErr: "scheme MetalRuntimes do not serve"},
	}
	for _, tc := range tests {
		t.Run(tc.source, func(t *testing.T) {
			cfg.ModelSource = tc.source
			got, err := e.resolveModel(context.Background(), cfg)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("resolveModel = %+v, %v; want an error containing %q", got, err, tc.wantErr)
				}
				return
			}
			if err != nil || got.Path != tc.want || got.Dir != tc.wantDir {
				t.Fatalf("resolveModel = %+v, %v; want {modelPath} %q and {modelDir} %q", got, err, tc.want, tc.wantDir)
			}
		})
	}
	if want := []string{"https://example.invalid/model.gguf", "hf://org/repo/model.gguf"}; !reflect.DeepEqual(
		downloader.sources, want) {
		t.Errorf("downloads = %q, want exactly the http(s) and hf sources %q", downloader.sources, want)
	}
}

// TestMetalRuntimeStartProcess_ModelDirInExtraArgs: {modelPath} and
// {modelDir} expand in spec.args and in spec.extraArgs, and a model only
// extraArgs names is resolved too.
func TestMetalRuntimeStartProcess_ModelDirInExtraArgs(t *testing.T) {
	argsFile := filepath.Join(t.TempDir(), "args")
	e, cfg, _ := metalRuntimeFixture(t, recordCmd(`for a in "$@"; do echo "$a"; done`, argsFile)+"exec sleep 60\n")
	model := filepath.Join(e.modelStorePath, "qwen", "model.safetensors")
	if err := os.WriteFile(model, []byte("weights"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg.ModelSource = "qwen/model.safetensors"
	cfg.MetalRuntime.Spec.Args = []string{"--port={port}", "--weights={modelPath}"}
	cfg.ExtraArgs = []string{"--root", "{modelDir}"}
	port := readyPathPort(t)
	e.allocatePort = func() (int, error) { return port, nil }

	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	t.Cleanup(func() { _ = e.StopProcess(proc.PID) })
	want := []string{fmt.Sprintf("--port=%d", port), "--weights=" + model, "--root", filepath.Dir(model)}
	if got := readLines(t, argsFile); !reflect.DeepEqual(got, want) {
		t.Errorf("engine argv = %q, want %q", got, want)
	}

	cfg.MetalRuntime.Spec.Args = []string{"--port={port}"}
	if !usesModelPlaceholder(cfg.MetalRuntime, cfg.ExtraArgs) {
		t.Error("a {modelDir} only spec.extraArgs carries does not resolve the model")
	}
	if usesModelPlaceholder(cfg.MetalRuntime, []string{"--name", "{name}"}) {
		t.Error("a template without {modelPath} or {modelDir} resolves the model")
	}
}

// discardStdoutFixture is metalRuntimeFixture with spec.output stdout
// Discard and stderr set, serving its readiness probe. {written} in body is
// a file the engine can touch once it has written its output, which
// waitForFile waits on.
func discardStdoutFixture(t *testing.T, body string, stderr inferencev1alpha1.MetalRuntimeStreamDestination,
) (*MetalRuntimeExecutor, ExecutorConfig, string) {
	t.Helper()
	written := filepath.Join(t.TempDir(), "written")
	e, cfg, _ := metalRuntimeFixture(t, strings.ReplaceAll(body, "{written}", written))
	cfg.MetalRuntime.Spec.Output = &inferencev1alpha1.MetalRuntimeOutput{
		Stdout: inferencev1alpha1.MetalRuntimeStreamDiscard, Stderr: stderr}
	port := readyPathPort(t)
	e.allocatePort = func() (int, error) { return port, nil }
	return e, cfg, written
}

// requireNoFileHolds fails when a regular file under dir holds text.
func requireNoFileHolds(t *testing.T, dir, text string) {
	t.Helper()
	_ = filepath.WalkDir(dir, func(path string, entry os.DirEntry, err error) error {
		if err != nil || !entry.Type().IsRegular() {
			return nil
		}
		if content, _ := os.ReadFile(path); strings.Contains(string(content), text) {
			t.Errorf("%s holds %q", path, text)
		}
		return nil
	})
}

// TestMetalRuntimeStartProcess_DiscardWritesNoLogFile: with both streams
// Discard, the engine's output reaches no file, only the in-memory tail, and
// its named pipe goes with the engine.
func TestMetalRuntimeStartProcess_DiscardWritesNoLogFile(t *testing.T) {
	discard := inferencev1alpha1.MetalRuntimeStreamDiscard
	e, cfg, written := discardStdoutFixture(t, "echo 'srv  log_server_r: response: secret answer'\n"+
		"echo 'warn: secret prompt' >&2\ntouch {written}\nexec sleep 60\n", discard)
	var spawned SpawnedProcess
	cfg.OnSpawned = func(sp SpawnedProcess) error { spawned = sp; return nil }
	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	logPath := filepath.Join(e.modelStorePath, "metalruntime-fake-ns-isvc.log")
	if _, err := os.Lstat(logPath); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("log file %s: %v, want none", logPath, err)
	}
	if proc.logPath != "" || spawned.LogPath != "" {
		t.Errorf("process log %q, recorded log %q; want none", proc.logPath, spawned.LogPath)
	}
	pipe := filepath.Join(e.modelStorePath, "metalruntime-fake-ns-isvc.discarded.fifo")
	if proc.MetalRuntime.DiscardedOutputPipe != pipe || spawned.MetalRuntime.DiscardedOutputPipe != pipe {
		t.Errorf("recorded pipe = %q, want %s", spawned.MetalRuntime.DiscardedOutputPipe, pipe)
	}
	if info, err := os.Lstat(pipe); err != nil || info.Mode()&os.ModeNamedPipe == 0 {
		t.Errorf("pipe %s = %v, %v; want a named pipe", pipe, info, err)
	}
	waitForFile(t, written)
	if err := e.StopProcess(proc.PID); err != nil {
		t.Fatalf("StopProcess: %v", err)
	}
	wantBytes := int64(len("srv  log_server_r: response: secret answer\n") + len("warn: secret prompt\n"))
	if got := proc.discardedOutput.countOnceEnded(); got != wantBytes {
		t.Errorf("discarded bytes = %d, want %d", got, wantBytes)
	}
	if tail := proc.discardedOutput.lastLines(processLogTailLines); tail != "" {
		t.Errorf("discarded tail of a ready engine = %q, want none kept", tail)
	}
	requireNoFileHolds(t, e.modelStorePath, "secret")
	waitForPathGone(t, pipe)
}

// TestMetalRuntimeStartProcess_DiscardedExitCarriesTheTail: an engine that
// exits during its start reports what it wrote to a Discard stream in the
// error, which the agent logs, and not in the Event's summary.
func TestMetalRuntimeStartProcess_DiscardedExitCarriesTheTail(t *testing.T) {
	e, cfg, _ := discardStdoutFixture(t, "echo 'error: no such model'\nexit 3\n",
		inferencev1alpha1.MetalRuntimeStreamLogFile)
	e.allocatePort = func() (int, error) { return closedPort(t), nil }
	_, err := e.StartProcess(context.Background(), cfg)
	if err == nil {
		t.Fatal("StartProcess succeeded with a child that exited")
	}
	for _, want := range []string{"no such model", "exit status 3"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error missing %q: %v", want, err)
		}
	}
	if summary, _ := summarizeForEvent(err); strings.Contains(summary, "no such model") {
		t.Errorf("Event summary %q carries the discarded output", summary)
	}
	requireNoFileHolds(t, e.modelStorePath, "no such model")
}

// TestMetalRuntimeStartProcess_DiscardStdoutKeepsStderrInTheLog: a Discard
// stdout stays out of the log file its LogFile stderr goes to.
func TestMetalRuntimeStartProcess_DiscardStdoutKeepsStderrInTheLog(t *testing.T) {
	e, cfg, written := discardStdoutFixture(t, "echo 'srv  log_server_r: response: secret answer'\n"+
		"echo 'fatal error: out of memory' >&2\ntouch {written}\nexec sleep 60\n",
		inferencev1alpha1.MetalRuntimeStreamLogFile)
	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	waitForFile(t, written)
	if err := e.StopProcess(proc.PID); err != nil {
		t.Fatalf("StopProcess: %v", err)
	}
	log, err := os.ReadFile(proc.logPath)
	if err != nil || !strings.Contains(string(log), "out of memory") {
		t.Errorf("log = %q, %v; want the engine's stderr", log, err)
	}
	wantBytes := int64(len("srv  log_server_r: response: secret answer\n"))
	if got := proc.discardedOutput.countOnceEnded(); got != wantBytes {
		t.Errorf("discarded bytes = %d, want the engine's stdout, %d", got, wantBytes)
	}
	requireNoFileHolds(t, e.modelStorePath, "secret")
}

// TestMetalRuntimeEngineExit_ReadyEngineLogsNoDiscardedContent: an engine
// that exits after it was ready has served requests, so the agent log gets
// the byte count of its Discard stream and none of its content.
func TestMetalRuntimeEngineExit_ReadyEngineLogsNoDiscardedContent(t *testing.T) {
	answer := "srv  log_server_r: response: secret answer\n"
	served := filepath.Join(t.TempDir(), "served")
	e, cfg, _ := discardStdoutFixture(t, "while [ ! -e "+served+" ]; do sleep 0.05; done\n"+
		"printf '"+strings.TrimSuffix(answer, "\n")+"\\n'\nexit 1\n",
		inferencev1alpha1.MetalRuntimeStreamDiscard)
	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	if err := os.WriteFile(served, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	select {
	case <-proc.exit.done:
	case <-time.After(5 * time.Second):
		t.Fatal("the engine did not exit")
	}

	core, logs := observer.New(zap.DebugLevel)
	a := NewMetalAgent(MetalAgentConfig{
		K8sClient:      fake.NewClientBuilder().WithScheme(newTestScheme()).Build(),
		Namespace:      "default",
		MemoryProvider: &mockMemoryProvider{totalBytes: 128 << 30},
	})
	a.logger = zap.New(core).Sugar()
	key := cfg.Namespace + "/" + cfg.Name
	a.processes[key] = proc
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	a.handleEngineExit(ctx, key, proc)

	exited := logs.FilterMessage("engine process exited").All()
	if len(exited) != 1 {
		t.Fatalf("engine exit log entries = %d, want 1", len(exited))
	}
	if got := exited[0].ContextMap()["discardedOutputBytes"]; got != int64(len(answer)) {
		t.Errorf("discardedOutputBytes = %v, want %d", got, len(answer))
	}
	for _, entry := range logs.All() {
		if text := fmt.Sprint(entry.Message, entry.ContextMap()); strings.Contains(text, "secret") {
			t.Errorf("agent log entry %q carries discarded content", text)
		}
	}
}
