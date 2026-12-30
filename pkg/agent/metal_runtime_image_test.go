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
	"archive/tar"
	"bytes"
	"context"
	"fmt"
	"io"
	"log"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-containerregistry/pkg/name"
	"github.com/google/go-containerregistry/pkg/registry"
	v1 "github.com/google/go-containerregistry/pkg/v1"
	"github.com/google/go-containerregistry/pkg/v1/empty"
	"github.com/google/go-containerregistry/pkg/v1/mutate"
	"github.com/google/go-containerregistry/pkg/v1/remote"
	"github.com/google/go-containerregistry/pkg/v1/tarball"
	"k8s.io/apimachinery/pkg/types"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/pkg/ociimage"
)

// engineImageRegistry is an in-memory registry; its host is the returned
// reference prefix.
func engineImageRegistry(t *testing.T) string {
	t.Helper()
	server := httptest.NewServer(registry.New(registry.Logger(log.New(io.Discard, "", 0))))
	t.Cleanup(server.Close)
	return strings.TrimPrefix(server.URL, "http://")
}

// engineImageFiles is an image for platform whose filesystem is files (path
// to contents, all 0755) and whose config is config.
func engineImageFiles(t *testing.T, platform v1.Platform, config v1.Config, files map[string]string) v1.Image {
	t.Helper()
	var buf bytes.Buffer
	writer := tar.NewWriter(&buf)
	paths := make([]string, 0, len(files))
	for path := range files {
		paths = append(paths, path)
	}
	slices.Sort(paths)
	for _, path := range paths {
		if err := writer.WriteHeader(&tar.Header{Typeflag: tar.TypeReg, Name: path, Mode: 0o755,
			Size: int64(len(files[path]))}); err != nil {
			t.Fatal(err)
		}
		if _, err := writer.Write([]byte(files[path])); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	raw := buf.Bytes()
	layer, err := tarball.LayerFromOpener(func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(raw)), nil })
	if err != nil {
		t.Fatal(err)
	}
	img, err := mutate.AppendLayers(empty.Image, layer)
	if err != nil {
		t.Fatal(err)
	}
	configFile, err := img.ConfigFile()
	if err != nil {
		t.Fatal(err)
	}
	configFile = configFile.DeepCopy()
	configFile.OS, configFile.Architecture, configFile.Config = platform.OS, platform.Architecture, config
	img, err = mutate.ConfigFile(img, configFile)
	if err != nil {
		t.Fatal(err)
	}
	return img
}

// pushEngineImage pushes img as reference and returns its digest.
func pushEngineImage(t *testing.T, reference string, img v1.Image) v1.Hash {
	t.Helper()
	ref, err := name.ParseReference(reference)
	if err != nil {
		t.Fatal(err)
	}
	if err := remote.Write(ref, img); err != nil {
		t.Fatalf("push %s: %v", reference, err)
	}
	digest, err := img.Digest()
	if err != nil {
		t.Fatal(err)
	}
	return digest
}

// hostEngineImage is an image for this host whose /usr/local/bin/engine is a
// shell script with body.
func hostEngineImage(t *testing.T, body string) v1.Image {
	t.Helper()
	return engineImageFiles(t, ociimage.HostPlatform(), v1.Config{
		Entrypoint: []string{"/usr/local/bin/engine", "--entrypoint-arg"},
		Cmd:        []string{"--from-cmd"},
		Env:        []string{"PATH=/image-only/bin", "ENGINE_IMAGE_MODE=image", "FAKE_ENGINE_MODE=image"},
		WorkingDir: "/srv",
	}, map[string]string{"usr/local/bin/engine": "#!/bin/sh\n" + body, "srv/README": "workdir"})
}

// imageMetalRuntime is a MetalRuntime named metalRuntime with no binary and
// no daemon, whose engine is each service's spec.image.
func imageMetalRuntime(metalRuntime string, args ...string) *inferencev1alpha1.MetalRuntime {
	return testMetalRuntime(metalRuntime, "", args...)
}

// TestMetalRuntimeStartProcess_RunsTheImageEntrypoint: a service with an
// engine image runs the entrypoint unpacked from the image as a host process:
// the entrypoint, then the MetalRuntime's args, then spec.extraArgs, in the
// image's WorkingDir, with the image's Env but PATH and the MetalRuntime's env
// over it.
func TestMetalRuntimeStartProcess_RunsTheImageEntrypoint(t *testing.T) {
	out := t.TempDir()
	argsFile, dirFile, envFile := filepath.Join(out, "args"), filepath.Join(out, "dir"), filepath.Join(out, "env")
	img := hostEngineImage(t, recordCmd(`for a in "$@"; do echo "$a"; done`, argsFile)+
		recordCmd(`pwd -P`, dirFile)+
		recordCmd(`echo "$ENGINE_IMAGE_MODE"; echo "$FAKE_ENGINE_MODE"; echo "$PATH"`, envFile)+
		"exec sleep 60\n")
	reference := engineImageRegistry(t) + "/engine:1"
	digest := pushEngineImage(t, reference, img)

	e, cfg, _ := metalRuntimeFixture(t, "exit 1\n")
	cfg.MetalRuntime.Spec.Binary = ""
	cfg.MetalRuntime.ProgramPaths = map[string]string{}
	cfg.EngineImage = reference
	cfg.ExtraArgs = []string{"--tokens", "256", "--name", "{name}"}
	e.engineImages = ociimage.NewStore(filepath.Join(t.TempDir(), "images"))
	port := readyPathPort(t)
	e.allocatePort = func() (int, error) { return port, nil }
	var spawned SpawnedProcess
	cfg.OnSpawned = func(sp SpawnedProcess) error { spawned = sp; return nil }

	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	t.Cleanup(func() { _ = e.StopProcess(proc.PID) })
	if proc.EngineImageDigest != digest.String() {
		t.Errorf("process EngineImageDigest = %q, want %s", proc.EngineImageDigest, digest)
	}
	wantProgramSuffix := filepath.Join(digest.Algorithm+"-"+digest.Hex, "rootfs", "usr", "local", "bin", "engine")
	if !strings.HasSuffix(spawned.LaunchPath, wantProgramSuffix) {
		t.Errorf("spawned from %s, want the image's entrypoint under .../%s", spawned.LaunchPath, wantProgramSuffix)
	}
	modelPath := filepath.Join(e.modelStorePath, "qwen")
	wantArgs := []string{"--entrypoint-arg", "serve", "--model", modelPath, "--host", "127.0.0.1",
		fmt.Sprintf("--port=%d", port), "--alias", "qwen38", "--budget", "1024", "--tokens", "256", "--name", "isvc"}
	if got := readLines(t, argsFile); !reflect.DeepEqual(got, wantArgs) {
		t.Errorf("engine argv\n got %q\nwant %q (entrypoint, MetalRuntime args, extraArgs)", got, wantArgs)
	}
	rootFS := filepath.Dir(filepath.Dir(filepath.Dir(filepath.Dir(spawned.LaunchPath))))
	wantDir, err := filepath.EvalSymlinks(filepath.Join(rootFS, "srv"))
	if err != nil {
		t.Fatal(err)
	}
	if got := readLines(t, dirFile); len(got) != 1 || got[0] != wantDir {
		t.Errorf("engine working directory = %q, want the image's WorkingDir %s", got, wantDir)
	}
	env := readLines(t, envFile)
	if len(env) != 3 || env[0] != "image" || env[1] != "test" || env[2] == "/image-only/bin" {
		t.Errorf("engine env = %q, want the image's ENGINE_IMAGE_MODE, the MetalRuntime's FAKE_ENGINE_MODE "+
			"and the host's PATH", env)
	}
}

// TestEngineCommand_ArgvOrder: the program, then the MetalRuntime's args (the
// image's Cmd when it has none), then spec.extraArgs, placeholders replaced
// in both.
func TestEngineCommand_ArgvOrder(t *testing.T) {
	reference := engineImageRegistry(t) + "/engine:1"
	pushEngineImage(t, reference, hostEngineImage(t, "exit 0\n"))
	values := templateValues{Port: 8080, Name: "isvc"}
	for _, tc := range []struct {
		name        string
		binary      string
		runtimeArgs []string
		image       string
		want        []string
	}{
		{"a binary", "fake-engine", []string{"--port", "{port}"}, "",
			[]string{"--port", "8080", "--tokens", "256", "--tag", "isvc"}},
		{"an image with args", "", []string{"--port", "{port}"}, reference,
			[]string{"--entrypoint-arg", "--port", "8080", "--tokens", "256", "--tag", "isvc"}},
		{"an image without args", "", nil, reference,
			[]string{"--entrypoint-arg", "--from-cmd", "--tokens", "256", "--tag", "isvc"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e, cfg, _ := metalRuntimeFixture(t, "exit 0\n")
			e.engineImages = ociimage.NewStore(filepath.Join(t.TempDir(), "images"))
			cfg.MetalRuntime.Spec.Binary, cfg.MetalRuntime.Spec.Args = tc.binary, tc.runtimeArgs
			cfg.EngineImage = tc.image
			cfg.ExtraArgs = []string{"--tokens", "256", "--tag", "{name}"}
			command, err := e.engineCommand(context.Background(), cfg, cfg.MetalRuntime, values)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(command.Args, tc.want) {
				t.Fatalf("args = %q, want %q", command.Args, tc.want)
			}
			if tc.image == "" && command.Program != cfg.MetalRuntime.ProgramPaths["fake-engine"] {
				t.Fatalf("program = %s, want the resolved binary", command.Program)
			}
		})
	}
}

// imageRecordingExecutor is a recordingExecutor whose engines run the
// manifest digest their engine image resolves to, as MetalRuntimeExecutor's
// do.
type imageRecordingExecutor struct {
	*recordingExecutor
	engineImages *ociimage.Store
}

func (e *imageRecordingExecutor) StartProcess(ctx context.Context, cfg ExecutorConfig) (*ManagedProcess, error) {
	proc, err := e.recordingExecutor.StartProcess(ctx, cfg)
	if err != nil || cfg.EngineImage == "" {
		return proc, err
	}
	digest, err := e.engineImages.Resolve(ctx, cfg.EngineImage)
	if err != nil {
		return nil, err
	}
	proc.EngineImageDigest = digest.String()
	return proc, nil
}

// imageAgent is metalRuntimeAgent with an image store and an executor that
// records the engine image's digest on its engines.
func imageAgent(t *testing.T, objs ...runtimeObject) (*MetalAgent, *recordingExecutor) {
	t.Helper()
	a, ex, _ := metalRuntimeAgent(t, objs...)
	a.engineImages = ociimage.NewStore(filepath.Join(t.TempDir(), "images"))
	a.metalRuntimeExecutor = &imageRecordingExecutor{recordingExecutor: ex, engineImages: a.engineImages}
	return a, ex
}

// TestEnsureProcess_EngineImageDigestIsTheEngineIdentity: the engine restarts
// when spec.image resolves to another manifest digest, and not when only its
// tag changes.
func TestEnsureProcess_EngineImageDigestIsTheEngineIdentity(t *testing.T) {
	host := engineImageRegistry(t)
	first := pushEngineImage(t, host+"/engine:1", hostEngineImage(t, "echo first\n"))
	pushEngineImage(t, host+"/engine:retagged", hostEngineImage(t, "echo first\n"))
	second := pushEngineImage(t, host+"/engine:2", hostEngineImage(t, "echo second\n"))

	isvc := metalRuntimeISVC("svc", "laya")
	isvc.Spec.Image = host + "/engine:1@" + first.String()
	a, ex := imageAgent(t, isvc, refusalModel(), imageMetalRuntime("laya", "--port", "{port}"))
	ctx := context.Background()
	if err := a.ensureProcess(ctx, isvc); err != nil {
		t.Fatalf("ensureProcess: %v", err)
	}
	if ex.starts != 1 || ex.lastCfg.EngineImage != isvc.Spec.Image ||
		a.processes["default/svc"].EngineImageDigest != first.String() {
		t.Fatalf("starts = %d image = %q, want one start of %s", ex.starts, ex.lastCfg.EngineImage, first)
	}

	for _, sameDigest := range []string{host + "/engine:retagged@" + first.String(), host + "/engine:retagged"} {
		isvc.Spec.Image = sameDigest
		if err := a.ensureProcess(ctx, isvc); err != nil {
			t.Fatalf("ensureProcess(%s): %v", sameDigest, err)
		}
		if ex.starts != 1 {
			t.Fatalf("spec.image %s, the same digest, restarted the engine (starts = %d)", sameDigest, ex.starts)
		}
	}

	isvc.Spec.Image = host + "/engine:2@" + second.String()
	if err := a.ensureProcess(ctx, isvc); err != nil {
		t.Fatalf("ensureProcess: %v", err)
	}
	if ex.starts != 2 || a.processes["default/svc"].EngineImageDigest != second.String() {
		t.Fatalf("starts = %d, want a restart onto %s", ex.starts, second)
	}
}

// TestEnsureProcess_BuiltInRuntimesIgnoreSpecImage: a native service of a
// built-in runtime keeps running the host's engine binary whatever spec.image
// names, as before engine images, and an adopted engine with no image digest
// is kept.
func TestEnsureProcess_BuiltInRuntimesIgnoreSpecImage(t *testing.T) {
	isvc := refusalISVC("svc")
	isvc.Spec.Runtime = runtimeLlamaCPP
	isvc.Spec.Image = "ghcr.io/ggml-org/llama.cpp:server"
	a, ex, _ := refusalFixture(t, MetalAgentConfig{}, isvc, refusalModel())
	imagesDir := filepath.Join(t.TempDir(), "images")
	a.engineImages = ociimage.NewStore(imagesDir)
	ctx := context.Background()
	if err := a.ensureProcess(ctx, isvc); err != nil {
		t.Fatalf("ensureProcess: %v", err)
	}
	if ex.starts != 1 || ex.lastCfg.EngineImage != "" {
		t.Fatalf("starts = %d image = %q, want one start of the llama.cpp binary", ex.starts, ex.lastCfg.EngineImage)
	}
	if err := a.ensureProcess(ctx, isvc); err != nil || ex.starts != 1 {
		t.Fatalf("ensureProcess again: err = %v starts = %d, want the running engine kept", err, ex.starts)
	}
	if references, _ := filepath.Glob(filepath.Join(imagesDir, "*")); len(references) != 0 {
		t.Fatalf("a built-in runtime's spec.image was resolved: %v", references)
	}

	vz := &inferencev1alpha1.InferenceService{Spec: inferencev1alpha1.InferenceServiceSpec{
		Image: "registry.example/engine:1", Executor: inferencev1alpha1.ExecutorVZ}}
	daemon := &resolvedMetalRuntime{Spec: inferencev1alpha1.MetalRuntimeSpec{
		Daemon: &inferencev1alpha1.MetalRuntimeDaemon{}}}
	if got := metalRuntimeEngineImage(vz, &resolvedMetalRuntime{}); got != "" {
		t.Fatalf("metalRuntimeEngineImage(vz) = %q, want none: a VM runs spec.image", got)
	}
	native := vz.DeepCopy()
	native.Spec.Executor = inferencev1alpha1.ExecutorNative
	if got := metalRuntimeEngineImage(native, daemon); got != "" {
		t.Fatalf("metalRuntimeEngineImage(daemon) = %q, want none", got)
	}
	if got := metalRuntimeEngineImage(native, nil); got != "" {
		t.Fatalf("metalRuntimeEngineImage(built-in runtime) = %q, want none", got)
	}
}

func TestEnsureProcess_EngineImageRefusals(t *testing.T) {
	host := engineImageRegistry(t)
	otherPlatform := v1.Platform{OS: "windows", Architecture: "amd64"}
	pushEngineImage(t, host+"/engine:windows", engineImageFiles(t, otherPlatform,
		v1.Config{Entrypoint: []string{"/engine.exe"}}, map[string]string{"engine.exe": "MZ"}))
	for _, tc := range []struct {
		name   string
		mr     *inferencev1alpha1.MetalRuntime
		image  string
		reason string
		want   string
	}{
		{"no binary and no image", imageMetalRuntime("laya"), "", EventReasonMetalRuntimeNeedsImage,
			`MetalRuntime "laya" sets neither binary nor daemon`},
		{"no entry for the host", imageMetalRuntime("laya"), host + "/engine:windows",
			EventReasonImagePlatformNotAvailable, "has no " + ociimage.HostPlatform().OS},
		{"a daemon with an image", testDaemonMetalRuntime("laya", 10100, ""), host + "/engine:windows",
			EventReasonRuntimeNotAvailable, "is a daemon, which runs no spec.image"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			isvc := metalRuntimeISVC("svc", "laya")
			isvc.Spec.Image = tc.image
			a, ex := imageAgent(t, isvc, refusalModel(), tc.mr)
			err := a.ensureProcess(context.Background(), isvc)
			if err == nil || !strings.Contains(err.Error(), tc.reason) || !strings.Contains(err.Error(), tc.want) ||
				ex.starts != 0 {
				t.Fatalf("err = %v starts = %d, want %s: %s", err, ex.starts, tc.reason, tc.want)
			}
			got := &inferencev1alpha1.InferenceService{}
			if err := a.config.K8sClient.Get(context.Background(),
				types.NamespacedName{Name: isvc.Name, Namespace: isvc.Namespace}, got); err != nil {
				t.Fatal(err)
			}
			if got.Status.SchedulingStatus != tc.reason {
				t.Fatalf("schedulingStatus = %q, want %q", got.Status.SchedulingStatus, tc.reason)
			}
		})
	}
}

// TestStartAdoption_RemovesEngineImagesNoAdoptedEngineRuns: the unpacked
// image of an adopted engine stays and every other one is removed.
func TestStartAdoption_RemovesEngineImagesNoAdoptedEngineRuns(t *testing.T) {
	host := engineImageRegistry(t)
	used := pushEngineImage(t, host+"/engine:used", hostEngineImage(t, "echo used\n"))
	unused := pushEngineImage(t, host+"/engine:unused", hostEngineImage(t, "echo unused\n"))
	a, _ := imageAgent(t)
	ctx := context.Background()
	imageDirs := map[string]string{}
	for tag, digest := range map[string]v1.Hash{"used": used, "unused": unused} {
		unpacked, err := a.engineImages.Unpack(ctx, host+"/engine:"+tag, digest)
		if err != nil {
			t.Fatal(err)
		}
		imageDirs[tag] = filepath.Dir(unpacked.RootFS)
	}
	a.processes["default/svc"] = &ManagedProcess{Name: "svc", Namespace: "default", EngineImageDigest: used.String()}

	a.startAdoption(ctx)
	if _, err := os.Stat(imageDirs["used"]); err != nil {
		t.Fatalf("the adopted engine's image was removed: %v", err)
	}
	if _, err := os.Stat(imageDirs["unused"]); !os.IsNotExist(err) {
		t.Fatalf("an image no engine runs survived adoption (err %v)", err)
	}
}

// TestEngineRecord_CarriesTheEngineImageDigest: the running record keeps the
// digest, so an adopted engine keeps its identity, and a record without one
// adopts as an engine that runs no image.
func TestEngineRecord_CarriesTheEngineImageDigest(t *testing.T) {
	a, _ := imageAgent(t)
	proc := &ManagedProcess{Name: "svc", Namespace: "default", PID: os.Getpid(), Port: 18080,
		Runtime: "laya", EngineImageDigest: "sha256:" + strings.Repeat("a", 64)}
	if err := a.engineRecords.WriteRunning(proc); err != nil {
		t.Fatal(err)
	}
	rec, ok := a.engineRecords.read("default", "svc")
	if !ok || rec.EngineImageDigest != proc.EngineImageDigest {
		t.Fatalf("record = %+v, want engineImageDigest %s", rec, proc.EngineImageDigest)
	}
	a.storeAdopted(rec, true, false)
	if got := a.processes["default/svc"].EngineImageDigest; got != proc.EngineImageDigest {
		t.Fatalf("adopted EngineImageDigest = %q, want %s", got, proc.EngineImageDigest)
	}
}
