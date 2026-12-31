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
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	v1 "github.com/google/go-containerregistry/pkg/v1"
	corev1 "k8s.io/api/core/v1"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/pkg/agent/policy"
	"github.com/defilantech/llmkube/pkg/ociimage"
)

func TestPodmanRunArgs(t *testing.T) {
	args := podmanRunArgs(containerRunSpec{
		Name:     "llmkube-ns-svc",
		Labels:   map[string]string{"b": "2", "a": "1"},
		Image:    "registry.example/engine@sha256:abc",
		ModelDir: "/store/qwen",
		Volumes: []containerVolume{
			{HostPath: "/home/user/.local/share/engine", ContainerPath: "/state"},
			{HostPath: "/etc/engine", ContainerPath: "/config", ReadOnly: true},
		},
		Devices:          []string{"vendor.example/accelerator=0"},
		Env:              []string{"ENGINE_MODE=fast"},
		PassthroughEnv:   []string{"HF_TOKEN"},
		MemoryLimitBytes: 2 << 30,
		Args:             []string{"--model", "/models/model.gguf", "--port", "8080"},
	})
	want := []string{"run", "--detach", "--name", "llmkube-ns-svc", "--network", "host", "--pull", "never",
		"--log-driver", "k8s-file", "--read-only", "--read-only-tmpfs=true", "--userns", "keep-id",
		"--label", "a=1", "--label", "b=2",
		"--mount", "type=bind,source=/store/qwen,destination=/models,ro=true",
		"--mount", "type=bind,source=/home/user/.local/share/engine,destination=/state",
		"--mount", "type=bind,source=/etc/engine,destination=/config,ro=true",
		"--device", "vendor.example/accelerator=0",
		"--env", "ENGINE_MODE=fast", "--env", "HF_TOKEN",
		"--memory", "2147483648",
		"registry.example/engine@sha256:abc", "--model", "/models/model.gguf", "--port", "8080"}
	if !reflect.DeepEqual(args, want) {
		t.Fatalf("podman run args\n got %q\nwant %q", args, want)
	}
	for _, flag := range []string{"--restart", "--rm", "--publish", "-p", "--publish-all", "-P"} {
		if slices.Contains(args, flag) {
			t.Errorf("podman run args carry %s: the agent alone restarts and reaches the engine", flag)
		}
	}
}

// TestPodmanCreateArgs: an engine container with a Discard stream is
// created as podman run would start it, with the none log driver.
func TestPodmanCreateArgs(t *testing.T) {
	spec := containerRunSpec{Name: "c", Image: "registry.example/engine@sha256:abc", Args: []string{"--port", "8080"}}
	run, create := podmanRunArgs(spec), podmanCreateArgs(spec)
	if create[0] != "create" || slices.Contains(create, "--detach") || runArgValue(create, "--log-driver") != "none" {
		t.Errorf("podman create args = %q, want create with the none log driver", create)
	}
	if !reflect.DeepEqual(create[1:], slices.Replace(slices.Clone(run[2:]), slices.Index(run[2:], "k8s-file"),
		slices.Index(run[2:], "k8s-file")+1, "none")) {
		t.Errorf("podman create args\n got %q\nwant those of run %q", create, run)
	}
}

func TestPodmanRunArgs_NoModelNoMemoryLimit(t *testing.T) {
	args := podmanRunArgs(containerRunSpec{Name: "c", Image: "registry.example/engine@sha256:abc"})
	for _, flag := range []string{"--mount", "--memory", "--device"} {
		if slices.Contains(args, flag) {
			t.Errorf("podman run args = %q carry %s for a spec that sets none", args, flag)
		}
	}
}

func TestContainerTemplateValues(t *testing.T) {
	values := templateValues{ModelPath: "/store/set/model.safetensors", ModelDir: "/store/set", Port: 9000,
		BindHost: "127.0.0.1"}
	got := containerTemplateValues(values, metalRuntimeModel{Path: "/store/set/model.safetensors", Dir: "/store/set"}, nil)
	if got.ModelPath != "/models/model.safetensors" || got.ModelDir != "/models" || got.Port != 9000 ||
		got.BindHost != "127.0.0.1" {
		t.Errorf("container values = %+v, want the model under /models and the rest as on the host", got)
	}
	nested := containerTemplateValues(values, metalRuntimeModel{Path: "/store/set/sub/a.bin", Dir: "/store/set"}, nil)
	if nested.ModelPath != "/models/sub/a.bin" {
		t.Errorf("nested {modelPath} = %q, want /models/sub/a.bin", nested.ModelPath)
	}
	dir := containerTemplateValues(values, metalRuntimeModel{Path: "/store/qwen", Dir: "/store/qwen"}, nil)
	if dir.ModelPath != "/models" {
		t.Errorf("directory {modelPath} = %q, want /models", dir.ModelPath)
	}
	if none := containerTemplateValues(values, metalRuntimeModel{}, nil); none.ModelPath != values.ModelPath {
		t.Errorf("no model: {modelPath} = %q, want it unchanged", none.ModelPath)
	}
}

func TestPinnedImageReference(t *testing.T) {
	digest := v1.Hash{Algorithm: "sha256", Hex: strings.Repeat("a", 64)}
	for reference, want := range map[string]string{
		"ghcr.io/owner/engine:1":                                   "ghcr.io/owner/engine@" + digest.String(),
		"ghcr.io/owner/engine:1@sha256:" + strings.Repeat("b", 64): "ghcr.io/owner/engine@" + digest.String(),
		"busybox": "index.docker.io/library/busybox@" + digest.String(),
	} {
		got, err := pinnedImageReference(reference, digest)
		if err != nil || got != want {
			t.Errorf("pinnedImageReference(%s) = %q, %v; want %s", reference, got, err, want)
		}
	}
}

func TestResolveContainerVolumes(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	state := filepath.Join(root, "engine")
	if err := os.Mkdir(state, 0o700); err != nil {
		t.Fatal(err)
	}
	outside := t.TempDir()
	link := filepath.Join(root, "escape")
	if err := os.Symlink(outside, link); err != nil {
		t.Fatal(err)
	}
	roots, err := ParseAllowedVolumeRoots([]string{root})
	if err != nil {
		t.Fatal(err)
	}
	rt := &resolvedMetalRuntime{Name: "engine"}
	rt.Spec.VolumeMounts = []corev1.VolumeMount{{Name: "state", MountPath: "/state"},
		{Name: "state", MountPath: "/config", ReadOnly: true}}
	rt.Spec.Volumes = []corev1.Volume{hostPathVolume("state", state, corev1.HostPathDirectory)}
	volumes, err := resolveContainerVolumes(rt, roots, "", true)
	want := []containerVolume{{HostPath: state, ContainerPath: "/state"},
		{HostPath: state, ContainerPath: "/config", ReadOnly: true}}
	if err != nil || !reflect.DeepEqual(volumes, want) {
		t.Fatalf("volumes = %+v, %v; want %+v", volumes, err, want)
	}

	for _, hostPath := range []string{outside, link} {
		rt.Spec.Volumes = []corev1.Volume{hostPathVolume("state", hostPath, corev1.HostPathDirectory)}
		_, err := resolveContainerVolumes(rt, roots, "", true)
		var notAllowed *VolumeNotAllowedError
		if !errors.As(err, &notAllowed) || !strings.Contains(err.Error(), "--allowed-volume-roots") {
			t.Errorf("hostPath %s: err = %v, want a VolumeNotAllowedError naming --allowed-volume-roots", hostPath, err)
		}
	}
	rt.Spec.Volumes = []corev1.Volume{hostPathVolume("state", state, corev1.HostPathDirectory)}
	if _, err := resolveContainerVolumes(rt, policy.Roots{}, "", true); err == nil ||
		!strings.Contains(err.Error(), "(none)") {
		t.Errorf("no roots: err = %v, want a refusal naming none", err)
	}
}

// TestResolveContainerVolumes_HostPathType: hostPath.type is checked as the
// kubelet checks it, and a missing DirectoryOrCreate or FileOrCreate path is
// created only with createMissing.
func TestResolveContainerVolumes_HostPathType(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(root, "dir")
	if err := os.Mkdir(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(root, "file")
	if err := os.WriteFile(file, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	roots, err := ParseAllowedVolumeRoots([]string{root, "/dev"})
	if err != nil {
		t.Fatal(err)
	}
	missing := filepath.Join(root, "missing")
	for _, tc := range []struct {
		name     string
		hostPath string
		pathType corev1.HostPathType
		want     string
	}{
		{"unset on a missing path", missing, corev1.HostPathUnset, ""},
		{"Directory on a directory", dir, corev1.HostPathDirectory, ""},
		{"Directory on a missing path", missing, corev1.HostPathDirectory, "does not exist"},
		{"Directory on a file", file, corev1.HostPathDirectory, "is a regular file"},
		{"DirectoryOrCreate on a file", file, corev1.HostPathDirectoryOrCreate, "is a regular file"},
		{"File on a file", file, corev1.HostPathFile, ""},
		{"File on a directory", dir, corev1.HostPathFile, "is a directory"},
		{"File on a missing path", missing, corev1.HostPathFile, "does not exist"},
		{"FileOrCreate on a directory", dir, corev1.HostPathFileOrCreate, "is a directory"},
		{"CharDevice on /dev/null", "/dev/null", corev1.HostPathCharDev, ""},
		{"BlockDevice on /dev/null", "/dev/null", corev1.HostPathBlockDev, "is a character device"},
		{"Socket on a file", file, corev1.HostPathSocket, "is a regular file"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rt := &resolvedMetalRuntime{Name: "engine"}
			rt.Spec.Volumes = []corev1.Volume{hostPathVolume("state", tc.hostPath, tc.pathType)}
			_, err := resolveContainerVolumes(rt, roots, "", true)
			if tc.want == "" {
				if err != nil {
					t.Fatalf("err = %v, want nil", err)
				}
				return
			}
			var notAvailable *VolumeNotAvailableError
			if !errors.As(err, &notAvailable) || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want a VolumeNotAvailableError containing %q", err, tc.want)
			}
		})
	}

	for _, tc := range []struct {
		pathType corev1.HostPathType
		isDir    bool
		mode     os.FileMode
	}{
		{corev1.HostPathDirectoryOrCreate, true, hostPathDirectoryMode},
		{corev1.HostPathFileOrCreate, false, hostPathFileMode},
	} {
		created := filepath.Join(root, string(tc.pathType))
		rt := &resolvedMetalRuntime{Name: "engine"}
		rt.Spec.Volumes = []corev1.Volume{hostPathVolume("state", created, tc.pathType)}
		if _, err := resolveContainerVolumes(rt, roots, "", false); err != nil {
			t.Fatalf("%s before the start: %v", tc.pathType, err)
		}
		if _, err := os.Stat(created); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%s created %s before the start: %v", tc.pathType, created, err)
		}
		if _, err := resolveContainerVolumes(rt, roots, "", true); err != nil {
			t.Fatalf("%s at the start: %v", tc.pathType, err)
		}
		info, err := os.Stat(created)
		if err != nil || info.IsDir() != tc.isDir || info.Mode().Perm() != tc.mode&^currentUmask(t) {
			t.Errorf("%s created %v, %v; want directory %t, mode %s", tc.pathType, info, err, tc.isDir, tc.mode)
		}
	}
}

// currentUmask is the process's umask, which narrows the modes os.MkdirAll
// and os.OpenFile create with.
func currentUmask(t *testing.T) os.FileMode {
	t.Helper()
	probe := filepath.Join(t.TempDir(), "umask")
	if err := os.WriteFile(probe, nil, 0o777); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(probe)
	if err != nil {
		t.Fatal(err)
	}
	return 0o777 &^ info.Mode().Perm()
}

// TestMetalRuntimeStartProcess_RefusesAMissingDirectoryVolume: the engine
// whose Directory volume is missing, or whose writable mount cannot write to
// its directory, is never run, and the start fails with a
// *VolumeNotAvailableError; a missing DirectoryOrCreate directory is created
// and mounted writable.
func TestMetalRuntimeStartProcess_RefusesAMissingDirectoryVolume(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	roots, err := ParseAllowedVolumeRoots([]string{root})
	if err != nil {
		t.Fatal(err)
	}
	labels := filepath.Join(root, "laya")
	start := func(t *testing.T, pathType corev1.HostPathType) (*fakeContainers, error) {
		e, cfg, containers, _ := containerExecutorFixture(t)
		e.volumeRoots = roots
		cfg.MetalRuntime.Spec.Volumes = []corev1.Volume{hostPathVolume("laya", labels, pathType)}
		cfg.MetalRuntime.Spec.VolumeMounts = []corev1.VolumeMount{{Name: "laya", MountPath: labels}}
		proc, err := e.StartProcess(context.Background(), cfg)
		if err == nil {
			t.Cleanup(func() { _ = e.StopProcess(proc.PID) })
		}
		return containers, err
	}

	containers, err := start(t, corev1.HostPathDirectory)
	var notAvailable *VolumeNotAvailableError
	if !errors.As(err, &notAvailable) || len(containers.runArgs) != 0 {
		t.Fatalf("a missing Directory: err = %v, podman runs = %d; want a VolumeNotAvailableError and no run",
			err, len(containers.runArgs))
	}

	containers, err = start(t, corev1.HostPathDirectoryOrCreate)
	if err != nil || len(containers.runArgs) != 1 {
		t.Fatalf("a missing DirectoryOrCreate: err = %v, podman runs = %d; want one run", err,
			len(containers.runArgs))
	}
	if info, err := os.Stat(labels); err != nil || !info.IsDir() {
		t.Fatalf("DirectoryOrCreate left %s: %v", labels, err)
	}
	mount := "type=bind,source=" + labels + ",destination=" + labels
	if !slices.Contains(containers.runArgs[0], mount) {
		t.Errorf("run args %q do not mount %s writable", containers.runArgs[0], labels)
	}

	if os.Getuid() == 0 {
		return
	}
	if err := os.Chmod(labels, 0o500); err != nil { //nolint:gosec // G302: a directory, made read-only
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(labels, 0o700) }) //nolint:gosec // G302: a directory, made writable again
	containers, err = start(t, corev1.HostPathDirectory)
	if !errors.As(err, &notAvailable) || !strings.Contains(err.Error(), "not writable") ||
		len(containers.runArgs) != 0 {
		t.Fatalf("a read-only directory mounted writable: err = %v, podman runs = %d; want a refusal and no run",
			err, len(containers.runArgs))
	}
}

func TestParseAllowedVolumeRoots(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "file")
	if err := os.WriteFile(file, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ParseAllowedVolumeRoots([]string{dir, " "}); err != nil {
		t.Errorf("an existing directory: %v", err)
	}
	for _, entry := range []string{"relative", file, filepath.Join(dir, "missing")} {
		if _, err := ParseAllowedVolumeRoots([]string{entry}); err == nil {
			t.Errorf("ParseAllowedVolumeRoots(%q) = nil, want an error", entry)
		}
	}
}

// containerExecutorFixture is metalRuntimeFixture for spec.executor podman:
// its MetalRuntime's engine is an image pushed to an in-memory registry, and
// fakeContainers runs it. The model is the file qwen/model.gguf in the store.
func containerExecutorFixture(t *testing.T) (*MetalRuntimeExecutor, ExecutorConfig, *fakeContainers, v1.Hash) {
	t.Helper()
	reference := engineImageRegistry(t) + "/engine:1"
	digest := pushEngineImage(t, reference, hostEngineImage(t, "exit 0\n"))
	e, cfg, _ := metalRuntimeFixture(t, "exit 1\n")
	if err := os.WriteFile(filepath.Join(e.modelStorePath, "qwen", "model.gguf"), []byte("weights"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg.ModelSource = "qwen/model.gguf"
	cfg.MetalRuntime.Spec.Binary = ""
	cfg.MetalRuntime.ProgramPaths = map[string]string{}
	cfg.MetalRuntime.Spec.Devices = []string{"vendor.example/accelerator=0"}
	cfg.EngineImage = reference
	cfg.Executor = inferencev1alpha1.ExecutorPodman
	cfg.SpecHash = "spec-hash"
	cfg.ModelWeightsDigest = "weights-digest"
	e.engineImages = ociimage.NewStore(filepath.Join(t.TempDir(), "images"))
	containers := newFakeContainers()
	e.containers = containers
	e.containerStateDir = "/state/dir"
	port := readyPathPort(t)
	e.allocatePort = func() (int, error) { return port, nil }
	return e, cfg, containers, digest
}

// TestMetalRuntimeStartProcess_RunsTheImageAsAContainer: the container runs
// the image pinned by the digest its reference resolves to, on the host's
// network, with the model's directory read-only at /models and {modelPath}
// rendered there, the MetalRuntime's devices, and labels naming the service,
// its spec hash, image digest and Model weights.
func TestMetalRuntimeStartProcess_RunsTheImageAsAContainer(t *testing.T) {
	e, cfg, containers, digest := containerExecutorFixture(t)
	var spawned SpawnedProcess
	cfg.OnSpawned = func(sp SpawnedProcess) error { spawned = sp; return nil }

	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	pinned, _ := pinnedImageReference(cfg.EngineImage, digest)
	if len(containers.runArgs) != 1 {
		t.Fatalf("podman runs = %d, want 1", len(containers.runArgs))
	}
	args := containers.runArgs[0]
	imageAt := slices.Index(args, pinned)
	if imageAt < 0 {
		t.Fatalf("run args %q do not run %s", args, pinned)
	}
	wantEngineArgs := []string{"serve", "--model", "/models/model.gguf", "--host", "127.0.0.1",
		"--port=" + strconv.Itoa(proc.Port), "--alias", "qwen38", "--budget", "1024"}
	if got := args[imageAt+1:]; !reflect.DeepEqual(got, wantEngineArgs) {
		t.Errorf("engine args\n got %q\nwant %q", got, wantEngineArgs)
	}
	modelDir := filepath.Join(e.modelStorePath, "qwen")
	for _, pair := range [][2]string{
		{"--network", "host"},
		{"--mount", "type=bind,source=" + modelDir + ",destination=/models,ro=true"},
		{"--device", "vendor.example/accelerator=0"},
		{"--env", "FAKE_ENGINE_MODE=test"},
		{"--name", "llmkube-ns-isvc"},
	} {
		if runArgValue(args, pair[0]) != pair[1] {
			t.Errorf("run args %q: %s = %q, want %q", args, pair[0], runArgValue(args, pair[0]), pair[1])
		}
	}
	state, err := containers.Inspect(context.Background(), "llmkube-ns-isvc")
	if err != nil {
		t.Fatal(err)
	}
	for key, want := range map[string]string{
		inferencev1alpha1.LabelManagedBy: inferencev1alpha1.ManagedByMetalAgent,
		containerLabelNamespace:          "ns", containerLabelName: "isvc",
		containerLabelSpecHash: "spec-hash", containerLabelImageDigest: digest.String(),
		containerLabelModelWeightsDigest: "weights-digest", containerLabelStateDir: "/state/dir",
	} {
		if state.Labels[key] != want {
			t.Errorf("label %s = %q, want %q", key, state.Labels[key], want)
		}
	}
	if proc.EngineImageDigest != digest.String() || proc.PID != 0 || proc.Executor != inferencev1alpha1.ExecutorPodman ||
		proc.MetalRuntime.Container == nil || proc.MetalRuntime.Container.ID != state.ID ||
		proc.ModelPath != filepath.Join(modelDir, "model.gguf") || !proc.Healthy {
		t.Errorf("process = %+v (container %+v), want the container's engine with the host model path",
			proc, proc.MetalRuntime.Container)
	}
	if spawned.MetalRuntime == nil || spawned.MetalRuntime.Container == nil || spawned.PID != 0 ||
		spawned.Executor != inferencev1alpha1.ExecutorPodman {
		t.Errorf("spawned = %+v, want the container recorded before the probes", spawned)
	}
	if log, err := os.ReadFile(proc.logPath); err != nil || !strings.Contains(string(log), "output of llmkube-ns-isvc") {
		t.Errorf("engine log = %q, %v; want the container's output", log, err)
	}
}

// TestMetalRuntimeStartProcess_StopsThePreviousContainerFirst: a container
// the service's last engine left, running or not, is stopped and removed,
// and gone, before the new one runs.
func TestMetalRuntimeStartProcess_StopsThePreviousContainerFirst(t *testing.T) {
	e, cfg, containers, _ := containerExecutorFixture(t)
	containers.add(containerState{ID: "old", Name: "llmkube-ns-isvc", Running: true})
	if _, err := e.StartProcess(context.Background(), cfg); err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	calls := containers.callLog()
	stopAt, rmAt, runAt := slices.Index(calls, "stop llmkube-ns-isvc"), slices.Index(calls, "rm llmkube-ns-isvc"),
		slices.Index(calls, "run llmkube-ns-isvc")
	if stopAt < 0 || rmAt < stopAt || runAt < rmAt {
		t.Fatalf("calls = %q, want stop, then rm, then run", calls)
	}
}

// TestMetalRuntimeStartProcess_ImageCmdStandsInForEmptyArgs: with no
// spec.args, the image's Cmd comes before spec.extraArgs, as for an image
// engine on the host.
func TestMetalRuntimeStartProcess_ImageCmdStandsInForEmptyArgs(t *testing.T) {
	e, cfg, containers, digest := containerExecutorFixture(t)
	cfg.MetalRuntime.Spec.Args = nil
	cfg.ExtraArgs = []string{"--name", "{name}"}
	containers.imageCommand = []string{"--from-cmd"}
	if _, err := e.StartProcess(context.Background(), cfg); err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	pinned, _ := pinnedImageReference(cfg.EngineImage, digest)
	args := containers.runArgs[0]
	got, want := args[slices.Index(args, pinned)+1:], []string{"--from-cmd", "--name", "isvc"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("engine args = %q, want %q", got, want)
	}
}

// TestMetalRuntimeStartProcess_ContainerExitBeforeReady: a container whose
// engine exits before its probes pass fails the start with its log and is
// removed.
func TestMetalRuntimeStartProcess_ContainerExitBeforeReady(t *testing.T) {
	e, cfg, containers, _ := containerExecutorFixture(t)
	containers.exitOnRun = true
	_, err := e.StartProcess(context.Background(), cfg)
	if !errors.Is(err, errChildExited) {
		t.Fatalf("err = %v, want the engine's exit", err)
	}
	_, inspectErr := containers.Inspect(context.Background(), "llmkube-ns-isvc")
	if !errors.Is(inspectErr, errContainerNotFound) {
		t.Errorf("the exited container is still there: %v", inspectErr)
	}
}

// TestMetalRuntimeStartProcess_UnknownCDIDevice: podman's refusal of a CDI
// device no host spec defines reaches the agent typed.
func TestMetalRuntimeStartProcess_UnknownCDIDevice(t *testing.T) {
	e, cfg, containers, _ := containerExecutorFixture(t)
	containers.runErr = &ContainerDeviceNotAvailableError{Devices: cfg.MetalRuntime.Spec.Devices,
		Message: "Error: setting up CDI devices: unresolvable CDI devices vendor.example/accelerator=0"}
	_, err := e.StartProcess(context.Background(), cfg)
	var deviceErr *ContainerDeviceNotAvailableError
	if !errors.As(err, &deviceErr) {
		t.Fatalf("err = %v, want a ContainerDeviceNotAvailableError", err)
	}
}

// TestMetalRuntimeStartProcess_RecordFailureRemovesTheContainer: a container
// the agent cannot record does not keep running.
func TestMetalRuntimeStartProcess_RecordFailureRemovesTheContainer(t *testing.T) {
	e, cfg, containers, _ := containerExecutorFixture(t)
	cfg.OnSpawned = func(SpawnedProcess) error { return errors.New("disk full") }
	if _, err := e.StartProcess(context.Background(), cfg); err == nil {
		t.Fatal("StartProcess succeeded with a failing record")
	}
	if _, err := containers.Inspect(context.Background(), "llmkube-ns-isvc"); !errors.Is(err, errContainerNotFound) {
		t.Errorf("the unrecorded container is still there: %v", err)
	}
}

func TestStopEngineContainer_StopsRemovesAndWaits(t *testing.T) {
	containers := newFakeContainers()
	containers.add(containerState{ID: "c1", Name: "llmkube-ns-svc", Running: true})
	if err := stopEngineContainer(context.Background(), containers, "llmkube-ns-svc", stopGracePeriod); err != nil {
		t.Fatalf("stopEngineContainer: %v", err)
	}
	got, want := containers.callLog(), []string{"stop llmkube-ns-svc", "rm llmkube-ns-svc"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("calls = %q, want %q", got, want)
	}
	if err := stopEngineContainer(context.Background(), containers, "llmkube-ns-svc", stopGracePeriod); err != nil {
		t.Errorf("a container already gone: %v, want it stopped", err)
	}
}

// TestMetalRuntimeStartProcess_DiscardContainerRunsAttached: a container
// with both streams Discard is created with the none log driver and started
// attached, its output only counted once it is ready, and no log file
// opened.
func TestMetalRuntimeStartProcess_DiscardContainerRunsAttached(t *testing.T) {
	e, cfg, containers, _ := containerExecutorFixture(t)
	discard := inferencev1alpha1.MetalRuntimeStreamDiscard
	cfg.MetalRuntime.Spec.Output = &inferencev1alpha1.MetalRuntimeOutput{Stdout: discard, Stderr: discard}
	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	args := containers.runArgs[0]
	if args[0] != "create" || runArgValue(args, "--log-driver") != "none" {
		t.Errorf("podman args = %q, want create with the none log driver", args)
	}
	calls := containers.callLog()
	if !slices.Contains(calls, "start-attached llmkube-ns-isvc") || slices.Contains(calls, "logs llmkube-ns-isvc") {
		t.Errorf("calls = %q, want an attached start and no podman logs", calls)
	}
	if proc.logPath != "" {
		t.Errorf("process log = %q, want none", proc.logPath)
	}
	if logs, _ := filepath.Glob(filepath.Join(e.modelStorePath, "*.log")); len(logs) != 0 {
		t.Errorf("log files %q, want none", logs)
	}
	containers.exitContainer("llmkube-ns-isvc")
	if got, want := proc.discardedOutput.countOnceEnded(),
		int64(len("output of llmkube-ns-isvc\nerrors of llmkube-ns-isvc\n")); got != want {
		t.Errorf("discarded bytes = %d, want the container's stdout and stderr, %d", got, want)
	}
	if tail := proc.discardedOutput.lastLines(processLogTailLines); tail != "" {
		t.Errorf("discarded tail of a ready container = %q, want none kept", tail)
	}
}

// TestMetalRuntimeStartProcess_DiscardContainerStderr: a LogFile stdout goes
// to the log file and a Discard stderr to no file.
func TestMetalRuntimeStartProcess_DiscardContainerStderr(t *testing.T) {
	e, cfg, containers, _ := containerExecutorFixture(t)
	cfg.MetalRuntime.Spec.Output = &inferencev1alpha1.MetalRuntimeOutput{
		Stdout: inferencev1alpha1.MetalRuntimeStreamLogFile, Stderr: inferencev1alpha1.MetalRuntimeStreamDiscard}
	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	log, err := os.ReadFile(proc.logPath)
	if err != nil || string(log) != "output of llmkube-ns-isvc\n" {
		t.Errorf("log = %q, %v; want the container's stdout only", log, err)
	}
	containers.exitContainer("llmkube-ns-isvc")
	if got, want := proc.discardedOutput.countOnceEnded(), int64(len("errors of llmkube-ns-isvc\n")); got != want {
		t.Errorf("discarded bytes = %d, want the container's stderr, %d", got, want)
	}
}

// TestMetalRuntimeStartProcess_DiscardContainerExitCarriesTheTail: a
// container that exits before it is ready fails the start with the tail of
// its Discard stream.
func TestMetalRuntimeStartProcess_DiscardContainerExitCarriesTheTail(t *testing.T) {
	e, cfg, containers, _ := containerExecutorFixture(t)
	cfg.MetalRuntime.Spec.Output = &inferencev1alpha1.MetalRuntimeOutput{
		Stderr: inferencev1alpha1.MetalRuntimeStreamDiscard}
	containers.exitOnRun = true
	_, err := e.StartProcess(context.Background(), cfg)
	if !errors.Is(err, errChildExited) || !strings.Contains(err.Error(), "errors of llmkube-ns-isvc") {
		t.Fatalf("err = %v, want the engine's exit with its discarded stderr", err)
	}
}
