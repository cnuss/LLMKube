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
	"slices"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

func TestPodmanProgram(t *testing.T) {
	missing := func(string) (string, error) { return "", os.ErrNotExist }
	found := func(string) (string, error) { return "/usr/bin/podman", nil }
	if _, why := podmanProgram("darwin", "", found); !strings.Contains(why, "Linux hosts only") {
		t.Errorf("macOS: %q, want a refusal naming Linux", why)
	}
	if _, why := podmanProgram("linux", "", missing); !strings.Contains(why, "--podman-bin") {
		t.Errorf("no podman on $PATH: %q, want a refusal naming --podman-bin", why)
	}
	if program, why := podmanProgram("linux", "", found); program != "/usr/bin/podman" || why != "" {
		t.Errorf("podman on $PATH: %q, %q", program, why)
	}
	if program, why := podmanProgram("linux", "/opt/podman", missing); program != "/opt/podman" || why != "" {
		t.Errorf("--podman-bin: %q, %q", program, why)
	}
}

// podmanAgent is imageAgent with fakeContainers as the agent's podman, an
// image MetalRuntime "podman-engine" and a service "svc" of it under
// spec.executor podman with an image pushed to an in-memory registry.
func podmanAgent(t *testing.T, mutate func(*inferencev1alpha1.MetalRuntime, *inferencev1alpha1.InferenceService),
) (*MetalAgent, *recordingExecutor, *fakeContainers, *inferencev1alpha1.InferenceService) {
	t.Helper()
	host := engineImageRegistry(t)
	digest := pushEngineImage(t, host+"/laya:1", hostEngineImage(t, "exit 0\n"))
	isvc := metalRuntimeISVC("svc", "podman-engine")
	isvc.Spec.Executor = inferencev1alpha1.ExecutorPodman
	isvc.Spec.Image = host + "/laya:1@" + digest.String()
	mr := imageMetalRuntime("podman-engine", "--model", "{modelPath}", "--port", "{port}")
	if mutate != nil {
		mutate(mr, isvc)
	}
	a, ex := imageAgent(t, isvc, refusalModel(), mr)
	containers := newFakeContainers()
	a.containers = containers
	a.containerStateDir = "/state"
	return a, ex, containers, isvc
}

func TestEnsureProcess_PodmanRefusals(t *testing.T) {
	noPodmanOnPath := func(string) (string, error) { return "", os.ErrNotExist }
	for _, tc := range []struct {
		name    string
		objects func(*inferencev1alpha1.MetalRuntime, *inferencev1alpha1.InferenceService)
		agent   func(*MetalAgent)
		reason  string
		want    string
	}{
		{name: "not Linux", reason: EventReasonExecutorNotAvailable, want: "Linux hosts only",
			agent: func(a *MetalAgent) { a.containers, a.containersUnavailable = nil, podmanUnavailable("darwin", nil) }},
		{name: "no podman", reason: EventReasonExecutorNotAvailable, want: "--podman-bin",
			agent: func(a *MetalAgent) {
				a.containers, a.containersUnavailable = nil, podmanUnavailable("linux", noPodmanOnPath)
			}},
		{name: "built-in runtime", reason: EventReasonExecutorNotAvailable, want: "MetalRuntime engines only",
			objects: func(_ *inferencev1alpha1.MetalRuntime, isvc *inferencev1alpha1.InferenceService) {
				isvc.Spec.Runtime = runtimeLlamaCPP
			}},
		{name: "no image", reason: EventReasonMetalRuntimeNeedsImage, want: "set spec.image",
			objects: func(mr *inferencev1alpha1.MetalRuntime, isvc *inferencev1alpha1.InferenceService) {
				mr.Spec.Binary = "fake-engine"
				isvc.Spec.Image = ""
			}},
		{name: "volume outside the roots", reason: EventReasonVolumeNotAllowed, want: "--allowed-volume-roots",
			objects: func(mr *inferencev1alpha1.MetalRuntime, _ *inferencev1alpha1.InferenceService) {
				mr.Spec.Volumes = []corev1.Volume{hostPathVolume("state", "/etc", corev1.HostPathDirectory)}
				mr.Spec.VolumeMounts = []corev1.VolumeMount{{Name: "state", MountPath: "/state"}}
			}},
		{name: "executor not listed", reason: EventReasonExecutorNotSupportedByRuntime, want: "spec.executors [native]",
			objects: func(mr *inferencev1alpha1.MetalRuntime, _ *inferencev1alpha1.InferenceService) {
				mr.Spec.Executors = []string{inferencev1alpha1.ExecutorNative}
			}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, ex, _, isvc := podmanAgent(t, tc.objects)
			if tc.agent != nil {
				tc.agent(a)
			}
			err := a.ensureProcess(context.Background(), isvc)
			if err == nil || !strings.Contains(err.Error(), tc.reason) || !strings.Contains(err.Error(), tc.want) ||
				ex.starts != 0 {
				t.Fatalf("err = %v starts = %d, want %s: %s", err, ex.starts, tc.reason, tc.want)
			}
		})
	}
}

// podmanUnavailable is why podmanProgram finds no podman on goos.
func podmanUnavailable(goos string, lookPath func(string) (string, error)) string {
	_, why := podmanProgram(goos, "", lookPath)
	return why
}

// TestEnsureProcess_PodmanDaemonIsRefused: a daemon MetalRuntime runs in no
// container.
func TestEnsureProcess_PodmanDaemonIsRefused(t *testing.T) {
	isvc := metalRuntimeISVC("svc", "magnitude")
	isvc.Spec.Executor = inferencev1alpha1.ExecutorPodman
	a, ex, _ := metalRuntimeAgent(t, isvc, refusalModel(), testDaemonMetalRuntime("magnitude", 10100, ""))
	a.containers = newFakeContainers()
	err := a.ensureProcess(context.Background(), isvc)
	if err == nil || !strings.Contains(err.Error(), EventReasonExecutorNotAvailable) ||
		!strings.Contains(err.Error(), "daemon") || ex.starts != 0 {
		t.Fatalf("err = %v starts = %d, want ExecutorNotAvailable for a daemon", err, ex.starts)
	}
}

// TestEnsureProcess_PodmanUnknownCDIDevice: podman's refusal of a device no
// host CDI spec defines refuses the start with DeviceNotAvailable.
func TestEnsureProcess_PodmanUnknownCDIDevice(t *testing.T) {
	a, ex, _, isvc := podmanAgent(t, nil)
	ex.startErr = &ContainerDeviceNotAvailableError{Devices: []string{"vendor.example/accelerator=0"},
		Message: "unresolvable CDI devices vendor.example/accelerator=0"}
	err := a.ensureProcess(context.Background(), isvc)
	if err == nil || !strings.Contains(err.Error(), EventReasonDeviceNotAvailable) {
		t.Fatalf("err = %v, want DeviceNotAvailable", err)
	}
	var got inferencev1alpha1.InferenceService
	if err := a.config.K8sClient.Get(context.Background(), client.ObjectKeyFromObject(isvc), &got); err != nil {
		t.Fatal(err)
	}
	if got.Status.SchedulingStatus != EventReasonDeviceNotAvailable {
		t.Errorf("scheduling status = %q, want %s", got.Status.SchedulingStatus, EventReasonDeviceNotAvailable)
	}
}

// TestEnsureProcess_PodmanStartConfig: the executor is told the executor,
// the spec hash and the Model weights digest the container is labeled with,
// and a memory limit only when podman can set one.
func TestEnsureProcess_PodmanStartConfig(t *testing.T) {
	for _, memoryLimited := range []bool{false, true} {
		a, ex, _, isvc := podmanAgent(t, nil)
		a.containerMemoryLimited = memoryLimited
		a.config.EngineMemoryLimit = &EngineMemoryLimitConfig{Factor: 2, Window: time.Minute}
		if err := a.ensureProcess(context.Background(), isvc); err != nil {
			t.Fatalf("ensureProcess: %v", err)
		}
		cfg := ex.lastCfg
		if cfg.Executor != inferencev1alpha1.ExecutorPodman || cfg.SpecHash != a.desiredSpecHash(isvc) ||
			cfg.ModelWeightsDigest == "" || cfg.EngineImage != isvc.Spec.Image {
			t.Errorf("config = executor %q spec hash %q weights %q image %q", cfg.Executor, cfg.SpecHash,
				cfg.ModelWeightsDigest, cfg.EngineImage)
		}
		want := uint64(0)
		if memoryLimited {
			want = 2 << 30 // twice the fixture MetalRuntime's 1 GiB charge
		}
		if cfg.ContainerMemoryLimitBytes != want {
			t.Errorf("memory limited %v: ContainerMemoryLimitBytes = %d, want %d", memoryLimited,
				cfg.ContainerMemoryLimitBytes, want)
		}
	}
}

func TestContainerMemoryLimitBytes(t *testing.T) {
	a := &MetalAgent{containerMemoryLimited: true,
		config: MetalAgentConfig{EngineMemoryLimit: &EngineMemoryLimitConfig{Factor: 1.5, Window: time.Minute}}}
	isvc := metalRuntimeISVC("svc", "laya")
	isvc.Spec.Executor = inferencev1alpha1.ExecutorPodman
	if got := a.containerMemoryLimitBytes(isvc, 4<<30); got != 6<<30 {
		t.Errorf("limit = %d, want 1.5 x 4 GiB", got)
	}
	isvc.Spec.EngineMemoryLimit = &inferencev1alpha1.EngineMemoryLimitSpec{Disabled: true}
	if got := a.containerMemoryLimitBytes(isvc, 4<<30); got != 0 {
		t.Errorf("opted out: limit = %d, want none", got)
	}
	isvc.Spec.EngineMemoryLimit = nil
	if got := a.containerMemoryLimitBytes(isvc, 0); got != 0 {
		t.Errorf("no charge: limit = %d, want none", got)
	}
	isvc.Spec.Executor = ""
	if got := a.containerMemoryLimitBytes(isvc, 4<<30); got != 0 {
		t.Errorf("native: limit = %d, want none", got)
	}
}

// containerEngineExecutor stands in for the MetalRuntime executor of a
// spec.executor podman service: each start runs a container in
// fakeContainers, as startContainer does, after onStart.
type containerEngineExecutor struct {
	*recordingExecutor
	containers *fakeContainers
	digest     func(cfg ExecutorConfig) string
}

func (e *containerEngineExecutor) StartProcess(ctx context.Context, cfg ExecutorConfig) (*ManagedProcess, error) {
	proc, err := e.recordingExecutor.StartProcess(ctx, cfg)
	if err != nil {
		return nil, err
	}
	name := engineContainerName(cfg.Namespace, cfg.Name)
	id, err := e.containers.Run(ctx, []string{"run", "--name", name})
	if err != nil {
		return nil, err
	}
	proc.PID = 0
	proc.Executor = cfg.Executor
	proc.EngineImageDigest = e.digest(cfg)
	proc.MetalRuntime = &metalRuntimeEngine{Name: cfg.MetalRuntime.Name, Digest: cfg.MetalRuntime.digest(),
		GracePeriodSeconds: 1, Container: &engineContainer{Name: name, ID: id}}
	return proc, nil
}

// TestEnsureProcess_PodmanImageDigestChangeStopsTheContainerFirst: a new
// digest restarts the engine, and the old container is stopped and removed
// before the new one starts.
func TestEnsureProcess_PodmanImageDigestChangeStopsTheContainerFirst(t *testing.T) {
	a, ex, containers, isvc := podmanAgent(t, nil)
	host, _, _ := strings.Cut(isvc.Spec.Image, "/")
	second := pushEngineImage(t, host+"/laya:2", hostEngineImage(t, "echo second\n"))
	a.metalRuntimeExecutor = &containerEngineExecutor{recordingExecutor: ex, containers: containers,
		digest: func(cfg ExecutorConfig) string {
			digest, err := a.engineImages.Resolve(context.Background(), cfg.EngineImage)
			if err != nil {
				t.Fatal(err)
			}
			return digest.String()
		}}
	ctx := context.Background()
	if err := a.ensureProcess(ctx, isvc); err != nil {
		t.Fatalf("ensureProcess: %v", err)
	}
	if err := a.ensureProcess(ctx, isvc); err != nil || ex.starts != 1 {
		t.Fatalf("an unchanged spec: err = %v starts = %d, want the container kept", err, ex.starts)
	}
	var callsAtSecondStart []string
	ex.onStart = func() { callsAtSecondStart = containers.callLog() }
	isvc.Spec.Image = host + "/laya:2@" + second.String()
	if err := a.ensureProcess(ctx, isvc); err != nil {
		t.Fatalf("ensureProcess: %v", err)
	}
	if ex.starts != 2 || a.processes["default/svc"].EngineImageDigest != second.String() {
		t.Fatalf("starts = %d, want a restart onto %s", ex.starts, second)
	}
	stopAt := slices.Index(callsAtSecondStart, "stop llmkube-default-svc")
	rmAt := slices.Index(callsAtSecondStart, "rm llmkube-default-svc")
	if stopAt < 0 || rmAt < stopAt {
		t.Fatalf("calls when the second engine started = %q, want the first container stopped and removed",
			callsAtSecondStart)
	}
}

// TestComputeSpecHash_PodmanExecutor: moving a service onto podman changes
// its hash; native and unset keep theirs.
func TestComputeSpecHash_PodmanExecutor(t *testing.T) {
	isvc := metalRuntimeISVC("svc", "laya")
	unset := computeSpecHash(isvc)
	isvc.Spec.Executor = inferencev1alpha1.ExecutorNative
	if computeSpecHash(isvc) != unset {
		t.Error("spec.executor native changed the hash of an unset executor")
	}
	isvc.Spec.Executor = inferencev1alpha1.ExecutorPodman
	if computeSpecHash(isvc) == unset {
		t.Error("spec.executor podman left the hash unchanged")
	}
}

func TestChargedOutsideAgentCgroup(t *testing.T) {
	if !chargedOutsideAgentCgroup("laya", inferencev1alpha1.ExecutorPodman) {
		t.Error("a podman container is charged to the agent's cgroup, want host-wide")
	}
	if chargedOutsideAgentCgroup("laya", "") || !chargedOutsideAgentCgroup(runtimeOllama, "") {
		t.Error("native engines changed where they are charged")
	}
}

// TestEnsureProcess_PodmanRefusesAnUnavailableVolume: an engine whose
// Directory volume is missing or is a file, whose File volume is missing, or
// whose writable mount the agent's user cannot write to, is refused with
// VolumeNotAvailable and never started.
func TestEnsureProcess_PodmanRefusesAnUnavailableVolume(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	labelsFile := filepath.Join(root, "labels.json")
	if err := os.WriteFile(labelsFile, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	readOnlyDir := filepath.Join(root, "read-only")
	if err := os.Mkdir(readOnlyDir, 0o500); err != nil {
		t.Fatal(err)
	}
	roots, err := ParseAllowedVolumeRoots([]string{root})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name     string
		volume   corev1.Volume
		readOnly bool
		want     string
	}{
		{"a missing Directory", hostPathVolume("labels", filepath.Join(root, "missing"), corev1.HostPathDirectory),
			false, "does not exist, and hostPath.type Directory needs one"},
		{"a Directory that is a file", hostPathVolume("labels", labelsFile, corev1.HostPathDirectory),
			false, "is a regular file, and hostPath.type Directory needs another kind"},
		{"a missing File", hostPathVolume("labels", filepath.Join(root, "missing.json"), corev1.HostPathFile),
			true, "does not exist, and hostPath.type File needs one"},
		{"a writable mount of a read-only directory", hostPathVolume("labels", readOnlyDir,
			corev1.HostPathDirectory), false, "is not writable by the agent's user"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.name == "a writable mount of a read-only directory" && os.Getuid() == 0 {
				t.Skip("root writes to a 0500 directory")
			}
			a, ex, containers, isvc := podmanAgent(t, func(mr *inferencev1alpha1.MetalRuntime,
				_ *inferencev1alpha1.InferenceService) {
				mr.Spec.Volumes = []corev1.Volume{tc.volume}
				mr.Spec.VolumeMounts = []corev1.VolumeMount{{Name: "labels", MountPath: "/labels",
					ReadOnly: tc.readOnly}}
			})
			a.config.AllowedVolumeRoots = roots
			err := a.ensureProcess(context.Background(), isvc)
			if err == nil || !strings.Contains(err.Error(), EventReasonVolumeNotAvailable) ||
				!strings.Contains(err.Error(), tc.want) || ex.starts != 0 || len(containers.runArgs) != 0 {
				t.Fatalf("err = %v starts = %d runs = %d, want %s: %s and no start", err, ex.starts,
					len(containers.runArgs), EventReasonVolumeNotAvailable, tc.want)
			}
			if isvc.Status.SchedulingStatus != EventReasonVolumeNotAvailable {
				t.Errorf("schedulingStatus = %q, want %s", isvc.Status.SchedulingStatus, EventReasonVolumeNotAvailable)
			}
		})
	}
	t.Run("a read-only mount of a read-only directory", func(t *testing.T) {
		a, ex, _, isvc := podmanAgent(t, func(mr *inferencev1alpha1.MetalRuntime,
			_ *inferencev1alpha1.InferenceService) {
			mr.Spec.Volumes = []corev1.Volume{hostPathVolume("labels", readOnlyDir, corev1.HostPathDirectory)}
			mr.Spec.VolumeMounts = []corev1.VolumeMount{{Name: "labels", MountPath: "/labels", ReadOnly: true}}
		})
		a.config.AllowedVolumeRoots = roots
		if err := a.ensureProcess(context.Background(), isvc); err != nil || ex.starts != 1 {
			t.Fatalf("err = %v starts = %d, want the engine started", err, ex.starts)
		}
	})
}

func TestValidateMetalRuntime_PodmanFields(t *testing.T) {
	resident := resource.MustParse("1Gi")
	valid := inferencev1alpha1.MetalRuntimeSpec{
		Memory:    inferencev1alpha1.MetalRuntimeMemory{ResidentBytes: &resident},
		Executors: []string{inferencev1alpha1.ExecutorNative, inferencev1alpha1.ExecutorPodman},
		Devices:   []string{"vendor.example/accelerator=0"},
		Volumes:   []corev1.Volume{hostPathVolume("state", "/srv/state", corev1.HostPathDirectory)},
		VolumeMounts: []corev1.VolumeMount{{Name: "state", MountPath: "/state"},
			{Name: "state", MountPath: "/config", ReadOnly: true}},
	}
	if _, err := newResolvedMetalRuntime("engine", valid); err != nil {
		t.Fatalf("a valid podman MetalRuntime: %v", err)
	}
	for name, mutate := range map[string]func(*inferencev1alpha1.MetalRuntimeSpec){
		"unknown executor": func(s *inferencev1alpha1.MetalRuntimeSpec) { s.Executors = []string{"docker"} },
		"unqualified device": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Devices = []string{"accelerator0"}
		},
		"device twice": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Devices = []string{"vendor.example/a=0", "vendor.example/a=0"}
		},
		"relative host path": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes[0].HostPath.Path = "srv"
		},
		"a host path with a comma": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes[0].HostPath.Path = "/srv/a,b"
		},
		"an unknown hostPath type": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes[0].HostPath.Type = ptr.To(corev1.HostPathType("Pipe"))
		},
		"a source other than hostPath": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes[0].EmptyDir = &corev1.EmptyDirVolumeSource{}
		},
		"no source": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes[0].HostPath = nil
		},
		"a volume name that is not a DNS label": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes[0].Name = "State"
			s.VolumeMounts = nil
		},
		"one volume name twice": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = append(s.Volumes, hostPathVolume("state", "/srv/other", corev1.HostPathUnset))
		},
		"a mount of no volume": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.VolumeMounts[0].Name = "cache"
		},
		"over the model": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.VolumeMounts[0].MountPath = "/models/x"
		},
		"at the root": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.VolumeMounts[0].MountPath = "/"
		},
		"a relative mount path": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.VolumeMounts[0].MountPath = "state"
		},
		"one mount path twice": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.VolumeMounts[1].MountPath = "/state"
		},
		"a subPath": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.VolumeMounts[0].SubPath = "labels"
		},
		"a subPathExpr": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.VolumeMounts[0].SubPathExpr = "$(POD_NAME)"
		},
		"a bidirectional mount": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.VolumeMounts[0].MountPropagation = ptr.To(corev1.MountPropagationBidirectional)
		},
		"a recursive read-only mount": func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.VolumeMounts[1].RecursiveReadOnly = ptr.To(corev1.RecursiveReadOnlyEnabled)
		},
	} {
		spec := *valid.DeepCopy()
		mutate(&spec)
		if _, err := newResolvedMetalRuntime("engine", spec); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestMeasureContainerFootprint(t *testing.T) {
	ctx := context.Background()
	cgroupRoot := t.TempDir()
	cgroup := filepath.Join(cgroupRoot, "user.slice", "libpod-c1.scope")
	if err := os.MkdirAll(cgroup, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cgroup, "memory.current"), []byte("123456\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	containers := newFakeContainers()
	containers.pids = []int{11, 12, 13}
	containers.add(containerState{ID: "c1", Name: "with-cgroup", Running: true,
		CgroupPath: "/user.slice/libpod-c1.scope"})
	containers.add(containerState{ID: "c2", Name: "without-memory-controller", Running: true,
		CgroupPath: "/user.slice/libpod-c2.scope"})
	containers.add(containerState{ID: "c3", Name: "stopped"})
	processes := &mockMemoryProvider{processFootprint: map[int]uint64{11: 100, 12: 20}}

	if got, err := measureContainerFootprint(ctx, containers, "with-cgroup", cgroupRoot, processes); err != nil ||
		got != 123456 {
		t.Errorf("cgroup memory.current: %d, %v; want 123456", got, err)
	}
	if got, err := measureContainerFootprint(ctx, containers, "without-memory-controller", cgroupRoot,
		processes); err != nil || got != 120 {
		t.Errorf("RSS of the container's processes: %d, %v; want 120", got, err)
	}
	if _, err := measureContainerFootprint(ctx, containers, "stopped", cgroupRoot, processes); err == nil {
		t.Error("a stopped container was measured")
	}
}

func TestMemoryWatchdog_MeasuresContainerEngines(t *testing.T) {
	var footprints map[string]uint64
	w := NewMemoryWatchdog(&mockMemoryProvider{totalBytes: 8 << 30, availableBytes: 6 << 30},
		func() []processMemInfo {
			return []processMemInfo{{Key: "default/svc", Name: "svc", Container: "llmkube-default-svc"}}
		}, nil, MemoryWatchdogConfig{Interval: time.Second, WarningThreshold: 0.2, CriticalThreshold: 0.1},
		newNopLogger())
	w.onEngineFootprints = func(f map[string]uint64) { footprints = f }
	w.containerFootprint = func(container string) (uint64, error) {
		if container != "llmkube-default-svc" {
			return 0, errors.New("unknown container")
		}
		return 3 << 30, nil
	}
	w.sample()
	if footprints["default/svc"] != 3<<30 {
		t.Errorf("footprints = %v, want the container's", footprints)
	}
}

// TestEngineMemoryLimit_AppliesToContainerEngines: a podman engine carries
// its served model's ID and is still one engine's footprint.
func TestEngineMemoryLimit_AppliesToContainerEngines(t *testing.T) {
	a := &MetalAgent{
		config: MetalAgentConfig{EngineMemoryLimit: &EngineMemoryLimitConfig{Factor: 1.5, Window: time.Minute}},
		processes: map[string]*ManagedProcess{"default/svc": {Name: "svc", Namespace: "default", ModelID: "laya",
			AdmittedBytes: 1 << 30, Executor: inferencev1alpha1.ExecutorPodman,
			MetalRuntime: &metalRuntimeEngine{Container: &engineContainer{Name: "llmkube-default-svc"}}}},
		engineMemoryUnchargedLogged: map[string]*ManagedProcess{},
		logger:                      newNopLogger(),
	}
	if _, ok := a.engineMemoryLimitCandidatesLocked()["default/svc"]; !ok {
		t.Error("the container engine is not limited")
	}
}

// TestAdmission_PodmanIsChargedHostWide: a container's memory is in a cgroup
// of podman's, outside the agent's.
func TestAdmission_PodmanIsChargedHostWide(t *testing.T) {
	a := &MetalAgent{processes: map[string]*ManagedProcess{
		"default/native": {Runtime: "laya", AdmittedBytes: 1 << 30},
		"default/podman": {Runtime: "laya", AdmittedBytes: 2 << 30, Executor: inferencev1alpha1.ExecutorPodman},
	}}
	inCgroup, _ := a.committedMemoryWithoutLocked(func(string) bool { return false }, true)
	all, _ := a.committedMemoryWithoutLocked(func(string) bool { return false }, false)
	if inCgroup != 1<<30 || all != 3<<30 {
		t.Errorf("committed in the agent's cgroup %d, host-wide %d; want 1 GiB and 3 GiB", inCgroup, all)
	}
}
