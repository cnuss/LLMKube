//go:build linux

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
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/pkg/ociimage"
)

// podmanIntegrationImage is a small public image whose busybox httpd stands
// in for an engine.
const podmanIntegrationImage = "docker.io/library/busybox:1.37"

// realPodman is the host's rootless podman and an image store that resolves
// podmanIntegrationImage, or a skip.
func realPodman(t *testing.T) (podmanCLI, *ociimage.Store) {
	t.Helper()
	program, err := exec.LookPath(podmanProgramName)
	if err != nil {
		t.Skip("podman is not on $PATH")
	}
	containers := podmanCLI{program: program}
	ctx := context.Background()
	if _, err := containers.CgroupControllers(ctx); err != nil {
		t.Skipf("podman info fails: %v", err)
	}
	images := ociimage.NewStore(filepath.Join(t.TempDir(), "images"))
	if _, err := images.Resolve(ctx, podmanIntegrationImage); err != nil {
		t.Skipf("cannot resolve %s: %v", podmanIntegrationImage, err)
	}
	return containers, images
}

// TestPodmanExecutor_RealPodmanDiscardedStdout runs an engine container whose
// stdout is Discard with the host's rootless podman: its stderr reaches the
// log file, its stdout no file, and podman keeps no log of it.
func TestPodmanExecutor_RealPodmanDiscardedStdout(t *testing.T) {
	containers, images := realPodman(t)
	ctx := context.Background()
	store := t.TempDir()
	if err := os.MkdirAll(filepath.Join(store, "www"), 0o755); err != nil {
		t.Fatal(err)
	}
	mr := imageMetalRuntime("busybox", "sh", "-c",
		"echo secret answer; echo engine warning >&2; exec httpd -f -p {bindHost}:{port} -h /etc")
	mr.Spec.Output = &inferencev1alpha1.MetalRuntimeOutput{Stdout: inferencev1alpha1.MetalRuntimeStreamDiscard}
	readiness := httpGetProbe("/passwd")
	readiness.PeriodSeconds, readiness.FailureThreshold = 1, 30
	rt := resolvedMetalRuntime{Name: mr.Name, Spec: mr.Spec, Probes: metalRuntimeProbes{Readiness: readiness},
		ProgramPaths: map[string]string{}}
	e := NewMetalRuntimeExecutor(store, nil, binaryRules{}, newNopLogger())
	e.engineImages, e.containers, e.containerStateDir = images, containers, t.TempDir()
	cfg := ExecutorConfig{Name: "podman-discard-it", Namespace: "llmkube-test", ModelSource: "www",
		MetalRuntime: &rt, EngineImage: podmanIntegrationImage, Executor: inferencev1alpha1.ExecutorPodman,
		AdmittedMemoryBytes: 1 << 30, SpecHash: "integration"}
	name := engineContainerName(cfg.Namespace, cfg.Name)
	t.Cleanup(func() { _ = stopEngineContainer(context.Background(), containers, name, time.Second) })

	proc, err := e.StartProcess(ctx, cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	if out, err := exec.Command(containers.program, "logs", name).CombinedOutput(); err == nil {
		t.Errorf("podman logs %s = %q, want none kept", name, out)
	}
	if err := stopEngineContainer(ctx, containers, name, 5*time.Second); err != nil {
		t.Fatalf("stopEngineContainer: %v", err)
	}
	<-proc.exit.done
	log, err := os.ReadFile(proc.logPath)
	if err != nil || strings.Contains(string(log), "secret answer") || !strings.Contains(string(log), "engine warning") {
		t.Errorf("log = %q, %v; want the stderr and no stdout", log, err)
	}
	if got, want := proc.discardedOutput.countOnceEnded(), int64(len("secret answer\n")); got != want {
		t.Errorf("discarded bytes = %d, want the stdout, %d", got, want)
	}
}

// TestPodmanExecutor_RealPodman runs a MetalRuntime engine container with the
// host's rootless podman: busybox httpd serves the model directory, mounted
// at /models, on 127.0.0.1:{port} of the host's network, and writes into a
// volume. It is skipped without podman or without the registry.
func TestPodmanExecutor_RealPodman(t *testing.T) {
	containers, images := realPodman(t)
	ctx := context.Background()

	store := t.TempDir()
	www := filepath.Join(store, "www")
	if err := os.MkdirAll(www, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(www, "health"), []byte("ok\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	volumeRoot, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	roots, err := ParseAllowedVolumeRoots([]string{volumeRoot})
	if err != nil {
		t.Fatal(err)
	}

	mr := imageMetalRuntime("busybox", "sh", "-c",
		"touch /state/written && exec httpd -f -p {bindHost}:{port} -h {modelDir}")
	mr.Spec.Volumes = []corev1.Volume{hostPathVolume("state", volumeRoot, corev1.HostPathDirectory)}
	mr.Spec.VolumeMounts = []corev1.VolumeMount{{Name: "state", MountPath: "/state"}}
	readiness := httpGetProbe("/health")
	readiness.PeriodSeconds, readiness.FailureThreshold = 1, 30
	rt := resolvedMetalRuntime{Name: mr.Name, Spec: mr.Spec, Probes: metalRuntimeProbes{Readiness: readiness},
		ProgramPaths: map[string]string{}}
	e := NewMetalRuntimeExecutor(store, nil, binaryRules{}, newNopLogger())
	e.engineImages, e.containers, e.containerStateDir = images, containers, t.TempDir()
	e.volumeRoots = roots
	cfg := ExecutorConfig{Name: "podman-it", Namespace: "llmkube-test", ModelSource: "www", MetalRuntime: &rt,
		EngineImage: podmanIntegrationImage, Executor: inferencev1alpha1.ExecutorPodman, AdmittedMemoryBytes: 1 << 30,
		SpecHash: "integration"}
	name := engineContainerName(cfg.Namespace, cfg.Name)
	t.Cleanup(func() { _ = stopEngineContainer(context.Background(), containers, name, time.Second) })

	proc, err := e.StartProcess(ctx, cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	state, err := containers.Inspect(ctx, name)
	if err != nil || !state.Running || state.Labels[containerLabelSpecHash] != "integration" {
		t.Fatalf("container = %+v, %v; want it running with its labels", state, err)
	}
	if _, err := os.Stat(filepath.Join(volumeRoot, "written")); err != nil {
		t.Errorf("the engine did not write into its volume: %v", err)
	}
	if footprint, err := measureContainerFootprint(ctx, containers, name, defaultCgroupRoot,
		&LinuxMemoryProvider{}); err != nil || footprint == 0 {
		t.Errorf("footprint = %d, %v; want the container measured", footprint, err)
	}
	if err := stopEngineContainer(ctx, containers, proc.MetalRuntime.Container.Name, 5*time.Second); err != nil {
		t.Fatalf("stopEngineContainer: %v", err)
	}
	if _, err := containers.Inspect(ctx, name); !errors.Is(err, errContainerNotFound) {
		t.Errorf("the stopped container is still there: %v", err)
	}
	<-proc.exit.done
}
