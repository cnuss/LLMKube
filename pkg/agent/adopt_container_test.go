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

	"go.uber.org/zap"
	"go.uber.org/zap/zaptest/observer"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// containerAdoptAgent is an agent with records in a temp dir, fakeContainers
// as its podman and MetalRuntime "laya" listed.
func containerAdoptAgent(t *testing.T) (*MetalAgent, *fakeContainers) {
	t.Helper()
	mr := imageMetalRuntime("laya", "--port", "{port}")
	a := NewMetalAgent(MetalAgentConfig{
		K8sClient:      fake.NewClientBuilder().WithScheme(newTestScheme()).WithObjects(mr).Build(),
		Namespace:      "default",
		MemoryProvider: &mockMemoryProvider{totalBytes: 128 << 30},
	})
	inspect := adoptInspector{}
	a.engineRecords = newEngineRecordStore(filepath.Join(t.TempDir(), "engines"), "v-test", inspect, nil)
	a.inspect = inspect
	containers := newFakeContainers()
	a.containers = containers
	a.containerStateDir = "/state"
	return a, containers
}

// containerLabelsFor are the labels startContainer gives svc's container.
func containerLabelsFor(name, specHash string) map[string]string {
	return map[string]string{
		inferencev1alpha1.LabelManagedBy: inferencev1alpha1.ManagedByMetalAgent,
		containerLabelNamespace:          "default", containerLabelName: name,
		containerLabelSpecHash: specHash, containerLabelImageDigest: "sha256:image",
		containerLabelStateDir: "/state",
	}
}

// writeContainerRecord records name's engine in container id on port, as
// running with specHash when it is set and as provisional otherwise.
func writeContainerRecord(t *testing.T, a *MetalAgent, name, id string, port int, specHash string) {
	t.Helper()
	engine := &metalRuntimeEngine{Name: "laya", GracePeriodSeconds: 1,
		Probes:    metalRuntimeProbes{Readiness: httpGetProbe("/ready")},
		Container: &engineContainer{Name: engineContainerName("default", name), ID: id}}
	if err := a.engineRecords.WriteProvisional("default", name, "laya", SpawnedProcess{
		Port: port, BindHost: engineBindHost, MetalRuntime: engine, Executor: inferencev1alpha1.ExecutorPodman,
		LogPath: filepath.Join(t.TempDir(), name+".log"),
	}); err != nil {
		t.Fatal(err)
	}
	if specHash == "" {
		return
	}
	if err := a.engineRecords.WriteRunning(&ManagedProcess{Namespace: "default", Name: name, Port: port,
		Runtime: "laya", MetalRuntime: engine, SpecHash: specHash, EngineImageDigest: "sha256:image",
		Executor: inferencev1alpha1.ExecutorPodman}); err != nil {
		t.Fatal(err)
	}
}

func TestStartAdoption_Containers(t *testing.T) {
	a, containers := containerAdoptAgent(t)
	port := readyPathPort(t)
	ctx := context.Background()

	// Running, labeled as its record says: adopted.
	writeContainerRecord(t, a, "running", "c-running", port, "hash")
	containers.add(containerState{ID: "c-running", Name: "llmkube-default-running", Running: true,
		Labels: containerLabelsFor("running", "hash")})
	// Started before the last agent stopped, never recorded running: adopted
	// with the labels' spec hash.
	writeContainerRecord(t, a, "provisional", "c-provisional", port, "")
	containers.add(containerState{ID: "c-provisional", Name: "llmkube-default-provisional", Running: true,
		Labels: containerLabelsFor("provisional", "label-hash")})
	// Gone after a reboot: nothing to adopt.
	writeContainerRecord(t, a, "gone", "c-gone", port, "hash")
	// Stopped by a reboot: removed for a fresh start.
	writeContainerRecord(t, a, "exited", "c-exited", port, "hash")
	containers.add(containerState{ID: "c-exited", Name: "llmkube-default-exited",
		Labels: containerLabelsFor("exited", "hash")})
	// Labeled with another spec than its record: stopped.
	writeContainerRecord(t, a, "relabeled", "c-relabeled", port, "hash")
	containers.add(containerState{ID: "c-relabeled", Name: "llmkube-default-relabeled", Running: true,
		Labels: containerLabelsFor("relabeled", "other-hash")})
	// No record names it: a stray of this agent's, removed; another agent's
	// is left alone.
	containers.add(containerState{ID: "c-stray", Name: "llmkube-default-stray", Running: true,
		Labels: containerLabelsFor("stray", "hash")})
	other := containerLabelsFor("other", "hash")
	other[containerLabelStateDir] = "/another/agent"
	containers.add(containerState{ID: "c-other", Name: "llmkube-default-other", Running: true, Labels: other})

	adopted := a.startAdoption(ctx)
	if !adopted["default/running"] || !adopted["default/provisional"] || len(adopted) != 2 {
		t.Fatalf("adopted = %v, want running and provisional", adopted)
	}
	proc := a.processes["default/running"]
	if !proc.Adopted || proc.Executor != inferencev1alpha1.ExecutorPodman || proc.MetalRuntime.Container == nil ||
		proc.MetalRuntime.Container.ID != "c-running" || !proc.Healthy {
		t.Errorf("adopted process = %+v, want the running container's engine", proc)
	}
	if got := a.processes["default/provisional"].SpecHash; got != "label-hash" {
		t.Errorf("provisional engine spec hash = %q, want the container's label", got)
	}
	for _, name := range []string{"gone", "exited", "relabeled"} {
		if recordExists(t, a, name) {
			t.Errorf("record of %s kept", name)
		}
	}
	for _, name := range []string{"exited", "relabeled", "stray"} {
		if _, err := containers.Inspect(ctx, "llmkube-default-"+name); !errors.Is(err, errContainerNotFound) {
			t.Errorf("container of %s not removed: %v", name, err)
		}
	}
	for _, name := range []string{"running", "provisional", "other"} {
		if _, err := containers.Inspect(ctx, "llmkube-default-"+name); err != nil {
			t.Errorf("container of %s removed: %v", name, err)
		}
	}
}

// TestWatchAdoptedContainers_HandlesTheExit: an adopted container's output
// is appended to its log and its exit is handled at once.
func TestWatchAdoptedContainers_HandlesTheExit(t *testing.T) {
	a, containers := containerAdoptAgent(t)
	port := readyPathPort(t)
	writeContainerRecord(t, a, "svc", "c1", port, "hash")
	containers.add(containerState{ID: "c1", Name: "llmkube-default-svc", Running: true,
		Labels: containerLabelsFor("svc", "hash")})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	a.startAdoption(ctx)
	proc := a.processes["default/svc"]
	if err := os.WriteFile(proc.logPath, []byte("before the agent restart\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	a.watchAdoptedContainers(ctx)
	if proc.exit == nil {
		t.Fatal("no exit watch on the adopted container")
	}
	if log, _ := os.ReadFile(proc.logPath); !strings.Contains(string(log), "before the agent restart\noutput of") {
		t.Errorf("log = %q, want the container's output appended", log)
	}
	containers.exitContainer("llmkube-default-svc")
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		a.mu.RLock()
		healthy := proc.Healthy
		a.mu.RUnlock()
		if !healthy {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("the adopted container's exit was not handled")
}

// TestWatchAdoptedContainers_AttachesToADiscardContainer: an adopted
// container with a Discard stream, which podman keeps no log of, is attached
// to: its LogFile stream is appended to the log, its Discard stream only
// counted.
func TestWatchAdoptedContainers_AttachesToADiscardContainer(t *testing.T) {
	a, containers := containerAdoptAgent(t)
	logPath := filepath.Join(t.TempDir(), "svc.log")
	engine := &metalRuntimeEngine{Name: "laya", GracePeriodSeconds: 1,
		Probes:    metalRuntimeProbes{Readiness: httpGetProbe("/ready")},
		Container: &engineContainer{Name: engineContainerName("default", "svc"), ID: "c1"},
		Output:    &inferencev1alpha1.MetalRuntimeOutput{Stdout: inferencev1alpha1.MetalRuntimeStreamDiscard}}
	proc := &ManagedProcess{Namespace: "default", Name: "svc", MetalRuntime: engine, Adopted: true,
		Executor: inferencev1alpha1.ExecutorPodman, logPath: logPath}
	if err := os.WriteFile(logPath, []byte("before the agent restart\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	a.processes["default/svc"] = proc
	containers.add(containerState{ID: "c1", Name: "llmkube-default-svc", Running: true,
		Labels: containerLabelsFor("svc", "hash")})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	a.watchAdoptedContainers(ctx)
	calls := containers.callLog()
	if !slices.Contains(calls, "attach llmkube-default-svc") || slices.Contains(calls, "logs llmkube-default-svc") {
		t.Errorf("calls = %q, want an attach and no podman logs", calls)
	}
	wantLog := "before the agent restart\nattached errors of llmkube-default-svc\n"
	if log, _ := os.ReadFile(logPath); string(log) != wantLog {
		t.Errorf("log = %q, want the container's stderr appended and no stdout", log)
	}
	if proc.discardedOutput == nil {
		t.Fatal("no count of the adopted container's Discard stream")
	}
	containers.exitContainer("llmkube-default-svc")
	if got, want := proc.discardedOutput.countOnceEnded(),
		int64(len("attached output of llmkube-default-svc\n")); got != want {
		t.Errorf("discarded bytes = %d, want the container's stdout, %d", got, want)
	}
	if tail := proc.discardedOutput.lastLines(processLogTailLines); tail != "" {
		t.Errorf("discarded tail of an adopted container = %q, want none kept", tail)
	}
}

func TestAdoptEngines_LogsTheContainerOfAContainerEngine(t *testing.T) {
	a, containers := containerAdoptAgent(t)
	core, logs := observer.New(zap.InfoLevel)
	a.logger = zap.New(core).Sugar()
	writeContainerRecord(t, a, "running", "c-running", readyPathPort(t), "hash")
	containers.add(containerState{ID: "c-running", Name: "llmkube-default-running", Running: true,
		Labels: containerLabelsFor("running", "hash")})

	if adopted := a.adoptEngines(context.Background()); !adopted["default/running"] {
		t.Fatalf("adopted = %v, want the running container", adopted)
	}
	entries := logs.FilterMessage("adopted engine from a previous agent process").All()
	if len(entries) != 1 {
		t.Fatalf("got %d adoption lines, want 1", len(entries))
	}
	fields := entries[0].ContextMap()
	if fields["containerID"] != "c-running" || fields["container"] != "llmkube-default-running" {
		t.Errorf("adoption line fields = %v, want the container's ID and name", fields)
	}
	if _, logged := fields["pid"]; logged {
		t.Errorf("adoption line of a container engine logs pid %v", fields["pid"])
	}
}

func TestEngineIdentityLogFields_ProcessEngineKeepsThePID(t *testing.T) {
	got := engineIdentityLogFields(engineRecord{PID: 4242})
	if len(got) != 2 || got[0] != "pid" || got[1] != 4242 {
		t.Errorf("engineIdentityLogFields of a process engine = %v, want pid 4242", got)
	}
}
