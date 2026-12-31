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
	"strings"
	"testing"
	"time"
)

// scriptedPodman is a podman stand-in that appends each command line to
// calls and answers as podman 5 does: c1 exists and runs until it is
// removed, any other container does not exist, and a run naming the device
// unknown.example/x=0 fails as podman fails an unresolvable CDI device.
const scriptedPodman = `#!/bin/sh
echo "$*" >> "$PODMAN_CALLS"
case "$1" in
info) echo '["cpu","pids","memory"]' ;;
container)
  for c in "$@"; do last="$c"; done
  if [ "$last" != c1 ] || [ -e "$PODMAN_CALLS.removed" ]; then echo "Error: no such container $last" >&2; exit 125; fi
  printf '[{"Id":"c1","Name":"llmkube-ns-svc",'
  printf '"State":{"Running":true,"Pid":4321,"ExitCode":0,"CgroupPath":"/user.slice/libpod-c1.scope"},'
  printf '"Config":{"Labels":{"llmkube.ai/name":"svc"}}}]\n' ;;
image) echo '["--from-cmd"]' ;;
ps) echo c1 ;;
run)
  case "$*" in *unknown.example/x=0*)
    echo "Error: setting up CDI devices: unresolvable CDI devices unknown.example/x=0" >&2; exit 125 ;;
  esac
  echo c1 ;;
top) printf 'HPID\n101\n102\n' ;;
stop)
  for c in "$@"; do last="$c"; done
  if [ "$last" != c1 ]; then echo "Error: no such container $last" >&2; exit 125; fi ;;
rm) touch "$PODMAN_CALLS.removed" ;;
wait) echo 3 ;;
logs) echo "engine output" ;;
esac
`

// scriptedPodmanCLI is podmanCLI over scriptedPodman, and the file its calls
// go to.
func scriptedPodmanCLI(t *testing.T) (podmanCLI, string) {
	t.Helper()
	dir := t.TempDir()
	program := filepath.Join(dir, "podman")
	if err := os.WriteFile(program, []byte(scriptedPodman), 0o700); err != nil {
		t.Fatal(err)
	}
	calls := filepath.Join(dir, "calls")
	t.Setenv("PODMAN_CALLS", calls)
	return podmanCLI{program: program}, calls
}

func TestPodmanCLI_Inspection(t *testing.T) {
	p, _ := scriptedPodmanCLI(t)
	ctx := context.Background()
	if controllers, err := p.CgroupControllers(ctx); err != nil ||
		!reflect.DeepEqual(controllers, []string{"cpu", "pids", "memory"}) {
		t.Errorf("CgroupControllers = %q, %v", controllers, err)
	}
	state, err := p.Inspect(ctx, "c1")
	if err != nil || state.ID != "c1" || state.Name != "llmkube-ns-svc" || !state.Running || state.PID != 4321 ||
		state.CgroupPath != "/user.slice/libpod-c1.scope" || state.Labels["llmkube.ai/name"] != "svc" {
		t.Errorf("Inspect = %+v, %v", state, err)
	}
	if _, err := p.Inspect(ctx, "missing"); !errors.Is(err, errContainerNotFound) {
		t.Errorf("Inspect(missing) = %v, want errContainerNotFound", err)
	}
	if listed, err := p.ListLabeled(ctx, "llmkube.ai/managed-by=metal-agent"); err != nil || len(listed) != 1 ||
		listed[0].ID != "c1" {
		t.Errorf("ListLabeled = %+v, %v", listed, err)
	}
	if pids, err := p.ProcessIDs(ctx, "c1"); err != nil || !reflect.DeepEqual(pids, []int{101, 102}) {
		t.Errorf("ProcessIDs = %v, %v", pids, err)
	}
	if command, err := p.ImageCommand(ctx, "image"); err != nil || !reflect.DeepEqual(command, []string{"--from-cmd"}) {
		t.Errorf("ImageCommand = %q, %v", command, err)
	}
}

func TestPodmanCLI_Run(t *testing.T) {
	p, _ := scriptedPodmanCLI(t)
	ctx := context.Background()
	if id, err := p.Run(ctx, []string{"run", "--detach", "--name", "llmkube-ns-svc", "image"}); err != nil || id != "c1" {
		t.Errorf("Run = %q, %v", id, err)
	}
	_, err := p.Run(ctx, []string{"run", "--device", "unknown.example/x=0", "image"})
	var deviceErr *ContainerDeviceNotAvailableError
	if !errors.As(err, &deviceErr) || !reflect.DeepEqual(deviceErr.Devices, []string{"unknown.example/x=0"}) {
		t.Errorf("Run with an unknown CDI device = %v, want a ContainerDeviceNotAvailableError", err)
	}
}

func TestPodmanCLI_Lifecycle(t *testing.T) {
	p, calls := scriptedPodmanCLI(t)
	ctx := context.Background()
	if err := p.Stop(ctx, "c1", 1500*time.Millisecond); err != nil {
		t.Errorf("Stop = %v", err)
	}
	if err := p.Stop(ctx, "missing", time.Second); !errors.Is(err, errContainerNotFound) {
		t.Errorf("Stop(missing) = %v, want errContainerNotFound", err)
	}
	if err := p.Remove(ctx, "c1"); err != nil {
		t.Errorf("Remove = %v", err)
	}
	exit, err := p.WatchExit("c1")
	if err != nil {
		t.Fatal(err)
	}
	<-exit.done
	if exit.err == nil || !strings.Contains(exit.err.Error(), "exit status 3") {
		t.Errorf("WatchExit err = %v, want the container's exit status 3", exit.err)
	}
	log, err := os.CreateTemp(t.TempDir(), "engine-log")
	if err != nil {
		t.Fatal(err)
	}
	if err := p.FollowLogs("c1", time.Date(2026, 12, 30, 10, 0, 0, 0, time.UTC), log); err != nil {
		t.Fatal(err)
	}
	_ = log.Close()
	waitForPodmanCalls(t, calls, "stop --time 2 c1", "rm --force --ignore c1", "wait c1",
		"logs --follow --since 2026-12-30T10:00:00Z c1")
	if raw, _ := os.ReadFile(log.Name()); !strings.Contains(string(raw), "engine output") {
		t.Errorf("followed log = %q, want the container's output", raw)
	}
}

// waitForPodmanCalls waits for every command line of want in calls: the
// followers run in the background.
func waitForPodmanCalls(t *testing.T, calls string, want ...string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		raw, _ := os.ReadFile(calls)
		missing := slices.DeleteFunc(slices.Clone(want), func(line string) bool {
			return strings.Contains(string(raw), line+"\n")
		})
		if len(missing) == 0 {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("podman calls\n%s\nmiss %q", raw, missing)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestParsePodmanTopPIDs(t *testing.T) {
	if pids, err := parsePodmanTopPIDs("HPID\n  42\n43\n\n"); err != nil || !reflect.DeepEqual(pids, []int{42, 43}) {
		t.Errorf("parsePodmanTopPIDs = %v, %v", pids, err)
	}
	if _, err := parsePodmanTopPIDs("HPID\nnot-a-pid\n"); err == nil {
		t.Error("a column that is no PID parsed")
	}
}

// TestRunStopEngines_StopsContainers: stop-engines stops and removes a
// recorded container engine through --podman-bin and drops its record.
func TestRunStopEngines_StopsContainers(t *testing.T) {
	p, calls := scriptedPodmanCLI(t)
	stateDir := t.TempDir()
	store := newEngineRecordStore(filepath.Join(stateDir, "engines"), "v-test", adoptInspector{}, nil)
	engine := &metalRuntimeEngine{Name: "laya", GracePeriodSeconds: 3,
		Container: &engineContainer{Name: "c1", ID: "c1"}}
	if err := store.WriteProvisional("ns", "svc", "laya", SpawnedProcess{Port: 18080, MetalRuntime: engine,
		Executor: "podman"}); err != nil {
		t.Fatal(err)
	}
	err := RunStopEngines(context.Background(), StopEnginesConfig{StateDir: stateDir, PodmanBin: p.program,
		Logger: newNopLogger()})
	if err != nil {
		t.Fatalf("RunStopEngines: %v", err)
	}
	raw, _ := os.ReadFile(calls)
	if !strings.Contains(string(raw), "stop --time 3 c1\n") || !strings.Contains(string(raw), "rm --force --ignore c1\n") {
		t.Errorf("podman calls = %q, want the container stopped and removed", raw)
	}
	if recs, _ := store.List(); len(recs) != 0 {
		t.Errorf("records = %+v, want none", recs)
	}
}
