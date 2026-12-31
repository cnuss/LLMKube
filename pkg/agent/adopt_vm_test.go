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
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
	"syscall"
	"testing"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/internal/vz"
)

// vmEnginePID is the VM process of an adopted vz engine; its VirtualMachine
// service is vmEngineServicePID.
const (
	vmEnginePID        = 4242
	vmEngineServicePID = 4243
)

// vmAgentExecutable is the agent binary a VM engine's vm process runs.
const vmAgentExecutable = "/opt/homebrew/Cellar/llmkube/0.10.9/bin/llmkube-metal-agent"

// writeVMEngineRecord writes the provisional and running records of a VM
// engine the way an agent that records the executor does, or, with
// recordsExecutor false, the way an older agent did.
func writeVMEngineRecord(t *testing.T, a *MetalAgent, recordsExecutor bool) {
	t.Helper()
	executor := ""
	if recordsExecutor {
		executor = inferencev1alpha1.ExecutorVZ
	}
	if err := a.engineRecords.WriteProvisional("default", "svc", runtimeLlamaCPP, SpawnedProcess{
		PID: vmEnginePID, PGID: vmEnginePID, Port: 18080, Executable: vmAgentExecutable,
		BindHost: engineBindHost, Executor: executor,
	}); err != nil {
		t.Fatal(err)
	}
	writeRunning(t, a, &ManagedProcess{Name: "svc", Namespace: "default", PID: vmEnginePID, Port: 18080,
		Runtime: runtimeLlamaCPP, SpecHash: "h", Executor: executor})
	data, err := os.ReadFile(a.engineRecords.path("default", "svc"))
	if err != nil {
		t.Fatal(err)
	}
	var fields map[string]any
	if err := json.Unmarshal(data, &fields); err != nil {
		t.Fatal(err)
	}
	if _, got := fields["executor"]; got != recordsExecutor {
		t.Fatalf("record %s carries the executor: %v, want %v", data, got, recordsExecutor)
	}
}

// adoptedVMFootprint adopts the record and runs one watchdog sample over the
// adopted processes, with the VM process at 1 GiB and its VirtualMachine
// service at 7 GiB.
func adoptedVMFootprint(t *testing.T, a *MetalAgent) MemoryStats {
	t.Helper()
	if adopted := a.adoptEngines(context.Background()); !adopted["default/svc"] {
		t.Fatalf("adopted = %v, want the VM engine adopted", adopted)
	}
	provider := &vmGuestMockProvider{
		mockMemoryProvider: mockMemoryProvider{
			totalBytes: 16 * gibibyte, availableBytes: gibibyte,
			processFootprint: map[int]uint64{vmEnginePID: gibibyte, vmEngineServicePID: 7 * gibibyte},
		},
		table: virtualMachineServiceTable{
			servicePIDs:    func() ([]int, error) { return []int{vmEngineServicePID}, nil },
			responsiblePID: func(int) (int, error) { return vmEnginePID, nil },
		},
	}
	var stats MemoryStats
	w := NewMemoryWatchdog(provider, a.processMemInfoSnapshot,
		func(_ MemoryPressureLevel, s MemoryStats) { stats = s }, defaultTestConfig(), testLogger())
	w.sample()
	return stats
}

// TestAdopt_VMEngineGuestMemoryCounted: an adopted vz engine is still a VM
// to the watchdog, which adds its VirtualMachine service's guest memory,
// from a record that carries the executor and from an older agent's record,
// whose engine runs the agent's vm subcommand.
func TestAdopt_VMEngineGuestMemoryCounted(t *testing.T) {
	for name, recordsExecutor := range map[string]bool{"executor recorded": true, "older record": false} {
		t.Run(name, func(t *testing.T) {
			in := adoptInspector{
				tokens: map[int]string{vmEnginePID: "t1"},
				exes:   map[int]string{vmEnginePID: vmAgentExecutable},
				argv:   map[int][]string{vmEnginePID: {vmAgentExecutable, vz.Command, "--image-store"}},
			}
			a, _ := newAdoptAgent(t, in, true, map[int]bool{vmEnginePID: true})
			writeVMEngineRecord(t, a, recordsExecutor)

			stats := adoptedVMFootprint(t, a)
			if p := a.processes["default/svc"]; p == nil || p.Executor != inferencev1alpha1.ExecutorVZ {
				t.Fatalf("adopted process = %+v, want executor %q", p, inferencev1alpha1.ExecutorVZ)
			}
			if stats.TotalFootprint != 8*gibibyte || len(stats.UnattributedVMs) != 0 {
				t.Errorf("total footprint %d GiB, unattributed %q, want 8 GiB with the guest counted",
					stats.TotalFootprint/gibibyte, stats.UnattributedVMs)
			}
		})
	}
}

// TestAdopt_VMEngineAfterAFailedPreflight: an agent whose vz preflight fails
// at start still adopts the VM engine a previous agent started, and signals
// the VM process no stop signal.
func TestAdopt_VMEngineAfterAFailedPreflight(t *testing.T) {
	in := adoptInspector{
		tokens: map[int]string{vmEnginePID: "t1"},
		exes:   map[int]string{vmEnginePID: vmAgentExecutable},
		argv:   map[int][]string{vmEnginePID: {vmAgentExecutable, vz.Command, "--image-store"}},
	}
	a, sent := newAdoptAgent(t, in, true, map[int]bool{vmEnginePID: true})
	a.config.EnableExperimentalVZ = true
	a.vzPreflightProbes = passingVZPreflightProbes()
	a.vzPreflightProbes.MacOSProductVersion = func() (string, error) { return "26.6.1", nil }
	a.buildVMExecutor()
	if a.vmExecutor != nil {
		t.Fatalf("executor %v after a failed preflight, want none", a.vmExecutor)
	}
	writeVMEngineRecord(t, a, true)

	if adopted := a.adoptEngines(context.Background()); !adopted["default/svc"] {
		t.Fatalf("adopted = %v, want the VM engine adopted", adopted)
	}
	if p := a.processes["default/svc"]; p == nil || p.Executor != inferencev1alpha1.ExecutorVZ {
		t.Fatalf("adopted process = %+v, want executor %q", p, inferencev1alpha1.ExecutorVZ)
	}
	for _, signal := range *sent {
		if strings.HasSuffix(signal, fmt.Sprintf(":%d", syscall.SIGTERM)) ||
			strings.HasSuffix(signal, fmt.Sprintf(":%d", syscall.SIGKILL)) {
			t.Errorf("signals sent = %q, want no stop signal", *sent)
		}
	}
}

// TestAdopt_OlderNativeRecordIsNotAVM: an older agent's record of an engine
// that does not run the vm subcommand stays a native engine.
func TestAdopt_OlderNativeRecordIsNotAVM(t *testing.T) {
	in := adoptInspector{
		tokens: map[int]string{4242: "t1"},
		exes:   map[int]string{4242: "/bin/engine"},
		argv:   map[int][]string{4242: {"/bin/engine", "--model"}},
	}
	a, _ := newAdoptAgent(t, in, true, map[int]bool{4242: true})
	writeSpawned(t, a)
	writeRunning(t, a, &ManagedProcess{Name: "svc", Namespace: "default", PID: 4242, Port: 18080,
		Runtime: runtimeLlamaServer, SpecHash: "h"})
	a.adoptEngines(context.Background())
	if p := a.processes["default/svc"]; p == nil || p.Executor != "" {
		t.Fatalf("adopted process = %+v, want no executor", p)
	}
}

// TestWatchdog_UnmeasuredVMIsUnattributed: a VM engine whose own process
// cannot be measured has no guest memory counted either, and is listed.
func TestWatchdog_UnmeasuredVMIsUnattributed(t *testing.T) {
	provider := &vmGuestMockProvider{
		mockMemoryProvider: mockMemoryProvider{
			totalBytes: 16 * gibibyte, availableBytes: gibibyte,
			processFootprint: map[int]uint64{30: 2 * gibibyte},
		},
		table: twoVMsAndDockerTable(),
	}
	var stats MemoryStats
	w := NewMemoryWatchdog(provider, func() []processMemInfo {
		return []processMemInfo{
			{Key: "default/gone-vm", Name: "gone-vm", PID: 10, VM: true},
			{Key: "default/native", Name: "native", PID: 30},
		}
	}, func(_ MemoryPressureLevel, s MemoryStats) { stats = s }, defaultTestConfig(), testLogger())
	w.sample()
	if !slices.Equal(stats.UnattributedVMs, []string{"gone-vm"}) {
		t.Errorf("unattributed VMs = %q, want the VM engine that could not be measured", stats.UnattributedVMs)
	}
}
