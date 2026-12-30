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
	"errors"
	"reflect"
	"slices"
	"testing"
)

const gibibyte = uint64(1 << 30)

// twoVMsAndDockerTable is a host running two VM engines (pids 10 and 20),
// Docker Desktop's VM (its service 103 answers to Docker's backend, 999),
// and a service that exits between the listing and the lookup (104).
func twoVMsAndDockerTable() virtualMachineServiceTable {
	responsible := map[int]int{101: 10, 102: 20, 103: 999}
	return virtualMachineServiceTable{
		servicePIDs: func() ([]int, error) { return []int{101, 102, 103, 104}, nil },
		responsiblePID: func(pid int) (int, error) {
			if r, ok := responsible[pid]; ok {
				return r, nil
			}
			return 0, errors.New("no such process")
		},
	}
}

func TestVMGuestProcessesAttributesByResponsibleProcess(t *testing.T) {
	guests, err := twoVMsAndDockerTable().vmGuestProcesses([]int{10, 20, 30})
	if err != nil {
		t.Fatal(err)
	}
	if want := map[int][]int{10: {101}, 20: {102}}; !reflect.DeepEqual(guests, want) {
		t.Errorf("guests = %v, want %v: Docker's service and the exited one belong to no VM engine", guests, want)
	}

	failing := virtualMachineServiceTable{servicePIDs: func() ([]int, error) { return nil, errors.New("ps failed") }}
	if _, err := failing.vmGuestProcesses([]int{10}); err == nil {
		t.Error("a failed process listing was not an error")
	}
}

// vmGuestMockProvider is mockMemoryProvider with a process table to find VM
// guest memory in.
type vmGuestMockProvider struct {
	mockMemoryProvider
	table virtualMachineServiceTable
}

func (p *vmGuestMockProvider) VMGuestProcesses(vmPIDs []int) (map[int][]int, error) {
	return p.table.vmGuestProcesses(vmPIDs)
}

func TestWatchdogCountsVMGuestMemory(t *testing.T) {
	provider := &vmGuestMockProvider{
		mockMemoryProvider: mockMemoryProvider{
			totalBytes: 16 * gibibyte, availableBytes: gibibyte, wiredBytes: 2 * gibibyte,
			processFootprint: map[int]uint64{
				10: gibibyte, 101: 7 * gibibyte, // the 9B's VM process and its guest
				20: gibibyte, 102: 3 * gibibyte, // a second VM engine
				30:  2 * gibibyte, // a native engine
				40:  gibibyte,     // a VM engine whose service is not found
				103: 9 * gibibyte, // Docker Desktop's VM
			},
		},
		table: twoVMsAndDockerTable(),
	}
	var stats MemoryStats
	w := NewMemoryWatchdog(provider, func() []processMemInfo {
		return []processMemInfo{
			{Key: "default/qwen-9b", Name: "qwen-9b", PID: 10, VM: true},
			{Key: "default/small-vm", Name: "small-vm", PID: 20, VM: true},
			{Key: "default/native", Name: "native", PID: 30},
			{Key: "default/lost-vm", Name: "lost-vm", PID: 40, VM: true},
		}
	}, func(_ MemoryPressureLevel, s MemoryStats) { stats = s }, defaultTestConfig(), testLogger())
	w.sample()

	want := map[string]uint64{
		"default/qwen-9b": 8 * gibibyte, "default/small-vm": 4 * gibibyte,
		"default/native": 2 * gibibyte, "default/lost-vm": gibibyte,
	}
	if !reflect.DeepEqual(stats.ProcessFootprint, want) {
		t.Errorf("per-engine footprint = %v, want %v", stats.ProcessFootprint, want)
	}
	if stats.TotalFootprint != 15*gibibyte {
		t.Errorf("total footprint = %d GiB, want 15: both guests counted, Docker's not", stats.TotalFootprint/gibibyte)
	}
	if !slices.Equal(stats.UnattributedVMs, []string{"lost-vm"}) {
		t.Errorf("unattributed VMs = %q, want the one whose service was not found", stats.UnattributedVMs)
	}
	w.sample()
	if len(w.unattributedLogged) != 1 {
		t.Errorf("unattributed VMs logged = %v, want one entry kept across samples", w.unattributedLogged)
	}
}
