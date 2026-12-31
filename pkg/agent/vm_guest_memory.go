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

import "fmt"

// A spec.executor vz engine's guest memory is not in its VM process: it
// lives in Virtualization.framework's VirtualMachine XPC service, a process
// launchd starts, which every other Virtualization.framework user on the Mac
// (Docker Desktop, for one) runs as well. The VM process makes itself
// responsible for itself when it starts (internal/vz), so macOS records it as the
// responsible process of its VirtualMachine service, and that is how its
// service is told apart from every other.

// VMGuestMemoryProvider is a MemoryProvider that can find the processes
// holding VM processes' guest memory.
type VMGuestMemoryProvider interface {
	// VMGuestProcesses maps each VM process in vmPIDs to the VirtualMachine
	// service processes it is responsible for; a VM process with none is
	// absent.
	VMGuestProcesses(vmPIDs []int) (map[int][]int, error)
}

// virtualMachineServiceTable is the host's process table as guest memory
// attribution reads it.
type virtualMachineServiceTable struct {
	// servicePIDs lists the running VirtualMachine service processes.
	servicePIDs func() ([]int, error)
	// responsiblePID is the process macOS holds responsible for pid.
	responsiblePID func(pid int) (int, error)
}

// vmGuestProcesses maps each VM process in vmPIDs to the VirtualMachine
// service processes whose responsible process it is. A service whose
// responsible process is not one of vmPIDs belongs to someone else and is
// left out.
func (t virtualMachineServiceTable) vmGuestProcesses(vmPIDs []int) (map[int][]int, error) {
	wanted := make(map[int]bool, len(vmPIDs))
	for _, pid := range vmPIDs {
		wanted[pid] = true
	}
	services, err := t.servicePIDs()
	if err != nil {
		return nil, fmt.Errorf("list VirtualMachine service processes: %w", err)
	}
	guests := map[int][]int{}
	for _, service := range services {
		responsible, err := t.responsiblePID(service)
		if err != nil {
			// The service may have exited since the listing.
			continue
		}
		if wanted[responsible] {
			guests[responsible] = append(guests[responsible], service)
		}
	}
	return guests, nil
}
