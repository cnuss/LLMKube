//go:build darwin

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
	"slices"
	"testing"
)

func TestVirtualMachineServicePIDsFromPS(t *testing.T) {
	output := "    1 /sbin/launchd\n" +
		"20839 " + virtualMachineServiceExecutable + "\n" +
		"33985 /Applications/Docker.app/Contents/MacOS/com.docker.virtualization\n" +
		"33986 " + virtualMachineServiceExecutable + "\n" +
		"bad " + virtualMachineServiceExecutable + "\n"
	if got := virtualMachineServicePIDsFromPS(output); !slices.Equal(got, []int{20839, 33986}) {
		t.Errorf("service pids = %v, want [20839 33986]", got)
	}
}
