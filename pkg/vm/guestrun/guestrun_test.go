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

package guestrun

import (
	"errors"
	"io"
	"strings"
	"testing"
)

func TestReadControlExit(t *testing.T) {
	status, err := ReadControlExit(strings.NewReader("noise\n" + ControlExitLine(143)))
	if err != nil || status != 143 {
		t.Errorf("ReadControlExit = %d, %v; want 143", status, err)
	}
	if _, err := ReadControlExit(strings.NewReader("")); !errors.Is(err, io.EOF) {
		t.Errorf("ReadControlExit of a closed connection = %v, want io.EOF", err)
	}
	if _, err := ReadControlExit(strings.NewReader("exit x\n")); err == nil {
		t.Error("a malformed exit line was accepted")
	}
}

func TestKernelLogLacksGPUHostVisibleMemory(t *testing.T) {
	without := "6,350,62521,-;virtio-pci 0000:00:0a.0: vp_get_shm_region: bar shorter than cap offset+len\n" +
		"6,351,62556,-;[drm] features: +virgl -edid +resource_blob -host_visible\n"
	with := "6,351,62556,-;[drm] features: +virgl -edid +resource_blob +host_visible\n"
	if !KernelLogLacksGPUHostVisibleMemory(without) {
		t.Error("a -host_visible feature line was not detected")
	}
	if KernelLogLacksGPUHostVisibleMemory(with) || KernelLogLacksGPUHostVisibleMemory("") {
		t.Error("a +host_visible feature line or an empty log was reported as lacking the window")
	}
}

func TestMemoryLine(t *testing.T) {
	meminfo := "MemTotal:        3989504 kB\nMemFree:         3000000 kB\nMemAvailable:    3100000 kB\n"
	if got := MemoryLine(meminfo); got != "MemTotal: 3989504 kB, MemAvailable: 3100000 kB" {
		t.Errorf("MemoryLine = %q", got)
	}
}
