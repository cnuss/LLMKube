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

func TestReadControlExitStatus(t *testing.T) {
	status, err := ReadControl(strings.NewReader("noise\n"+ControlExitLine(143)), nil)
	if err != nil || status != 143 {
		t.Errorf("ReadControl = %d, %v; want 143", status, err)
	}
	if _, err := ReadControl(strings.NewReader(""), nil); !errors.Is(err, io.EOF) {
		t.Errorf("ReadControl of a closed connection = %v, want io.EOF", err)
	}
	if _, err := ReadControl(strings.NewReader("exit x\n"), nil); err == nil {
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

func TestGuestMemoryRoundTrip(t *testing.T) {
	meminfo := "MemTotal:        3989504 kB\nMemFree:          500000 kB\nMemAvailable:    2770000 kB\n" +
		"Shmem:            818500 kB\n"
	status := "Name:\tllama-server\nVmRSS:\t  420000 kB\n"
	vmstat := "nr_free_pages 1000\nnr_balloon_pages 16384\nballoon_inflate 20000\n"
	stat := "42 (llama server) S 1 42 42 0 -1 4194560 100 0 0 0 1250 375 0 0 20 0 8 0 300 1000 100"
	memory, err := ParseGuestMemory(meminfo, vmstat, status, stat, 16384)
	if err != nil {
		t.Fatal(err)
	}
	want := GuestMemory{TotalBytes: 3989504 << 10, AvailableBytes: 2770000 << 10, ShmemBytes: 818500 << 10,
		EngineRSSBytes: 420000 << 10, BalloonBytes: 16384 * 16384, EngineCPUNanoseconds: 1625 * 1e7}
	if memory != want {
		t.Fatalf("ParseGuestMemory = %+v, want %+v", memory, want)
	}
	if _, err := ParseGuestMemory("MemFree: 1 kB\n", "", "", "", 16384); err == nil {
		t.Error("a meminfo without MemTotal and MemAvailable was parsed")
	}
	var reports []GuestMemory
	status143, err := ReadControl(strings.NewReader(ControlMemoryLine(want)+"memory bad\n"+ControlMemoryLine(want)+
		ControlExitLine(143)), func(m GuestMemory) { reports = append(reports, m) })
	if err != nil || status143 != 143 || len(reports) != 2 || reports[0] != want {
		t.Errorf("ReadControl = %d, %v with reports %+v; want 143 and two reports of %+v", status143, err, reports, want)
	}
}
