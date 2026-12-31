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

// Package guestrun is the contract between the host side of internal/vz and the
// init process it boots inside the VM (internal/vz/guestinit): where the init
// finds its run spec, and the vsock ports both sides use.
package guestrun

import (
	"bufio"
	"fmt"
	"io"
	"strconv"
	"strings"
	"time"
)

const (
	// InitPath is the init binary's path in the VM's initramfs; the kernel
	// command line names it with rdinit=.
	InitPath = "/.llmkube-init"
	// SpecShareTag is the virtiofs tag of the read-only share holding
	// SpecFileName.
	SpecShareTag = "llmkube-run"
	// SpecMountPath is where the init mounts the SpecShareTag share.
	SpecMountPath = "/.llmkube-run"
	// SpecFileName is the run spec's file name in the SpecShareTag share.
	SpecFileName = "spec.json"
	// EngineVsockPort is the guest port the init relays to the engine's unix
	// socket.
	EngineVsockPort = 1024
	// ControlVsockPort is the guest port the host connects to once, to stop
	// the engine and to learn its exit status.
	ControlVsockPort = 1025
)

// Share is a host directory the VM mounts with virtiofs.
type Share struct {
	Tag       string `json:"tag"`
	GuestPath string `json:"guestPath"`
	ReadOnly  bool   `json:"readOnly"`
}

// Spec is what the init runs: the engine process and the shares it mounts
// before starting it.
type Spec struct {
	// Argv is the engine's full command line; Argv[0] is resolved against
	// PATH in Env.
	Argv []string `json:"argv"`
	// Env is NAME=VALUE entries: the image's environment, then the
	// service's.
	Env        []string `json:"env"`
	WorkingDir string   `json:"workingDir,omitempty"`
	Hostname   string   `json:"hostname,omitempty"`
	Shares     []Share  `json:"shares,omitempty"`
	// EngineSocketPath is the unix socket the engine listens on, which the
	// init relays to EngineVsockPort.
	EngineSocketPath string `json:"engineSocketPath"`
	// StopGraceSeconds is how long the init waits after SIGTERM before it
	// kills the engine.
	StopGraceSeconds int `json:"stopGraceSeconds"`
	// NeedsGPUHostVisibleMemory is set when the engine's GPU backend maps
	// the virtio-gpu device's shared-memory window (llama.cpp's API
	// Remoting): the init refuses to start it when the kernel has no window.
	NeedsGPUHostVisibleMemory bool `json:"needsGPUHostVisibleMemory,omitempty"`
}

// MemoryLine is /proc/meminfo's MemTotal and MemAvailable on one line.
func MemoryLine(meminfo string) string {
	var fields []string
	for _, line := range strings.Split(meminfo, "\n") {
		if strings.HasPrefix(line, "MemTotal:") || strings.HasPrefix(line, "MemAvailable:") {
			fields = append(fields, strings.Join(strings.Fields(line), " "))
		}
	}
	return strings.Join(fields, ", ")
}

// KernelLogLacksGPUHostVisibleMemory reports whether the kernel log's
// virtio-gpu feature line says the device's shared-memory window is unusable
// ("-host_visible"), which Linux logs when the window is longer than its
// PCI BAR.
func KernelLogLacksGPUHostVisibleMemory(kernelLog string) bool {
	for _, line := range strings.Split(kernelLog, "\n") {
		if strings.Contains(line, "[drm] features:") && strings.Contains(line, "-host_visible") {
			return true
		}
	}
	return false
}

// Control messages, one per line, on the ControlVsockPort connection.
const (
	// ControlStop asks the init to stop the engine (host to guest).
	ControlStop = "stop"
	// ControlCompactMemory asks the init to compact the guest's memory
	// before the host takes memory back through the balloon (host to
	// guest).
	ControlCompactMemory = "compact"
	// controlExitPrefix precedes the engine's exit status (guest to host).
	controlExitPrefix = "exit "
	// controlMemoryPrefix precedes a GuestMemory report (guest to host).
	controlMemoryPrefix = "memory "
)

// MemoryReportInterval is how often the init reports the guest's memory.
const MemoryReportInterval = 5 * time.Second

// GuestMemory is the guest's memory as its kernel reports it.
type GuestMemory struct {
	// TotalBytes is MemTotal: the guest's memory less what the balloon holds.
	TotalBytes uint64 `json:"totalBytes"`
	// AvailableBytes is MemAvailable.
	AvailableBytes uint64 `json:"availableBytes"`
	// ShmemBytes is Shmem: tmpfs, the root filesystem included.
	ShmemBytes uint64 `json:"shmemBytes"`
	// EngineRSSBytes is the engine process's VmRSS.
	EngineRSSBytes uint64 `json:"engineRSSBytes"`
	// BalloonBytes is what the memory balloon holds now (/proc/vmstat's
	// nr_balloon_pages): MemAvailable excludes it, and MemTotal still
	// counts it when the device negotiated deflate-on-OOM.
	BalloonBytes uint64 `json:"balloonBytes"`
	// EngineCPUNanoseconds is the engine process's user and system CPU
	// time so far, from /proc/<pid>/stat.
	EngineCPUNanoseconds uint64 `json:"engineCPUNanoseconds"`
}

// clockTicksPerSecond is Linux's USER_HZ, the unit of /proc/<pid>/stat's
// CPU times.
const clockTicksPerSecond = 100

// engineCPUNanoseconds is utime plus stime from a /proc/<pid>/stat line, or
// 0 when it does not parse.
func engineCPUNanoseconds(stat string) uint64 {
	// The command name is in parentheses and may hold spaces; the fields
	// after it start with the state.
	closing := strings.LastIndex(stat, ")")
	if closing < 0 {
		return 0
	}
	fields := strings.Fields(stat[closing+1:])
	const utimeField, stimeField = 11, 12
	if len(fields) <= stimeField {
		return 0
	}
	utime, err1 := strconv.ParseUint(fields[utimeField], 10, 64)
	stime, err2 := strconv.ParseUint(fields[stimeField], 10, 64)
	if err1 != nil || err2 != nil {
		return 0
	}
	return (utime + stime) * (uint64(time.Second) / clockTicksPerSecond)
}

// ParseGuestMemory reads a GuestMemory from /proc/meminfo, /proc/vmstat,
// the engine's /proc/<pid>/status and /proc/<pid>/stat, and the guest's
// page size.
func ParseGuestMemory(meminfo, vmstat, engineStatus, engineStat string, pageBytes uint64) (GuestMemory, error) {
	fields := map[string]uint64{}
	for _, text := range []string{meminfo, engineStatus} {
		for _, line := range strings.Split(text, "\n") {
			name, rest, ok := strings.Cut(line, ":")
			if !ok {
				continue
			}
			value := strings.Fields(rest)
			if len(value) != 2 || value[1] != "kB" {
				continue
			}
			kib, err := strconv.ParseUint(value[0], 10, 64)
			if err != nil {
				continue
			}
			fields[name] = kib << 10
		}
	}
	if _, ok := fields["MemTotal"]; !ok {
		return GuestMemory{}, fmt.Errorf("no MemTotal in /proc/meminfo")
	}
	if _, ok := fields["MemAvailable"]; !ok {
		return GuestMemory{}, fmt.Errorf("no MemAvailable in /proc/meminfo")
	}
	var balloonPages uint64
	for _, line := range strings.Split(vmstat, "\n") {
		if value, ok := strings.CutPrefix(line, "nr_balloon_pages "); ok {
			balloonPages, _ = strconv.ParseUint(strings.TrimSpace(value), 10, 64)
		}
	}
	return GuestMemory{
		TotalBytes: fields["MemTotal"], AvailableBytes: fields["MemAvailable"], ShmemBytes: fields["Shmem"],
		EngineRSSBytes: fields["VmRSS"], BalloonBytes: balloonPages * pageBytes,
		EngineCPUNanoseconds: engineCPUNanoseconds(engineStat),
	}, nil
}

// ControlExitLine is the line the init writes when the engine exits with
// status.
func ControlExitLine(status int) string {
	return controlExitPrefix + strconv.Itoa(status) + "\n"
}

// ControlMemoryLine is the line the init writes to report memory.
func ControlMemoryLine(memory GuestMemory) string {
	return fmt.Sprintf("%s%d %d %d %d %d %d\n", controlMemoryPrefix, memory.TotalBytes, memory.AvailableBytes,
		memory.ShmemBytes, memory.EngineRSSBytes, memory.BalloonBytes, memory.EngineCPUNanoseconds)
}

// ReadControl reads the init's lines from r, handing each memory report to
// onMemory, until the engine's exit status. A malformed memory line is
// skipped.
func ReadControl(r io.Reader, onMemory func(GuestMemory)) (int, error) {
	scanner := bufio.NewScanner(r)
	for scanner.Scan() {
		line := scanner.Text()
		if values, ok := strings.CutPrefix(line, controlMemoryPrefix); ok {
			var memory GuestMemory
			if _, err := fmt.Sscanf(values, "%d %d %d %d %d %d", &memory.TotalBytes, &memory.AvailableBytes,
				&memory.ShmemBytes, &memory.EngineRSSBytes, &memory.BalloonBytes,
				&memory.EngineCPUNanoseconds); err == nil && onMemory != nil {
				onMemory(memory)
			}
			continue
		}
		if !strings.HasPrefix(line, controlExitPrefix) {
			continue
		}
		status, err := strconv.Atoi(strings.TrimPrefix(line, controlExitPrefix))
		if err != nil {
			return 0, fmt.Errorf("malformed exit line %q: %w", line, err)
		}
		return status, nil
	}
	if err := scanner.Err(); err != nil {
		return 0, err
	}
	return 0, io.EOF
}
