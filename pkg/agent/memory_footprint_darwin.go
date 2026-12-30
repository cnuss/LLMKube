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
	"fmt"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
	"golang.org/x/sys/unix"
)

// rusageInfoV4Flavor is RUSAGE_INFO_V4.
const rusageInfoV4Flavor = 4

// rusageInfoV4 is struct rusage_info_v4 (<sys/resource.h>): 296 bytes, with
// ri_phys_footprint at offset 72.
type rusageInfoV4 struct {
	_ [72]byte
	// physFootprint is the memory Activity Monitor and footprint(1) report
	// for the process, its IOAccelerator (GPU) memory included.
	physFootprint uint64
	_             [27]uint64
}

// procPIDRusage is libproc's proc_pid_rusage, loaded once.
var procPIDRusage = sync.OnceValues(func() (uintptr, error) {
	libSystem, err := purego.Dlopen("/usr/lib/libSystem.B.dylib", purego.RTLD_NOW|purego.RTLD_GLOBAL)
	if err != nil {
		return 0, err
	}
	return purego.Dlsym(libSystem, "proc_pid_rusage")
})

// kernelProcessRusage is pid's RUSAGE_INFO_V4 usage from proc_pid_rusage.
// The error is the call's errno: EPERM for another user's process without
// root, ESRCH for no process.
func kernelProcessRusage(pid int) (rusageInfoV4, error) {
	var usage rusageInfoV4
	function, err := procPIDRusage()
	if err != nil {
		return usage, fmt.Errorf("load proc_pid_rusage: %w", err)
	}
	result, _, errno := purego.SyscallN(function,
		uintptr(pid), rusageInfoV4Flavor, uintptr(unsafe.Pointer(&usage))) //nolint:gosec // G103, G115: a pid fits 32 bits
	// result and errno are C ints in 64-bit registers.
	if int32(result) != 0 { //nolint:gosec // G115: a C int
		return usage, unix.Errno(int32(errno)) //nolint:gosec // G115: a C int
	}
	return usage, nil
}
