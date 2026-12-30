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

package vm

import (
	"fmt"
	"os"

	"github.com/ebitengine/purego"
)

// The guest's memory lives in Virtualization.framework's VirtualMachine XPC
// service process, a child of launchd, not of the VM process. macOS records
// which process is responsible for it: the responsible process of the
// process that started the VM, which for a VM child is the agent or the
// terminal that started the agent. A VM process that is responsible for
// itself makes its VirtualMachine service its own, so the agent can tell
// which service holds which VM's memory (ResponsiblePID).

// responsibleForSelfEnv marks the re-executed VM process, so a re-exec that
// did not take effect is not repeated.
const responsibleForSelfEnv = "LLMKUBE_VM_RESPONSIBLE_FOR_SELF"

// posixSpawnSetExec is POSIX_SPAWN_SETEXEC: posix_spawn replaces the
// calling process, keeping its pid, as execve does.
const posixSpawnSetExec = 0x0040

// responsibilityFunctions are libSystem's responsibility and posix_spawn
// functions.
type responsibilityFunctions struct {
	responsiblePIDForPID func(pid int32) int32
	spawnAttrInit        func(attr *uintptr) int32
	spawnAttrSetFlags    func(attr *uintptr, flags int16) int32
	spawnAttrSetDisclaim func(attr *uintptr, disclaim int32) int32
	spawn                func(pid *int32, path *byte, fileActions uintptr, attr *uintptr, argv, envp **byte) int32
}

func loadResponsibilityFunctions() (*responsibilityFunctions, error) {
	libSystem, err := purego.Dlopen("/usr/lib/libSystem.B.dylib", purego.RTLD_NOW|purego.RTLD_GLOBAL)
	if err != nil {
		return nil, err
	}
	f := &responsibilityFunctions{}
	for symbol, fn := range map[string]any{
		"responsibility_get_pid_responsible_for_pid": &f.responsiblePIDForPID,
		"posix_spawnattr_init":                       &f.spawnAttrInit,
		"posix_spawnattr_setflags":                   &f.spawnAttrSetFlags,
		"responsibility_spawnattrs_setdisclaim":      &f.spawnAttrSetDisclaim,
		"posix_spawn":                                &f.spawn,
	} {
		address, err := purego.Dlsym(libSystem, symbol)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", symbol, err)
		}
		purego.RegisterFunc(fn, address)
	}
	return f, nil
}

// ResponsiblePID is the process macOS holds responsible for pid.
func ResponsiblePID(pid int) (int, error) {
	f, err := loadResponsibilityFunctions()
	if err != nil {
		return 0, err
	}
	responsible := f.responsiblePIDForPID(int32(pid)) //nolint:gosec // G115: a pid fits 32 bits
	if responsible <= 0 {
		return 0, fmt.Errorf("no responsible process for pid %d", pid)
	}
	return int(responsible), nil
}

// execResponsibleForSelf re-executes this process in place, keeping its
// pid, arguments and environment, with responsibility disclaimed, so it is
// responsible for itself. It returns only when the process already is, or
// when the re-exec failed.
func execResponsibleForSelf() error {
	f, err := loadResponsibilityFunctions()
	if err != nil {
		return err
	}
	pid := int32(os.Getpid()) //nolint:gosec // G115: a pid fits 32 bits
	if f.responsiblePIDForPID(pid) == pid {
		return os.Unsetenv(responsibleForSelfEnv)
	}
	if os.Getenv(responsibleForSelfEnv) != "" {
		return fmt.Errorf("still not responsible for itself after a re-exec (responsible pid %d)",
			f.responsiblePIDForPID(pid))
	}
	executable, err := os.Executable()
	if err != nil {
		return err
	}
	var attr uintptr
	if code := f.spawnAttrInit(&attr); code != 0 {
		return fmt.Errorf("posix_spawnattr_init: errno %d", code)
	}
	if code := f.spawnAttrSetFlags(&attr, posixSpawnSetExec); code != 0 {
		return fmt.Errorf("posix_spawnattr_setflags: errno %d", code)
	}
	if code := f.spawnAttrSetDisclaim(&attr, 1); code != 0 {
		return fmt.Errorf("responsibility_spawnattrs_setdisclaim: errno %d", code)
	}
	argv := cStringArray(os.Args)
	envp := cStringArray(append(os.Environ(), responsibleForSelfEnv+"=1"))
	path := append([]byte(executable), 0)
	var spawned int32
	code := f.spawn(&spawned, &path[0], 0, &attr, &argv[0], &envp[0])
	return fmt.Errorf("posix_spawn of %s to disclaim responsibility: errno %d", executable, code)
}

// cStringArray is strings as a NULL-terminated array of C strings.
func cStringArray(strings []string) []*byte {
	array := make([]*byte, 0, len(strings)+1)
	for _, s := range strings {
		b := append([]byte(s), 0)
		array = append(array, &b[0])
	}
	return append(array, nil)
}
