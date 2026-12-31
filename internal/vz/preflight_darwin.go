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

package vz

import (
	"errors"
	"fmt"
	"sync"
	"syscall"

	"github.com/ebitengine/purego"
)

func macOSProductVersion() (string, error) {
	return syscall.Sysctl("kern.osproductversion")
}

func virtualizationSupported() (bool, error) {
	if err := loadFrameworks(); err != nil {
		return false, err
	}
	vmClass := class("VZVirtualMachine")
	if vmClass == 0 {
		return false, errors.New("the framework has no VZVirtualMachine")
	}
	return sendBool(vmClass, sel("isSupported")), nil
}

// kCFStringEncodingUTF8 is CFStringBuiltInEncodings' kCFStringEncodingUTF8.
const kCFStringEncodingUTF8 = 0x08000100

// Security.framework's task entitlement functions and the CoreFoundation
// functions their values need, loaded once.
var (
	securityFunctionsOnce sync.Once
	securityFunctionsErr  error

	secTaskCreateFromSelf          func(allocator uintptr) uintptr
	secTaskCopyValueForEntitlement func(task, entitlement uintptr, cfError *uintptr) uintptr
	cfStringCreateWithCString      func(allocator uintptr, cString *byte, encoding uint32) uintptr
	cfGetTypeID                    func(cf uintptr) uintptr
	cfBooleanGetTypeID             func() uintptr
	cfBooleanGetValue              func(boolean uintptr) bool
	cfRelease                      func(cf uintptr)
)

func loadSecurityFunctions() error {
	securityFunctionsOnce.Do(func() {
		coreFoundation, err := purego.Dlopen("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation",
			purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err != nil {
			securityFunctionsErr = fmt.Errorf("load CoreFoundation.framework: %w", err)
			return
		}
		security, err := purego.Dlopen("/System/Library/Frameworks/Security.framework/Security",
			purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err != nil {
			securityFunctionsErr = fmt.Errorf("load Security.framework: %w", err)
			return
		}
		purego.RegisterLibFunc(&secTaskCreateFromSelf, security, "SecTaskCreateFromSelf")
		purego.RegisterLibFunc(&secTaskCopyValueForEntitlement, security, "SecTaskCopyValueForEntitlement")
		purego.RegisterLibFunc(&cfStringCreateWithCString, coreFoundation, "CFStringCreateWithCString")
		purego.RegisterLibFunc(&cfGetTypeID, coreFoundation, "CFGetTypeID")
		purego.RegisterLibFunc(&cfBooleanGetTypeID, coreFoundation, "CFBooleanGetTypeID")
		purego.RegisterLibFunc(&cfBooleanGetValue, coreFoundation, "CFBooleanGetValue")
		purego.RegisterLibFunc(&cfRelease, coreFoundation, "CFRelease")
	})
	return securityFunctionsErr
}

// virtualizationEntitled reads VirtualizationEntitlement from this process's
// code signature: true only when it is the boolean true.
func virtualizationEntitled() (bool, error) {
	if err := loadSecurityFunctions(); err != nil {
		return false, err
	}
	task := secTaskCreateFromSelf(0)
	if task == 0 {
		return false, errors.New("SecTaskCreateFromSelf returned NULL")
	}
	defer cfRelease(task)
	entitlementName := append([]byte(VirtualizationEntitlement), 0)
	entitlement := cfStringCreateWithCString(0, &entitlementName[0], kCFStringEncodingUTF8)
	if entitlement == 0 {
		return false, errors.New("CFStringCreateWithCString returned NULL")
	}
	defer cfRelease(entitlement)
	var cfError uintptr
	value := secTaskCopyValueForEntitlement(task, entitlement, &cfError)
	if cfError != 0 {
		cfRelease(cfError)
		return false, errors.New("SecTaskCopyValueForEntitlement failed")
	}
	if value == 0 {
		return false, nil
	}
	defer cfRelease(value)
	return cfGetTypeID(value) == cfBooleanGetTypeID() && cfBooleanGetValue(value), nil
}
