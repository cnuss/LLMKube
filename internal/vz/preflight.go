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
	"fmt"
	"runtime"
	"strconv"
	"strings"
)

// RequiredPlatform is the only GOOS/GOARCH a VM runs on.
const RequiredPlatform = "darwin/arm64"

// MinimumMacOSMajorVersion is the first macOS with VZCustomVirtioDevice,
// which the Metal GPU device is.
const MinimumMacOSMajorVersion = 27

// VirtualizationEntitlement is the entitlement Virtualization.framework
// requires of the process that starts a VM.
const VirtualizationEntitlement = "com.apple.security.virtualization"

// PreflightProbes read what the vz preflight checks. Only PreflightFailures
// calls them, so probes that are never checked load no framework.
type PreflightProbes struct {
	// Platform is the running binary's GOOS/GOARCH.
	Platform func() string
	// MacOSProductVersion is the kern.osproductversion sysctl, such as "27.0".
	MacOSProductVersion func() (string, error)
	// VirtualizationSupported is +[VZVirtualMachine isSupported].
	VirtualizationSupported func() (bool, error)
	// VirtualizationEntitled is whether the running binary is signed with
	// VirtualizationEntitlement.
	VirtualizationEntitled func() (bool, error)
	// MissingPayload is nil when the running binary carries the guest kernel,
	// the guest init and the API Remoting libraries, and otherwise says which
	// it lacks.
	MissingPayload func() error
}

// HostPreflightProbes are the probes of this host and this binary.
func HostPreflightProbes() PreflightProbes {
	return PreflightProbes{
		Platform:                func() string { return runtime.GOOS + "/" + runtime.GOARCH },
		MacOSProductVersion:     macOSProductVersion,
		VirtualizationSupported: virtualizationSupported,
		VirtualizationEntitled:  virtualizationEntitled,
		MissingPayload:          MissingEmbeddedPayload,
	}
}

// PreflightFailures is one message per failed vz preflight check, each
// starting with the check's name; none when a VM can run. On a platform
// other than RequiredPlatform it is that check's failure alone: the other
// checks read macOS.
func PreflightFailures(probes PreflightProbes) []string {
	if platform := probes.Platform(); platform != RequiredPlatform {
		return []string{fmt.Sprintf("platform: %s, not %s", platform, RequiredPlatform)}
	}
	var failures []string
	if failure := macOSVersionFailure(probes.MacOSProductVersion()); failure != "" {
		failures = append(failures, failure)
	}
	switch supported, err := probes.VirtualizationSupported(); {
	case err != nil:
		failures = append(failures, "Virtualization.framework: "+err.Error())
	case !supported:
		failures = append(failures, "Virtualization.framework: VZVirtualMachine.isSupported is false on this Mac")
	}
	switch entitled, err := probes.VirtualizationEntitled(); {
	case err != nil:
		failures = append(failures, "virtualization entitlement: "+err.Error())
	case !entitled:
		failures = append(failures, "virtualization entitlement: the agent binary is not signed with "+
			VirtualizationEntitlement+"; install a release build, or build one with make build-metal-agent-vm")
	}
	if err := probes.MissingPayload(); err != nil {
		failures = append(failures, "VM payload: "+err.Error())
	}
	return failures
}

// macOSVersionFailure is the macOS version check's failure for the
// kern.osproductversion productVersion, or "" when it passes.
func macOSVersionFailure(productVersion string, err error) string {
	if err != nil {
		return "macOS version: kern.osproductversion: " + err.Error()
	}
	majorText, _, _ := strings.Cut(productVersion, ".")
	major, parseErr := strconv.Atoi(majorText)
	if parseErr != nil {
		return fmt.Sprintf("macOS version: kern.osproductversion %q is not a version", productVersion)
	}
	if major < MinimumMacOSMajorVersion {
		return fmt.Sprintf("macOS version: %s, not %d or later (the Metal GPU device is a VZCustomVirtioDevice)",
			productVersion, MinimumMacOSMajorVersion)
	}
	return ""
}
