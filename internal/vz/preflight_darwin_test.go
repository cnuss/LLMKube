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
	"strconv"
	"strings"
	"testing"
)

func TestMacOSProductVersion_ReadsTheMajorVersion(t *testing.T) {
	version, err := macOSProductVersion()
	if err != nil {
		t.Fatalf("macOSProductVersion: %v", err)
	}
	majorText, _, _ := strings.Cut(version, ".")
	if major, err := strconv.Atoi(majorText); err != nil || major < 11 {
		t.Fatalf("kern.osproductversion = %q, want a macOS 11 or later version", version)
	}
}

// TestVirtualizationEntitled_TestBinaryIsNot: go test links its binary with
// an ad-hoc signature that has no entitlements.
func TestVirtualizationEntitled_TestBinaryIsNot(t *testing.T) {
	entitled, err := virtualizationEntitled()
	if err != nil || entitled {
		t.Fatalf("virtualizationEntitled() = %v, %v; want false for a binary signed without %s", entitled, err,
			VirtualizationEntitlement)
	}
}
