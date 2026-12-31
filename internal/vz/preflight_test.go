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
	"slices"
	"strings"
	"testing"
)

// passingPreflightProbes are probes of a host and binary that pass every check.
func passingPreflightProbes() PreflightProbes {
	return PreflightProbes{
		Platform:                func() string { return RequiredPlatform },
		MacOSProductVersion:     func() (string, error) { return "27.0", nil },
		VirtualizationSupported: func() (bool, error) { return true, nil },
		VirtualizationEntitled:  func() (bool, error) { return true, nil },
		MissingPayload:          func() error { return nil },
	}
}

func TestPreflightFailures_EachCheck(t *testing.T) {
	cases := []struct {
		name     string
		override func(*PreflightProbes)
		want     []string
	}{
		{name: "every check passes", override: func(*PreflightProbes) {}},
		{name: "a later macOS major", override: func(p *PreflightProbes) {
			p.MacOSProductVersion = func() (string, error) { return "28.1.2", nil }
		}},
		{name: "macOS 26", override: func(p *PreflightProbes) {
			p.MacOSProductVersion = func() (string, error) { return "26.6.1", nil }
		}, want: []string{"macOS version: 26.6.1, not 27 or later"}},
		{name: "an unreadable macOS version", override: func(p *PreflightProbes) {
			p.MacOSProductVersion = func() (string, error) { return "", errors.New("no such sysctl") }
		}, want: []string{"macOS version: kern.osproductversion: no such sysctl"}},
		{name: "a macOS version that is not a number", override: func(p *PreflightProbes) {
			p.MacOSProductVersion = func() (string, error) { return "beta", nil }
		}, want: []string{`macOS version: kern.osproductversion "beta" is not a version`}},
		{name: "Virtualization.framework unsupported", override: func(p *PreflightProbes) {
			p.VirtualizationSupported = func() (bool, error) { return false, nil }
		}, want: []string{"Virtualization.framework: VZVirtualMachine.isSupported is false"}},
		{name: "Virtualization.framework does not load", override: func(p *PreflightProbes) {
			p.VirtualizationSupported = func() (bool, error) { return false, errors.New("load failed") }
		}, want: []string{"Virtualization.framework: load failed"}},
		{name: "a binary without the entitlement", override: func(p *PreflightProbes) {
			p.VirtualizationEntitled = func() (bool, error) { return false, nil }
		}, want: []string{"virtualization entitlement: the agent binary is not signed with " + VirtualizationEntitlement}},
		{name: "an unreadable entitlement", override: func(p *PreflightProbes) {
			p.VirtualizationEntitled = func() (bool, error) { return false, errors.New("SecTask failed") }
		}, want: []string{"virtualization entitlement: SecTask failed"}},
		{name: "the stub build", override: func(p *PreflightProbes) {
			p.MissingPayload = func() error { return ErrNotEmbedded }
		}, want: []string{"VM payload: " + ErrNotEmbedded.Error()}},
		{name: "every macOS check fails", override: func(p *PreflightProbes) {
			p.MacOSProductVersion = func() (string, error) { return "15.7", nil }
			p.VirtualizationSupported = func() (bool, error) { return false, nil }
			p.VirtualizationEntitled = func() (bool, error) { return false, nil }
			p.MissingPayload = func() error { return ErrNotEmbedded }
		}, want: []string{"macOS version: 15.7", "Virtualization.framework:", "virtualization entitlement:",
			"VM payload:"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			probes := passingPreflightProbes()
			tc.override(&probes)
			got := PreflightFailures(probes)
			if len(got) != len(tc.want) {
				t.Fatalf("failures = %q, want %d starting with %q", got, len(tc.want), tc.want)
			}
			for i, prefix := range tc.want {
				if !strings.HasPrefix(got[i], prefix) {
					t.Errorf("failure %d = %q, want it to start with %q", i, got[i], prefix)
				}
			}
		})
	}
}

// TestPreflightFailures_OtherPlatformProbesNoMacOS: off darwin/arm64 the
// platform check fails alone and no macOS probe runs.
func TestPreflightFailures_OtherPlatformProbesNoMacOS(t *testing.T) {
	probes := PreflightProbes{
		Platform: func() string { return "linux/arm64" },
		MacOSProductVersion: func() (string, error) {
			t.Error("the macOS version was read off darwin/arm64")
			return "", nil
		},
		VirtualizationSupported: func() (bool, error) {
			t.Error("Virtualization.framework was probed off darwin/arm64")
			return false, nil
		},
		VirtualizationEntitled: func() (bool, error) {
			t.Error("the entitlement was read off darwin/arm64")
			return false, nil
		},
		MissingPayload: func() error {
			t.Error("the payload was checked off darwin/arm64")
			return nil
		},
	}
	got := PreflightFailures(probes)
	if want := []string{"platform: linux/arm64, not darwin/arm64"}; !slices.Equal(got, want) {
		t.Fatalf("failures = %q, want %q", got, want)
	}
}
