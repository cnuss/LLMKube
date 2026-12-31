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

package main

import (
	"bytes"
	"testing"

	"github.com/defilantech/llmkube/internal/vz"
)

func TestRunVZPreflightCommand(t *testing.T) {
	passing := vz.PreflightProbes{
		Platform:                func() string { return vz.RequiredPlatform },
		MacOSProductVersion:     func() (string, error) { return "27.0", nil },
		VirtualizationSupported: func() (bool, error) { return true, nil },
		VirtualizationEntitled:  func() (bool, error) { return true, nil },
		MissingPayload:          func() error { return nil },
	}
	failing := passing
	failing.MacOSProductVersion = func() (string, error) { return "26.6.1", nil }
	failing.MissingPayload = func() error { return vz.ErrNotEmbedded }

	cases := []struct {
		name       string
		probes     vz.PreflightProbes
		wantCode   int
		wantStdout string
		wantStderr string
	}{
		{name: "every check passes", probes: passing, wantStdout: "vz preflight passed\n"},
		{name: "two checks fail", probes: failing, wantCode: 1,
			wantStderr: "macOS version: 26.6.1, not 27 or later (the Metal GPU device is a VZCustomVirtioDevice)\n" +
				"VM payload: " + vz.ErrNotEmbedded.Error() + "\n"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := runVZPreflightCommand(nil, tc.probes, &stdout, &stderr)
			if code != tc.wantCode || stdout.String() != tc.wantStdout || stderr.String() != tc.wantStderr {
				t.Errorf("exit %d, stdout %q, stderr %q; want %d, %q, %q", code, stdout.String(), stderr.String(),
					tc.wantCode, tc.wantStdout, tc.wantStderr)
			}
		})
	}
}

func TestRunVZPreflightCommand_RefusesArguments(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := runVZPreflightCommand([]string{"--now"}, vz.PreflightProbes{}, &stdout, &stderr); code != 2 ||
		stderr.Len() == 0 {
		t.Errorf("exit %d, stderr %q; want 2 and a usage line", code, stderr.String())
	}
}
