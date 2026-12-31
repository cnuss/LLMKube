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

package cli

import (
	"context"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"

	"github.com/defilantech/llmkube/pkg/metaljoin"
)

// writeAgentWithVZPreflight makes the fake agent binary one that has the
// vz-preflight subcommand.
func writeAgentWithVZPreflight(t *testing.T, mac *fakeMac) {
	t.Helper()
	script := []byte("#!/bin/sh\n# usage: llmkube-metal-agent " + metaljoin.VZPreflightCommand + "\n")
	if err := os.WriteFile(mac.agentBin, script, 0o755); err != nil { //nolint:gosec // G306: an executable
		t.Fatal(err)
	}
}

// TestMetalJoinRefusesAFailedVZPreflight: with --enable-experimental-vz, join
// runs the agent's vz preflight before it uses the join string, and a failed
// one refuses the join with the checks that failed.
func TestMetalJoinRefusesAFailedVZPreflight(t *testing.T) {
	_, c, ns := metalEnvtest(t)
	mac := newFakeMac(t)
	writeAgentWithVZPreflight(t, mac)
	mac.onAgent = func([]string) error { return errors.New("exit status 1") }
	mac.agentStderr = "macOS version: 26.6.1, not 27 or later (the Metal GPU device is a VZCustomVirtioDevice)\n"
	joinString, _ := issueJoinString(t, ns)

	_, _, err := runMetal(t, "join", joinString, "--wait", "0", "--agent-arg", "enable-experimental-vz")
	if err == nil {
		t.Fatal("join with a failed vz preflight succeeded")
	}
	for _, want := range []string{"--enable-experimental-vz", mac.agentStderr, "join string has not been used"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("join error = %q, want it to name %q", err, want)
		}
	}
	if want := []string{"agent " + mac.agentBin + " " + metaljoin.VZPreflightCommand}; !slices.Equal(mac.calls, want) {
		t.Errorf("calls = %q, want only the preflight %q", mac.calls, want)
	}
	if _, statErr := os.Stat(mac.paths().Plist); !os.IsNotExist(statErr) {
		t.Errorf("a refused join wrote the LaunchAgent: stat: %v", statErr)
	}
	if err := c.Get(context.Background(), types.NamespacedName{Namespace: ns, Name: "llmkube-metal-mac-a-join"},
		&corev1.Secret{}); err != nil {
		t.Errorf("a refused join used up the join string: get join Secret: %v", err)
	}
}

func TestMetalJoinRunsTheVZPreflightOnlyForVZ(t *testing.T) {
	_, _, ns := metalEnvtest(t)
	preflight := func(mac *fakeMac) string {
		return "agent " + mac.agentBin + " " + metaljoin.VZPreflightCommand
	}
	cases := []struct {
		name          string
		agentArgs     []string
		withPreflight bool
		wantPreflight bool
		wantStderr    string
	}{
		{name: "a passing preflight", agentArgs: []string{"--agent-arg", "enable-experimental-vz=true"},
			withPreflight: true, wantPreflight: true},
		{name: "vz off", agentArgs: []string{"--agent-arg", "enable-experimental-vz=false"}, withPreflight: true},
		{name: "no vz flag", withPreflight: true},
		{name: "an agent binary from before the preflight", agentArgs: []string{"--agent-arg", "enable-experimental-vz"},
			wantStderr: "has no " + metaljoin.VZPreflightCommand},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mac := newFakeMac(t)
			if tc.withPreflight {
				writeAgentWithVZPreflight(t, mac)
			}
			joinString, _ := issueJoinString(t, ns)
			_, stderr, err := runMetal(t, append([]string{"join", joinString, "--wait", "0"}, tc.agentArgs...)...)
			if err != nil {
				t.Fatalf("join: %v\n%s", err, stderr)
			}
			if got := slices.Contains(mac.calls, preflight(mac)); got != tc.wantPreflight {
				t.Errorf("preflight ran = %v, want %v (calls %q)", got, tc.wantPreflight, mac.calls)
			}
			if !strings.Contains(stderr, tc.wantStderr) {
				t.Errorf("join stderr = %q, want %q", stderr, tc.wantStderr)
			}
		})
	}
}
