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
	"os/exec"
	"strings"
	"testing"
)

// responsibilityHelperEnv makes this test binary act as a VM process.
const responsibilityHelperEnv = "LLMKUBE_VM_TEST_RESPONSIBILITY_HELPER"

// TestExecResponsibleForSelf runs this test binary as a child, as the agent
// runs a VM process, and checks that after the re-exec the child has its
// own pid and is responsible for itself.
func TestExecResponsibleForSelf(t *testing.T) {
	if os.Getenv(responsibilityHelperEnv) != "" {
		if err := execResponsibleForSelf(); err != nil {
			fmt.Printf("error: %v\n", err)
			return
		}
		responsible, err := ResponsiblePID(os.Getpid())
		fmt.Printf("pid=%d responsible=%d err=%v marker=%q\n", os.Getpid(), responsible, err,
			os.Getenv(responsibleForSelfEnv))
		return
	}
	//nolint:gosec // G702: this test binary itself
	cmd := exec.Command(os.Args[0], "-test.run=^TestExecResponsibleForSelf$", "-test.v")
	cmd.Env = append(os.Environ(), responsibilityHelperEnv+"=1")
	output, err := cmd.Output()
	if err != nil {
		t.Fatalf("helper: %v\n%s", err, output)
	}
	var pid int
	line := ""
	for _, l := range strings.Split(string(output), "\n") {
		if strings.HasPrefix(l, "pid=") || strings.HasPrefix(l, "error:") {
			line = l
		}
	}
	if _, err := fmt.Sscanf(line, "pid=%d", &pid); err != nil {
		t.Fatalf("helper said %q", line)
	}
	if pid != cmd.Process.Pid || !strings.Contains(line, fmt.Sprintf("responsible=%d ", pid)) ||
		!strings.Contains(line, `marker=""`) {
		t.Errorf("helper %d said %q; want its own pid, responsible for itself, the marker cleared", cmd.Process.Pid, line)
	}
}
