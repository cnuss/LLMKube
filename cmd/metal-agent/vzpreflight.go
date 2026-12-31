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
	"fmt"
	"io"

	"github.com/defilantech/llmkube/internal/vz"
	"github.com/defilantech/llmkube/pkg/metaljoin"
)

// runVZPreflightCommand runs the vz preflight with probes, writes each failed
// check to stderr, and returns 1 when one failed and 2 for any argument.
func runVZPreflightCommand(args []string, probes vz.PreflightProbes, stdout, stderr io.Writer) int {
	if len(args) > 0 {
		_, _ = fmt.Fprintf(stderr, "llmkube-metal-agent %s takes no arguments: it checks that this Mac and this "+
			"binary can run spec.executor vz\n", metaljoin.VZPreflightCommand)
		return 2
	}
	failures := vz.PreflightFailures(probes)
	for _, failure := range failures {
		_, _ = fmt.Fprintln(stderr, failure)
	}
	if len(failures) > 0 {
		return 1
	}
	_, _ = fmt.Fprintln(stdout, "vz preflight passed")
	return 0
}
