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
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	v1 "github.com/google/go-containerregistry/pkg/v1"

	"github.com/defilantech/llmkube/internal/vz/guestrun"
)

// TestWriteRunSpec_ModelPathsWithTheGuestBackend: an upstream image given the
// guest backend runs the engine with the agent's --model and --mmproj guest
// paths, the backend's environment, and the model share at /models.
func TestWriteRunSpec_ModelPathsWithTheGuestBackend(t *testing.T) {
	staged := t.TempDir()
	opts := &Options{
		StateDir: t.TempDir(),
		Image:    "ghcr.io/ggml-org/llama.cpp:server",
		Shares:   []ReadOnlyShare{{HostPath: staged, GuestPath: "/models"}},
		EngineArgs: []string{
			"--model", "/models/Q8_0/model-00001-of-00002.gguf", "--mmproj", "/models/mmproj-F16.gguf",
		},
		Env: []string{"HF_HUB_OFFLINE=1"},
	}
	image := &engineImage{
		Config:    v1.Config{Entrypoint: []string{"/app/llama-server"}, Env: []string{"PATH=/bin"}},
		Additions: guestAdditions{Env: apirGuestEnv()},
	}
	shares, err := writeRunSpec(opts, image)
	if err != nil {
		t.Fatalf("writeRunSpec: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(opts.StateDir, "run", guestrun.SpecFileName))
	if err != nil {
		t.Fatal(err)
	}
	var spec guestrun.Spec
	if err := json.Unmarshal(raw, &spec); err != nil {
		t.Fatal(err)
	}
	wantArgv := append([]string{"/app/llama-server"}, opts.EngineArgs...)
	if !slices.Equal(spec.Argv, wantArgv) {
		t.Errorf("argv = %q, want %q", spec.Argv, wantArgv)
	}
	for _, entry := range append(apirGuestEnv(), "HF_HUB_OFFLINE=1") {
		if !slices.Contains(spec.Env, entry) {
			t.Errorf("env = %q, want %s", spec.Env, entry)
		}
	}
	if len(spec.Shares) != 1 || spec.Shares[0].GuestPath != "/models" ||
		len(shares) != 2 || shares[1].HostPath != staged {
		t.Errorf("shares = %+v (host %+v), want the staged directory at /models", spec.Shares, shares)
	}
}
