//go:build llmkube_vm_embed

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
	"slices"
	"testing"

	"github.com/defilantech/llmkube/pkg/enginecontainer"
)

func TestEmbeddedAPIRPayloadIsThePinnedBuild(t *testing.T) {
	payload, err := EmbeddedAPIRPayload()
	if err != nil {
		t.Fatal(err)
	}
	want := LlamaCppBuild{Version: enginecontainer.LlamaCppBuild, Revision: enginecontainer.LlamaCppRevision}
	if payload.Build != want {
		t.Errorf("embedded build = %+v, want enginecontainer's %+v", payload.Build, want)
	}
	names := func(files []*EmbeddedFile) []string {
		out := make([]string, 0, len(files))
		for _, f := range files {
			out = append(out, f.name)
		}
		slices.Sort(out)
		return out
	}
	if got := names(payload.hostLibraries); !slices.Equal(got, []string{
		ggmlBaseLibraryFileName, ggmlMetalLibraryFileName, apirBackendLibraryFileName,
	}) {
		t.Errorf("host libraries = %q", got)
	}
	if got := names(payload.guestFiles); !slices.Equal(got, []string{apirGuestLibdrmFileName, apirGuestBackendFileName}) {
		t.Errorf("guest files = %q", got)
	}
}

func TestMissingEmbeddedPayload_EmbedBuildCarriesItAll(t *testing.T) {
	if err := MissingEmbeddedPayload(); err != nil {
		t.Fatalf("MissingEmbeddedPayload() = %v, want nil in the llmkube_vm_embed build", err)
	}
}
