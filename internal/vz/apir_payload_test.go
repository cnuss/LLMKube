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
	"bytes"
	"compress/gzip"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const testLlamaCppRevision = "8e5a58df87ab59dfceb5b961ae26691e39f30c24"

func testEmbeddedFile(t *testing.T, name, contents string) *EmbeddedFile {
	t.Helper()
	var buf bytes.Buffer
	w := gzip.NewWriter(&buf)
	if _, err := w.Write([]byte(contents)); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	f, err := NewEmbeddedFile(name, 0o500, buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	return f
}

func testAPIRPayload(t *testing.T, metalContents string) *APIRPayload {
	t.Helper()
	p, err := NewAPIRPayload([]byte(`{"version":"b11854","revision":"`+testLlamaCppRevision+`"}`),
		[]*EmbeddedFile{
			testEmbeddedFile(t, ggmlBaseLibraryFileName, "base"),
			testEmbeddedFile(t, ggmlMetalLibraryFileName, metalContents),
			testEmbeddedFile(t, apirBackendLibraryFileName, "backend"),
		},
		[]*EmbeddedFile{
			testEmbeddedFile(t, apirGuestBackendFileName, "guest backend"),
			testEmbeddedFile(t, apirGuestLibdrmFileName, "libdrm"),
		})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestNewAPIRPayloadNeedsVersionAndRevision(t *testing.T) {
	for _, record := range []string{`{}`, `{"version":"b1"}`, `{"revision":"abc"}`, `not json`} {
		if _, err := NewAPIRPayload([]byte(record), nil, nil); err == nil {
			t.Errorf("NewAPIRPayload(%s) succeeded", record)
		}
	}
}

func TestUsesAPIR(t *testing.T) {
	p := testAPIRPayload(t, "metal")
	upstream := func(revision string) map[string]string {
		return map[string]string{
			ociImageSourceLabel: llamaCppImageSource, ociImageRevisionLabel: revision, ociImageVersionLabel: "b9999",
		}
	}
	if uses, err := p.UsesAPIR("ghcr.io/ggml-org/llama.cpp:server-b11854", upstream(testLlamaCppRevision)); !uses ||
		err != nil {
		t.Errorf("an upstream image at the pair's revision = %t, %v; want the guest backend", uses, err)
	}
	uses, err := p.UsesAPIR("ghcr.io/ggml-org/llama.cpp:server-b9999", upstream("0123"))
	if uses || err == nil || !strings.Contains(err.Error(), "llama.cpp b9999") ||
		!strings.Contains(err.Error(), "ghcr.io/ggml-org/llama.cpp:server-b11854") {
		t.Errorf("an upstream image at another revision = %t, %v; want a refusal naming both builds", uses, err)
	}
	if uses, err := p.UsesAPIR("ghcr.io/defilantech/llmkube-llama-mtlv:b1b770d", nil); uses || err != nil {
		t.Errorf("an image without llama.cpp's source label = %t, %v; want its own GPU backend", uses, err)
	}
	gitSource := upstream(testLlamaCppRevision)
	gitSource[ociImageSourceLabel] = llamaCppImageSource + ".git"
	if uses, err := p.UsesAPIR("r", gitSource); !uses || err != nil {
		t.Errorf("a .git source label = %t, %v; want the guest backend", uses, err)
	}
}

func TestEnsureHostLibrariesKeepsTheirNames(t *testing.T) {
	dir := t.TempDir()
	p := testAPIRPayload(t, "metal")
	libraryDir, err := p.EnsureHostLibraries(dir)
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Dir(libraryDir) != dir || !strings.HasPrefix(filepath.Base(libraryDir), "llmkube-vm-apir-b11854-") {
		t.Errorf("library dir = %s, want %s/llmkube-vm-apir-b11854-<digest>", libraryDir, dir)
	}
	for name, want := range map[string]string{
		ggmlBaseLibraryFileName: "base", ggmlMetalLibraryFileName: "metal", apirBackendLibraryFileName: "backend",
	} {
		if got, err := os.ReadFile(filepath.Join(libraryDir, name)); err != nil || string(got) != want {
			t.Errorf("%s = %q, %v; want %q under its own name, which @loader_path finds", name, got, err, want)
		}
	}
	tampered := filepath.Join(libraryDir, ggmlMetalLibraryFileName)
	if err := os.Chmod(tampered, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(tampered, []byte("tampered"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := p.EnsureHostLibraries(dir); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(tampered); string(got) != "metal" {
		t.Errorf("a tampered library was not re-extracted: %q", got)
	}

	other := testAPIRPayload(t, "metal v2")
	if other.HostLibraryDirName() == p.HostLibraryDirName() {
		t.Error("libraries with other contents share a directory")
	}
	otherDir, err := other.EnsureHostLibraries(dir)
	if err != nil {
		t.Fatal(err)
	}
	unrelated := filepath.Join(dir, "llmkube-vm-kernel-abc")
	if err := os.WriteFile(unrelated, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if errs := RemoveStaleAPIRHostLibraries(dir, other); len(errs) != 0 {
		t.Fatal(errs)
	}
	if _, err := os.Stat(libraryDir); !os.IsNotExist(err) {
		t.Errorf("the stale library dir survived: %v", err)
	}
	for _, kept := range []string{otherDir, unrelated} {
		if _, err := os.Stat(kept); err != nil {
			t.Errorf("%s was removed: %v", kept, err)
		}
	}
}

func TestIsUpstreamLlamaCppImage(t *testing.T) {
	upstreamLabels := map[string]string{ociImageSourceLabel: llamaCppImageSource}
	for _, c := range []struct {
		reference   string
		labels      map[string]string
		configKnown bool
		want        bool
	}{
		{"ghcr.io/ggml-org/llama.cpp:server-b11854", nil, false, true},
		{"ghcr.io/ggml-org/llama.cpp:server-b11854@sha256:20c4", nil, false, true},
		{"ghcr.io/ggml-org/llama.cpp@sha256:20c4", nil, false, true},
		{"ghcr.io/defilantech/llmkube-llama-mtlv:b1b770d", nil, false, false},
		{"registry.example:5000/llama.cpp:server", nil, false, false},
		{"registry.example:5000/llama.cpp:server", upstreamLabels, true, true},
		{"ghcr.io/ggml-org/llama.cpp:server-b11854", nil, true, false},
	} {
		if got := IsUpstreamLlamaCppImage(c.reference, c.labels, c.configKnown); got != c.want {
			t.Errorf("IsUpstreamLlamaCppImage(%q, %v, %t) = %t, want %t", c.reference, c.labels, c.configKnown,
				got, c.want)
		}
	}
}

func TestLastResolvedImage(t *testing.T) {
	store := t.TempDir()
	if _, ok := LastResolvedImage(store, "r:1"); ok {
		t.Fatal("an unresolved reference has a record")
	}
	want := ResolvedImage{Digest: "sha256:aa", InitramfsBytes: 818500 << 10}
	if err := RecordResolvedImage(store, "r:1", want); err != nil {
		t.Fatal(err)
	}
	if got, ok := LastResolvedImage(store, "r:1"); !ok || got.Digest != want.Digest ||
		got.InitramfsBytes != want.InitramfsBytes {
		t.Errorf("record = %+v, %t; want %+v", got, ok, want)
	}
}
