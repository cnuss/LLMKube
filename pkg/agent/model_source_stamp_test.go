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

package agent

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

// TestEnsureModel_SourceChangeWithTheSameFileNameDownloadsAgain: a Model
// whose source moves to another URL with the same file name, and no digest,
// gets the new file, not the one cached for the old source.
func TestEnsureModel_SourceChangeWithTheSameFileNameDownloadsAgain(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body := "weights-from-v1"
		if r.URL.Path == "/v2/model.gguf" {
			body = "weights-from-v2"
		}
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()
	e := hfTestExecutor(t, t.TempDir())
	first, err := e.ensureModel(t.Context(), srv.URL+"/v1/model.gguf", "m", nil, "")
	if err != nil {
		t.Fatal(err)
	}
	second, err := e.ensureModel(t.Context(), srv.URL+"/v2/model.gguf", "m", nil, "")
	if err != nil {
		t.Fatal(err)
	}
	if first != second {
		t.Fatalf("cache slots %q and %q differ; the test expects one slot", first, second)
	}
	if b, _ := os.ReadFile(second); string(b) != "weights-from-v2" {
		t.Errorf("model file = %q after the source moved to v2, want the v2 download", b)
	}
}

// TestEnsureModel_SlotWithoutSourceStampIsKept: a slot cached before source
// stamps existed is served as before, not downloaded again on the agent
// upgrade, and is stamped with the source that served it.
func TestEnsureModel_SlotWithoutSourceStampIsKept(t *testing.T) {
	requests := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		requests++
		_, _ = w.Write([]byte("new"))
	}))
	defer srv.Close()
	store := t.TempDir()
	source := srv.URL + "/v1/model.gguf"
	slot := modelCacheSlot(store, "m", source)
	if err := os.MkdirAll(filepath.Dir(slot), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(slot, []byte("cached"), 0o600); err != nil {
		t.Fatal(err)
	}
	path, err := hfTestExecutor(t, store).ensureModel(t.Context(), source, "m", nil, "")
	if err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(path); string(b) != "cached" || requests != 0 {
		t.Fatalf("model file = %q after %d requests, want the cached file and no download", b, requests)
	}
	if cachedForOtherSource(slot, source) || !cachedForOtherSource(slot, srv.URL+"/v2/model.gguf") {
		t.Fatalf("source stamp does not name %s", source)
	}
}
