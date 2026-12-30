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
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// reuseFixture is a store holding the Model's old single-file cache slot,
// stamped with the digest of slotBytes, and a Model that now stages the same
// file as a pinned spec.files set from a stand-in for huggingface.co.
func reuseFixture(t *testing.T, slotBytes, stampedFor string) (string, string, *hfRepoFiles, *inferencev1alpha1.Model) {
	t.Helper()
	store := t.TempDir()
	slot := filepath.Join(store, "m", "Qwen3-0.6B-Q8_0.gguf")
	if err := os.MkdirAll(filepath.Dir(slot), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(slot, []byte(slotBytes), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := writeSHA256Stamp(slot, string(digestOf(stampedFor))); err != nil {
		t.Fatal(err)
	}
	repo := serveHFRepo(t, "Qwen/Qwen3-0.6B-GGUF", map[string]string{"Q8_0/Qwen3-0.6B-Q8_0.gguf": "weights"})
	model := fileSetModel("Qwen/Qwen3-0.6B-GGUF", "gguf", []string{"Q8_0/Qwen3-0.6B-Q8_0.gguf"})
	model.Spec.FileSHA256 = map[string]inferencev1alpha1.SHA256Digest{"Q8_0/Qwen3-0.6B-Q8_0.gguf": digestOf("weights")}
	return store, slot, repo, model
}

// TestStageModelFiles_PlacesTheStampedSlotInsteadOfDownloading: a pinned
// staged file the Model's old cache slot already holds, by its stamp, is
// placed from it (a clone on macOS) and verified, not downloaded.
func TestStageModelFiles_PlacesTheStampedSlotInsteadOfDownloading(t *testing.T) {
	store, slot, repo, model := reuseFixture(t, "weights", "weights")
	staged, err := stageFor(t, store, model)
	if err != nil {
		t.Fatalf("stage: %v", err)
	}
	if n := repo.getsOf("Q8_0/Qwen3-0.6B-Q8_0.gguf"); n != 0 {
		t.Errorf("downloaded %d times, want the slot's file placed", n)
	}
	if readStaged(t, staged.PrimaryPath) != "weights" || readSHA256Stamp(staged.PrimaryPath) == "" {
		t.Errorf("staged file = %q, stamp %q; want the verified bytes", readStaged(t, staged.PrimaryPath),
			readSHA256Stamp(staged.PrimaryPath))
	}
	if readStaged(t, slot) != "weights" {
		t.Error("placing the file changed the old slot")
	}
}

// TestStageModelFiles_HardLinksWithoutAClone: with no copy-on-write clone,
// the file is hard-linked on the same filesystem.
func TestStageModelFiles_HardLinksWithoutAClone(t *testing.T) {
	orig := cloneModelFile
	cloneModelFile = func(_, _ string) error { return errors.New("no clone") }
	t.Cleanup(func() { cloneModelFile = orig })
	store, slot, repo, model := reuseFixture(t, "weights", "weights")
	staged, err := stageFor(t, store, model)
	if err != nil {
		t.Fatalf("stage: %v", err)
	}
	slotInfo, _ := os.Stat(slot)
	stagedInfo, _ := os.Stat(staged.PrimaryPath)
	if repo.getsOf("Q8_0/Qwen3-0.6B-Q8_0.gguf") != 0 || !os.SameFile(slotInfo, stagedInfo) {
		t.Errorf("staged file is not a hard link of the slot (downloads %d)", repo.getsOf("Q8_0/Qwen3-0.6B-Q8_0.gguf"))
	}
}

// TestStageModelFiles_StampMismatchDownloads: a file whose stamp records the
// pinned digest but whose bytes differ is not used: the staged file is
// downloaded, and the old slot is left as it is.
func TestStageModelFiles_StampMismatchDownloads(t *testing.T) {
	store, slot, repo, model := reuseFixture(t, "stale!!", "weights")
	staged, err := stageFor(t, store, model)
	if err != nil {
		t.Fatalf("stage: %v", err)
	}
	if repo.getsOf("Q8_0/Qwen3-0.6B-Q8_0.gguf") != 1 || readStaged(t, staged.PrimaryPath) != "weights" {
		t.Errorf("staged file = %q after %d downloads, want the downloaded bytes", readStaged(t, staged.PrimaryPath),
			repo.getsOf("Q8_0/Qwen3-0.6B-Q8_0.gguf"))
	}
	if readStaged(t, slot) != "stale!!" {
		t.Error("the mismatch changed the old slot")
	}
}

// TestEnsureModel_PlacesAStampedFileOfTheSameModel: a single-file Model with
// spec.sha256 whose source moved to another file name is placed from the file
// its old slot holds.
func TestEnsureModel_PlacesAStampedFileOfTheSameModel(t *testing.T) {
	var gets atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		gets.Add(1)
		_, _ = w.Write([]byte("weights"))
	}))
	defer srv.Close()
	store := t.TempDir()
	old := filepath.Join(store, "m", "old.gguf")
	if err := os.MkdirAll(filepath.Dir(old), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(old, []byte("weights"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := writeSHA256Stamp(old, string(digestOf("weights"))); err != nil {
		t.Fatal(err)
	}
	path, err := hfTestExecutor(t, store).ensureModel(t.Context(), srv.URL+"/new.gguf", "m", nil,
		string(digestOf("weights")))
	if err != nil {
		t.Fatal(err)
	}
	if gets.Load() != 0 || readStaged(t, path) != "weights" {
		t.Errorf("model file = %q after %d downloads, want the stamped file placed", readStaged(t, path), gets.Load())
	}
}
