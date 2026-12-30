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
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// pinnedRevision is a Hugging Face commit, as a source pins one.
const pinnedRevision = "0123456789abcdef0123456789abcdef01234567"

// hfRepoFiles serves the files of one Hugging Face repository at
// pinnedRevision, keyed by repo-relative path, and counts the GETs of each.
type hfRepoFiles struct {
	repo  string
	files map[string]string

	mu   sync.Mutex
	gets map[string]int
}

func (r *hfRepoFiles) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	prefix := "/" + r.repo + "/resolve/" + pinnedRevision + "/"
	name, ok := strings.CutPrefix(req.URL.Path, prefix)
	body, found := r.files[name]
	if !ok || !found {
		http.NotFound(w, req)
		return
	}
	w.Header().Set("Content-Length", strconv.Itoa(len(body)))
	if req.Method == http.MethodHead {
		return
	}
	r.mu.Lock()
	r.gets[name]++
	r.mu.Unlock()
	_, _ = w.Write([]byte(body))
}

func (r *hfRepoFiles) getsOf(name string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.gets[name]
}

// serveHFRepo serves files as repo on a local server that stands in for
// huggingface.co.
func serveHFRepo(t *testing.T, repo string, files map[string]string) *hfRepoFiles {
	t.Helper()
	r := &hfRepoFiles{repo: repo, files: files, gets: map[string]int{}}
	srv := httptest.NewServer(r)
	t.Cleanup(srv.Close)
	pinHFHost(t, srv.URL)
	return r
}

func digestOf(body string) inferencev1alpha1.SHA256Digest {
	sum := sha256.Sum256([]byte(body))
	return inferencev1alpha1.SHA256Digest(hex.EncodeToString(sum[:]))
}

// fileSetModel is a Model staging files of repo at pinnedRevision.
func fileSetModel(repo, format string, files []string) *inferencev1alpha1.Model {
	return &inferencev1alpha1.Model{
		ObjectMeta: metav1.ObjectMeta{Name: "m", Namespace: "default"},
		Spec: inferencev1alpha1.ModelSpec{
			Source:   "hf://" + repo + "@" + pinnedRevision,
			Format:   format,
			Files:    files,
			Hardware: &inferencev1alpha1.HardwareSpec{Accelerator: "metal"},
		},
	}
}

// stageFor stages model as an engine start does.
func stageFor(t *testing.T, store string, model *inferencev1alpha1.Model) (stagedModelFiles, error) {
	t.Helper()
	cfg := buildExecutorConfig(refusalISVC("svc"), model, executorBaseConfig{})
	return hfTestExecutor(t, store).ensureRecordedModel(t.Context(), cfg)
}

func readStaged(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	return string(b)
}

// TestStageModelFiles_GGUFShardSet: a split GGUF set stages every shard side
// by side, each checked against its spec.fileSha256 digest, and the engine is
// handed files[0], as the controller hands llama.cpp in-cluster.
func TestStageModelFiles_GGUFShardSet(t *testing.T) {
	files := map[string]string{
		"Q8_0/Qwen3-0.6B-Q8_0-00001-of-00002.gguf": "shard-one",
		"Q8_0/Qwen3-0.6B-Q8_0-00002-of-00002.gguf": "shard-two",
	}
	serveHFRepo(t, "Qwen/Qwen3-0.6B-GGUF", files)
	model := fileSetModel("Qwen/Qwen3-0.6B-GGUF", "gguf", []string{
		"Q8_0/Qwen3-0.6B-Q8_0-00001-of-00002.gguf", "Q8_0/Qwen3-0.6B-Q8_0-00002-of-00002.gguf",
	})
	model.Spec.FileSHA256 = map[string]inferencev1alpha1.SHA256Digest{}
	for name, body := range files {
		model.Spec.FileSHA256[name] = digestOf(body)
	}

	staged, err := stageFor(t, t.TempDir(), model)
	if err != nil {
		t.Fatalf("stage: %v", err)
	}
	for name, body := range files {
		if got := readStaged(t, filepath.Join(staged.Dir, filepath.FromSlash(name))); got != body {
			t.Errorf("%s = %q, want %q", name, got, body)
		}
	}
	want := filepath.Join(staged.Dir, "Q8_0", "Qwen3-0.6B-Q8_0-00001-of-00002.gguf")
	if staged.PrimaryPath != want {
		t.Errorf("PrimaryPath = %q, want %q", staged.PrimaryPath, want)
	}
	for _, directoryRuntime := range []bool{false, true} {
		if got := staged.ServedPath("gguf", directoryRuntime); got != want {
			t.Errorf("ServedPath(gguf, %v) = %q, want files[0] %q", directoryRuntime, got, want)
		}
	}
}

// TestStageModelFiles_NestedDirectorySet: a safetensors model whose files sit
// in subdirectories stages with its layout kept, and a runtime that loads a
// directory is handed the staged directory.
func TestStageModelFiles_NestedDirectorySet(t *testing.T) {
	files := map[string]string{ //nolint:gosec // G101: tokenizer file names, not credentials
		"config.json":                     `{"architectures":["Classifier"]}`,
		"model.safetensors":               "weights",
		"encoder/config.json":             `{"hidden_size":8}`,
		"tokenizer/tokenizer.json":        `{"version":"1.0"}`,
		"tokenizer/tokenizer_config.json": `{}`,
	}
	serveHFRepo(t, "example-org/classifier", files)
	model := fileSetModel("example-org/classifier", "safetensors", []string{
		"model.safetensors", "config.json", "encoder/config.json",
		"tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
	})
	model.Spec.FileSHA256 = map[string]inferencev1alpha1.SHA256Digest{
		"model.safetensors":        digestOf(files["model.safetensors"]),
		"tokenizer/tokenizer.json": digestOf(files["tokenizer/tokenizer.json"]),
	}

	store := t.TempDir()
	staged, err := stageFor(t, store, model)
	if err != nil {
		t.Fatalf("stage: %v", err)
	}
	if !strings.HasPrefix(staged.Dir, filepath.Join(store, "m")+string(filepath.Separator)) {
		t.Errorf("Dir = %q, want a directory under %s", staged.Dir, filepath.Join(store, "m"))
	}
	for name, body := range files {
		if got := readStaged(t, filepath.Join(staged.Dir, filepath.FromSlash(name))); got != body {
			t.Errorf("%s = %q, want %q", name, got, body)
		}
	}
	if got := staged.ServedPath("safetensors", true); got != staged.Dir {
		t.Errorf("ServedPath(safetensors, directory runtime) = %q, want the staged directory %q", got, staged.Dir)
	}
	if got := staged.ServedPath("safetensors", false); got != filepath.Join(staged.Dir, "model.safetensors") {
		t.Errorf("ServedPath(safetensors, file runtime) = %q, want files[0]", got)
	}
}

// TestStageModelFiles_FileDestinationRenames: a renamed entry stages under
// its destination, fetched from its repo path, with the digest its spec.files
// entry is keyed by.
func TestStageModelFiles_FileDestinationRenames(t *testing.T) {
	files := map[string]string{"weights/model.gguf": "renamed-weights"}
	serveHFRepo(t, "example-org/renamed", files)
	model := fileSetModel("example-org/renamed", "gguf", []string{"weights/model.gguf"})
	model.Spec.FileDestinations = map[string]inferencev1alpha1.CacheDestPath{"weights/model.gguf": "model.gguf"}
	model.Spec.FileSHA256 = map[string]inferencev1alpha1.SHA256Digest{"weights/model.gguf": digestOf("renamed-weights")}

	staged, err := stageFor(t, t.TempDir(), model)
	if err != nil {
		t.Fatalf("stage: %v", err)
	}
	if staged.PrimaryPath != filepath.Join(staged.Dir, "model.gguf") ||
		readStaged(t, staged.PrimaryPath) != "renamed-weights" {
		t.Errorf("PrimaryPath = %q, want the renamed file with the repo file's bytes", staged.PrimaryPath)
	}
}

// TestStageModelFiles_DigestMismatchIsRefused: a file whose bytes do not
// match its digest is refused, not staged.
func TestStageModelFiles_DigestMismatchIsRefused(t *testing.T) {
	serveHFRepo(t, "example-org/classifier", map[string]string{"model.safetensors": "tampered", "config.json": "{}"})
	model := fileSetModel("example-org/classifier", "safetensors", []string{"model.safetensors", "config.json"})
	model.Spec.FileSHA256 = map[string]inferencev1alpha1.SHA256Digest{"model.safetensors": digestOf("weights")}

	_, err := stageFor(t, t.TempDir(), model)
	var mismatch *ModelDigestMismatchError
	if !errors.As(err, &mismatch) {
		t.Fatalf("stage = %v, want a ModelDigestMismatchError", err)
	}
}

// TestStageModelFiles_StagedFilesAreKept: staging again downloads nothing
// while every file is staged from the same URL.
func TestStageModelFiles_StagedFilesAreKept(t *testing.T) {
	files := map[string]string{"model.safetensors": "weights", "config.json": "{}"}
	repo := serveHFRepo(t, "example-org/classifier", files)
	model := fileSetModel("example-org/classifier", "safetensors", []string{"model.safetensors", "config.json"})
	model.Spec.FileSHA256 = map[string]inferencev1alpha1.SHA256Digest{"model.safetensors": digestOf("weights")}

	store := t.TempDir()
	for range 2 {
		if _, err := stageFor(t, store, model); err != nil {
			t.Fatalf("stage: %v", err)
		}
	}
	for name := range files {
		if n := repo.getsOf(name); n != 1 {
			t.Errorf("%s downloaded %d times, want once", name, n)
		}
	}
}

// TestStageModelFiles_RevisionBumpStagesAgain: a source pinned at another
// revision stages into another directory, so the old revision's files are not
// served for it.
func TestStageModelFiles_RevisionBumpStagesAgain(t *testing.T) {
	serveHFRepo(t, "example-org/classifier", map[string]string{"model.safetensors": "weights"})
	model := fileSetModel("example-org/classifier", "safetensors", []string{"model.safetensors"})
	store := t.TempDir()
	first, err := stageFor(t, store, model)
	if err != nil {
		t.Fatalf("stage: %v", err)
	}
	bumped := model.DeepCopy()
	bumped.Spec.Source = "hf://example-org/classifier@main"
	if first.Dir == stagedModelDir(store, "m", modelFileSetFor(bumped).StagingKey) {
		t.Fatalf("revisions %s and main stage into one directory %s", pinnedRevision, first.Dir)
	}
}

// TestStageModelFiles_UnservableSetsAreRefused: a glob, which needs a
// repository listing, and a source the agent cannot fetch files from are
// refused with a reason, before any download.
func TestStageModelFiles_UnservableSetsAreRefused(t *testing.T) {
	glob := fileSetModel("example-org/classifier", "gguf", []string{"*.gguf"})
	local := fileSetModel("example-org/classifier", "gguf", []string{"model.gguf"})
	local.Spec.Source = "/Users/shared/models/classifier"
	oci := fileSetModel("example-org/classifier", "gguf", []string{"model.gguf"})
	oci.Spec.Source = "oci://registry.example/models/classifier:1"
	for name, model := range map[string]*inferencev1alpha1.Model{"glob": glob, "local": local, "oci": oci} {
		t.Run(name, func(t *testing.T) {
			_, err := stageFor(t, t.TempDir(), model)
			var refused *ModelFileSetNotServableError
			if !errors.As(err, &refused) {
				t.Fatalf("stage = %v, want a ModelFileSetNotServableError", err)
			}
		})
	}
}

// TestStageModelFiles_MmprojReachesLlamaServer: spec.mmproj stages beside the
// weights and is passed as --mmproj, unless extraArgs names one.
func TestStageModelFiles_MmprojReachesLlamaServer(t *testing.T) {
	serveHFRepo(t, "example-org/vision", map[string]string{"model.gguf": "weights", "mmproj-F16.gguf": "projector"})
	model := fileSetModel("example-org/vision", "gguf", []string{"model.gguf"})
	model.Spec.Mmproj = "mmproj-F16.gguf"
	staged, err := stageFor(t, t.TempDir(), model)
	if err != nil {
		t.Fatalf("stage: %v", err)
	}
	if staged.MmprojPath != filepath.Join(staged.Dir, "mmproj-F16.gguf") ||
		readStaged(t, staged.MmprojPath) != "projector" {
		t.Fatalf("MmprojPath = %q, want the staged projector", staged.MmprojPath)
	}
	args := buildLlamaServerArgs(staged.PrimaryPath, 8080, ExecutorConfig{MmprojPath: staged.MmprojPath})
	if i := slices.Index(args, "--mmproj"); i < 0 || args[i+1] != staged.MmprojPath {
		t.Errorf("args = %v, want --mmproj %s", args, staged.MmprojPath)
	}
	args = buildLlamaServerArgs(staged.PrimaryPath, 8080,
		ExecutorConfig{MmprojPath: staged.MmprojPath, ExtraArgs: []string{"--mmproj", "/elsewhere.gguf"}})
	if n := strings.Count(strings.Join(args, " "), "--mmproj"); n != 1 {
		t.Errorf("args = %v, want only the extraArgs --mmproj", args)
	}
}

// TestProbeFileSetSize: the pre-flight size of a file set is the sum of its
// files' sizes, and of the staged files once all of them are on this host.
func TestProbeFileSetSize(t *testing.T) {
	files := map[string]string{"model.safetensors": "0123456789", "tokenizer/tokenizer.json": "{}"}
	serveHFRepo(t, "example-org/classifier", files)
	model := fileSetModel("example-org/classifier", "safetensors",
		[]string{"model.safetensors", "tokenizer/tokenizer.json"})
	store := t.TempDir()
	a := NewMetalAgent(MetalAgentConfig{
		K8sClient:            fake.NewClientBuilder().WithScheme(newTestScheme()).Build(),
		Namespace:            "default",
		AllowedDownloadHosts: []string{"127.0.0.1"},
		ModelStorePath:       store,
	})
	size, probed, err := a.probeRemoteModelSize(context.Background(), model)
	if err != nil || !probed || size != 12 {
		t.Fatalf("probe = %d, %v, %v; want the 12 bytes of both files", size, probed, err)
	}
	if _, _, ok := stagedFileSetSize(store, model); ok {
		t.Fatal("stagedFileSetSize reported a set nothing staged yet")
	}
	if _, err := stageFor(t, store, model); err != nil {
		t.Fatalf("stage: %v", err)
	}
	staged, size, ok := stagedFileSetSize(store, model)
	if !ok || size != 12 || staged.PrimaryPath != filepath.Join(staged.Dir, "model.safetensors") {
		t.Fatalf("stagedFileSetSize = %+v, %d, %v; want the staged primary and 12 bytes", staged, size, ok)
	}
}

// TestCheckModelFileSet_RefusesBeforeAdmission: a llama-server start of a
// file set the agent cannot stage is refused with RuntimeCannotServeSource.
func TestCheckModelFileSet_RefusesBeforeAdmission(t *testing.T) {
	model := refusalModel()
	model.Spec.Files = []string{"*.gguf"}
	isvc := refusalISVC("svc")
	a, ex, _ := refusalFixture(t, MetalAgentConfig{}, isvc, model)
	_ = a.ensureProcess(context.Background(), isvc)
	if ex.starts != 0 {
		t.Fatalf("starts = %d, want the start refused", ex.starts)
	}
	got := &inferencev1alpha1.InferenceService{}
	key := types.NamespacedName{Namespace: "default", Name: "svc"}
	if err := a.config.K8sClient.Get(context.Background(), key, got); err != nil {
		t.Fatal(err)
	}
	if got.Status.SchedulingStatus != EventReasonRuntimeCannotServeSource {
		t.Errorf("schedulingStatus = %q, want %s", got.Status.SchedulingStatus, EventReasonRuntimeCannotServeSource)
	}
}

// TestDigestMemo_FileSHA256EditRetries: a recorded digest refusal is dropped
// once spec.fileSha256 changes, so the corrected Model downloads again.
func TestDigestMemo_FileSHA256EditRetries(t *testing.T) {
	memo := newDigestMismatchMemo()
	key := types.NamespacedName{Namespace: "default", Name: "m"}
	model := fileSetModel("example-org/classifier", "safetensors", []string{"model.safetensors"})
	model.Spec.FileSHA256 = map[string]inferencev1alpha1.SHA256Digest{"model.safetensors": digestOf("a")}
	memo.record(key, model.Spec.Source, modelWeightsDigest(model), errors.New("mismatch"))
	if memo.check(key, model.Spec.Source, modelWeightsDigest(model)) == nil {
		t.Fatal("the unchanged Model is not refused")
	}
	model.Spec.FileSHA256["model.safetensors"] = digestOf("b")
	if err := memo.check(key, model.Spec.Source, modelWeightsDigest(model)); err != nil {
		t.Fatalf("check after the fileSha256 edit = %v, want nil", err)
	}
}

// TestStageModelFiles_ExplicitFileURL: a spec.files entry that is a URL is
// fetched from that URL and staged under the name it derives.
func TestStageModelFiles_ExplicitFileURL(t *testing.T) {
	serveHFRepo(t, "example-org/vision", map[string]string{"model.gguf": "weights"})
	mirror := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/projectors/mmproj-F16.gguf" {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write([]byte("projector"))
	}))
	t.Cleanup(mirror.Close)
	model := fileSetModel("example-org/vision", "gguf", []string{"model.gguf", mirror.URL + "/projectors/mmproj-F16.gguf"})
	staged, err := stageFor(t, t.TempDir(), model)
	if err != nil {
		t.Fatalf("stage: %v", err)
	}
	if got := readStaged(t, filepath.Join(staged.Dir, "mmproj-F16.gguf")); got != "projector" {
		t.Errorf("mmproj-F16.gguf = %q, want the bytes from the explicit URL", got)
	}
}
