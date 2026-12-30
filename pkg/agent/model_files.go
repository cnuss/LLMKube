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
	"fmt"
	"os"
	"path/filepath"
	"strings"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/internal/safehttp"
	"github.com/defilantech/llmkube/pkg/cachekey"
	"github.com/defilantech/llmkube/pkg/fileset"
	"github.com/defilantech/llmkube/pkg/hfsource"
)

// ModelFileSet is a Model's multi-file staging: spec.files, spec.mmproj,
// spec.fileSha256 keyed by staged name, and spec.fileDestinations.
type ModelFileSet struct {
	Files               []string
	Mmproj              string
	DigestsByStagedName map[string]inferencev1alpha1.SHA256Digest
	FileDestinations    map[string]inferencev1alpha1.CacheDestPath
	// StagingKey names the staged directory: cachekey.ModelSourceKey, the key
	// the controller stages the same Model under in-cluster.
	StagingKey string
}

// modelFileSetFor returns the file set of model, or nil when it sets neither
// spec.files nor spec.mmproj.
func modelFileSetFor(model *inferencev1alpha1.Model) *ModelFileSet {
	if len(model.Spec.Files) == 0 && model.Spec.Mmproj == "" {
		return nil
	}
	return &ModelFileSet{
		Files:               model.Spec.Files,
		Mmproj:              model.Spec.Mmproj,
		DigestsByStagedName: fileset.DigestsByStagedName(model),
		FileDestinations:    model.Spec.FileDestinations,
		StagingKey:          cachekey.ModelSourceKey(model),
	}
}

// stagedModelFiles is where a Model's weights are on this host. A file set
// keeps its repository layout under Dir, subdirectories included; a single
// file has no Dir.
type stagedModelFiles struct {
	// Dir is the staged directory of a file set, "" for a single file.
	Dir string
	// PrimaryPath is the staged spec.files[0], or the single file.
	PrimaryPath string
	// MmprojPath is the staged spec.mmproj, "" without one.
	MmprojPath string
}

// ServedPath is the model path a runtime is handed, the rule the controller
// applies in-cluster: Dir for a runtime that loads a directory when the format
// is not gguf, else PrimaryPath.
func (s stagedModelFiles) ServedPath(format string, directoryRuntime bool) string {
	return fileset.ServedPath(s.Dir, s.PrimaryPath, format, directoryRuntime)
}

// stagedModelDir is where the file set of the Model named modelName stages:
// <store>/<model>/<staging key>.
func stagedModelDir(modelStorePath, modelName, stagingKey string) string {
	return filepath.Join(modelStorePath, modelName, stagingKey)
}

// ModelFileSetNotServableError reports a file set the agent cannot stage: a
// source it cannot fetch files from, a glob, or a plan fileset.Resolve
// refuses. It is refused with EventReasonRuntimeCannotServeSource.
type ModelFileSetNotServableError struct {
	Model  string
	Reason string
}

func (e *ModelFileSetNotServableError) Error() string {
	return fmt.Sprintf("Model %s: the host agent cannot stage its spec.files: %s", e.Model, e.Reason)
}

// resolveModelFileSet resolves set into its staging plan and the base URL each
// file is fetched against: the resolve URL at the pinned revision for a Hugging
// Face repo, the source itself for an http(s) or s3:// base.
func resolveModelFileSet(modelName, source string, set *ModelFileSet) (*fileset.Plan, string, error) {
	notServable := func(reason string) error {
		return &ModelFileSetNotServableError{Model: modelName, Reason: reason}
	}
	base := source
	switch {
	case hfsource.HasSchemeFold(source, "hf://") || hfsource.IsHuggingFaceURL(source):
		base = hfNormalize(source)
	case strings.HasPrefix(source, "https://") || strings.HasPrefix(source, "http://") || isS3Source(source):
	default:
		return nil, "", notServable(fmt.Sprintf(
			"spec.source %q is not a Hugging Face repository, http(s) base or s3:// prefix", source))
	}
	for _, entry := range set.Files {
		if fileset.HasGlob(entry) {
			return nil, "", notServable(fmt.Sprintf("spec.files entry %q is a glob; list the files", entry))
		}
	}
	plan, err := fileset.Resolve(set.Files, set.Mmproj, nil, set.FileDestinations)
	if err != nil {
		return nil, "", notServable(err.Error())
	}
	for _, name := range plan.Files {
		if !filepath.IsLocal(filepath.FromSlash(name)) {
			return nil, "", notServable(fmt.Sprintf("staged path %q leaves the staged directory", name))
		}
	}
	return plan, base, nil
}

// stageModelFiles downloads every file of config's file set into its staged
// directory, keeping the repository layout, and verifies each file that
// spec.fileSha256 pins. A file already staged from the same URL, and matching
// its digest when pinned, is not downloaded again.
func (e *MetalExecutor) stageModelFiles(ctx context.Context, config ExecutorConfig) (stagedModelFiles, error) {
	set := config.ModelFileSet
	plan, base, err := resolveModelFileSet(config.ModelName, config.ModelSource, set)
	if err != nil {
		return stagedModelFiles{}, err
	}
	dir := stagedModelDir(e.modelStorePath, config.ModelName, set.StagingKey)
	for _, name := range plan.Files {
		localPath := filepath.Join(dir, filepath.FromSlash(name))
		digest := string(set.DigestsByStagedName[name])
		if err := e.ensureDownloadedFile(ctx, plan.FetchURL(name, base), localPath, config.SourceSecret, digest); err != nil {
			return stagedModelFiles{}, fmt.Errorf("stage %s: %w", name, err)
		}
	}
	staged := stagedModelFiles{Dir: dir, PrimaryPath: filepath.Join(dir, filepath.FromSlash(plan.Primary))}
	if plan.MmprojDest != "" {
		staged.MmprojPath = filepath.Join(dir, filepath.FromSlash(plan.MmprojDest))
	}
	return staged, nil
}

// probeFileSetSize sums the remote sizes of every file model's file set
// stages, each probed the way probeRemoteModelSize probes a single source.
func (a *MetalAgent) probeFileSetSize(ctx context.Context, model *inferencev1alpha1.Model) (uint64, error) {
	plan, base, err := resolveModelFileSet(model.Name, model.Spec.Source, modelFileSetFor(model))
	if err != nil {
		return 0, err
	}
	probeClient := safehttp.NewClient(a.downloadAllow, 0, downloadHostsFlag)
	defer probeClient.CloseIdleConnections()
	var total uint64
	for _, name := range plan.Files {
		fileURL := plan.FetchURL(name, base)
		var size uint64
		if isS3Source(fileURL) {
			size, err = a.s3FileSize(ctx, model, fileURL)
		} else {
			size, err = remoteModelSize(ctx, probeClient, fileURL)
		}
		if err != nil {
			return 0, fmt.Errorf("%s: %w", name, err)
		}
		total += size
	}
	return total, nil
}

// stagedFileSetSize sums the sizes of model's staged files. ok is false for a
// Model without a file set, or while any of its files is not staged yet: a
// partly staged directory would undercount the model.
func stagedFileSetSize(modelStorePath string, model *inferencev1alpha1.Model) (stagedModelFiles, uint64, bool) {
	set := modelFileSetFor(model)
	if set == nil {
		return stagedModelFiles{}, 0, false
	}
	plan, _, err := resolveModelFileSet(model.Name, model.Spec.Source, set)
	if err != nil {
		return stagedModelFiles{}, 0, false
	}
	dir := stagedModelDir(modelStorePath, model.Name, set.StagingKey)
	var total uint64
	for _, name := range plan.Files {
		info, err := os.Lstat(filepath.Join(dir, filepath.FromSlash(name)))
		if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
			return stagedModelFiles{}, 0, false
		}
		total += uint64(info.Size()) //nolint:gosec // G115: os.FileInfo.Size is non-negative by contract
	}
	return stagedModelFiles{Dir: dir, PrimaryPath: filepath.Join(dir, filepath.FromSlash(plan.Primary))}, total, true
}

// checkModelFileSet refuses, before memory admission, a llama-server start
// whose Model's file set the agent cannot stage. A MetalRuntime start stages
// in StartProcess, and handleStartProcessError refuses the same error there.
func (a *MetalAgent) checkModelFileSet(
	ctx context.Context, isvc *inferencev1alpha1.InferenceService, model *inferencev1alpha1.Model, runtime string,
) error {
	set := modelFileSetFor(model)
	if set == nil || (runtime != runtimeLlamaServer && runtime != runtimeLlamaCPP) {
		return nil
	}
	if _, _, err := resolveModelFileSet(model.Name, model.Spec.Source, set); err != nil {
		return a.refuseStart(ctx, isvc, EventReasonRuntimeCannotServeSource, err.Error())
	}
	return nil
}
