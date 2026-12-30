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

package controller

import (
	"slices"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/pkg/fileset"
)

// StagingPlan is fileset.Plan.
type StagingPlan = fileset.Plan

// ResolveFileSet is fileset.Resolve.
func ResolveFileSet(
	files []string, mmproj string, repoFileList []string, destinations map[string]inferencev1alpha1.CacheDestPath,
) (*StagingPlan, error) {
	return fileset.Resolve(files, mmproj, repoFileList, destinations)
}

func stagedNameFor(model *inferencev1alpha1.Model, entry string) string {
	return fileset.StagedNameFor(model, entry)
}

func fileEntryPath(entry string) (string, error) {
	return fileset.EntryPath(entry)
}

func expandFilePattern(entry string, repoFileList []string) ([]string, error) {
	return fileset.ExpandPattern(entry, repoFileList)
}

func hasGlob(value string) bool {
	return fileset.HasGlob(value)
}

func stagedCachePath(modelDir string, repoRelative string) string {
	return fileset.CachePath(modelDir, repoRelative)
}

func planHasRenames(plan *StagingPlan) bool {
	return fileset.HasRenames(plan)
}

func validateRepoRelativePath(p string) error {
	return fileset.ValidateRepoRelativePath(p)
}

func containsString(values []string, needle string) bool {
	return slices.Contains(values, needle)
}
