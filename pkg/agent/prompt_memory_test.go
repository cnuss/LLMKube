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
	"math"
	"slices"
	"testing"

	"k8s.io/utils/ptr"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// settingsIn looks settings up in extraArgs alone.
func settingsIn(extraArgs ...string) serviceSettingLookup {
	return func(flags []string, _ string) (string, bool) { return llamaArgValue(extraArgs, flags...) }
}

func TestPlanPromptMemory(t *testing.T) {
	const mib = uint64(1 << 20)
	for name, tc := range map[string]struct {
		budget, slots, checkpointBytes uint64
		serviceSetting                 serviceSettingLookup
		unsizedCheckpointsOff          bool
		want                           promptMemoryLimits
	}{
		"dense model": {1024 * mib, 4, 0, settingsIn(), false,
			promptMemoryLimits{CacheRAMMiBArg: "1024", LimitBytes: 1024 * mib}},
		"dense model in a guest": {1024 * mib, 4, 0, settingsIn(), true,
			promptMemoryLimits{CtxCheckpointsArg: "0", CacheRAMMiBArg: "1024", LimitBytes: 1024 * mib}},
		// Half of 1 GiB holds 2 checkpoints of 50 MiB for each of 4 slots.
		"hybrid model": {1024 * mib, 4, 50 * mib, settingsIn(), false,
			promptMemoryLimits{CtxCheckpointsArg: "2", CacheRAMMiBArg: "624", LimitBytes: 1024 * mib}},
		"checkpoints capped at the default": {64 * 1024 * mib, 1, mib, settingsIn(), false,
			promptMemoryLimits{CtxCheckpointsArg: "32", CacheRAMMiBArg: "65504", LimitBytes: 64 * 1024 * mib}},
		"service's cache": {1024 * mib, 4, 50 * mib, settingsIn("--cache-ram", "4096"), false,
			promptMemoryLimits{CtxCheckpointsArg: "2", LimitBytes: 4096*mib + 400*mib}},
		"service's unlimited cache": {1024 * mib, 4, 0, settingsIn("-cram", "-1"), false,
			promptMemoryLimits{LimitBytes: llamaServerDefaultCacheRAMMiB * mib}},
		"service's checkpoints": {1024 * mib, 4, 50 * mib, settingsIn("--ctx-checkpoints=8"), false,
			promptMemoryLimits{CacheRAMMiBArg: "0", LimitBytes: 1600 * mib}},
		"checkpoints overflow": {1024 * mib, 4, math.MaxUint64 / 2, settingsIn("-ctxcp", "8"), false,
			promptMemoryLimits{CacheRAMMiBArg: "0", LimitBytes: math.MaxUint64}},
	} {
		t.Run(name, func(t *testing.T) {
			got := planPromptMemory(tc.budget, tc.slots, tc.checkpointBytes, tc.serviceSetting,
				tc.unsizedCheckpointsOff)
			if got != tc.want {
				t.Errorf("planPromptMemory = %+v, want %+v", got, tc.want)
			}
		})
	}
}

// TestNativePromptMemoryCharged: a native llama-server chat engine is
// charged the prompt memory its --cache-ram and --ctx-checkpoints allow, a
// quarter of its weights up to 1 GiB, or what its extraArgs set.
func TestNativePromptMemoryCharged(t *testing.T) {
	a := &MetalAgent{}
	for name, tc := range map[string]struct {
		weightsBytes uint64
		extraArgs    []string
		want         uint64
	}{
		"9B":                 {6 << 30, nil, 1 << 30},
		"1B":                 {800 << 20, nil, 200 << 20},
		"service's cache":    {6 << 30, []string{"--cache-ram", "8192"}, 8 << 30},
		"service's no cache": {6 << 30, []string{"--cache-ram", "0"}, 0},
	} {
		t.Run(name, func(t *testing.T) {
			isvc := refusalISVC("svc")
			isvc.Spec.ExtraArgs = tc.extraArgs
			estimate := MemoryEstimate{WeightsBytes: tc.weightsBytes, TotalBytes: tc.weightsBytes}
			got := a.withNativePromptMemory(estimate, isvc)
			if got.PromptMemoryBytes != tc.want || got.TotalBytes != tc.weightsBytes+tc.want {
				t.Errorf("estimate = %+v, want prompt memory %d in the total", got, tc.want)
			}
		})
	}
}

// TestNativePromptMemoryOnlyForNativeLlamaServerChat: an embedding or rerank
// service (--cache-ram 0, no checkpoints), a VM engine (its guest holds it),
// another runtime and a MetalRuntime are not charged prompt memory.
func TestNativePromptMemoryOnlyForNativeLlamaServerChat(t *testing.T) {
	a := &MetalAgent{}
	embedding := refusalISVC("svc")
	embedding.Spec.Mode = inferencev1alpha1.ServingModeEmbedding
	rerank := refusalISVC("svc")
	rerank.Spec.Mode = inferencev1alpha1.ServingModeRerank
	ollama := refusalISVC("svc")
	ollama.Spec.Runtime = runtimeOllama
	metalRuntime := refusalISVC("svc")
	metalRuntime.Spec.Runtime = "laya-hailo10h"
	for name, isvc := range map[string]*inferencev1alpha1.InferenceService{
		"embedding": embedding, "rerank": rerank, "vz": vmISVC(), "ollama": ollama, "MetalRuntime": metalRuntime,
	} {
		if _, ok := a.nativePromptMemoryLimits(isvc, MemoryEstimate{WeightsBytes: 6 << 30}); ok {
			t.Errorf("%s: charged prompt memory", name)
		}
	}
}

// TestNativePromptMemoryCheckpointsFromTheEstimate: a hybrid's checkpoints
// are sized from the estimate's checkpoint size and the slot count.
func TestNativePromptMemoryCheckpointsFromTheEstimate(t *testing.T) {
	isvc := refusalISVC("svc")
	isvc.Spec.ParallelSlots = ptr.To[int32](2)
	limits, ok := (&MetalAgent{}).nativePromptMemoryLimits(isvc,
		MemoryEstimate{WeightsBytes: 6 << 30, ContextCheckpointBytes: 50 << 20})
	// Half of 1 GiB holds 5 checkpoints of 50 MiB for each of 2 slots.
	if !ok || limits.CtxCheckpointsArg != "5" || limits.CacheRAMMiBArg != "524" || limits.LimitBytes != 1<<30 {
		t.Errorf("limits = %+v, %v; want 5 checkpoints and a 524 MiB cache in 1 GiB", limits, ok)
	}
}

// TestEnsureProcess_NativeEngineGetsItsChargedPromptMemory: the start passes
// the --cache-ram admission charged, and the admitted charge holds it.
func TestEnsureProcess_NativeEngineGetsItsChargedPromptMemory(t *testing.T) {
	model := refusalModel()
	model.Status.Size = "4.0 GiB"
	isvc := refusalISVC("svc")
	a, ex, _ := refusalFixture(t, MetalAgentConfig{}, isvc, model)
	if err := a.ensureProcess(context.Background(), isvc); err != nil {
		t.Fatalf("ensureProcess: %v", err)
	}
	limits := ex.lastCfg.PromptMemory
	if limits == nil || limits.CacheRAMMiBArg != "1024" {
		t.Fatalf("PromptMemory = %+v, want a 1024 MiB cache", limits)
	}
	estimate, _, err := a.admissionEstimate(context.Background(), isvc, model)
	if err != nil {
		t.Fatal(err)
	}
	if estimate.PromptMemoryBytes != 1<<30 || a.processes["default/svc"].AdmittedBytes != estimate.TotalBytes {
		t.Errorf("estimate %+v, admitted %d: want 1 GiB of prompt memory in the charge",
			estimate, a.processes["default/svc"].AdmittedBytes)
	}

	args := buildLlamaServerArgs("/m.gguf", 8080, ex.lastCfg)
	if i := slices.Index(args, "--cache-ram"); i < 0 || args[i+1] != "1024" || slices.Contains(args, "--ctx-checkpoints") {
		t.Errorf("args = %v, want --cache-ram 1024 and no --ctx-checkpoints for a model without a checkpoint size", args)
	}
}
