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
	"math"
	"math/bits"
	"strconv"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// llama-server keeps two stores in its process's memory that llama.cpp does
// not size to the memory the process has: the host-RAM prompt cache, at most
// --cache-ram MiB, and up to --ctx-checkpoints context checkpoints per slot,
// which the cache's limit does not cover (common/common.h,
// tools/server/server-context.cpp, llama.cpp b11854). The agent passes both
// sized to a budget for every chat engine it runs: a VM engine's guest
// (vmPromptMemoryBytes), a native engine's share of the host
// (nativePromptMemoryBudgetBytes), which admission charges.

// llamaServerDefaultCtxCheckpoints is llama-server's --ctx-checkpoints when
// none is given (common/common.h n_ctx_checkpoints, llama.cpp b11854).
const llamaServerDefaultCtxCheckpoints = 32

// llamaServerDefaultCacheRAMMiB is llama-server's --cache-ram when none is
// given (common/common.h cache_ram_mib, llama.cpp b11854). A --cache-ram of
// -1, no limit, is charged as this too.
const llamaServerDefaultCacheRAMMiB = 8192

// llama-server's spellings of the two flags, and the variables that set them.
var (
	cacheRAMFlags       = []string{"--cache-ram", "-cram"}
	ctxCheckpointsFlags = []string{"--ctx-checkpoints", "-ctxcp", "--swa-checkpoints"}
)

const (
	cacheRAMEnvVar       = "LLAMA_ARG_CACHE_RAM"
	ctxCheckpointsEnvVar = "LLAMA_ARG_CTX_CHECKPOINTS"
)

// serviceSettingLookup is the value a service gives a llama-server setting:
// the last of flags in what it passes, or the variable envVar.
type serviceSettingLookup func(flags []string, envVar string) (value string, set bool)

// promptMemoryLimits are the --ctx-checkpoints and --cache-ram the agent
// passes a llama-server chat engine, and the memory the limits in force let
// the engine fill.
type promptMemoryLimits struct {
	// CtxCheckpointsArg and CacheRAMMiBArg are the flag values the agent
	// passes; "" passes none: the service set it, or, for the checkpoints,
	// their size is unknown and llama-server's default stands.
	CtxCheckpointsArg string
	CacheRAMMiBArg    string
	// LimitBytes is the prompt cache's limit plus every slot's checkpoints,
	// under the agent's values and the service's alike. Checkpoints of
	// unknown size count as nothing.
	LimitBytes uint64
}

// appendArgs appends the flags the agent passes.
func (l promptMemoryLimits) appendArgs(args []string) []string {
	if l.CtxCheckpointsArg != "" {
		args = append(args, "--ctx-checkpoints", l.CtxCheckpointsArg)
	}
	if l.CacheRAMMiBArg != "" {
		args = append(args, "--cache-ram", l.CacheRAMMiBArg)
	}
	return args
}

// planPromptMemory sizes an engine's checkpoints and prompt cache to
// budgetBytes: the checkpoints, checkpointBytes each for each of slots, get
// at most half of it and llama-server's default count at most, the cache the
// rest. A setting the service gives is kept and charged as it is.
// unsizedCheckpointsOff passes --ctx-checkpoints 0 when checkpointBytes is 0,
// which costs a model that makes no checkpoints nothing.
func planPromptMemory(budgetBytes, slots, checkpointBytes uint64, serviceSetting serviceSettingLookup,
	unsizedCheckpointsOff bool) promptMemoryLimits {
	var limits promptMemoryLimits
	var checkpoints uint64
	if value, set := serviceSetting(ctxCheckpointsFlags, ctxCheckpointsEnvVar); set {
		checkpoints = llamaServerDefaultCtxCheckpoints
		if parsed, err := strconv.ParseUint(value, 10, 32); err == nil {
			checkpoints = parsed
		}
	} else if checkpointBytes > 0 {
		if overflow, slotCheckpointBytes := bits.Mul64(slots, checkpointBytes); overflow == 0 {
			checkpoints = min(llamaServerDefaultCtxCheckpoints, budgetBytes/2/slotCheckpointBytes)
		}
		limits.CtxCheckpointsArg = strconv.FormatUint(checkpoints, 10)
	} else if unsizedCheckpointsOff {
		limits.CtxCheckpointsArg = "0"
	}
	checkpointsBytes := uint64(math.MaxUint64)
	if overflow, product := bits.Mul64(slots*checkpoints, checkpointBytes); overflow == 0 {
		checkpointsBytes = product
	}

	var cacheBytes uint64
	if value, set := serviceSetting(cacheRAMFlags, cacheRAMEnvVar); set {
		cacheMiB := uint64(llamaServerDefaultCacheRAMMiB)
		if parsed, err := strconv.ParseUint(value, 10, 32); err == nil {
			cacheMiB = parsed
		}
		cacheBytes = cacheMiB << 20
	} else {
		if checkpointsBytes < budgetBytes {
			cacheBytes = budgetBytes - checkpointsBytes
		}
		limits.CacheRAMMiBArg = strconv.FormatUint(cacheBytes>>20, 10)
		cacheBytes = cacheBytes >> 20 << 20
	}
	limits.LimitBytes = cacheBytes + checkpointsBytes
	if limits.LimitBytes < cacheBytes {
		limits.LimitBytes = math.MaxUint64
	}
	return limits
}

// nativePromptMemoryMaxBytes bounds a native chat engine's prompt cache and
// checkpoints: the host's memory is every engine's and the system's, and
// a cache that holds a few prompts' KV state already saves their prefill.
const nativePromptMemoryMaxBytes = 1 << 30

// nativePromptMemoryWeightsDivisor keeps a small model's prompt memory in
// proportion to it: at most a quarter of its weights.
const nativePromptMemoryWeightsDivisor = 4

// nativePromptMemoryBudgetBytes is the memory a native chat engine's prompt
// cache and checkpoints are sized to.
func nativePromptMemoryBudgetBytes(estimate MemoryEstimate) uint64 {
	return min(nativePromptMemoryMaxBytes, estimate.WeightsBytes/nativePromptMemoryWeightsDivisor)
}

// nativePromptMemoryLimits are the prompt memory limits of isvc's engine
// when it is a native llama-server chat engine; ok is false for every other
// engine: another runtime, a MetalRuntime's, a VM's (whose guest memory holds
// them), and an embedding or rerank service's, whose mode passes
// --cache-ram 0 and which makes no checkpoints. The service's extraArgs
// settings are kept; a native engine gets no spec.env. Checkpoints of a size
// estimate cannot give keep llama-server's default and are not charged.
func (a *MetalAgent) nativePromptMemoryLimits(isvc *inferencev1alpha1.InferenceService,
	estimate MemoryEstimate) (limits promptMemoryLimits, ok bool) {
	runtime := a.resolveRuntime(isvc)
	if (runtime != runtimeLlamaServer && runtime != runtimeLlamaCPP) || isVZExecutor(isvc) ||
		isvc.Spec.Mode == inferencev1alpha1.ServingModeEmbedding || isvc.Spec.Mode == inferencev1alpha1.ServingModeRerank {
		return promptMemoryLimits{}, false
	}
	extraArgs := isvc.Spec.ExtraArgs
	slots := recurrentSequences(derefInt32(isvc.Spec.ParallelSlots))
	if value, set := llamaArgValue(extraArgs, "--parallel", "-np"); set {
		if parsed, err := strconv.ParseUint(value, 10, 32); err == nil && parsed > 0 {
			slots = parsed
		}
	}
	extraArgsSetting := func(flags []string, _ string) (string, bool) { return llamaArgValue(extraArgs, flags...) }
	return planPromptMemory(nativePromptMemoryBudgetBytes(estimate), slots, estimate.ContextCheckpointBytes,
		extraArgsSetting, false), true
}

// withNativePromptMemory charges a native llama-server chat engine's prompt
// memory limits (nativePromptMemoryLimits) in its estimate.
func (a *MetalAgent) withNativePromptMemory(estimate MemoryEstimate,
	isvc *inferencev1alpha1.InferenceService) MemoryEstimate {
	limits, ok := a.nativePromptMemoryLimits(isvc, estimate)
	if !ok {
		return estimate
	}
	estimate.PromptMemoryBytes = limits.LimitBytes
	if estimate.TotalBytes+limits.LimitBytes < estimate.TotalBytes {
		estimate.TotalBytes = math.MaxUint64
		return estimate
	}
	estimate.TotalBytes += limits.LimitBytes
	return estimate
}
