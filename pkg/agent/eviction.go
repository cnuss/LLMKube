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
	"sort"
)

// Skip reasons returned alongside a nil eviction target. Surfaced to the
// evictions_skipped_total counter so operators can debug "watchdog went
// Critical but nothing was evicted" without trawling logs.
//
// These are distinct rather than collapsed into one because they imply
// different operator actions: floor means "this is single-tenant by
// design," all_protected means "review your evictionProtection settings,"
// runtime_ineligible means "every workload here is a model in a shared
// daemon."
// no managed processes at all
const SkipReasonEmpty = "empty"

// safety floor: refused to evict the last managed process
const SkipReasonFloor = "floor"

// at least one engine the agent owns exists, but every one has
// EvictionProtection=true so none are eligible
const SkipReasonAllProtected = "all_protected"

// every managed process is a model in a shared daemon (oMLX, Ollama, a
// daemon MetalRuntime) whose process the agent does not stop with it
const SkipReasonRuntimeIneligible = "runtime_ineligible"

// pickEvictionTarget returns the process that should be evicted first under
// memory pressure, or (nil, reason) when nothing is eligible. Selection
// rules, in order of precedence:
//
//  1. Safety floor: if there is at most one managed process total, return
//     (nil, "floor"). Killing the last workload helps no one and would
//     surprise a single-tenant operator who installed LLMKube to run one
//     big model. The floor counts ALL managed processes (including
//     protected and shared-daemon entries) on purpose so the rule is
//     simple and predictable.
//  2. Skip a model in a shared daemon (engineInSharedDaemon): oMLX,
//     Ollama, and a MetalRuntime with spec.daemon. Stopping one unloads the
//     model and leaves the daemon's process running, and Ollama's memory is
//     not in the agent's cgroup the watchdog reads on Linux. Every engine
//     whose process the agent spawned or adopted is a candidate: llama-server
//     native or under spec.executor vz, a MetalRuntime binary or image, and
//     the other runtimes that start one process per service.
//  3. Skip processes with EvictionProtection=true so users can opt
//     individual workloads out of eviction.
//  4. Lowest InferenceService.Spec.Priority wins (batch < low < normal <
//     high < critical). Reuses the existing Priority field; see priority.go
//     for the rationale on conflating GPU-scheduling priority with eviction
//     priority.
//  5. Tie-break by largest footprint so we free the most memory per eviction.
//  6. Final tie-break by oldest StartedAt so the choice is deterministic
//     across runs and the most recently started process gets the benefit of
//     the doubt.
//
// Returns (nil, "runtime_ineligible") when every managed process is a model
// in a shared daemon, (nil, "all_protected") when every other one has
// EvictionProtection=true, and (nil, "empty") when the input map is empty or
// nil.
func pickEvictionTarget(processes map[string]*ManagedProcess, footprints map[string]uint64) (*ManagedProcess, string) {
	if len(processes) == 0 {
		return nil, SkipReasonEmpty
	}
	// Rule 1: safety floor. Counted on the FULL processes map (not on the
	// filtered candidate set) so the rule is simple to reason about: "only
	// one workload? leave it alone."
	if len(processes) <= 1 {
		return nil, SkipReasonFloor
	}

	// Two-pass filter so we can distinguish "only shared-daemon models"
	// from "all workloads opted out": the first surfaces a runtime/config
	// problem, the second surfaces a settings problem the operator can fix.
	ownedEngines := make([]*ManagedProcess, 0, len(processes))
	for _, p := range processes {
		// Rule 2: only an engine whose process the agent owns.
		if p != nil && !engineInSharedDaemon(p) {
			ownedEngines = append(ownedEngines, p)
		}
	}
	if len(ownedEngines) == 0 {
		return nil, SkipReasonRuntimeIneligible
	}

	candidates := make([]*ManagedProcess, 0, len(ownedEngines))
	for _, p := range ownedEngines {
		// Rule 3: respect per-workload opt-out.
		if p.EvictionProtection {
			continue
		}
		candidates = append(candidates, p)
	}
	if len(candidates) == 0 {
		return nil, SkipReasonAllProtected
	}

	sort.Slice(candidates, func(i, j int) bool {
		pi, pj := candidates[i], candidates[j]
		// Rule 4: lower priority weight first.
		wi, wj := priorityWeight(pi.Priority), priorityWeight(pj.Priority)
		if wi != wj {
			return wi < wj
		}
		// Rule 5: larger footprint first (we want to free more memory).
		fi := footprints[managedProcessFootprintKey(pi)]
		fj := footprints[managedProcessFootprintKey(pj)]
		if fi != fj {
			return fi > fj
		}
		// Rule 6: oldest StartedAt first (deterministic tie-break).
		return pi.StartedAt.Before(pj.StartedAt)
	})

	return candidates[0], ""
}

// engineInSharedDaemon reports whether p is a model loaded into a daemon that
// serves other models too (oMLX, Ollama, a MetalRuntime with spec.daemon):
// stopping p unloads the model, and the daemon's process keeps running.
func engineInSharedDaemon(p *ManagedProcess) bool {
	if p.Runtime == runtimeOMLX || runsOutsideAgentCgroup(p.Runtime) {
		return true
	}
	return p.MetalRuntime != nil && p.MetalRuntime.Daemon
}

// managedProcessFootprintKey returns the key used to look up a process's
// footprint in the MemoryStats.ProcessFootprint map: the process's InferenceService name, which is
// what the watchdog keys it by (processMemInfoSnapshot hands it each
// process's Name). Two services with the same name in different namespaces
// share one entry there. If the watchdog changes its key, change it here.
func managedProcessFootprintKey(p *ManagedProcess) string {
	if p == nil {
		return ""
	}
	return p.Name
}

// shouldEvict returns true when the watchdog's pressure level warrants
// eviction AND the metal agent's processes' footprint is >50% of the
// system's total memory (the "don't friendly-fire when pressure comes from
// non-LLMKube workloads" guard).
//
// Without this guard, a build job, an IDE, or a browser process spiking
// system memory would cause us to evict production llama-server processes
// that are not actually contributing to the problem.
func shouldEvict(level MemoryPressureLevel, stats MemoryStats, evictionEnabled bool) bool {
	if !evictionEnabled {
		return false
	}
	if level != MemoryPressureCritical {
		return false
	}
	if stats.TotalMemory == 0 {
		// Defensive: a zero divisor means the watchdog gave us a malformed
		// stats snapshot; refuse to evict rather than panic.
		return false
	}
	footprintShare := float64(stats.TotalFootprint) / float64(stats.TotalMemory)
	return footprintShare > 0.5
}
