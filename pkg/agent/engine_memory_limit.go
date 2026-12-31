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
	"time"

	corev1 "k8s.io/api/core/v1"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// An engine's memory limit is a ceiling on its measured footprint (the
// watchdog's per-engine number: phys_footprint on macOS, which for a vz engine
// adds its VirtualMachine service) derived from the memory admission charged
// it. An engine above its limit on every watchdog sample for the window is
// stopped and restarted through the health-restart path, with its backoff.
// The guest kernel of a vz engine enforces the guest's RAM on its own; this
// limit is the host side, the vm process and what it maps.

// EventReasonEngineMemoryLimitExceeded is the Event reason for an engine
// restarted for staying above its memory limit.
const EventReasonEngineMemoryLimitExceeded = "EngineMemoryLimitExceeded"

// Engine memory limit defaults (--engine-memory-limit-factor and
// --engine-memory-limit-window).
const (
	DefaultEngineMemoryLimitFactor = 1.5
	DefaultEngineMemoryLimitWindow = 2 * time.Minute
)

// engineMemoryLimitMinimumOvershoot is how far above its charge an engine's
// limit is at least, whatever the factor.
const engineMemoryLimitMinimumOvershoot = 512 << 20

// EngineMemoryLimitConfig configures the engine memory limit.
type EngineMemoryLimitConfig struct {
	// Factor is the limit as a multiple of an engine's admitted charge.
	Factor float64
	// Window is how long an engine's footprint stays above its limit before
	// the engine is restarted.
	Window time.Duration
}

// engineMemoryLimitBytes is the limit of an engine charged charge bytes at
// factor: factor times the charge, and at least the charge plus
// engineMemoryLimitMinimumOvershoot.
func engineMemoryLimitBytes(charge uint64, factor float64) uint64 {
	return max(uint64(float64(charge)*factor), charge+engineMemoryLimitMinimumOvershoot)
}

// engineMemoryOverrun is an engine whose footprint was above its limit on
// every watchdog sample since since.
type engineMemoryOverrun struct {
	process *ManagedProcess
	since   time.Time
}

// engineMemoryLimitCandidate is a tracked engine the limit applies to, read
// under a.mu.
type engineMemoryLimitCandidate struct {
	process *ManagedProcess
	charge  uint64
	factor  float64
}

// engineMemoryLimitCandidatesLocked returns the tracked engines the limit
// applies to, by key, and logs once per engine one it skips for having no
// charge. It skips the shared oMLX and Ollama daemons, whose footprint is not
// one model's, services that opted out, and adopted engines whose charge has
// not been re-estimated yet. The caller must hold a.mu.
func (a *MetalAgent) engineMemoryLimitCandidatesLocked() map[string]engineMemoryLimitCandidate {
	candidates := map[string]engineMemoryLimitCandidate{}
	for key, p := range a.processes {
		if (p.ModelID != "" && p.Executor != inferencev1alpha1.ExecutorPodman) || runsOutsideAgentCgroup(p.Runtime) {
			continue
		}
		factor := a.config.EngineMemoryLimit.Factor
		if override := p.EngineMemoryLimit; override != nil {
			if override.Disabled {
				continue
			}
			if override.Factor != nil {
				factor = *override.Factor
			}
		}
		if p.Adopted && !p.AdmissionReestimated {
			continue
		}
		if p.AdmittedBytes == 0 {
			if a.engineMemoryUnchargedLogged[key] != p {
				a.engineMemoryUnchargedLogged[key] = p
				a.logger.Infow("engine memory limit not applied: the engine has no admitted memory charge",
					"key", key, "pid", p.PID)
			}
			continue
		}
		candidates[key] = engineMemoryLimitCandidate{process: p, charge: p.AdmittedBytes, factor: factor}
	}
	for key, p := range a.engineMemoryUnchargedLogged {
		if a.processes[key] != p {
			delete(a.engineMemoryUnchargedLogged, key)
		}
	}
	return candidates
}

// enforceEngineMemoryLimits checks one watchdog sample of the engines'
// footprints, keyed like a.processes, against their limits, and restarts an
// engine that has been above its limit on every sample for the window. A
// sample at or below the limit, or one with no footprint for the engine,
// starts its window again. It runs on the watchdog's goroutine, the only one
// that reads or writes a.engineMemoryOverruns.
func (a *MetalAgent) enforceEngineMemoryLimits(ctx context.Context, footprints map[string]uint64) {
	now := a.clock()
	if a.engineMemoryOverruns == nil {
		a.engineMemoryOverruns = map[string]engineMemoryOverrun{}
	}
	a.mu.Lock()
	if a.engineMemoryUnchargedLogged == nil {
		a.engineMemoryUnchargedLogged = map[string]*ManagedProcess{}
	}
	candidates := a.engineMemoryLimitCandidatesLocked()
	a.mu.Unlock()

	for key := range a.engineMemoryOverruns {
		if _, ok := candidates[key]; !ok {
			delete(a.engineMemoryOverruns, key)
		}
	}
	for key, candidate := range candidates {
		footprint, measured := footprints[key]
		limit := engineMemoryLimitBytes(candidate.charge, candidate.factor)
		if !measured || footprint <= limit {
			delete(a.engineMemoryOverruns, key)
			continue
		}
		overrun, ok := a.engineMemoryOverruns[key]
		if !ok || overrun.process != candidate.process {
			overrun = engineMemoryOverrun{process: candidate.process, since: now}
			a.engineMemoryOverruns[key] = overrun
			a.logger.Warnw("engine memory footprint above its limit",
				"key", key, "footprint", formatMemory(footprint), "charge", formatMemory(candidate.charge),
				"limit", formatMemory(limit), "restartAfter", a.config.EngineMemoryLimit.Window)
		}
		over := now.Sub(overrun.since)
		if over < a.config.EngineMemoryLimit.Window {
			continue
		}
		breach := engineMemoryBreach{
			footprint: footprint, charge: candidate.charge, factor: candidate.factor, limit: limit, over: over,
		}
		if a.restartOverMemoryLimit(ctx, key, candidate.process, breach) {
			delete(a.engineMemoryOverruns, key)
		}
	}
}

// engineMemoryBreach is what an engine restarted for its memory limit
// measured against.
type engineMemoryBreach struct {
	footprint, charge, limit uint64
	factor                   float64
	// over is how long the footprint was above the limit.
	over time.Duration
}

// restartOverMemoryLimit withdraws proc's endpoint, stops it and schedules its
// replacement on the service's restart backoff (stopForRestart), with a
// Warning Event. It reports false when proc is still tracked and was left
// running (a start in flight for key, or a health probe that marked it healthy
// since), so the next sample tries again.
func (a *MetalAgent) restartOverMemoryLimit(
	ctx context.Context, key string, proc *ManagedProcess, breach engineMemoryBreach,
) bool {
	a.mu.Lock()
	if a.processes[key] != proc {
		a.mu.Unlock()
		return true
	}
	proc.Healthy = false
	a.mu.Unlock()
	processHealthy.WithLabelValues(proc.Name, proc.Namespace).Set(0)
	a.withdrawEndpoint(ctx, proc.Name, proc.Namespace)

	restartIn, ok := a.stopForRestart(ctx, key, proc,
		"reason", EventReasonEngineMemoryLimitExceeded, "footprint", formatMemory(breach.footprint),
		"charge", formatMemory(breach.charge), "limit", formatMemory(breach.limit))
	if !ok {
		a.mu.Lock()
		defer a.mu.Unlock()
		return a.processes[key] != proc
	}
	engineMemoryLimitRestartsTotal.WithLabelValues(proc.Name, proc.Namespace).Inc()
	a.emitInferenceEvent(ctx, proc, corev1.EventTypeWarning, EventReasonEngineMemoryLimitExceeded, "%s",
		fmt.Sprintf("Engine memory footprint %s stayed above its limit of %s (%g times its %s charge, "+
			"and at least 512 MiB over it) for %s; stopped it, restarting in %s",
			formatMemory(breach.footprint), formatMemory(breach.limit), breach.factor,
			formatMemory(breach.charge), breach.over.Round(time.Second), eventDelay(restartIn)))
	return true
}
