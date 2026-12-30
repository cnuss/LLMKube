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

// Memory preemption (--memory-preemption-enabled): a start that memory
// admission refuses for the charges already committed stops lower-priority
// engines on this agent when that makes it fit, after Kubernetes pod
// preemption. Victims are engines whose process the agent owns, without
// spec.evictionProtection, whose spec.priority is strictly lower than the
// starting service's; an engine of equal or higher priority is never stopped.
// They are taken lowest priority first, then largest charge, then key, until
// the start fits, and then every victim the start still fits without is
// spared, from the last taken back, as the Kubernetes scheduler reprieves
// victims. When stopping every candidate is not enough, nothing is stopped
// and the start is refused as before.
//
// A victim is blocked like a watchdog eviction (pressure_restart.go): its
// engine stops, its endpoint is withdrawn before the stop, its
// SchedulingStatus reads PreemptedForMemory naming the preempting service,
// and it restarts through the watchdog's Normal samples once its charge fits
// this host's budget and the available memory, on the eviction restart
// backoff. Its restart is an admission like any other, so it can preempt only
// engines of lower priority than its own, never the service that preempted
// it: priority is a strict order, so preemption cannot cycle.
//
// Only a start's admission preempts. The serving-budget refit
// (recheckServingCharge) and the re-estimate of an adopted engine's charge
// (reestimateAdoptedCharge) report a charge that does not fit and stop
// nothing: they run against an engine already serving, and stopping a
// neighbour for a figure that moved would turn a budget edit into an outage.
// An adopted engine is a victim like a spawned one, charged what its
// re-estimate set, or its recorded bytes while that is pending.

import (
	"context"
	"errors"
	"fmt"
	"sort"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// EventReasonPreemptedForMemory is the SchedulingStatus and Warning Event
// reason of a service stopped so a higher-priority start fits.
const EventReasonPreemptedForMemory = inferencev1alpha1.ReasonPreemptedForMemory

// preemptionVictim is a running engine admission stops for a start.
type preemptionVictim struct {
	key     string
	process *ManagedProcess
}

// pickPreemptionVictims returns the keys of the engines to stop so a start of
// preemptorPriority under preemptorKey fits, or nil when stopping every
// candidate would not make it fit. fitsWithout reports whether the start fits
// with the given keys' charges released.
func pickPreemptionVictims(
	processes map[string]*ManagedProcess, preemptorKey, preemptorPriority string,
	fitsWithout func(stopped map[string]bool) bool,
) []string {
	preemptorWeight := priorityWeight(preemptorPriority)
	candidates := make([]string, 0, len(processes))
	for key, p := range processes {
		if key == preemptorKey || p == nil || engineInSharedDaemon(p) || p.EvictionProtection ||
			p.AdmittedBytes == 0 || priorityWeight(p.Priority) >= preemptorWeight {
			continue
		}
		candidates = append(candidates, key)
	}
	sort.Slice(candidates, func(i, j int) bool {
		pi, pj := processes[candidates[i]], processes[candidates[j]]
		if wi, wj := priorityWeight(pi.Priority), priorityWeight(pj.Priority); wi != wj {
			return wi < wj
		}
		if pi.AdmittedBytes != pj.AdmittedBytes {
			return pi.AdmittedBytes > pj.AdmittedBytes
		}
		return candidates[i] < candidates[j]
	})

	stopped := make(map[string]bool, len(candidates))
	var taken []string
	for _, key := range candidates {
		stopped[key] = true
		taken = append(taken, key)
		if fitsWithout(stopped) {
			break
		}
	}
	if len(taken) == 0 || !fitsWithout(stopped) {
		return nil
	}
	for i := len(taken) - 1; i >= 0; i-- {
		delete(stopped, taken[i])
		if !fitsWithout(stopped) {
			stopped[taken[i]] = true
		}
	}
	victims := make([]string, 0, len(stopped))
	for _, key := range taken {
		if stopped[key] {
			victims = append(victims, key)
		}
	}
	return victims
}

// preemptForAdmissionLocked picks the engines a start that does not fit must
// stop, and blocks them before the caller releases a.mu, so no reconcile or
// queued restart brings one back while it is being stopped. It returns nil
// when preemption is off, when the estimate does not fit its own budget
// (stopping others cannot help), or when no set of victims makes it fit.
// Caller holds a.mu.
func (a *MetalAgent) preemptForAdmissionLocked(
	key, priority string, b *admissionBudget, estimate MemoryEstimate,
) []preemptionVictim {
	if !a.config.MemoryPreemptionEnabled || a.config.WatchdogConfig == nil || !b.budget.Fits {
		return nil
	}
	fitsWithout := func(stopped map[string]bool) bool {
		excluded := func(k string) bool { return k == key || stopped[k] }
		return a.fitAdmissionWithoutLocked(excluded, b, estimate).fits
	}
	keys := pickPreemptionVictims(a.processes, key, priority, fitsWithout)
	victims := make([]preemptionVictim, 0, len(keys))
	for _, victimKey := range keys {
		p := a.processes[victimKey]
		a.pressureBlocked[victimKey] = evictedService{
			notBefore: a.nextEvictedRestartLocked(victimKey),
			charge:    p.AdmittedBytes,
			preemptor: key,
		}
		delete(a.pressureRestarting, victimKey)
		victims = append(victims, preemptionVictim{key: victimKey, process: p})
	}
	return victims
}

// stopPreemptedEngines stops the victims preemptForAdmissionLocked blocked
// for preemptor's start. A victim whose stop failed may still hold its
// memory: its block is lifted so it is not left down for nothing, and the
// error makes the caller refuse the start. Victims stopped before it stay
// blocked and restart once they fit.
func (a *MetalAgent) stopPreemptedEngines(
	ctx context.Context, preemptor *inferencev1alpha1.InferenceService, estimate MemoryEstimate,
	victims []preemptionVictim,
) error {
	preemptorKey := types.NamespacedName{Namespace: preemptor.Namespace, Name: preemptor.Name}.String()
	for _, v := range victims {
		a.logger.Warnw("preempting a lower-priority engine for memory",
			"key", v.key, "priority", priorityName(v.process.Priority),
			"charge", formatMemory(v.process.AdmittedBytes),
			"preemptor", preemptorKey, "preemptorPriority", priorityName(preemptor.Spec.Priority),
			"estimate", formatMemory(estimate.TotalBytes))
		a.withdrawStoppingEndpoint(ctx, v.process)
		if err := a.deleteProcess(ctx, v.key); err != nil {
			if errors.Is(err, errStopFailed) {
				a.mu.Lock()
				delete(a.pressureBlocked, v.key)
				a.mu.Unlock()
				a.logger.Errorw("preemption failed; cleared its block", "key", v.key, "error", err)
				return fmt.Errorf("stopping lower-priority %s to make room failed", v.key)
			}
			a.logger.Warnw("preemption completed; engine stopped; keeping its block", "key", v.key, "error", err)
		}
		memoryPreemptionsTotal.Inc()
		msg := fmt.Sprintf("stopped to make room for %s (priority %s, estimated %s): this service "+
			"(priority %s) held %s of this host's memory budget; it restarts once that fits again",
			preemptorKey, priorityName(preemptor.Spec.Priority), formatMemory(estimate.TotalBytes),
			priorityName(v.process.Priority), formatMemory(v.process.AdmittedBytes))
		a.reportPreempted(ctx, v.process, msg)
	}
	return nil
}

// reportPreempted writes PreemptedForMemory on a stopped victim's status, on
// a fresh copy, and emits its Warning Event.
func (a *MetalAgent) reportPreempted(ctx context.Context, p *ManagedProcess, msg string) {
	if a.config.K8sClient == nil {
		return
	}
	namespaced := types.NamespacedName{Namespace: p.Namespace, Name: p.Name}
	fresh := &inferencev1alpha1.InferenceService{}
	if err := a.config.K8sClient.Get(ctx, namespaced, fresh); err != nil {
		a.logger.Warnw("failed to fetch a preempted InferenceService to record its stop",
			"key", namespaced.String(), "error", err)
		return
	}
	fresh.Status.SchedulingStatus = EventReasonPreemptedForMemory
	fresh.Status.SchedulingMessage = msg
	if err := a.config.K8sClient.Status().Update(ctx, fresh); err != nil {
		a.logger.Warnw("failed to record a preempted service's stop", "key", namespaced.String(), "error", err)
	}
	a.emitInferenceEvent(ctx, p, corev1.EventTypeWarning, EventReasonPreemptedForMemory, "Preempted: %s", msg)
}
