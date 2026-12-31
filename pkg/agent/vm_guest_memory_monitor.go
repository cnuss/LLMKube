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
	"path/filepath"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/internal/vz"
)

// A spec.executor vz engine's guest reports its memory to its VM process,
// which records it in the VM's state directory (vz.GuestMemoryRecord). The
// agent reads it: the container's own view of its memory, where the
// watchdog sees the host's cost.
const (
	// vmGuestMemoryPollInterval is how often the agent reads the reports.
	vmGuestMemoryPollInterval = 10 * time.Second
	// vmGuestMemoryStaleAfter is how old a report may be and still count.
	vmGuestMemoryStaleAfter = 30 * time.Second
	// vmGuestMemoryLowFloorBytes and vmGuestMemoryLowFraction set when a
	// guest is low on memory: MemAvailable under the larger of the two, of
	// MemTotal for the fraction.
	vmGuestMemoryLowFloorBytes = 256 << 20
	vmGuestMemoryLowFraction   = 0.10
	// vmGuestMemoryWarningInterval spaces the Warning events of a guest that
	// stays low.
	vmGuestMemoryWarningInterval = 10 * time.Minute

	// ConditionVMGuestMemoryPressure is True while the guest is low on
	// memory.
	ConditionVMGuestMemoryPressure = "VMGuestMemoryPressure"
	ReasonVMGuestMemoryLow         = "GuestMemoryLow"
	ReasonVMGuestMemoryNormal      = "GuestMemoryNormal"
	EventReasonVMGuestMemoryLow    = "VMGuestMemoryLow"
)

// vmGuestMemoryState is what the agent remembers of one VM engine's guest.
type vmGuestMemoryState struct {
	namespace, name string
	low             bool
	known           bool
	lastWarning     time.Time
}

// vmServiceStateDir is one service's own VM directory under vmStateDir.
func vmServiceStateDir(vmStateDir, namespace, name string) string {
	return filepath.Join(vmStateDir, "services", namespace, name)
}

// vmGuestMemoryLow reports whether memory is low enough to warn about.
func vmGuestMemoryLow(memory vz.GuestMemoryRecord) bool {
	threshold := max(uint64(vmGuestMemoryLowFloorBytes), uint64(float64(memory.TotalBytes)*vmGuestMemoryLowFraction))
	return memory.AvailableBytes < threshold
}

// vmGuestMemoryMessage describes a guest's memory for its condition and
// event.
func vmGuestMemoryMessage(memory vz.GuestMemoryRecord, low bool) string {
	summary := fmt.Sprintf("the VM's guest has %s of %s available; the engine uses %s, tmpfs (the root "+
		"filesystem among it) %s", formatMemory(memory.AvailableBytes), formatMemory(memory.TotalBytes),
		formatMemory(memory.EngineRSSBytes), formatMemory(memory.ShmemBytes))
	if !low {
		return summary
	}
	return summary + "; before the guest kernel's OOM killer stops the engine, raise spec.resources.memory, " +
		"or lower the engine's memory: a smaller spec.contextSize, or --cache-ram in spec.extraArgs"
}

// runVMGuestMemoryMonitor samples the VM engines' guest memory until ctx
// ends.
func (a *MetalAgent) runVMGuestMemoryMonitor(ctx context.Context) {
	ticker := time.NewTicker(vmGuestMemoryPollInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case now := <-ticker.C:
			a.sampleVMGuestMemory(ctx, now)
		}
	}
}

// sampleVMGuestMemory reads every VM engine's latest guest report, sets its
// gauges, and updates its condition and warns when it turns low.
func (a *MetalAgent) sampleVMGuestMemory(ctx context.Context, now time.Time) {
	if a.vmStateDir == "" {
		return
	}
	a.mu.RLock()
	engines := make([]*ManagedProcess, 0, len(a.processes))
	for _, p := range a.processes {
		if p.Executor == inferencev1alpha1.ExecutorVZ {
			engines = append(engines, p)
		}
	}
	a.mu.RUnlock()

	seen := map[string]bool{}
	for _, p := range engines {
		key := types.NamespacedName{Namespace: p.Namespace, Name: p.Name}.String()
		record, ok := vz.ReadGuestMemoryRecord(vmServiceStateDir(a.vmStateDir, p.Namespace, p.Name))
		if !ok || now.Sub(record.ReportedAt) > vmGuestMemoryStaleAfter {
			continue
		}
		seen[key] = true
		vmGuestMemoryTotalBytes.WithLabelValues(p.Name, p.Namespace).Set(float64(record.TotalBytes))
		vmGuestMemoryAvailableBytes.WithLabelValues(p.Name, p.Namespace).Set(float64(record.AvailableBytes))
		vmGuestEngineRSSBytes.WithLabelValues(p.Name, p.Namespace).Set(float64(record.EngineRSSBytes))
		vmGuestBalloonBytes.WithLabelValues(p.Name, p.Namespace).Set(float64(record.BalloonBytes))

		low := vmGuestMemoryLow(record)
		state := a.vmGuestMemory[key]
		if state == nil {
			state = &vmGuestMemoryState{namespace: p.Namespace, name: p.Name}
			a.vmGuestMemory[key] = state
		}
		if !state.known || state.low != low {
			if err := a.updateVMGuestMemoryCondition(ctx, p, low, vmGuestMemoryMessage(record, low)); err != nil {
				a.logger.Warnw("failed to update the VM guest memory condition", "key", key, "error", err)
			} else {
				state.known, state.low = true, low
			}
		}
		if low && now.Sub(state.lastWarning) >= vmGuestMemoryWarningInterval {
			state.lastWarning = now
			a.emitInferenceEvent(ctx, p, corev1.EventTypeWarning, EventReasonVMGuestMemoryLow, "%s",
				vmGuestMemoryMessage(record, true))
		}
	}
	for key, state := range a.vmGuestMemory {
		if seen[key] {
			continue
		}
		delete(a.vmGuestMemory, key)
		vmGuestMemoryTotalBytes.DeleteLabelValues(state.name, state.namespace)
		vmGuestMemoryAvailableBytes.DeleteLabelValues(state.name, state.namespace)
		vmGuestEngineRSSBytes.DeleteLabelValues(state.name, state.namespace)
		vmGuestBalloonBytes.DeleteLabelValues(state.name, state.namespace)
	}
}

// updateVMGuestMemoryCondition sets the service's VMGuestMemoryPressure
// condition on its live object.
func (a *MetalAgent) updateVMGuestMemoryCondition(
	ctx context.Context, p *ManagedProcess, low bool, message string,
) error {
	if a.config.K8sClient == nil {
		return nil
	}
	isvc := &inferencev1alpha1.InferenceService{}
	if err := a.config.K8sClient.Get(ctx, types.NamespacedName{Namespace: p.Namespace, Name: p.Name}, isvc); err != nil {
		if apierrors.IsNotFound(err) {
			return nil
		}
		return fmt.Errorf("get InferenceService: %w", err)
	}
	status, reason := metav1.ConditionFalse, ReasonVMGuestMemoryNormal
	if low {
		status, reason = metav1.ConditionTrue, ReasonVMGuestMemoryLow
	}
	meta.SetStatusCondition(&isvc.Status.Conditions, metav1.Condition{
		Type:               ConditionVMGuestMemoryPressure,
		Status:             status,
		ObservedGeneration: isvc.Generation,
		Reason:             reason,
		Message:            message,
	})
	return a.config.K8sClient.Status().Update(ctx, isvc)
}
