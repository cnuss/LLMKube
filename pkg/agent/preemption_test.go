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
	"slices"
	"strings"
	"testing"
	"time"

	discoveryv1 "k8s.io/api/discovery/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/record"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// The preemption tests run on the cumulative admission host: a 48 GiB budget,
// and a "33.0 GiB" Model that estimates at 40.1 GiB, so a start fits once
// 7.9 GiB or less is committed to the others.

// preemptionISVC is a cumulative-admission service at priority.
func preemptionISVC(name, priority string) *inferencev1alpha1.InferenceService {
	isvc := cumulativeISVC(name)
	isvc.Spec.Priority = priority
	return isvc
}

// preemptionAgent is a cumulative-admission agent with preemption on and a
// watchdog configured, whose engines stop through a stub executor.
func preemptionAgent(
	t *testing.T, isvcs ...*inferencev1alpha1.InferenceService,
) (*MetalAgent, *record.FakeRecorder) {
	t.Helper()
	watchdog := &MemoryWatchdogConfig{Interval: time.Second, WarningThreshold: 0.20, CriticalThreshold: 0.10}
	a, rec := newCumulativeAgent(t, MetalAgentConfig{MemoryPreemptionEnabled: true, WatchdogConfig: watchdog},
		isvcs...)
	a.executors[runtimeLlamaServer] = stubExecutor{}
	a.registry = NewServiceRegistry(a.config.K8sClient, "", newNopLogger(), "")
	return a, rec
}

// runEngine stores a running engine for isvc charged chargeGiB.
func runEngine(a *MetalAgent, isvc *inferencev1alpha1.InferenceService, chargeGiB float64) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.processes["default/"+isvc.Name] = &ManagedProcess{
		Name: isvc.Name, Namespace: "default", PID: 4242, Port: 18080, Runtime: runtimeLlamaServer,
		Priority: isvc.Spec.Priority, SpecHash: computeSpecHash(isvc), AdmittedBytes: gib(chargeGiB),
		Healthy: true, StartedAt: time.Now(),
	}
}

// admitQwen runs checkMemoryAdmission for qwen's 40.1 GiB estimate.
func admitQwen(a *MetalAgent, qwen *inferencev1alpha1.InferenceService) error {
	_, _, err := a.checkMemoryAdmission(context.Background(), qwen, sizedModel("33.0 GiB"), 2048, "", "")
	return err
}

func TestPickPreemptionVictims(t *testing.T) {
	process := func(priority string, chargeGiB float64) *ManagedProcess {
		return &ManagedProcess{Priority: priority, AdmittedBytes: gib(chargeGiB)}
	}
	// fitsWhenFreed fits once the stopped engines' charges reach needGiB.
	fitsWhenFreed := func(processes map[string]*ManagedProcess, needGiB float64) func(map[string]bool) bool {
		return func(stopped map[string]bool) bool {
			var freed uint64
			for key := range stopped {
				freed += processes[key].AdmittedBytes
			}
			return freed >= gib(needGiB)
		}
	}
	tests := []struct {
		name      string
		processes map[string]*ManagedProcess
		needGiB   float64
		want      []string
	}{
		{"lowest priority first", map[string]*ManagedProcess{
			"low": process("low", 5), "batch": process("batch", 5),
		}, 4, []string{"batch"}},
		{"largest charge first within a priority", map[string]*ManagedProcess{
			"small": process("batch", 2), "large": process("batch", 6),
		}, 4, []string{"large"}},
		{"key breaks a tie", map[string]*ManagedProcess{
			"b": process("batch", 5), "a": process("batch", 5),
		}, 4, []string{"a"}},
		{"several when one is not enough", map[string]*ManagedProcess{
			"batch": process("batch", 3), "low": process("low", 3),
		}, 5, []string{"batch", "low"}},
		{"a victim the start fits without is spared", map[string]*ManagedProcess{
			"batch": process("batch", 1), "low": process("low", 8),
		}, 6, []string{"low"}},
		{"equal and higher priority are never stopped", map[string]*ManagedProcess{
			"normal": process("normal", 20), "critical": process("critical", 20), "batch": process("batch", 1),
		}, 4, nil},
		{"protected, shared-daemon and unsized engines are never stopped", map[string]*ManagedProcess{
			"protected": {Priority: "batch", AdmittedBytes: gib(10), EvictionProtection: true},
			"ollama":    {Priority: "batch", AdmittedBytes: gib(10), Runtime: runtimeOllama},
			"unsized":   {Priority: "batch"},
		}, 4, nil},
		{"the preemptor itself is never a victim", map[string]*ManagedProcess{
			"preemptor": process("batch", 10),
		}, 4, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := pickPreemptionVictims(tt.processes, "preemptor", "normal", fitsWhenFreed(tt.processes, tt.needGiB))
			if !slices.Equal(got, tt.want) {
				t.Errorf("pickPreemptionVictims = %v, want %v", got, tt.want)
			}
		})
	}
}

// TestCheckMemoryAdmission_PreemptsLowerPriorityEngine is the homelab case: a
// high-priority start that does not fit next to a batch engine stops the batch
// engine and is admitted, and the batch service says who stopped it.
func TestCheckMemoryAdmission_PreemptsLowerPriorityEngine(t *testing.T) {
	qwen, laya := preemptionISVC("qwen", "high"), preemptionISVC("laya", "batch")
	a, rec := preemptionAgent(t, qwen, laya)
	runEngine(a, laya, 10)

	if err := admitQwen(a, qwen); err != nil {
		t.Fatalf("qwen refused although stopping batch laya makes it fit: %v", err)
	}

	if slices.Contains(runningKeys(a), "default/laya") {
		t.Error("laya is still running")
	}
	a.mu.RLock()
	blocked, isBlocked := a.pressureBlocked["default/laya"]
	_, reserved := a.reservedMemory["default/qwen"]
	a.mu.RUnlock()
	if !isBlocked || blocked.preemptor != "default/qwen" || blocked.charge != gib(10) {
		t.Errorf("laya's block = %+v (blocked %v), want one naming default/qwen with a 10 GiB charge", blocked, isBlocked)
	}
	if !reserved {
		t.Error("qwen's admission holds no reservation")
	}
	status, msg := schedulingStatus(t, a, "laya")
	if status != EventReasonPreemptedForMemory || !strings.Contains(msg, "default/qwen") ||
		!strings.Contains(msg, "priority high") {
		t.Errorf("laya's status = %q %q, want %s naming default/qwen and its priority",
			status, msg, EventReasonPreemptedForMemory)
	}
	events := drainEvents(rec)
	if !slices.ContainsFunc(events, func(e string) bool {
		return strings.HasPrefix(e, "Warning "+EventReasonPreemptedForMemory) && strings.Contains(e, "default/qwen")
	}) {
		t.Errorf("events = %q, want a Warning %s naming default/qwen", events, EventReasonPreemptedForMemory)
	}
}

// TestCheckMemoryAdmission_DoesNotPreemptEqualOrHigherPriority: a start of
// the same or lower priority than what holds the budget is refused as before,
// and nothing is stopped.
func TestCheckMemoryAdmission_DoesNotPreemptEqualOrHigherPriority(t *testing.T) {
	for _, holder := range []string{"normal", "high", "critical"} {
		t.Run(holder, func(t *testing.T) {
			qwen, other := preemptionISVC("qwen", "normal"), preemptionISVC("other", holder)
			a, _ := preemptionAgent(t, qwen, other)
			runEngine(a, other, 10)

			if err := admitQwen(a, qwen); err == nil {
				t.Fatalf("qwen (normal) admitted by stopping a %s engine", holder)
			}
			if !slices.Contains(runningKeys(a), "default/other") || a.isPressureBlocked("default/other") {
				t.Errorf("the %s engine was stopped or blocked", holder)
			}
		})
	}
}

// TestCheckMemoryAdmission_PreemptsNothingWhenNotEnough: when stopping every
// lower-priority engine would still not make the start fit, none is stopped.
func TestCheckMemoryAdmission_PreemptsNothingWhenNotEnough(t *testing.T) {
	qwen := preemptionISVC("qwen", "high")
	batch, critical := preemptionISVC("batch", "batch"), preemptionISVC("critical", "critical")
	a, _ := preemptionAgent(t, qwen, batch, critical)
	runEngine(a, batch, 2)
	runEngine(a, critical, 8.5)

	if err := admitQwen(a, qwen); err == nil {
		t.Fatal("qwen admitted next to 8.5 GiB of critical charge, which no batch stop can free")
	}
	if got, want := runningKeys(a), []string{"default/batch", "default/critical"}; !slices.Equal(got, want) {
		t.Errorf("running = %v, want %v untouched", got, want)
	}
	if status, _ := schedulingStatus(t, a, "qwen"); status != EventReasonInsufficientMemory {
		t.Errorf("qwen's status = %q, want %q", status, EventReasonInsufficientMemory)
	}
}

// TestCheckMemoryAdmission_PreemptionOffRefuses: without
// --memory-preemption-enabled admission refuses as before.
func TestCheckMemoryAdmission_PreemptionOffRefuses(t *testing.T) {
	qwen, laya := preemptionISVC("qwen", "high"), preemptionISVC("laya", "batch")
	a, _ := preemptionAgent(t, qwen, laya)
	a.config.MemoryPreemptionEnabled = false
	runEngine(a, laya, 10)

	if err := admitQwen(a, qwen); err == nil {
		t.Fatal("qwen admitted with preemption off")
	}
	if !slices.Contains(runningKeys(a), "default/laya") {
		t.Error("laya was stopped with preemption off")
	}
}

// TestPreemptedService_ReturnsOnlyWhenItFits: the preempted service neither
// preempts the higher-priority one back nor restarts while that one holds the
// budget, however much memory is available, and restarts once it fits.
func TestPreemptedService_ReturnsOnlyWhenItFits(t *testing.T) {
	qwen, laya := preemptionISVC("qwen", "high"), preemptionISVC("laya", "batch")
	a, _ := preemptionAgent(t, qwen, laya)
	a.restartSettleTime = 0
	runEngine(a, laya, 10)
	if err := admitQwen(a, qwen); err != nil {
		t.Fatalf("qwen refused: %v", err)
	}
	a.releaseAdmission("default/qwen")
	runEngine(a, qwen, 40.1)

	_, _, err := a.checkMemoryAdmission(context.Background(), laya, sizedModel("8.0 GiB"), 2048, "", "")
	if err == nil {
		t.Fatal("laya admitted next to qwen")
	}
	if !slices.Contains(runningKeys(a), "default/qwen") {
		t.Fatal("laya's admission stopped the higher-priority qwen")
	}

	normal := func() {
		a.handleMemoryPressure(context.Background(), MemoryPressureNormal, MemoryStats{
			TotalMemory: cumulativeTotal, AvailableMemory: 60 << 30,
		})
	}
	normal()
	if !a.isPressureBlocked("default/laya") || restartPending(a, "default/laya") {
		t.Fatal("laya's restart was queued while qwen holds the budget its charge needs")
	}

	if err := a.deleteProcess(context.Background(), "default/qwen"); err != nil {
		t.Fatalf("stop qwen: %v", err)
	}
	normal()
	if a.isPressureBlocked("default/laya") || !restartPending(a, "default/laya") {
		t.Error("laya's restart was not queued once its charge fits")
	}
}

// TestCheckMemoryAdmission_PreemptionWithdrawsEndpointBeforeStop: callers
// stop being routed to a preempted engine before its stop starts, and its
// endpoint is gone once it has stopped.
func TestCheckMemoryAdmission_PreemptionWithdrawsEndpointBeforeStop(t *testing.T) {
	qwen, laya := preemptionISVC("qwen", "high"), preemptionISVC("laya", "batch")
	a, _ := preemptionAgent(t, qwen, laya)
	ex := &recordingExecutor{}
	a.executors[runtimeLlamaServer] = ex
	runEngine(a, laya, 10)
	if err := a.registry.RegisterEndpoint(context.Background(), laya, 18080); err != nil {
		t.Fatalf("register laya: %v", err)
	}
	readyAtStop := true
	ex.onStop = func() { readyAtStop, _ = endpointReady(t, a.config.K8sClient, "laya") }

	if err := admitQwen(a, qwen); err != nil {
		t.Fatalf("qwen refused: %v", err)
	}

	if len(ex.stopped) != 1 {
		t.Fatalf("stopped %d engine(s), want laya's", len(ex.stopped))
	}
	if readyAtStop {
		t.Error("laya's endpoint was still Ready while its engine stopped")
	}
	slice := &discoveryv1.EndpointSlice{}
	err := a.config.K8sClient.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: "laya"}, slice)
	if !apierrors.IsNotFound(err) {
		t.Errorf("get laya's EndpointSlice after the preemption: %v, want NotFound", err)
	}
}

// TestRefitServingBudgets_NeverPreempts: a serving engine whose charge no
// longer fits next to a lower-priority one is reported, and the lower-priority
// engine keeps running.
func TestRefitServingBudgets_NeverPreempts(t *testing.T) {
	model := sizedModel("33.0 GiB")
	qwen, laya := preemptionISVC("qwen", "high"), preemptionISVC("laya", "batch")
	a, _ := preemptionAgent(t, qwen, laya)
	if err := a.config.K8sClient.Create(context.Background(), model); err != nil {
		t.Fatalf("create Model: %v", err)
	}
	runEngine(a, qwen, 40.1)
	runEngine(a, laya, 10)

	a.refitServingBudgets(context.Background())

	if status, _ := schedulingStatus(t, a, "qwen"); status != EventReasonInsufficientMemory {
		t.Errorf("qwen's status = %q, want the %s serving report", status, EventReasonInsufficientMemory)
	}
	if got, want := runningKeys(a), []string{"default/laya", "default/qwen"}; !slices.Equal(got, want) {
		t.Errorf("running = %v, want %v: a serving report must not stop anything", got, want)
	}
}
