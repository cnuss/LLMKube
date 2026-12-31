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
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	discoveryv1 "k8s.io/api/discovery/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// These tests run the two engines of a 16 GiB Mac with --memory-fraction 0.8
// (a 12.8 GiB budget) through the real start, watchdog, eviction, restart and
// preemption paths:
//
//   - qwen: llama.cpp under spec.executor vz, priority critical,
//     evictionProtection, charged 10.78 GiB (a 4.4 GiB GGUF, the default
//     4 GiB guest and the unresolved image's 1 GiB root filesystem). The
//     watchdog measures it as its VM process plus that VM's VirtualMachine
//     service.
//   - laya: a MetalRuntime engine run from an OCI image (spec.image, no
//     binary, no daemon), priority batch, charged the 1.5 GiB its
//     spec.resources.memory sets, which names its model in ModelID.

const (
	scenarioTotal      = 16 << 30
	scenarioQwenVMPID  = 5010
	scenarioQwenVMXPC  = 5101
	scenarioLayaPID    = 4242
	scenarioQwenCharge = 10.78
	scenarioLayaCharge = 1.5
)

// pidExecutor is a recordingExecutor whose engines run as pid.
type pidExecutor struct {
	*recordingExecutor
	pid int
}

func (e *pidExecutor) StartProcess(ctx context.Context, cfg ExecutorConfig) (*ManagedProcess, error) {
	proc, err := e.recordingExecutor.StartProcess(ctx, cfg)
	if proc != nil {
		proc.PID = e.pid
	}
	return proc, err
}

// metalRuntimeEngineExecutor is an imageRecordingExecutor whose engines carry
// their MetalRuntime and served model name as MetalRuntimeExecutor's do.
type metalRuntimeEngineExecutor struct {
	*imageRecordingExecutor
}

func (e *metalRuntimeEngineExecutor) StartProcess(ctx context.Context, cfg ExecutorConfig) (*ManagedProcess, error) {
	proc, err := e.imageRecordingExecutor.StartProcess(ctx, cfg)
	if proc != nil && cfg.MetalRuntime != nil {
		proc.ModelID = metalRuntimeServedName(cfg)
		proc.MetalRuntime = &metalRuntimeEngine{Name: cfg.MetalRuntime.Name, Daemon: cfg.MetalRuntime.isDaemon()}
	}
	return proc, err
}

// scenarioProvider is the 16 GiB host: qwen's VM process and its
// VirtualMachine service, and laya's engine process.
func scenarioProvider() *vmGuestMockProvider {
	return &vmGuestMockProvider{
		mockMemoryProvider: mockMemoryProvider{
			totalBytes: scenarioTotal, availableBytes: 8 << 30,
			processFootprint: map[int]uint64{
				scenarioQwenVMPID: gib(0.5), scenarioQwenVMXPC: gib(10.3), scenarioLayaPID: gib(1.5),
			},
		},
		table: virtualMachineServiceTable{
			servicePIDs: func() ([]int, error) { return []int{scenarioQwenVMXPC}, nil },
			responsiblePID: func(pid int) (int, error) {
				if pid == scenarioQwenVMXPC {
					return scenarioQwenVMPID, nil
				}
				return 0, errors.New("no such process")
			},
		},
	}
}

// scenarioModel is a Metal GGUF Model whose only size signal is status.size.
func scenarioModel(name, size string) *inferencev1alpha1.Model {
	return &inferencev1alpha1.Model{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "default"},
		Spec: inferencev1alpha1.ModelSpec{Source: "https://example.invalid/" + name + ".gguf", Format: "gguf",
			Hardware: &inferencev1alpha1.HardwareSpec{Accelerator: "metal"}},
		Status: inferencev1alpha1.ModelStatus{Size: size},
	}
}

// scenario is the homelab agent with both engines started.
type scenario struct {
	a        *MetalAgent
	provider *vmGuestMockProvider
	watchdog *MemoryWatchdog
	qwen     *inferencev1alpha1.InferenceService
	laya     *inferencev1alpha1.InferenceService
	qwenVM   *pidExecutor
	layaExec *recordingExecutor
	clock    *time.Time
}

func newScenario(t *testing.T, evictionEnabled, preemptionEnabled bool) *scenario {
	t.Helper()
	host := engineImageRegistry(t)
	digest := pushEngineImage(t, host+"/laya:1", hostEngineImage(t, "echo laya\n"))

	qwen := refusalISVC("qwen")
	qwen.Spec.ModelRef = "qwen-model"
	qwen.Spec.Runtime = runtimeLlamaCPP
	qwen.Spec.Executor = inferencev1alpha1.ExecutorVZ
	qwen.Spec.Priority = "critical"
	qwen.Spec.EvictionProtection = ptr.To(true)
	laya := metalRuntimeISVC("laya", "laya")
	laya.Spec.ModelRef = "laya-model"
	laya.Spec.Image = host + "/laya:1@" + digest.String()
	laya.Spec.Priority = "batch"
	laya.Spec.Resources = &inferencev1alpha1.InferenceResourceRequirements{Memory: "1536Mi"}

	a, layaExec := imageAgent(t, qwen, laya, scenarioModel("qwen-model", "4.4 GiB"),
		scenarioModel("laya-model", "0.8 GiB"), testMetalRuntime("laya", "", "--port", "{port}"))
	s := &scenario{a: a, provider: scenarioProvider(), qwen: qwen, laya: laya, layaExec: layaExec,
		qwenVM: &pidExecutor{recordingExecutor: &recordingExecutor{}, pid: scenarioQwenVMPID}}
	a.vmExecutor = s.qwenVM
	a.metalRuntimeExecutor = &metalRuntimeEngineExecutor{
		imageRecordingExecutor: &imageRecordingExecutor{recordingExecutor: layaExec, engineImages: a.engineImages},
	}
	a.memoryProvider = s.provider
	a.memoryFraction = 0.8
	a.config.EvictionEnabled = evictionEnabled
	a.config.MemoryPreemptionEnabled = preemptionEnabled
	a.config.WatchdogConfig = &MemoryWatchdogConfig{Interval: 10 * time.Second, WarningThreshold: 0.20,
		CriticalThreshold: 0.10}
	now := time.Date(2026, 12, 30, 12, 0, 0, 0, time.UTC)
	s.clock = &now
	a.now = func() time.Time { return *s.clock }
	s.watchdog = NewMemoryWatchdog(s.provider, a.processMemInfoSnapshot,
		func(level MemoryPressureLevel, stats MemoryStats) {
			a.handleMemoryPressure(context.Background(), level, stats)
		}, *a.config.WatchdogConfig, newNopLogger())
	s.watchdog.wantNormal = a.hasEvictedWaiting

	for _, isvc := range []*inferencev1alpha1.InferenceService{qwen, laya} {
		if err := a.ensureProcess(context.Background(), isvc); err != nil {
			t.Fatalf("start %s: %v", isvc.Name, err)
		}
	}
	s.requireCharge(t, "qwen", scenarioQwenCharge)
	s.requireCharge(t, "laya", scenarioLayaCharge)
	if p := s.process("laya"); p.MetalRuntime == nil || p.MetalRuntime.Daemon || p.ModelID == "" ||
		p.EngineImageDigest != digest.String() {
		t.Fatalf("laya = %+v, want a MetalRuntime image engine naming its model", p)
	}
	if p := s.process("qwen"); p.Executor != inferencev1alpha1.ExecutorVZ || !p.EvictionProtection {
		t.Fatalf("qwen = %+v, want a protected vz engine", p)
	}
	return s
}

// process returns name's running engine, or nil.
func (s *scenario) process(name string) *ManagedProcess {
	s.a.mu.RLock()
	defer s.a.mu.RUnlock()
	return s.a.processes["default/"+name]
}

// requireCharge fails unless name runs charged about chargeGiB.
func (s *scenario) requireCharge(t *testing.T, name string, chargeGiB float64) {
	t.Helper()
	p := s.process(name)
	if p == nil {
		t.Fatalf("%s is not running", name)
	}
	if got := float64(p.AdmittedBytes) / (1 << 30); got < chargeGiB-0.02 || got > chargeGiB+0.02 {
		t.Fatalf("%s is charged %.2f GiB, want about %.2f", name, got, chargeGiB)
	}
}

// sample sets available memory, runs one watchdog sample and the restarts it
// queued.
func (s *scenario) sample(availGiB float64) {
	s.provider.availableBytes = gib(availGiB)
	s.watchdog.sample()
	s.a.runDueRestarts(context.Background())
}

// normalFor samples availGiB as often as the watchdog would for d.
func (s *scenario) normalFor(d time.Duration, availGiB float64) {
	for elapsed := time.Duration(0); elapsed < d; elapsed += 10 * time.Second {
		s.sample(availGiB)
		*s.clock = s.clock.Add(10 * time.Second)
	}
	s.sample(availGiB)
}

// TestHomelabScenario_CriticalPressureEvictsLaya: at Critical, laya is
// evicted and qwen never is; laya's endpoint is not ready when its stop
// starts; laya stays down while available memory less its charge is under
// the 20% Warning floor, and comes back after 2 minutes at Normal with room.
func TestHomelabScenario_CriticalPressureEvictsLaya(t *testing.T) {
	s := newScenario(t, true, false)
	readyAtStop := true
	s.layaExec.onStop = func() { readyAtStop, _ = endpointReady(t, s.a.config.K8sClient, "laya") }

	s.sample(1.5) // 9.4% available: Critical
	if s.process("laya") != nil || !s.a.isPressureBlocked("default/laya") {
		t.Fatal("laya was not evicted at Critical")
	}
	if readyAtStop {
		t.Error("laya's endpoint was still Ready while its engine stopped")
	}
	err := s.a.config.K8sClient.Get(context.Background(),
		types.NamespacedName{Namespace: "default", Name: "laya"}, &discoveryv1.EndpointSlice{})
	if !apierrors.IsNotFound(err) {
		t.Errorf("laya's EndpointSlice after the eviction: %v, want NotFound", err)
	}
	for range 5 {
		s.sample(1.0)
	}
	if s.process("qwen") == nil || len(s.qwenVM.stopped) != 0 {
		t.Fatal("qwen was evicted")
	}

	// 4.5 GiB is Normal, but 4.5 - 1.5 leaves under the 3.2 GiB floor.
	s.normalFor(5*time.Minute, 4.5)
	if s.process("laya") != nil {
		t.Fatal("laya came back with 3 GiB left after its restart, under the 3.2 GiB floor")
	}

	// Warning: the settle starts over, from the watchdog's third Normal
	// sample in a row, 20 seconds after the first.
	s.sample(3.0)
	s.normalFor(2*time.Minute, 5.0)
	if s.process("laya") != nil {
		t.Fatal("laya came back 2 minutes after the Warning sample, before 2 minutes at Normal")
	}
	s.normalFor(20*time.Second, 5.0)
	if s.process("laya") == nil {
		t.Fatal("laya did not come back after 2 minutes at Normal with room")
	}
	s.requireCharge(t, "laya", scenarioLayaCharge)
	if ready, _ := endpointReady(t, s.a.config.K8sClient, "laya"); !ready {
		t.Error("laya's endpoint is not Ready after its restart")
	}
}

// restartQwenLarger edits qwen's guest memory up 1 GiB and reconciles it, the
// restart that re-admits it charged 11.78 GiB: 13.28 GiB next to laya.
func (s *scenario) restartQwenLarger(t *testing.T) error {
	t.Helper()
	fresh := &inferencev1alpha1.InferenceService{}
	if err := s.a.config.K8sClient.Get(context.Background(),
		types.NamespacedName{Namespace: "default", Name: "qwen"}, fresh); err != nil {
		t.Fatalf("get qwen: %v", err)
	}
	fresh.Spec.Resources = &inferencev1alpha1.InferenceResourceRequirements{Memory: "5Gi"}
	if err := s.a.config.K8sClient.Update(context.Background(), fresh); err != nil {
		t.Fatalf("update qwen: %v", err)
	}
	return s.a.ensureProcess(context.Background(), fresh)
}

// TestHomelabScenario_QwenRestartPreemptsLaya: qwen's restart that no longer
// fits next to laya stops laya and starts; laya says qwen preempted it, and
// laya's own start cannot preempt qwen back. A restart that still fits next
// to laya leaves laya running.
func TestHomelabScenario_QwenRestartPreemptsLaya(t *testing.T) {
	s := newScenario(t, false, true)

	if err := s.a.deleteProcess(context.Background(), "default/qwen"); err != nil {
		t.Fatalf("stop qwen: %v", err)
	}
	if err := s.a.ensureProcess(context.Background(), s.qwen); err != nil {
		t.Fatalf("qwen's restart at the same charge: %v", err)
	}
	if s.process("laya") == nil || s.a.isPressureBlocked("default/laya") {
		t.Fatal("qwen's restart at 10.78 GiB, which fits next to laya, preempted laya")
	}

	if err := s.restartQwenLarger(t); err != nil {
		t.Fatalf("qwen's restart at 11.78 GiB: %v", err)
	}
	s.requireCharge(t, "qwen", scenarioQwenCharge+1)
	if s.process("laya") != nil || !s.a.isPressureBlocked("default/laya") {
		t.Fatal("laya is still running next to qwen's 11.78 GiB")
	}
	status, msg := schedulingStatus(t, s.a, "laya")
	if status != EventReasonPreemptedForMemory || !strings.Contains(msg, "default/qwen") {
		t.Errorf("laya's status = %q %q, want %s naming default/qwen", status, msg, EventReasonPreemptedForMemory)
	}

	if err := s.a.ensureProcess(context.Background(), s.laya); err != nil {
		t.Fatalf("laya's reconcile: %v", err)
	}
	_, _, err := s.a.checkMemoryAdmission(context.Background(), s.laya, scenarioModel("laya-model", "0.8 GiB"),
		2048, "", "")
	if err == nil {
		t.Error("laya was admitted next to qwen's 11.78 GiB on the 12.8 GiB budget")
	}
	s.normalFor(3*time.Minute, 8.0)
	if s.process("laya") != nil || s.process("qwen") == nil || len(s.qwenVM.stopped) != 2 {
		t.Errorf("laya running = %v, qwen running = %v, qwen stops = %d; want laya down and qwen up",
			s.process("laya") != nil, s.process("qwen") != nil, len(s.qwenVM.stopped))
	}
}

// TestHomelabScenario_QwenRestartRefusedWithoutPreemption: with preemption
// off, the same restart is refused InsufficientMemory and laya keeps running.
func TestHomelabScenario_QwenRestartRefusedWithoutPreemption(t *testing.T) {
	s := newScenario(t, false, false)

	if err := s.restartQwenLarger(t); err == nil {
		t.Fatal("qwen's restart at 11.78 GiB was admitted next to laya with preemption off")
	}
	if status, _ := schedulingStatus(t, s.a, "qwen"); status != EventReasonInsufficientMemory {
		t.Errorf("qwen's status = %q, want %q", status, EventReasonInsufficientMemory)
	}
	if s.process("qwen") != nil || s.process("laya") == nil || !slices.Equal(s.layaExec.stopped, nil) {
		t.Errorf("qwen running = %v, laya running = %v, laya stops = %v; want only laya running",
			s.process("qwen") != nil, s.process("laya") != nil, s.layaExec.stopped)
	}
}
