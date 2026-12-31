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
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"k8s.io/utils/ptr"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// engineMemoryLimitSampleInterval is the watchdog's default interval.
const engineMemoryLimitSampleInterval = 10 * time.Second

// newEngineMemoryLimitFixture is a restartFixture whose engine was admitted
// with chargeBytes, under the default engine memory limit.
func newEngineMemoryLimitFixture(t *testing.T, name string, chargeBytes uint64) *restartFixture {
	t.Helper()
	f := newRestartFixture(t, name)
	f.agent.config.EngineMemoryLimit = &EngineMemoryLimitConfig{
		Factor: DefaultEngineMemoryLimitFactor, Window: DefaultEngineMemoryLimitWindow,
	}
	f.tracked().AdmittedBytes = chargeBytes
	return f
}

// sampleFootprint feeds samples watchdog samples of footprintBytes for the
// fixture's engine, engineMemoryLimitSampleInterval apart, the first at the
// fixture's current time.
func (f *restartFixture) sampleFootprint(samples int, footprintBytes uint64) {
	for i := range samples {
		if i > 0 {
			f.advance(engineMemoryLimitSampleInterval)
		}
		f.agent.enforceEngineMemoryLimits(context.Background(), map[string]uint64{f.key: footprintBytes})
	}
}

// eventMessages drains the recorder and returns the messages of the events
// with reason.
func (f *restartFixture) eventMessages(reason string) []string {
	var messages []string
	for {
		select {
		case e := <-f.rec.Events:
			if _, message, ok := strings.Cut(e, " "+reason+" "); ok {
				messages = append(messages, message)
			}
		default:
			return messages
		}
	}
}

func TestEngineMemoryLimitBytes(t *testing.T) {
	for _, tc := range []struct {
		name          string
		charge        uint64
		factor        float64
		wantLimitMiB  uint64
		wantLimitNote string
	}{
		{"factor above the floor", 8 << 30, 1.5, 12 << 10, "1.5 times 8 GiB"},
		{"floor above the factor", 200 << 20, 1.5, 712, "200 MiB plus 512 MiB"},
		{"factor of one", 4 << 30, 1, 4<<10 + 512, "4 GiB plus 512 MiB"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := engineMemoryLimitBytes(tc.charge, tc.factor) >> 20; got != tc.wantLimitMiB {
				t.Errorf("limit = %d MiB, want %d MiB (%s)", got, tc.wantLimitMiB, tc.wantLimitNote)
			}
		})
	}
}

// An engine over its limit for less than the window keeps running; one over
// it on every sample for the window is stopped, restarted on the restart
// path, counted and reported.
func TestEngineMemoryLimit_RestartsAfterTheWindow(t *testing.T) {
	f := newEngineMemoryLimitFixture(t, "limit-window", 4<<30)
	restartsBefore := testutil.ToFloat64(engineMemoryLimitRestartsTotal.WithLabelValues(f.isvc.Name, "default"))
	samplesInWindow := int(DefaultEngineMemoryLimitWindow / engineMemoryLimitSampleInterval)

	// A spike of one window's worth of samples less one, then a sample back
	// under the limit, starts the window again.
	f.sampleFootprint(samplesInWindow, 7<<30)
	f.advance(engineMemoryLimitSampleInterval)
	f.sampleFootprint(1, 5<<30)
	f.advance(engineMemoryLimitSampleInterval)
	f.sampleFootprint(samplesInWindow, 7<<30)
	if got := f.exec.recorded(); len(got) != 0 {
		t.Fatalf("executor calls = %v after spikes shorter than the window, want none", got)
	}

	f.advance(engineMemoryLimitSampleInterval)
	f.sampleFootprint(1, 7<<30)

	if got, want := f.exec.recorded(), []string{"stop 1111"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("executor calls = %v once over the limit for the window, want %v", got, want)
	}
	if p := f.tracked(); p != nil {
		t.Fatalf("engine PID %d still tracked after its memory limit restart", p.PID)
	}
	f.agent.runDueRestarts(context.Background())
	if p := f.tracked(); p == nil || p.PID != 1 {
		t.Fatalf("tracked process after the restart = %+v, want the replacement (PID 1)", p)
	}
	if got := testutil.ToFloat64(engineMemoryLimitRestartsTotal.WithLabelValues(f.isvc.Name, "default")) -
		restartsBefore; got != 1 {
		t.Errorf("engine_memory_limit_restarts_total grew by %v, want 1", got)
	}
	messages := f.eventMessages(EventReasonEngineMemoryLimitExceeded)
	if len(messages) != 1 {
		t.Fatalf("%s events = %q, want one", EventReasonEngineMemoryLimitExceeded, messages)
	}
	for _, want := range []string{"7.0 GB", "6.0 GB", "1.5 times", "4.0 GB charge", "2m0s"} {
		if !strings.Contains(messages[0], want) {
			t.Errorf("event message %q does not name %q (footprint, limit, factor, charge, time over)",
				messages[0], want)
		}
	}
}

// The floor keeps a small engine running through an overshoot of its factor
// smaller than engineMemoryLimitMinimumOvershoot.
func TestEngineMemoryLimit_FloorKeepsSmallEngine(t *testing.T) {
	f := newEngineMemoryLimitFixture(t, "limit-floor", 200<<20)
	samplesPastWindow := int(DefaultEngineMemoryLimitWindow/engineMemoryLimitSampleInterval) + 2

	f.sampleFootprint(samplesPastWindow, 700<<20)
	if got := f.exec.recorded(); len(got) != 0 {
		t.Fatalf("executor calls = %v for 700 MiB against a 200 MiB charge, want none: under its 712 MiB limit", got)
	}
	f.sampleFootprint(samplesPastWindow, 800<<20)
	if got := f.exec.recorded(); !reflect.DeepEqual(got, []string{"stop 1111"}) {
		t.Errorf("executor calls = %v for 800 MiB against a 200 MiB charge, want the engine stopped", got)
	}
}

// spec.engineMemoryLimit opts a service out, or replaces the agent's factor.
func TestEngineMemoryLimit_ServiceOverride(t *testing.T) {
	samplesPastWindow := int(DefaultEngineMemoryLimitWindow/engineMemoryLimitSampleInterval) + 2

	disabled := newEngineMemoryLimitFixture(t, "limit-disabled", 4<<30)
	disabled.tracked().EngineMemoryLimit = &inferencev1alpha1.EngineMemoryLimitSpec{Disabled: true}
	disabled.sampleFootprint(samplesPastWindow, 40<<30)
	if got := disabled.exec.recorded(); len(got) != 0 {
		t.Errorf("executor calls = %v for an opted-out service, want none", got)
	}

	raised := newEngineMemoryLimitFixture(t, "limit-raised", 4<<30)
	raised.tracked().EngineMemoryLimit = &inferencev1alpha1.EngineMemoryLimitSpec{Factor: ptr.To(3.0)}
	raised.sampleFootprint(samplesPastWindow, 11<<30)
	if got := raised.exec.recorded(); len(got) != 0 {
		t.Errorf("executor calls = %v for 11 GiB under a 12 GiB limit (factor 3), want none", got)
	}
	raised.sampleFootprint(samplesPastWindow, 13<<30)
	if got := raised.exec.recorded(); !reflect.DeepEqual(got, []string{"stop 1111"}) {
		t.Errorf("executor calls = %v for 13 GiB over a 12 GiB limit (factor 3), want the engine stopped", got)
	}
}

// The limit skips an engine whose charge it cannot trust: none, or an adopted
// engine's recorded charge before its re-estimate, and a model in a shared
// daemon, whose footprint is not one model's.
func TestEngineMemoryLimit_SkipsEnginesWithoutACharge(t *testing.T) {
	samplesPastWindow := int(DefaultEngineMemoryLimitWindow/engineMemoryLimitSampleInterval) + 2
	for _, tc := range []struct {
		name   string
		mutate func(p *ManagedProcess)
	}{
		{"no charge", func(p *ManagedProcess) { p.AdmittedBytes = 0 }},
		{"adopted, not re-estimated", func(p *ManagedProcess) { p.Adopted = true }},
		{"Ollama model", func(p *ManagedProcess) { p.ModelID = "qwen3:8b"; p.Runtime = runtimeOllama }},
		{"oMLX model", func(p *ManagedProcess) { p.ModelID = "qwen3-8b"; p.Runtime = runtimeOMLX }},
		{"daemon MetalRuntime model", func(p *ManagedProcess) {
			p.ModelID = "qwen3-8b"
			p.MetalRuntime = &metalRuntimeEngine{Name: "laya-daemon", Daemon: true}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newEngineMemoryLimitFixture(t, "limit-skip", 4<<30)
			tc.mutate(f.tracked())
			f.sampleFootprint(samplesPastWindow, 40<<30)
			if got := f.exec.recorded(); len(got) != 0 {
				t.Errorf("executor calls = %v, want none", got)
			}
		})
	}

	reestimated := newEngineMemoryLimitFixture(t, "limit-reestimated", 4<<30)
	reestimated.tracked().Adopted = true
	reestimated.tracked().AdmissionReestimated = true
	reestimated.sampleFootprint(samplesPastWindow, 40<<30)
	if p := reestimated.tracked(); p != nil {
		t.Errorf("adopted engine PID %d past its re-estimate still tracked over its limit, want it stopped", p.PID)
	}
}

// A vz engine is measured as its vm process plus the VirtualMachine service
// it is responsible for; the watchdog's sample drives the limit.
func TestEngineMemoryLimit_VZEngineCountsItsVirtualMachineService(t *testing.T) {
	f := newEngineMemoryLimitFixture(t, "limit-vz", 5<<30)
	vmEngine := f.tracked()
	vmEngine.PID = 10
	vmEngine.Executor = inferencev1alpha1.ExecutorVZ
	provider := &vmGuestMockProvider{
		mockMemoryProvider: mockMemoryProvider{
			totalBytes: 16 * gibibyte, availableBytes: 8 * gibibyte,
			processFootprint: map[int]uint64{10: gibibyte, 101: 7 * gibibyte, 103: 9 * gibibyte},
		},
		table: twoVMsAndDockerTable(),
	}
	w := NewMemoryWatchdog(provider, f.agent.processMemInfoSnapshot, nil, defaultTestConfig(), testLogger())
	var sampled map[string]uint64
	w.onEngineFootprints = func(footprints map[string]uint64) {
		sampled = footprints
		f.agent.enforceEngineMemoryLimits(context.Background(), footprints)
	}

	for i := range int(DefaultEngineMemoryLimitWindow/engineMemoryLimitSampleInterval) + 1 {
		if i > 0 {
			f.advance(engineMemoryLimitSampleInterval)
		}
		w.sample()
	}

	if got, want := sampled[f.key], 8*gibibyte; got != want {
		t.Errorf("vz engine footprint = %d GiB, want 8: its vm process and its own service, not Docker's",
			got/gibibyte)
	}
	if got := f.exec.recorded(); !reflect.DeepEqual(got, []string{"stop 10"}) {
		t.Errorf("executor calls = %v for 8 GiB over the 7.5 GiB limit of a 5 GiB charge, want the engine stopped",
			got)
	}
}

// An edit to spec.engineMemoryLimit reaches the running engine without a
// restart, as spec.evictionProtection does.
func TestEngineMemoryLimit_SpecEditReachesTheRunningEngine(t *testing.T) {
	f := newEngineMemoryLimitFixture(t, "limit-edit", 4<<30)
	edited := f.isvc.DeepCopy()
	edited.Spec.EngineMemoryLimit = &inferencev1alpha1.EngineMemoryLimitSpec{Disabled: true}

	f.agent.refreshEvictionPolicy(f.key, edited)

	if got := f.tracked().EngineMemoryLimit; got == nil || !got.Disabled {
		t.Fatalf("engine's memory limit override = %+v, want the edit's opt-out", got)
	}
	edited.Spec.EngineMemoryLimit.Disabled = false
	if f.tracked().EngineMemoryLimit.Disabled != true {
		t.Error("the engine's override aliases the InferenceService's: want a copy")
	}
}

// An engine whose process the agent owns is limited whatever model ID it
// serves under: a native MetalRuntime engine, mlx-server, TensorFold and
// vllm-swift all set one.
func TestEngineMemoryLimit_LimitsOwnedEnginesWithAModelID(t *testing.T) {
	samplesPastWindow := int(DefaultEngineMemoryLimitWindow/engineMemoryLimitSampleInterval) + 2
	for _, tc := range []struct {
		name   string
		mutate func(p *ManagedProcess)
	}{
		{"native MetalRuntime engine", func(p *ManagedProcess) {
			p.ModelID = "qwen3-8b"
			p.MetalRuntime = &metalRuntimeEngine{Name: "laya"}
		}},
		{"mlx-server", func(p *ManagedProcess) { p.ModelID = "qwen3-8b"; p.Runtime = runtimeMLXServer }},
		{"TensorFold", func(p *ManagedProcess) { p.ModelID = "qwen3-8b"; p.Runtime = runtimeTensorFold }},
		{"vllm-swift", func(p *ManagedProcess) { p.ModelID = "qwen3-8b"; p.Runtime = runtimeVLLMSwift }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newEngineMemoryLimitFixture(t, "limit-owned", 4<<30)
			tc.mutate(f.tracked())
			f.sampleFootprint(samplesPastWindow, 40<<30)
			if p := f.tracked(); p != nil {
				t.Fatalf("engine PID %d still tracked at 40 GiB over its 6 GiB limit, want it stopped for restart", p.PID)
			}
			if len(f.eventMessages(EventReasonEngineMemoryLimitExceeded)) != 1 {
				t.Errorf("want one %s event", EventReasonEngineMemoryLimitExceeded)
			}
		})
	}
}
