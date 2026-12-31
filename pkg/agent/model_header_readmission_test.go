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
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"k8s.io/apimachinery/pkg/types"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// qwen3_32BKVAtDefaultContext is the f16 KV cache of qwen3_32BShape at
// defaultContextSize.
const qwen3_32BKVAtDefaultContext = uint64(64 * 8 * defaultContextSize * (128 + 128) * 2)

// modelHeaderReadmissionFixture is an agent whose Model is not on disk and
// whose status has a size but no attention shape, so admission counts no KV
// cache; its executor stages the model by writing qwen3_32BShape's GGUF
// header into the model's store slot.
func modelHeaderReadmissionFixture(t *testing.T, totalMemoryBytes uint64) (
	*MetalAgent, *recordingExecutor, *inferencev1alpha1.InferenceService,
) {
	t.Helper()
	isvc := refusalISVC("embed")
	isvc.Spec.Mode = inferencev1alpha1.ServingModeEmbedding
	model := refusalModel()
	model.Status.Size = "4.0 KiB"
	a, ex, _ := refusalFixture(t, MetalAgentConfig{
		MemoryProvider: &mockMemoryProvider{totalBytes: totalMemoryBytes},
		MemoryFraction: 0.75,
	}, isvc, model)
	a.memoryCheckWarnOnly = false
	slot := modelCacheSlot(a.config.ModelStorePath, model.Name, model.Spec.Source)
	ex.stageModel = func() { writeTestGGUF(t, slot, qwen3_32BShape) }
	return a, ex, isvc
}

// A start admitted before the download lands, without a KV cache, is admitted
// again from the downloaded file's header before the engine starts, and its
// charge is the KV-inclusive estimate.
func TestEnsureProcess_ReadmitsWithModelHeaderBeforeStart(t *testing.T) {
	a, ex, isvc := modelHeaderReadmissionFixture(t, 2*oneGiB)

	if err := a.ensureProcess(context.Background(), isvc); err != nil {
		t.Fatalf("ensureProcess: %v", err)
	}
	if ex.lastCfg.ReadmitWithModelHeader == nil {
		t.Fatal("ExecutorConfig.ReadmitWithModelHeader is nil for a start admitted without a KV cache")
	}
	key := types.NamespacedName{Namespace: isvc.Namespace, Name: isvc.Name}.String()
	a.mu.Lock()
	process := a.processes[key]
	a.mu.Unlock()
	if process == nil {
		t.Fatal("no process stored after a re-admission that fits")
	}
	if process.servingCharge == nil || process.servingCharge.estimate.KVCacheBytes != qwen3_32BKVAtDefaultContext {
		t.Fatalf("serving charge = %+v, want the header's KV cache %d", process.servingCharge,
			qwen3_32BKVAtDefaultContext)
	}
	if process.AdmittedBytes != process.servingCharge.estimate.TotalBytes ||
		ex.lastCfg.AdmittedMemoryBytes != process.AdmittedBytes {
		t.Errorf("AdmittedBytes = %d, config AdmittedMemoryBytes = %d, want both the re-admitted %d",
			process.AdmittedBytes, ex.lastCfg.AdmittedMemoryBytes, process.servingCharge.estimate.TotalBytes)
	}
}

// A start whose KV cache, counted from the downloaded file's header, does not
// fit is refused with InsufficientMemory before the engine starts, and gives
// its reservation back.
func TestEnsureProcess_ReadmissionWithModelHeaderRefusesBeforeStart(t *testing.T) {
	a, _, isvc := modelHeaderReadmissionFixture(t, oneGiB)

	err := a.ensureProcess(context.Background(), isvc)
	if err == nil || !strings.Contains(err.Error(), "insufficient memory") {
		t.Fatalf("ensureProcess error = %v, want the re-admission's insufficient memory refusal", err)
	}
	updated := &inferencev1alpha1.InferenceService{}
	if getErr := a.config.K8sClient.Get(context.Background(),
		types.NamespacedName{Namespace: isvc.Namespace, Name: isvc.Name}, updated); getErr != nil {
		t.Fatalf("re-fetch InferenceService: %v", getErr)
	}
	if updated.Status.SchedulingStatus != EventReasonInsufficientMemory {
		t.Errorf("SchedulingStatus = %q, want %q", updated.Status.SchedulingStatus, EventReasonInsufficientMemory)
	}
	a.mu.Lock()
	processes, reserved := len(a.processes), len(a.reservedMemory)
	a.mu.Unlock()
	if processes != 0 || reserved != 0 {
		t.Errorf("processes = %d, reservations = %d after the refusal, want none", processes, reserved)
	}
}

// A start admitted with the KV cache counted is not admitted again.
func TestModelHeaderReadmission_NilWhenKVCacheCounted(t *testing.T) {
	a := &MetalAgent{}
	contextSize := defaultContextSize
	if got := a.modelHeaderReadmission(refusalISVC("svc"), refusalModel(), "", "",
		&MemoryEstimate{KVCacheBytes: 1}, &contextSize); got != nil {
		t.Error("modelHeaderReadmission is set for an estimate that counts the KV cache")
	}
}

// The llama.cpp executors run ReadmitWithModelHeader once the model is staged
// and start no engine when it fails.
func TestStartProcess_ReadmitWithModelHeaderRunsAfterStaging(t *testing.T) {
	refusal := errors.New("insufficient memory: estimated 1.0 GB required")
	for name, start := range map[string]func(t *testing.T, readmit func(context.Context, *ExecutorConfig) error) (
		spawnedMarker string, err error){
		"native": func(t *testing.T, readmit func(context.Context, *ExecutorConfig) error) (string, error) {
			modelPath := writeLocalModel(t, "m", "model.gguf")
			marker := filepath.Join(t.TempDir(), "spawned")
			bin := filepath.Join(t.TempDir(), "llama-server")
			if err := os.WriteFile(bin, []byte("#!/bin/sh\ntouch "+marker+"\nexec sleep 60\n"), 0o700); err != nil {
				t.Fatal(err)
			}
			e := NewMetalExecutor(bin, t.TempDir(), newNopLogger())
			e.SetPort(healthyPort(t))
			e.SetStartupTimeout(2 * time.Second)
			_, err := e.StartProcess(context.Background(), ExecutorConfig{
				Name: "isvc", Namespace: "ns", ModelSource: modelPath, ModelName: "m",
				ContextSize: defaultContextSize, ReadmitWithModelHeader: readmit,
			})
			return marker, err
		},
		"vz": func(t *testing.T, readmit func(context.Context, *ExecutorConfig) error) (string, error) {
			marker := filepath.Join(t.TempDir(), "spawned")
			e, cfg, _ := vmExecutorFixture(t, "touch "+marker+"\nexec sleep 60\n")
			cfg.ReadmitWithModelHeader = readmit
			_, err := e.StartProcess(context.Background(), cfg)
			return marker, err
		},
	} {
		t.Run(name, func(t *testing.T) {
			readmissions := 0
			marker, err := start(t, func(_ context.Context, _ *ExecutorConfig) error {
				readmissions++
				return refusal
			})
			var readmissionErr *ModelHeaderReadmissionError
			if !errors.As(err, &readmissionErr) || !errors.Is(err, refusal) {
				t.Fatalf("StartProcess error = %v, want the re-admission's refusal as a *ModelHeaderReadmissionError", err)
			}
			if readmissions != 1 {
				t.Errorf("ReadmitWithModelHeader ran %d times, want once", readmissions)
			}
			if _, statErr := os.Stat(marker); !os.IsNotExist(statErr) {
				t.Errorf("the engine started after a refused re-admission (stat err: %v)", statErr)
			}
		})
	}
}
