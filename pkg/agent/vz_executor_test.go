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
	"bytes"
	"context"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	"go.uber.org/zap"
	"go.uber.org/zap/zaptest/observer"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	v1 "github.com/google/go-containerregistry/pkg/v1"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/internal/controller"
	"github.com/defilantech/llmkube/internal/vz"
	"github.com/defilantech/llmkube/pkg/enginecontainer"
	"github.com/defilantech/llmkube/pkg/gguf"
)

// vmISVC is the service "svc" with spec.executor vz.
func vmISVC() *inferencev1alpha1.InferenceService {
	isvc := refusalISVC("svc")
	isvc.Spec.Executor = inferencev1alpha1.ExecutorVZ
	return isvc
}

func TestBuildVMEngineSpec_Defaults(t *testing.T) {
	spec, err := buildVMEngineSpec(vmISVC(), refusalModel())
	if err != nil {
		t.Fatalf("buildVMEngineSpec: %v", err)
	}
	if spec.Image != enginecontainer.LlamaCppVMImage || spec.Command != nil || spec.Env != nil ||
		spec.CPUs != defaultVMCPUs || spec.MemoryMiB != defaultVMMemoryBytes>>20 || !spec.MetalGPU {
		t.Errorf("spec = %+v, want the mtlv image, the image entrypoint, no env, default resources, the Metal GPU", spec)
	}
	args, _ := spec.Args("/models/m.gguf", "", attentionShape{})
	want := []string{"--model", "/models/m.gguf", "--host", enginecontainer.VMGuestSocketPath,
		"--alias", refusalModelName, "--n-gpu-layers", "99", "--metrics", "--ctx-size", "2048",
		"--load-mode", vmLoadMode, "--ctx-checkpoints", "0", "--cache-ram", "0"}
	if !slices.Equal(args, want) {
		t.Errorf("args = %v, want %v (no prompt cache or checkpoints for a model whose header gave no shape)",
			args, want)
	}
}

// vmHybridShape is a 32-block hybrid model whose 800 MiB of token embeddings
// stay in the guest and whose context checkpoints take 50 MiB each.
var vmHybridShape = attentionShape{
	LayerCount: 32, EmbeddingSize: 4096,
	TokenEmbeddingBytes: 800 << 20, RecurrentStatePerSeq: 50 << 20,
}

// vmPromptMemoryArgs renders the args of isvc with a 3 GiB guest for shape,
// and returns its --cache-ram and --ctx-checkpoints values, "" for a flag it
// lacks, failing on a flag it carries twice.
func vmPromptMemoryArgs(t *testing.T, isvc *inferencev1alpha1.InferenceService,
	shape attentionShape) (cacheRAM, ctxCheckpoints string) {
	t.Helper()
	isvc.Spec.Resources = &inferencev1alpha1.InferenceResourceRequirements{Memory: "3Gi"}
	spec, err := buildVMEngineSpec(isvc, refusalModel())
	if err != nil {
		t.Fatalf("buildVMEngineSpec: %v", err)
	}
	args, _ := spec.Args("/models/m.gguf", "", shape)
	value := func(flag string) string {
		found := ""
		for i, arg := range args {
			if arg != flag {
				continue
			}
			if found != "" {
				t.Fatalf("args %v carry %s twice", args, flag)
			}
			found = args[i+1]
		}
		return found
	}
	return value("--cache-ram"), value("--ctx-checkpoints")
}

// TestBuildVMEngineSpec_SizesPromptMemoryToTheGuest: llama-server's 8 GiB
// prompt cache and 32 checkpoints per slot default would fill a 3 GiB guest.
// The guest's 3072 MiB less 800 MiB of token embeddings, 512 MiB of engine
// buffers and 512 MiB reserved leave 1248 MiB: half of it, 624 MiB, holds
// 3 checkpoints of 50 MiB for each of the 4 default slots (600 MiB), and the
// cache gets the other 648 MiB.
func TestBuildVMEngineSpec_SizesPromptMemoryToTheGuest(t *testing.T) {
	cacheRAM, ctxCheckpoints := vmPromptMemoryArgs(t, vmISVC(), vmHybridShape)
	if cacheRAM != "648" || ctxCheckpoints != "3" {
		t.Errorf("--cache-ram %q --ctx-checkpoints %q, want 648 and 3", cacheRAM, ctxCheckpoints)
	}

	dense := vmHybridShape
	dense.RecurrentStatePerSeq = 0
	cacheRAM, ctxCheckpoints = vmPromptMemoryArgs(t, vmISVC(), dense)
	if cacheRAM != "1248" || ctxCheckpoints != "0" {
		t.Errorf("dense model: --cache-ram %q --ctx-checkpoints %q, want 1248 and 0", cacheRAM, ctxCheckpoints)
	}

	twoSlots := vmISVC()
	twoSlots.Spec.ParallelSlots = ptr.To[int32](2)
	cacheRAM, ctxCheckpoints = vmPromptMemoryArgs(t, twoSlots, vmHybridShape)
	if cacheRAM != "648" || ctxCheckpoints != "6" {
		t.Errorf("2 slots: --cache-ram %q --ctx-checkpoints %q, want 648 and 6", cacheRAM, ctxCheckpoints)
	}

	small := vmISVC()
	small.Spec.ExtraArgs = []string{"--parallel", "1"}
	cacheRAM, ctxCheckpoints = vmPromptMemoryArgs(t, small, attentionShape{
		LayerCount: 32, EmbeddingSize: 4096, TokenEmbeddingBytes: 2 << 30, RecurrentStatePerSeq: 50 << 20})
	if cacheRAM != "0" || ctxCheckpoints != "0" {
		t.Errorf("no room: --cache-ram %q --ctx-checkpoints %q, want 0 and 0", cacheRAM, ctxCheckpoints)
	}
}

// vmSlidingWindowShape is a 48-block sliding-window model with a 1024-token
// window and 8 KV heads of 256-wide keys and values: a checkpoint holds
// 48 layers x 1024 cells x 8 heads x (256 + 256) x 2 bytes = 384 MiB at f16.
var vmSlidingWindowShape = attentionShape{
	LayerCount: 48, EmbeddingSize: 3840, HeadCount: 16, HeadCountKV: 8, KeyLength: 256, ValueLength: 256,
	TokenEmbeddingBytes: 800 << 20, SlidingWindow: 1024,
}

// TestBuildVMEngineSpec_SizesSlidingWindowCheckpoints: a sliding-window
// model's checkpoints hold its SWA cache, so they are sized like a hybrid's
// recurrent state. Of the 1248 MiB, half is 624 MiB: no 384 MiB checkpoint
// fits for each of 4 slots, one fits a single slot, and a q8_0 cache halves
// the checkpoint to 204 MiB, which fits 3.
func TestBuildVMEngineSpec_SizesSlidingWindowCheckpoints(t *testing.T) {
	cacheRAM, ctxCheckpoints := vmPromptMemoryArgs(t, vmISVC(), vmSlidingWindowShape)
	if cacheRAM != "1248" || ctxCheckpoints != "0" {
		t.Errorf("4 slots: --cache-ram %q --ctx-checkpoints %q, want 1248 and 0", cacheRAM, ctxCheckpoints)
	}

	oneSlot := vmISVC()
	oneSlot.Spec.ParallelSlots = ptr.To[int32](1)
	cacheRAM, ctxCheckpoints = vmPromptMemoryArgs(t, oneSlot, vmSlidingWindowShape)
	if cacheRAM != "864" || ctxCheckpoints != "1" {
		t.Errorf("1 slot: --cache-ram %q --ctx-checkpoints %q, want 864 and 1", cacheRAM, ctxCheckpoints)
	}

	quantized := vmISVC()
	quantized.Spec.ParallelSlots = ptr.To[int32](1)
	quantized.Spec.ExtraArgs = []string{"--cache-type-k", "q8_0", "--cache-type-v", "q8_0"}
	cacheRAM, ctxCheckpoints = vmPromptMemoryArgs(t, quantized, vmSlidingWindowShape)
	if cacheRAM != "636" || ctxCheckpoints != "3" {
		t.Errorf("q8_0, 1 slot: --cache-ram %q --ctx-checkpoints %q, want 636 and 3", cacheRAM, ctxCheckpoints)
	}
}

// TestShapeFromParsed_SlidingWindow: the header's sliding_window is the SWA
// width a checkpoint is sized for.
func TestShapeFromParsed_SlidingWindow(t *testing.T) {
	header := map[string]uint32{"attention.sliding_window": 1024}
	for key, value := range qwen3_32BShape {
		header[key] = value
	}
	parsed, err := gguf.Parse(bytes.NewReader(buildTestGGUF("gemma3", header)))
	if err != nil {
		t.Fatal(err)
	}
	if got := shapeFromParsed(parsed).SlidingWindow; got != 1024 {
		t.Errorf("SlidingWindow = %d, want 1024", got)
	}
}

// TestBuildVMEngineSpec_PromptMemoryKeepsTheServicesFlags: a --cache-ram or
// --ctx-checkpoints the service sets is kept, and the checkpoints it asks
// for come out of the cache's share.
func TestBuildVMEngineSpec_PromptMemoryKeepsTheServicesFlags(t *testing.T) {
	cacheSet := vmISVC()
	cacheSet.Spec.ExtraArgs = []string{"--cache-ram", "256"}
	cacheRAM, ctxCheckpoints := vmPromptMemoryArgs(t, cacheSet, vmHybridShape)
	if cacheRAM != "256" || ctxCheckpoints != "3" {
		t.Errorf("--cache-ram 256 in extraArgs: --cache-ram %q --ctx-checkpoints %q, want 256 and 3",
			cacheRAM, ctxCheckpoints)
	}

	checkpointsSet := vmISVC()
	checkpointsSet.Spec.ExtraArgs = []string{"-ctxcp=2"}
	cacheRAM, ctxCheckpoints = vmPromptMemoryArgs(t, checkpointsSet, vmHybridShape)
	if cacheRAM != "848" || ctxCheckpoints != "" {
		t.Errorf("-ctxcp=2 in extraArgs: --cache-ram %q --ctx-checkpoints %q, want 1248 less 4 slots of "+
			"2 x 50 MiB, 848, and no --ctx-checkpoints of the agent's", cacheRAM, ctxCheckpoints)
	}

	envSet := vmISVC()
	envSet.Spec.Env = []corev1.EnvVar{{Name: "LLAMA_ARG_CACHE_RAM", Value: "128"}}
	if cacheRAM, _ = vmPromptMemoryArgs(t, envSet, vmHybridShape); cacheRAM != "" {
		t.Errorf("LLAMA_ARG_CACHE_RAM in spec.env: --cache-ram %q, want none of the agent's", cacheRAM)
	}
	envSet.Spec.Env = []corev1.EnvVar{{Name: "LLAMA_ARG_CTX_CHECKPOINTS", Value: "2"}}
	cacheRAM, ctxCheckpoints = vmPromptMemoryArgs(t, envSet, vmHybridShape)
	if cacheRAM != "848" || ctxCheckpoints != "" {
		t.Errorf("LLAMA_ARG_CTX_CHECKPOINTS=2 in spec.env: --cache-ram %q --ctx-checkpoints %q, want 848 "+
			"and none of the agent's", cacheRAM, ctxCheckpoints)
	}
}

// TestBuildVMEngineSpec_PromptMemoryOffWhenTheGuestHoldsTheModel: weights or
// a KV cache on the guest's CPU are not sized, so the guest gets no cache.
func TestBuildVMEngineSpec_PromptMemoryOffWhenTheGuestHoldsTheModel(t *testing.T) {
	for name, extraArgs := range map[string][]string{
		"partial offload": {"-ngl", "32"},
		"cpu moe":         {"--cpu-moe"},
		"no kv offload":   {"-nkvo"},
		"tensor override": {"-ot", "exps=CPU"},
	} {
		t.Run(name, func(t *testing.T) {
			isvc := vmISVC()
			isvc.Spec.ExtraArgs = extraArgs
			cacheRAM, ctxCheckpoints := vmPromptMemoryArgs(t, isvc, vmHybridShape)
			if cacheRAM != "0" || ctxCheckpoints != "0" {
				t.Errorf("--cache-ram %q --ctx-checkpoints %q, want 0 and 0", cacheRAM, ctxCheckpoints)
			}
		})
	}
}

// TestBuildVMEngineSpec_EmbeddingPromptMemoryUnchanged: an embedding or
// rerank service keeps the --cache-ram 0 its mode sets and gets no
// checkpoints, which llama-server makes only for completions.
func TestBuildVMEngineSpec_EmbeddingPromptMemoryUnchanged(t *testing.T) {
	for _, mode := range []string{inferencev1alpha1.ServingModeEmbedding, inferencev1alpha1.ServingModeRerank} {
		isvc := vmISVC()
		isvc.Spec.Mode = mode
		cacheRAM, ctxCheckpoints := vmPromptMemoryArgs(t, isvc, vmHybridShape)
		if cacheRAM != "0" || ctxCheckpoints != "" {
			t.Errorf("%s: --cache-ram %q --ctx-checkpoints %q, want the mode's 0 and none", mode,
				cacheRAM, ctxCheckpoints)
		}
	}
}

// TestShapeFromParsed_TokenEmbeddingBytes: the header's tensor index sizes
// the token embeddings a VM engine keeps in the guest.
func TestShapeFromParsed_TokenEmbeddingBytes(t *testing.T) {
	parsed, err := gguf.Parse(bytes.NewReader(buildTestGGUF("llama", qwen3_32BShape)))
	if err != nil {
		t.Fatal(err)
	}
	parsed.TensorInfo = []gguf.TensorInfo{{
		Name: gguf.TokenEmbeddingTensorName, Dimensions: []uint64{5120, 151936}, Type: gguf.GGMLTypeQ8_0}}
	if got, want := shapeFromParsed(parsed).TokenEmbeddingBytes, uint64(5120*151936/32*34); got != want {
		t.Errorf("TokenEmbeddingBytes = %d, want %d", got, want)
	}
}

// TestBuildVMEngineSpec_KeepsTheServicesLoadMode: a load mode in extraArgs
// replaces the VM's default instead of colliding with it.
func TestBuildVMEngineSpec_KeepsTheServicesLoadMode(t *testing.T) {
	isvc := vmISVC()
	isvc.Spec.ExtraArgs = []string{"-lm", "mmap"}
	spec, err := buildVMEngineSpec(isvc, refusalModel())
	if err != nil {
		t.Fatalf("buildVMEngineSpec: %v", err)
	}
	args, _ := spec.Args("/models/m.gguf", "", attentionShape{})
	if slices.Contains(args, "--load-mode") || !slices.Contains(args, "-lm") {
		t.Errorf("args = %v, want the service's -lm mmap and no default --load-mode", args)
	}
}

func TestBuildVMEngineSpec_FromSpec(t *testing.T) {
	isvc := vmISVC()
	isvc.Spec.Image = "registry.example/llama:mine"
	isvc.Spec.Command = []string{"/app/llama-server"}
	isvc.Spec.HubOffline = ptr.To(true)
	isvc.Spec.Env = []corev1.EnvVar{{Name: "GGML_METAL_LOG", Value: "1"}}
	isvc.Spec.Resources = &inferencev1alpha1.InferenceResourceRequirements{CPU: "2500m", Memory: "3Gi"}

	spec, err := buildVMEngineSpec(isvc, refusalModel())
	if err != nil {
		t.Fatalf("buildVMEngineSpec: %v", err)
	}
	if spec.Image != "registry.example/llama:mine" || !slices.Equal(spec.Command, []string{"/app/llama-server"}) {
		t.Errorf("image %q command %v, want spec.image and spec.command", spec.Image, spec.Command)
	}
	wantEnv := []string{"HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "GGML_METAL_LOG=1"}
	if !slices.Equal(spec.Env, wantEnv) {
		t.Errorf("env = %v, want %v (hubOffline env, then spec.env, as in the Pod)", spec.Env, wantEnv)
	}
	if spec.CPUs != 3 || spec.MemoryMiB != 3072 {
		t.Errorf("cpus %d memoryMiB %d, want 3 (2500m rounded up) and 3072", spec.CPUs, spec.MemoryMiB)
	}
}

func TestBuildVMEngineSpec_RefusesWhatAVMCannotResolve(t *testing.T) {
	valueFrom := vmISVC()
	valueFrom.Spec.Env = []corev1.EnvVar{{Name: "HF_TOKEN", ValueFrom: &corev1.EnvVarSource{
		SecretKeyRef: &corev1.SecretKeySelector{Key: "token"}}}}
	badCPU := vmISVC()
	badCPU.Spec.Resources = &inferencev1alpha1.InferenceResourceRequirements{CPU: "lots"}
	for name, tc := range map[string]struct {
		isvc *inferencev1alpha1.InferenceService
		want string
	}{
		"env valueFrom":   {valueFrom, "spec.env HF_TOKEN uses valueFrom"},
		"unparseable cpu": {badCPU, `spec.resources.cpu "lots"`},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := buildVMEngineSpec(tc.isvc, refusalModel()); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("buildVMEngineSpec error = %v, want %q", err, tc.want)
			}
		})
	}
}

// TestVMEngineArgsAreThePodArgs is the single-source guard: a VM runs the
// args the controller renders into the service's Pod, the listener and the
// VM's load mode aside.
func TestVMEngineArgsAreThePodArgs(t *testing.T) {
	isvc := vmISVC()
	isvc.Spec.ContextSize = ptr.To[int32](16384)
	isvc.Spec.ParallelSlots = ptr.To[int32](2)
	isvc.Spec.FlashAttention = ptr.To(true)
	isvc.Spec.CacheTypeCustomK = "turbo3"
	isvc.Spec.Mode = inferencev1alpha1.ServingModeEmbedding
	isvc.Spec.SpeculativeDecoding = &inferencev1alpha1.SpeculativeDecodingSpec{Type: "ngram-cache"}
	isvc.Spec.ExtraArgs = []string{"--seed", "7"}
	model := refusalModel()
	model.Spec.Hardware.GPU = &inferencev1alpha1.GPUSpec{Enabled: true, Count: 1}

	spec, err := buildVMEngineSpec(isvc, model)
	if err != nil {
		t.Fatalf("buildVMEngineSpec: %v", err)
	}
	vmArgs, _ := spec.Args("/models/m.gguf", "", attentionShape{})
	podArgs := (&controller.LlamaCppBackend{}).BuildArgs(isvc, model, "/models/m.gguf", "", 8080)

	listener := func(args []string, flags ...string) []string {
		var out []string
		for i := 0; i < len(args); i++ {
			if slices.Contains(flags, args[i]) {
				i++
				continue
			}
			out = append(out, args[i])
		}
		return out
	}
	if i := slices.Index(vmArgs, "--load-mode"); i < 0 || i+1 >= len(vmArgs) || vmArgs[i+1] != vmLoadMode {
		t.Errorf("VM args %v lack --load-mode %s", vmArgs, vmLoadMode)
	}
	got, want := listener(vmArgs, "--host", "--load-mode"), listener(podArgs, "--host", "--port")
	if !slices.Equal(got, want) {
		t.Fatalf("VM args without the listener:\n%v\nPod args without the listener:\n%v", got, want)
	}
}

// TestVMEngineArgsContextSize guards that a VM engine runs the context size
// admission charges the KV cache for, and that a context size in extraArgs
// is the one it runs.
func TestVMEngineArgsContextSize(t *testing.T) {
	for name, tc := range map[string]struct {
		contextSize *int32
		extraArgs   []string
		want        string
	}{
		"contextSize unset":          {want: strconv.Itoa(defaultContextSize)},
		"contextSize set":            {contextSize: ptr.To[int32](16384), want: "16384"},
		"extraArgs --ctx-size":       {extraArgs: []string{"--ctx-size", "8192"}, want: "8192"},
		"extraArgs -c":               {extraArgs: []string{"-c", "8192"}, want: "8192"},
		"extraArgs --ctx-size=":      {extraArgs: []string{"--ctx-size=8192"}, want: "8192"},
		"extraArgs over contextSize": {contextSize: ptr.To[int32](16384), extraArgs: []string{"-c", "8192"}, want: "8192"},
	} {
		t.Run(name, func(t *testing.T) {
			isvc := vmISVC()
			isvc.Spec.ContextSize = tc.contextSize
			isvc.Spec.ExtraArgs = tc.extraArgs
			spec, err := buildVMEngineSpec(isvc, refusalModel())
			if err != nil {
				t.Fatalf("buildVMEngineSpec: %v", err)
			}
			args, _ := spec.Args("/models/m.gguf", "", attentionShape{})
			if got, ok := llamaArgValue(args, "--ctx-size", "-c"); !ok || got != tc.want {
				t.Errorf("args %v run context size %q (set %v), want %q", args, got, ok, tc.want)
			}
			if tc.contextSize == nil && tc.extraArgs == nil {
				if got := admissionContextSize(isvc); strconv.Itoa(got) != tc.want {
					t.Errorf("admissionContextSize = %d, want the %s the VM runs", got, tc.want)
				}
			}
		})
	}
}

func TestWithVMGuestMemory(t *testing.T) {
	a := &MetalAgent{}
	native := MemoryEstimate{TotalBytes: 5 << 30}
	if got := a.withVMGuestMemory(native, refusalISVC("svc")); got != native {
		t.Errorf("native estimate = %+v, want it unchanged", got)
	}
	isvc := vmISVC()
	isvc.Spec.Resources = &inferencev1alpha1.InferenceResourceRequirements{Memory: "3Gi"}
	got := a.withVMGuestMemory(native, isvc)
	if want := uint64(3 << 30); got.VMGuestBytes != want ||
		got.VMRootFilesystemBytes != unresolvedImageRootFilesystemBytes ||
		got.TotalBytes != 5<<30+want+unresolvedImageRootFilesystemBytes {
		t.Errorf("VM estimate = %+v, want guest %d and the unresolved-image root filesystem on top of the "+
			"host-side 5 GiB", got, want)
	}

	a.vmImageStore = t.TempDir()
	if err := vz.RecordResolvedImage(a.vmImageStore, vmEngineImage(isvc), vz.ResolvedImage{
		Digest: "sha256:aa", InitramfsBytes: 818500 << 10,
	}); err != nil {
		t.Fatal(err)
	}
	got = a.withVMGuestMemory(native, isvc)
	if want := uint64(800 << 20); got.VMRootFilesystemBytes != want || got.TotalBytes != 5<<30+3<<30+want {
		t.Errorf("VM estimate = %+v, want the recorded 818500 KiB initramfs rounded up to %d", got, want)
	}
}

func TestVMGPUWindowRefusal(t *testing.T) {
	a := &MetalAgent{}
	model := refusalModel()
	model.Spec.Hardware = &inferencev1alpha1.HardwareSpec{Accelerator: "metal"}
	tooBig := MemoryEstimate{WeightsBytes: 6 << 30, KVCacheBytes: 3 << 30}
	fits := MemoryEstimate{WeightsBytes: 5 << 30, KVCacheBytes: 1 << 30}

	upstream := vmISVC()
	upstream.Spec.Image = ""
	refusal := a.vmGPUWindowRefusal(upstream, model, tooBig)
	if !strings.Contains(refusal, formatMemory(9<<30)) ||
		!strings.Contains(refusal, formatMemory(vz.SharedMemoryWindowBytes)) {
		t.Errorf("refusal = %q, want it to name the 9 GiB the model needs and the window", refusal)
	}
	if refusal := a.vmGPUWindowRefusal(upstream, model, fits); refusal != "" {
		t.Errorf("a model inside the window was refused: %q", refusal)
	}

	mtlv := vmISVC()
	mtlv.Spec.Image = enginecontainer.LlamaCppMtlvImage
	if refusal := a.vmGPUWindowRefusal(mtlv, model, tooBig); refusal != "" {
		t.Errorf("the mtlv image, whose weights are GPU-only blobs, was refused: %q", refusal)
	}
	if refusal := a.vmGPUWindowRefusal(refusalISVC("svc"), model, tooBig); refusal != "" {
		t.Errorf("a native engine was refused: %q", refusal)
	}

	mirrored := vmISVC()
	mirrored.Spec.Image = "registry.example/llama.cpp:server-b11854"
	if refusal := a.vmGPUWindowRefusal(mirrored, model, tooBig); refusal != "" {
		t.Errorf("an unresolved image outside upstream's repository was refused: %q", refusal)
	}
	a.vmImageStore = t.TempDir()
	if err := vz.RecordResolvedImage(a.vmImageStore, mirrored.Spec.Image, vz.ResolvedImage{
		Digest: "sha256:aa", Config: v1.Config{Labels: map[string]string{
			"org.opencontainers.image.source": "https://github.com/ggml-org/llama.cpp",
		}},
	}); err != nil {
		t.Fatal(err)
	}
	if refusal := a.vmGPUWindowRefusal(mirrored, model, tooBig); refusal == "" {
		t.Error("a mirrored upstream image, by its recorded labels, was not refused")
	}
}

// vmRoutingFixture is refusalFixture with a recording VM executor.
func vmRoutingFixture(t *testing.T,
	isvc *inferencev1alpha1.InferenceService) (*MetalAgent, *recordingExecutor, *recordingExecutor) {
	t.Helper()
	a, llama, _ := refusalFixture(t, MetalAgentConfig{}, isvc, refusalModel())
	vmExec := &recordingExecutor{}
	a.vmExecutor = vmExec
	return a, llama, vmExec
}

func TestEnsureProcess_VZExecutorRunsOnTheVMExecutor(t *testing.T) {
	isvc := vmISVC()
	a, llama, vmExec := vmRoutingFixture(t, isvc)

	if err := a.ensureProcess(context.Background(), isvc); err != nil {
		t.Fatalf("ensureProcess: %v", err)
	}
	if vmExec.starts != 1 || llama.starts != 0 {
		t.Fatalf("starts: VM executor %d, llama.cpp executor %d; want the VM executor only", vmExec.starts, llama.starts)
	}
	if vmExec.lastCfg.VMEngine == nil || vmExec.lastCfg.VMEngine.Image != enginecontainer.LlamaCppVMImage {
		t.Errorf("VM engine spec = %+v, want the service's container", vmExec.lastCfg.VMEngine)
	}
	proc := a.processes["default/svc"]
	if proc == nil || proc.Executor != inferencev1alpha1.ExecutorVZ {
		t.Fatalf("process = %+v, want one recorded with executor vz", proc)
	}

	if err := a.stopManagedProcess(context.Background(), proc, true); err != nil {
		t.Fatalf("stopManagedProcess: %v", err)
	}
	if !slices.Equal(vmExec.stopped, []int{proc.PID}) || len(llama.stopped) != 0 {
		t.Errorf("stopped: VM executor %v, llama.cpp executor %v; want the VM executor to stop pid %d",
			vmExec.stopped, llama.stopped, proc.PID)
	}
}

func TestEnsureProcess_NativeExecutorStaysNative(t *testing.T) {
	isvc := refusalISVC("svc")
	isvc.Spec.Executor = inferencev1alpha1.ExecutorNative
	a, llama, vmExec := vmRoutingFixture(t, isvc)

	if err := a.ensureProcess(context.Background(), isvc); err != nil {
		t.Fatalf("ensureProcess: %v", err)
	}
	if llama.starts != 1 || vmExec.starts != 0 || llama.lastCfg.VMEngine != nil {
		t.Fatalf("starts: llama.cpp executor %d, VM executor %d, VMEngine %v; want a native start",
			llama.starts, vmExec.starts, llama.lastCfg.VMEngine)
	}
}

func TestEnsureProcess_VZExecutorRefusals(t *testing.T) {
	cases := []struct {
		name    string
		runtime string
		noVM    bool
		want    string
	}{
		{name: "an agent started without --enable-experimental-vz", runtime: runtimeLlamaCPP, noVM: true,
			want: "--enable-experimental-vz"},
		{name: "a runtime without a VM image", runtime: runtimeOllama, want: `runtime "ollama" has no VM image yet`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			isvc := vmISVC()
			isvc.Spec.Runtime = tc.runtime
			a, llama, vmExec := vmRoutingFixture(t, isvc)
			a.executors[runtimeOllama] = llama
			if tc.noVM {
				a.vmExecutor = nil
				a.buildVMExecutor()
			}

			err := a.ensureProcess(context.Background(), isvc)
			if err == nil || !strings.Contains(err.Error(), EventReasonExecutorNotAvailable) {
				t.Fatalf("ensureProcess error = %v, want %s", err, EventReasonExecutorNotAvailable)
			}
			if llama.starts != 0 || vmExec.starts != 0 {
				t.Errorf("starts: native %d, VM %d; want none", llama.starts, vmExec.starts)
			}
			got := &inferencev1alpha1.InferenceService{}
			if gErr := a.config.K8sClient.Get(context.Background(),
				types.NamespacedName{Name: "svc", Namespace: "default"}, got); gErr != nil {
				t.Fatalf("get InferenceService: %v", gErr)
			}
			if got.Status.SchedulingStatus != EventReasonExecutorNotAvailable ||
				!strings.Contains(got.Status.SchedulingMessage, tc.want) {
				t.Errorf("status = %q %q, want %s naming %q", got.Status.SchedulingStatus,
					got.Status.SchedulingMessage, EventReasonExecutorNotAvailable, tc.want)
			}
		})
	}
}

// TestBuildVMExecutor_RequiresExperimentalFlag: without
// --enable-experimental-vz there is no executor, and the refusal names the
// flag.
func TestBuildVMExecutor_RequiresExperimentalFlag(t *testing.T) {
	a, _, _ := refusalFixture(t, MetalAgentConfig{StateDir: t.TempDir()})
	a.buildVMExecutor()
	if a.vmExecutor != nil || a.vzExecutorRefusal(runtimeLlamaCPP) != vzExperimentalRefusal {
		t.Fatalf("executor %v, refusal %q; want none and %q", a.vmExecutor, a.vzExecutorRefusal(runtimeLlamaCPP),
			vzExperimentalRefusal)
	}
}

// passingVZPreflightProbes are probes of a host and binary that pass every
// vz preflight check.
func passingVZPreflightProbes() vz.PreflightProbes {
	return vz.PreflightProbes{
		Platform:                func() string { return vz.RequiredPlatform },
		MacOSProductVersion:     func() (string, error) { return "27.0", nil },
		VirtualizationSupported: func() (bool, error) { return true, nil },
		VirtualizationEntitled:  func() (bool, error) { return true, nil },
		MissingPayload:          func() error { return nil },
	}
}

// TestBuildVMExecutor_WithoutEmbeddedKernel is the stub build (no
// llmkube_vm_embed tag), which every test binary is: no executor, and the
// refusal says the agent was built without the guest kernel and init.
func TestBuildVMExecutor_WithoutEmbeddedKernel(t *testing.T) {
	a, _, _ := refusalFixture(t, MetalAgentConfig{StateDir: t.TempDir(), EnableExperimentalVZ: true})
	a.vzPreflightProbes = passingVZPreflightProbes()
	a.vzPreflightProbes.MissingPayload = vz.MissingEmbeddedPayload
	a.buildVMExecutor()
	want := vzPreflightRefusal([]string{"VM payload: " + vz.ErrNotEmbedded.Error()})
	if a.vmExecutor != nil || a.vzExecutorRefusal(runtimeLlamaCPP) != want {
		t.Fatalf("executor %v, refusal %q; want none and %q", a.vmExecutor, a.vzExecutorRefusal(runtimeLlamaCPP), want)
	}
}

// TestBuildVMExecutor_PreflightFailureRefusesVZOnly: a failed preflight
// leaves no VM executor, and a spec.executor vz service is refused with
// ExecutorNotAvailable naming every failed check while a native one starts.
func TestBuildVMExecutor_PreflightFailureRefusesVZOnly(t *testing.T) {
	isvc := vmISVC()
	native := refusalISVC("native")
	a, llama, _ := refusalFixture(t, MetalAgentConfig{StateDir: t.TempDir(), EnableExperimentalVZ: true},
		isvc, native, refusalModel())
	a.vzPreflightProbes = passingVZPreflightProbes()
	a.vzPreflightProbes.MacOSProductVersion = func() (string, error) { return "26.6.1", nil }
	a.vzPreflightProbes.VirtualizationEntitled = func() (bool, error) { return false, nil }
	a.guestKernel = func() (*vz.EmbeddedFile, error) {
		t.Error("the guest kernel was read after a failed preflight")
		return nil, vz.ErrNotEmbedded
	}
	a.buildVMExecutor()
	if a.vmExecutor != nil {
		t.Fatalf("executor %v after a failed preflight, want none", a.vmExecutor)
	}

	err := a.ensureProcess(context.Background(), isvc)
	if err == nil || !strings.Contains(err.Error(), EventReasonExecutorNotAvailable) {
		t.Fatalf("ensureProcess error = %v, want %s", err, EventReasonExecutorNotAvailable)
	}
	got := &inferencev1alpha1.InferenceService{}
	if gErr := a.config.K8sClient.Get(context.Background(),
		types.NamespacedName{Name: "svc", Namespace: "default"}, got); gErr != nil {
		t.Fatalf("get InferenceService: %v", gErr)
	}
	for _, want := range []string{"vz preflight failed", "macOS version: 26.6.1, not 27 or later",
		"virtualization entitlement: the agent binary is not signed with " + vz.VirtualizationEntitlement} {
		if got.Status.SchedulingStatus != EventReasonExecutorNotAvailable ||
			!strings.Contains(got.Status.SchedulingMessage, want) {
			t.Errorf("status = %q %q, want %s naming %q", got.Status.SchedulingStatus,
				got.Status.SchedulingMessage, EventReasonExecutorNotAvailable, want)
		}
	}

	if err := a.ensureProcess(context.Background(), native); err != nil {
		t.Fatalf("ensureProcess(native): %v", err)
	}
	if llama.starts != 1 {
		t.Errorf("native starts = %d, want 1: a failed vz preflight leaves native engines served", llama.starts)
	}
}

// TestBuildVMExecutor_FlagOffRunsNoPreflightProbe: without
// --enable-experimental-vz no probe runs, so no framework is loaded.
func TestBuildVMExecutor_FlagOffRunsNoPreflightProbe(t *testing.T) {
	a, _, _ := refusalFixture(t, MetalAgentConfig{StateDir: t.TempDir()})
	probeRan := func(name string) { t.Errorf("the %s probe ran without --enable-experimental-vz", name) }
	a.vzPreflightProbes = vz.PreflightProbes{
		Platform:                func() string { probeRan("platform"); return vz.RequiredPlatform },
		MacOSProductVersion:     func() (string, error) { probeRan("macOS version"); return "27.0", nil },
		VirtualizationSupported: func() (bool, error) { probeRan("Virtualization.framework"); return true, nil },
		VirtualizationEntitled:  func() (bool, error) { probeRan("entitlement"); return true, nil },
		MissingPayload:          func() error { probeRan("payload"); return nil },
	}
	a.buildVMExecutor()
	if a.vmExecutor != nil || a.vzExecutorRefusal(runtimeLlamaCPP) != vzExperimentalRefusal {
		t.Fatalf("executor %v, refusal %q; want none and %q", a.vmExecutor, a.vzExecutorRefusal(runtimeLlamaCPP),
			vzExperimentalRefusal)
	}
}

func TestBuildVMExecutor_WithEmbeddedKernel(t *testing.T) {
	stateDir := t.TempDir()
	a, _, _ := refusalFixture(t, MetalAgentConfig{StateDir: stateDir, EnableExperimentalVZ: true})
	a.vzPreflightProbes = passingVZPreflightProbes()
	command, kernel := fakeVMCommand(t, "exec sleep 60\n")
	a.guestKernel = func() (*vz.EmbeddedFile, error) { return kernel, nil }
	a.vmCommand = func() (string, error) { return command, nil }
	a.buildVMExecutor()
	executor, ok := a.vmExecutor.(*VMExecutor)
	if !ok || executor.command != command || executor.kernel != kernel ||
		executor.kernelDir != filepath.Join(stateDir, "bin") || executor.vmStateDir != filepath.Join(stateDir, "vm") {
		t.Fatalf("executor %+v, want one running %s, extracting the kernel to <state-dir>/bin with its VMs under "+
			"<state-dir>/vm", a.vmExecutor, command)
	}
}

func TestComputeSpecHash_VMFields(t *testing.T) {
	native := refusalISVC("svc")
	withImage := native.DeepCopy()
	withImage.Spec.Image = "registry.example/llama:mine"
	if computeSpecHash(native) != computeSpecHash(withImage) {
		t.Error("spec.image changed a native engine's hash; it would restart engines that do not read it")
	}
	nativeExecutor := native.DeepCopy()
	nativeExecutor.Spec.Executor = inferencev1alpha1.ExecutorNative
	if computeSpecHash(native) != computeSpecHash(nativeExecutor) {
		t.Error("the schema default executor native changed a native engine's hash; the upgrade would restart every engine")
	}
	vmService := vmISVC()
	if computeSpecHash(native) == computeSpecHash(vmService) {
		t.Error("switching to executor vz does not change the hash; the native engine would keep running")
	}
}

// TestComputeSpecHash_CoversEveryVMEngineField is the VM half of
// TestComputeSpecHash_CoversEveryExecutorConfigField: set each spec field of a
// VM service in turn, and whenever the engine container it renders differs,
// the hash must differ too.
func TestComputeSpecHash_CoversEveryVMEngineField(t *testing.T) {
	model := refusalModel()
	type renderedEngine struct {
		Spec VMEngineSpec
		Args []string
		Err  string
	}
	render := func(isvc *inferencev1alpha1.InferenceService) renderedEngine {
		spec, err := buildVMEngineSpec(isvc, model)
		if err != nil {
			return renderedEngine{Err: err.Error()}
		}
		args, _ := spec.Args("/models/m.gguf", "", attentionShape{})
		spec.Args = nil
		return renderedEngine{Spec: *spec, Args: args}
	}
	base := vmISVC()
	baseEngine, baseHash := render(base), computeSpecHash(base)

	specType := reflect.TypeOf(inferencev1alpha1.InferenceServiceSpec{})
	for i := range specType.NumField() {
		field := specType.Field(i)
		mut := base.DeepCopy()
		if !setNonZero(reflect.ValueOf(&mut.Spec).Elem().Field(i)) {
			continue
		}
		if field.Name == "Executor" {
			continue
		}
		if reflect.DeepEqual(baseEngine, render(mut)) {
			continue
		}
		if computeSpecHash(mut) == baseHash {
			t.Errorf("spec.%s changes a VM engine's container but not the spec hash: add it to vmSpecHash", field.Name)
		}
	}
}

// TestVZExecutorChargesGuestMemory: a VM service's admission charge, and the
// re-estimate an adopted engine gets, is the native engine's plus the VM's
// guest memory.
func TestVZExecutorChargesGuestMemory(t *testing.T) {
	model := refusalModel()
	model.Status.Size = "4.0 GiB"
	// The engine's 3 GiB, and the root filesystem of an image no VM here has
	// resolved.
	guest := uint64(3<<30) + unresolvedImageRootFilesystemBytes
	charge := func(isvc *inferencev1alpha1.InferenceService) (admitted, reestimated uint64) {
		t.Helper()
		a, _, _ := refusalFixture(t, MetalAgentConfig{}, isvc, model)
		a.vmExecutor = &recordingExecutor{}
		if err := a.ensureProcess(context.Background(), isvc); err != nil {
			t.Fatalf("ensureProcess: %v", err)
		}
		estimate, _, err := a.admissionEstimate(context.Background(), isvc, model)
		if err != nil {
			t.Fatalf("admissionEstimate: %v", err)
		}
		return a.processes["default/svc"].AdmittedBytes, estimate.TotalBytes
	}
	vmService := vmISVC()
	vmService.Spec.Resources = &inferencev1alpha1.InferenceResourceRequirements{Memory: "3Gi"}
	// The native engine's prompt memory, a quarter of the 4 GiB model, is in
	// the VM's guest instead.
	const nativePromptMemory = uint64(1 << 30)
	nativeAdmitted, nativeEstimate := charge(refusalISVC("svc"))
	vmAdmitted, vmEstimate := charge(vmService)
	if nativeAdmitted == 0 || vmAdmitted != nativeAdmitted-nativePromptMemory+guest {
		t.Errorf("admitted: native %d, VM %d; want the VM to add %d for the native prompt memory's %d",
			nativeAdmitted, vmAdmitted, guest, nativePromptMemory)
	}
	if vmEstimate != nativeEstimate-nativePromptMemory+guest {
		t.Errorf("re-estimate: native %d, VM %d; want the VM to add %d for the native prompt memory's %d",
			nativeEstimate, vmEstimate, guest, nativePromptMemory)
	}
}

// TestVZExecutorRefusesAModelOverTheGPUWindow: an upstream llama.cpp image's
// service whose model does not fit the GPU window is refused at admission,
// before the VM starts, with both sizes in its status.
func TestVZExecutorRefusesAModelOverTheGPUWindow(t *testing.T) {
	model := refusalModel()
	model.Status.Size = "12.0 GiB"
	model.Spec.Hardware = &inferencev1alpha1.HardwareSpec{Accelerator: "metal"}
	isvc := vmISVC()
	isvc.Spec.Image = ""
	a, llama, _ := refusalFixture(t, MetalAgentConfig{}, isvc, model)
	vmExec := &recordingExecutor{}
	a.vmExecutor = vmExec

	err := a.ensureProcess(context.Background(), isvc)
	if err == nil || !strings.Contains(err.Error(), EventReasonExecutorNotAvailable) {
		t.Fatalf("ensureProcess error = %v, want %s", err, EventReasonExecutorNotAvailable)
	}
	if llama.starts != 0 || vmExec.starts != 0 {
		t.Errorf("starts: native %d, VM %d; want none", llama.starts, vmExec.starts)
	}
	got := &inferencev1alpha1.InferenceService{}
	if gErr := a.config.K8sClient.Get(context.Background(),
		types.NamespacedName{Name: "svc", Namespace: "default"}, got); gErr != nil {
		t.Fatalf("get InferenceService: %v", gErr)
	}
	if got.Status.SchedulingStatus != EventReasonExecutorNotAvailable ||
		!strings.Contains(got.Status.SchedulingMessage, formatMemory(vz.SharedMemoryWindowBytes)) {
		t.Errorf("status = %q %q, want %s naming the window", got.Status.SchedulingStatus,
			got.Status.SchedulingMessage, EventReasonExecutorNotAvailable)
	}
}

// initramfsPruneAgent is an agent with a VM image store holding a stale
// initramfs and the one the adopted VM engine "default/svc" booted, which
// running adds to its processes.
func initramfsPruneAgent(t *testing.T, running *ManagedProcess) (a *MetalAgent, stalePath, bootedPath string,
	logs *observer.ObservedLogs) {
	t.Helper()
	vmStateDir := t.TempDir()
	core, logs := observer.New(zap.InfoLevel)
	a = &MetalAgent{
		vmStateDir:   vmStateDir,
		vmImageStore: filepath.Join(vmStateDir, "images"),
		processes:    map[string]*ManagedProcess{"default/svc": running},
		logger:       zap.New(core).Sugar(),
	}
	cacheDir := filepath.Join(a.vmImageStore, "initramfs")
	if err := os.MkdirAll(cacheDir, 0o700); err != nil {
		t.Fatal(err)
	}
	stalePath = filepath.Join(cacheDir, "aaaa-1111111111111111.cpio")
	bootedPath = filepath.Join(cacheDir, "bbbb-2222222222222222.cpio")
	for _, initramfsPath := range []string{stalePath, bootedPath} {
		if err := os.WriteFile(initramfsPath, make([]byte, 4), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return a, stalePath, bootedPath, logs
}

func TestRemoveUnusedVMInitramfs_KeepsWhatAnAdoptedVMBooted(t *testing.T) {
	adopted := &ManagedProcess{Name: "svc", Namespace: "default", PID: vmEnginePID, Adopted: true,
		Executor: inferencev1alpha1.ExecutorVZ}
	a, stalePath, bootedPath, logs := initramfsPruneAgent(t, adopted)
	serviceStateDir := vmServiceStateDir(a.vmStateDir, "default", "svc")
	if err := os.MkdirAll(serviceStateDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := vz.RecordBootedInitramfs(serviceStateDir, bootedPath); err != nil {
		t.Fatal(err)
	}

	a.removeUnusedVMInitramfs()
	if _, err := os.Stat(stalePath); !os.IsNotExist(err) {
		t.Errorf("unused initramfs kept: %v", err)
	}
	if _, err := os.Stat(bootedPath); err != nil {
		t.Errorf("the adopted VM's initramfs removed: %v", err)
	}
	summary := logs.FilterMessage("removed unused VM initramfs files").All()
	if len(summary) != 1 {
		t.Fatalf("got %d summary lines, want 1", len(summary))
	}
	if fields := summary[0].ContextMap(); fields["files"] != int64(1) || fields["bytesFreed"] != int64(4) {
		t.Errorf("summary fields = %v, want 1 file and 4 bytes freed", fields)
	}
}

func TestRemoveUnusedVMInitramfs_ReadsTheBootFromAnOlderVMsLog(t *testing.T) {
	logPath := filepath.Join(t.TempDir(), vmLogName+"-default-svc.log")
	adopted := &ManagedProcess{Name: "svc", Namespace: "default", PID: vmEnginePID, Adopted: true, logPath: logPath}
	a, stalePath, bootedPath, _ := initramfsPruneAgent(t, adopted)
	vmLog := "llmkube-vm: image ghcr.io/ggml-org/llama.cpp:server (sha256:bbbb), initramfs " + bootedPath + "\n"
	if err := os.WriteFile(logPath, []byte(vmLog), 0o600); err != nil {
		t.Fatal(err)
	}

	a.removeUnusedVMInitramfs()
	if _, err := os.Stat(stalePath); !os.IsNotExist(err) {
		t.Errorf("unused initramfs kept: %v", err)
	}
	if _, err := os.Stat(bootedPath); err != nil {
		t.Errorf("the initramfs the VM's log names removed: %v", err)
	}
}

func TestRemoveUnusedVMInitramfs_KeepsEveryOneWhenAVMBootIsUnknown(t *testing.T) {
	adopted := &ManagedProcess{Name: "svc", Namespace: "default", PID: vmEnginePID, Adopted: true,
		Executor: inferencev1alpha1.ExecutorVZ}
	a, stalePath, bootedPath, logs := initramfsPruneAgent(t, adopted)

	a.removeUnusedVMInitramfs()
	for _, kept := range []string{stalePath, bootedPath} {
		if _, err := os.Stat(kept); err != nil {
			t.Errorf("%s removed: %v", kept, err)
		}
	}
	if logs.FilterMessage("keeping every VM initramfs: the initramfs a VM engine booted is unknown").Len() != 1 {
		t.Error("no warning names the VM engine whose boot is unknown")
	}
}

func TestRemoveUnusedVMInitramfs_NativeEngineAndNoStore(t *testing.T) {
	native := &ManagedProcess{Name: "svc", Namespace: "default", PID: vmEnginePID, Runtime: runtimeLlamaServer}
	a, stalePath, _, _ := initramfsPruneAgent(t, native)
	a.removeUnusedVMInitramfs()
	if _, err := os.Stat(stalePath); !os.IsNotExist(err) {
		t.Errorf("a native engine kept an unused initramfs: %v", err)
	}

	core, logs := observer.New(zap.InfoLevel)
	vmStateDir := t.TempDir()
	withoutStore := &MetalAgent{vmStateDir: vmStateDir, vmImageStore: filepath.Join(vmStateDir, "images"),
		processes: map[string]*ManagedProcess{}, logger: zap.New(core).Sugar()}
	withoutStore.removeUnusedVMInitramfs()
	withoutVMExecutor := &MetalAgent{logger: zap.New(core).Sugar()}
	withoutVMExecutor.removeUnusedVMInitramfs()
	if logs.Len() != 0 {
		t.Errorf("an agent without an image store logged %v", logs.All())
	}
}
