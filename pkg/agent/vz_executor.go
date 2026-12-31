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
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"k8s.io/apimachinery/pkg/api/resource"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/internal/vz"
	"github.com/defilantech/llmkube/pkg/enginecontainer"
)

// Guest resources for a service whose spec.resources leaves them unset.
const (
	defaultVMCPUs        = 4
	defaultVMMemoryBytes = 4 << 30
)

// vmLoadMode is the llama.cpp load mode of a VM engine whose spec sets none:
// the model is read through virtiofs into the GPU's buffers instead of mapped,
// so the guest's memory does not have to hold the model file.
const vmLoadMode = "none"

// isVZExecutor reports whether the service's engine runs in a VM.
func isVZExecutor(isvc *inferencev1alpha1.InferenceService) bool {
	return isvc.Spec.Executor == inferencev1alpha1.ExecutorVZ
}

// VMEngineSpec is the engine container a spec.executor vz service runs:
// what a kubelet would run for the service's Pod, rendered by
// pkg/enginecontainer as the controller renders the Pod.
type VMEngineSpec struct {
	Image string
	// Command replaces the image's entrypoint; nil keeps it.
	Command []string
	// Env is NAME=VALUE entries added to the image's environment.
	Env       []string
	CPUs      int
	MemoryMiB int
	// MetalGPU attaches the Mac's Metal GPU to the VM.
	MetalGPU bool
	// Args renders the container's args for the model file's path inside
	// the VM and the shape its GGUF header gives (attentionShape{} when it
	// gives none); warnings name spec fields its extraArgs override.
	Args func(guestModelPath, guestMmprojPath string, modelShape attentionShape) (args []string, warnings []error)
}

// vzExecutorRefusal returns why this agent cannot run the service in a VM,
// or "" when it can.
func (a *MetalAgent) vzExecutorRefusal(runtime string) string {
	if runtime != runtimeLlamaCPP && runtime != runtimeLlamaServer {
		return fmt.Sprintf("spec.executor %q runs runtime llamacpp only: runtime %q has no VM image yet; "+
			"set spec.runtime to llamacpp, or spec.executor to %q",
			inferencev1alpha1.ExecutorVZ, runtime, inferencev1alpha1.ExecutorNative)
	}
	if a.vmExecutor == nil {
		return a.vmUnavailable
	}
	return ""
}

// buildVMEngineSpec renders the engine container for a spec.executor vz
// service. The model path, the unix socket listener and the Metal GPU are
// what differ from the service's Pod: the model file's directory is mounted
// read-only at enginecontainer.VMModelGuestDir, the vm subcommand relays the
// engine's TCP port to the guest socket, and the GPU is the VM's virtio-gpu
// device. The context size without spec.contextSize
// (appendVMContextSizeArgs), the load mode and llama-server's prompt cache and
// context checkpoint limits are the VM's own (appendVMPromptMemoryArgs).
func buildVMEngineSpec(isvc *inferencev1alpha1.InferenceService,
	model *inferencev1alpha1.Model) (*VMEngineSpec, error) {
	cpus, memoryBytes, err := vmGuestResources(isvc)
	if err != nil {
		return nil, err
	}
	var env []string
	for _, e := range append(enginecontainer.HubOfflineEnv(isvc), isvc.Spec.Env...) {
		if e.ValueFrom != nil {
			return nil, fmt.Errorf("spec.env %s uses valueFrom, which spec.executor %q cannot resolve; set value instead",
				e.Name, inferencev1alpha1.ExecutorVZ)
		}
		env = append(env, e.Name+"="+e.Value)
	}
	image := vmEngineImage(isvc)
	metalGPU := model.Spec.Hardware != nil && model.Spec.Hardware.Accelerator == "metal"
	command, _ := enginecontainer.CommandAndArgs(isvc, nil, nil)
	return &VMEngineSpec{
		Image:     image,
		Command:   command,
		Env:       env,
		CPUs:      cpus,
		MemoryMiB: int(memoryBytes >> 20),
		MetalGPU:  metalGPU,
		Args: func(guestModelPath, guestMmprojPath string, modelShape attentionShape) ([]string, []error) {
			gpu := enginecontainer.GPU{Present: metalGPU, Count: 1}
			args, warnings := enginecontainer.LlamaCppArgs(isvc, model, guestModelPath, "", guestMmprojPath, gpu,
				enginecontainer.Listener{UnixSocketPath: enginecontainer.VMGuestSocketPath})
			_, args = enginecontainer.CommandAndArgs(isvc, nil, args)
			args = appendVMContextSizeArgs(args, isvc)
			if !hasLoadModeExtraArg(args) {
				args = append(args, "--load-mode", vmLoadMode)
			}
			args = appendVMPromptMemoryArgs(args, isvc, memoryBytes, metalGPU, modelShape)
			return args, warnings
		},
	}, nil
}

// appendVMContextSizeArgs passes --ctx-size admissionContextSize when args
// set no context size, as the native path does: llama-server otherwise sizes
// its KV cache for the model's trained context, which admission does not
// charge.
func appendVMContextSizeArgs(args []string, isvc *inferencev1alpha1.InferenceService) []string {
	if enginecontainer.HasFlag(args, "--ctx-size", "-c") {
		return args
	}
	return append(args, "--ctx-size", strconv.Itoa(admissionContextSize(isvc)))
}

// vmGuestReservedBytes is the guest memory a VM engine's prompt cache and
// context checkpoints are not given: the guest kernel's, and the engine's
// heap beyond the buffers vmPromptMemoryBytes counts.
const vmGuestReservedBytes = 512 << 20

// appendVMPromptMemoryArgs sizes a chat engine's prompt cache and context
// checkpoints (planPromptMemory) to vmPromptMemoryBytes: under API Remoting
// both live in the guest, and a guest that fills is killed by its OOM
// killer. A setting in args (extraArgs) or its LLAMA_ARG_ variable in
// spec.env is kept. A model whose checkpoints the header cannot size gets
// --ctx-checkpoints 0. Embedding and rerank services keep the --cache-ram 0
// of their mode and make no checkpoints.
func appendVMPromptMemoryArgs(args []string, isvc *inferencev1alpha1.InferenceService,
	guestMemoryBytes uint64, metalGPU bool, modelShape attentionShape) []string {
	if isvc.Spec.Mode == inferencev1alpha1.ServingModeEmbedding || isvc.Spec.Mode == inferencev1alpha1.ServingModeRerank {
		return args
	}
	slots := uint64(llamaServerAutoSlots)
	if value, ok := llamaArgValue(args, "--parallel", "-np"); ok {
		if parsed, err := strconv.ParseUint(value, 10, 32); err == nil && parsed > 0 {
			slots = parsed
		}
	}
	cacheTypeK, _ := llamaArgValue(args, "--cache-type-k", "-ctk")
	cacheTypeV, _ := llamaArgValue(args, "--cache-type-v", "-ctv")
	serviceSetting := func(flags []string, envVar string) (string, bool) {
		if value, set := llamaArgValue(args, flags...); set {
			return value, true
		}
		return envVarValue(isvc, envVar)
	}
	limits := planPromptMemory(vmPromptMemoryBytes(args, guestMemoryBytes, metalGPU, modelShape), slots,
		modelShape.contextCheckpointBytes(cacheTypeK, cacheTypeV), serviceSetting, true)
	return limits.appendArgs(args)
}

// vmPromptMemoryBytes is the guest memory a VM engine's prompt cache and
// context checkpoints may fill: guestMemoryBytes less the token embeddings,
// which llama.cpp keeps on the CPU as its input layer and API Remoting, with
// no host buffer type, leaves in the guest; the estimate's
// engineOverheadBytes for the CPU compute buffers and logits; and
// vmGuestReservedBytes. It is 0 when the header gave no token embeddings, and
// when the engine keeps weights or its KV cache on the guest's CPU, which
// this does not size.
func vmPromptMemoryBytes(args []string, guestMemoryBytes uint64, metalGPU bool, modelShape attentionShape) uint64 {
	if modelShape.TokenEmbeddingBytes == 0 || !metalGPU || vmEngineKeepsModelOnCPU(args, modelShape) {
		return 0
	}
	guestBuffersBytes := modelShape.TokenEmbeddingBytes + engineOverheadBytes + vmGuestReservedBytes
	if guestBuffersBytes < modelShape.TokenEmbeddingBytes || guestBuffersBytes >= guestMemoryBytes {
		return 0
	}
	return guestMemoryBytes - guestBuffersBytes
}

// vmEngineKeepsModelOnCPU reports whether args keep weights other than the
// token embeddings, or the KV cache, on the CPU: MoE experts or tensor
// overrides, no KV offload, or --n-gpu-layers at most the block count, which
// leaves the first layer there (llama.cpp offloads block_count + 1 layers,
// the output layer first; src/llama-model.cpp i_gpu_start).
func vmEngineKeepsModelOnCPU(args []string, modelShape attentionShape) bool {
	if enginecontainer.HasFlag(args, "--cpu-moe", "-cmoe", "--n-cpu-moe", "-ncmoe",
		"--override-tensor", "-ot", "--no-kv-offload", "-nkvo") {
		return true
	}
	value, ok := llamaArgValue(args, "--n-gpu-layers", "-ngl", "--gpu-layers")
	if !ok {
		return false
	}
	layers, err := strconv.ParseInt(value, 10, 64)
	return err == nil && layers >= 0 && uint64(layers) <= modelShape.LayerCount
}

// llamaArgValue is the value of the last of names in args, as "--flag value"
// or "--flag=value": the one llama.cpp's parser keeps.
func llamaArgValue(args []string, names ...string) (string, bool) {
	value, found := "", false
	for i, arg := range args {
		for _, name := range names {
			switch {
			case arg == name && i+1 < len(args):
				value, found = args[i+1], true
			case strings.HasPrefix(arg, name+"="):
				value, found = strings.TrimPrefix(arg, name+"="), true
			}
		}
	}
	return value, found
}

// envVarValue is the value spec.env sets for the variable name.
func envVarValue(isvc *inferencev1alpha1.InferenceService, name string) (string, bool) {
	value, found := "", false
	for _, e := range isvc.Spec.Env {
		if e.Name == name {
			value, found = e.Value, true
		}
	}
	return value, found
}

// vmGuestResources is the VM's CPU count and memory: spec.resources.cpu
// rounded up to whole CPUs and spec.resources.memory rounded up to MiB, or
// the defaults when unset.
func vmGuestResources(isvc *inferencev1alpha1.InferenceService) (cpus int, memoryBytes uint64, err error) {
	cpus, memoryBytes = defaultVMCPUs, defaultVMMemoryBytes
	res := isvc.Spec.Resources
	if res == nil {
		return cpus, memoryBytes, nil
	}
	if res.CPU != "" {
		q, err := resource.ParseQuantity(res.CPU)
		if err != nil || q.Sign() <= 0 {
			return 0, 0, fmt.Errorf("spec.resources.cpu %q is not a positive quantity", res.CPU)
		}
		cpus = int((q.MilliValue() + 999) / 1000)
	}
	if res.Memory != "" {
		q, err := resource.ParseQuantity(res.Memory)
		if err != nil || q.Sign() <= 0 {
			return 0, 0, fmt.Errorf("spec.resources.memory %q is not a positive quantity", res.Memory)
		}
		const mib = 1 << 20
		memoryBytes = (uint64(q.Value()) + mib - 1) / mib * mib //nolint:gosec // G115: q.Sign() > 0 checked above
	}
	return cpus, memoryBytes, nil
}

// unresolvedImageRootFilesystemBytes is the root filesystem admission charges
// for an image no VM on this host has resolved yet: upstream's llama.cpp
// image at b11854 unpacks to about 800 MiB, the mtlv image to about 150 MiB.
const unresolvedImageRootFilesystemBytes = 1 << 30

// withVMGuestMemory adds a spec.executor vz service's guest memory to its
// estimate: spec.resources.memory for the engine, and the image's root
// filesystem, which internal/vz boots as an initramfs in guest memory on top of
// it. The estimate itself stays the host-side charge: in a VM the weights
// and KV cache are GPU blobs the host allocates, as for a native engine. A
// spec whose resources do not parse adds nothing here; the start refuses it
// before it is admitted.
func (a *MetalAgent) withVMGuestMemory(estimate MemoryEstimate,
	isvc *inferencev1alpha1.InferenceService) MemoryEstimate {
	if !isVZExecutor(isvc) {
		return estimate
	}
	if _, memoryBytes, err := vmGuestResources(isvc); err == nil {
		estimate.VMGuestBytes = memoryBytes
		estimate.TotalBytes += estimate.VMGuestBytes
	}
	estimate.VMRootFilesystemBytes = a.vmRootFilesystemBytes(vmEngineImage(isvc))
	estimate.TotalBytes += estimate.VMRootFilesystemBytes
	return estimate
}

// vmRootFilesystemBytes is the guest memory image's root filesystem takes:
// the size of the initramfs a VM on this host last booted for it, rounded up
// to MiB as the VM sizes it, or unresolvedImageRootFilesystemBytes before
// any has. Admission reads it from the image store rather than pull an
// image it may refuse.
func (a *MetalAgent) vmRootFilesystemBytes(image string) uint64 {
	if a.vmImageStore == "" {
		return unresolvedImageRootFilesystemBytes
	}
	resolved, ok := vz.LastResolvedImage(a.vmImageStore, image)
	if !ok || resolved.InitramfsBytes <= 0 {
		return unresolvedImageRootFilesystemBytes
	}
	const mib = 1 << 20
	return (uint64(resolved.InitramfsBytes) + mib - 1) / mib * mib
}

// vmEngineImage is the image a spec.executor vz service runs.
func vmEngineImage(isvc *inferencev1alpha1.InferenceService) string {
	if isvc.Spec.Image != "" {
		return isvc.Spec.Image
	}
	return enginecontainer.LlamaCppVMImage
}

// vmGPUWindowRefusal returns why a spec.executor vz service's model cannot
// load on the Metal GPU, or "" when it can. An upstream llama.cpp image maps
// every GPU buffer into the device's shared-memory window (internal/vz), so its
// weights and KV cache must fit vz.SharedMemoryWindowBytes. An image that
// brings its own GPU backend, as the mtlv image does, keeps its weights in
// GPU-only blobs, which the window does not bound.
func (a *MetalAgent) vmGPUWindowRefusal(isvc *inferencev1alpha1.InferenceService,
	model *inferencev1alpha1.Model, estimate MemoryEstimate) string {
	if !isVZExecutor(isvc) || model.Spec.Hardware == nil || model.Spec.Hardware.Accelerator != "metal" {
		return ""
	}
	image := vmEngineImage(isvc)
	var resolved vz.ResolvedImage
	configKnown := false
	if a.vmImageStore != "" {
		resolved, configKnown = vz.LastResolvedImage(a.vmImageStore, image)
	}
	if !vz.IsUpstreamLlamaCppImage(image, resolved.Config.Labels, configKnown) {
		return ""
	}
	gpuBufferBytes := estimate.WeightsBytes + estimate.KVCacheBytes
	if gpuBufferBytes <= vz.SharedMemoryWindowBytes {
		return ""
	}
	return fmt.Sprintf("the model's weights and KV cache need %s of GPU buffers, over the %s "+
		"shared-memory window llama.cpp's API Remoting maps them through under spec.executor %q; "+
		"lower spec.contextSize or use a smaller quantization, or set spec.executor to %q",
		formatMemory(gpuBufferBytes), formatMemory(vz.SharedMemoryWindowBytes),
		inferencev1alpha1.ExecutorVZ, inferencev1alpha1.ExecutorNative)
}

// vzExperimentalRefusal is why a service with spec.executor vz is refused by
// an agent started without --enable-experimental-vz.
const vzExperimentalRefusal = "spec.executor vz is experimental: start the metal-agent with --enable-experimental-vz"

// vzPreflightRefusal is why a service with spec.executor vz is refused by
// an agent whose vz preflight failed with failures.
func vzPreflightRefusal(failures []string) string {
	return "spec.executor vz is unavailable on this host: the metal-agent's vz preflight failed: " +
		strings.Join(failures, "; ")
}

// buildVMExecutor registers the VM executor when --enable-experimental-vz is
// set, the vz preflight passes and this agent carries the guest kernel
// (internal/vz), and otherwise records why the vz executor is unavailable.
// Without the flag it runs no preflight probe.
func (a *MetalAgent) buildVMExecutor() {
	if !a.config.EnableExperimentalVZ {
		a.vmUnavailable = vzExperimentalRefusal
		return
	}
	if failures := vz.PreflightFailures(a.vzPreflightProbes); len(failures) > 0 {
		a.vmUnavailable = vzPreflightRefusal(failures)
		a.logger.Warnw("vz executor unavailable: the vz preflight failed", "failedChecks", failures)
		return
	}
	kernel, err := a.guestKernel()
	if err != nil {
		a.vmUnavailable = err.Error()
		a.logger.Warnw("vz executor unavailable", "reason", a.vmUnavailable)
		return
	}
	command, err := a.vmCommand()
	if err != nil {
		a.vmUnavailable = fmt.Sprintf("the agent's own executable is not resolved: %v", err)
		a.logger.Warnw("vz executor unavailable", "reason", a.vmUnavailable)
		return
	}
	stateDir, err := resolveStateDir(a.config.StateDir, a.home)
	if err != nil {
		a.vmUnavailable = fmt.Sprintf("the agent's state directory is not resolved: %v", err)
		a.logger.Warnw("vz executor unavailable", "reason", a.vmUnavailable)
		return
	}
	kernelDir := filepath.Join(stateDir, "bin")
	vmExec := NewVMExecutor(command, kernel, kernelDir, filepath.Join(stateDir, "vm"),
		a.newModelFetcher(), a.logger.With("subsystem", "executor"))
	if a.config.LlamaServerStartupTimeout > 0 {
		vmExec.startupTimeout = a.config.LlamaServerStartupTimeout
	}
	vmExec.SetEngineEnvPassthrough(a.config.EngineEnvPassthrough)
	a.vmExecutor = vmExec
	a.vmImageStore = vmExec.imageStore()
	a.vmStateDir = vmExec.vmStateDir
	a.vmKernelDir = kernelDir
	a.vmKernel = kernel
	fields := []any{"kernel", kernel.SHA256}
	if a.apirPayload != nil {
		if payload, err := a.apirPayload(); err == nil {
			fields = append(fields, "llamaCppAPIRBuild", payload.Build.Version)
		}
	}
	a.logger.Infow("experimental vz executor available", fields...)
}

// agentExecutable is this process's executable with symlinks resolved, so a
// VM child runs the same binary even after a Homebrew upgrade relinks it.
func agentExecutable() (string, error) {
	path, err := os.Executable()
	if err != nil {
		return "", err
	}
	return filepath.EvalSymlinks(path)
}

// removeStaleVMKernels deletes guest kernels and API Remoting host libraries
// an earlier agent version extracted.
func (a *MetalAgent) removeStaleVMKernels() {
	if a.vmKernel == nil {
		return
	}
	for _, err := range vz.RemoveStaleKernels(a.vmKernelDir, a.vmKernel) {
		a.logger.Warnw("failed to remove a stale VM guest kernel", "error", err)
	}
	if a.apirPayload == nil {
		return
	}
	payload, err := a.apirPayload()
	if err != nil {
		return
	}
	for _, err := range vz.RemoveStaleAPIRHostLibraries(a.vmKernelDir, payload) {
		a.logger.Warnw("failed to remove stale API Remoting host libraries", "error", err)
	}
}

// removeUnusedVMInitramfs deletes the VM root filesystems in the image store
// that no adopted engine's VM booted and no image reference last resolved
// to (vz.RemoveUnusedInitramfs). A VM engine whose booted initramfs is
// recorded nowhere keeps every initramfs. A VM engine is one under
// spec.executor vz or one logging to a VM log, for an adopted engine whose
// executor is unknown.
func (a *MetalAgent) removeUnusedVMInitramfs() {
	if a.vmImageStore == "" {
		return
	}
	var bootedInitramfsPaths []string
	unknownBootKey := ""
	a.mu.RLock()
	for key, p := range a.processes {
		if initramfsPath, ok := vz.ReadBootedInitramfs(vmServiceStateDir(a.vmStateDir, p.Namespace, p.Name)); ok {
			bootedInitramfsPaths = append(bootedInitramfsPaths, initramfsPath)
			continue
		}
		if p.Executor != inferencev1alpha1.ExecutorVZ && !strings.HasPrefix(filepath.Base(p.logPath), vmLogName+"-") {
			continue
		}
		if initramfsPath, ok := vz.BootedInitramfsFromVMLog(p.logPath); ok {
			bootedInitramfsPaths = append(bootedInitramfsPaths, initramfsPath)
			continue
		}
		unknownBootKey = key
		break
	}
	a.mu.RUnlock()
	if unknownBootKey != "" {
		a.logger.Warnw("keeping every VM initramfs: the initramfs a VM engine booted is unknown",
			"key", unknownBootKey)
		return
	}
	removed, errs := vz.RemoveUnusedInitramfs(a.vmImageStore, bootedInitramfsPaths)
	for _, err := range errs {
		a.logger.Warnw("failed to remove an unused VM initramfs", "error", err)
	}
	var bytesFreed int64
	for _, initramfs := range removed {
		bytesFreed += initramfs.Bytes
		a.logger.Infow("removed an unused VM initramfs", "path", initramfs.Path, "bytes", initramfs.Bytes)
	}
	if len(removed) > 0 {
		a.logger.Infow("removed unused VM initramfs files", "files", len(removed), "bytesFreed", bytesFreed)
	}
}
