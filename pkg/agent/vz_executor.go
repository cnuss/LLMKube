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

	"k8s.io/apimachinery/pkg/api/resource"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/pkg/enginecontainer"
	"github.com/defilantech/llmkube/pkg/vm"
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
	// the VM; warnings name spec fields its extraArgs override.
	Args func(guestModelPath, guestMmprojPath string) (args []string, warnings []error)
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
// device.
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
		Args: func(guestModelPath, guestMmprojPath string) ([]string, []error) {
			gpu := enginecontainer.GPU{Present: metalGPU, Count: 1}
			args, warnings := enginecontainer.LlamaCppArgs(isvc, model, guestModelPath, "", guestMmprojPath, gpu,
				enginecontainer.Listener{UnixSocketPath: enginecontainer.VMGuestSocketPath})
			_, args = enginecontainer.CommandAndArgs(isvc, nil, args)
			if !hasLoadModeExtraArg(args) {
				args = append(args, "--load-mode", vmLoadMode)
			}
			return args, warnings
		},
	}, nil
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
// filesystem, which pkg/vm boots as an initramfs in guest memory on top of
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
	resolved, ok := vm.LastResolvedImage(a.vmImageStore, image)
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
// every GPU buffer into the device's shared-memory window (pkg/vm), so its
// weights and KV cache must fit vm.SharedMemoryWindowBytes. An image that
// brings its own GPU backend, as the mtlv image does, keeps its weights in
// GPU-only blobs, which the window does not bound.
func (a *MetalAgent) vmGPUWindowRefusal(isvc *inferencev1alpha1.InferenceService,
	model *inferencev1alpha1.Model, estimate MemoryEstimate) string {
	if !isVZExecutor(isvc) || model.Spec.Hardware == nil || model.Spec.Hardware.Accelerator != "metal" {
		return ""
	}
	image := vmEngineImage(isvc)
	var resolved vm.ResolvedImage
	configKnown := false
	if a.vmImageStore != "" {
		resolved, configKnown = vm.LastResolvedImage(a.vmImageStore, image)
	}
	if !vm.IsUpstreamLlamaCppImage(image, resolved.Config.Labels, configKnown) {
		return ""
	}
	gpuBufferBytes := estimate.WeightsBytes + estimate.KVCacheBytes
	if gpuBufferBytes <= vm.SharedMemoryWindowBytes {
		return ""
	}
	return fmt.Sprintf("the model's weights and KV cache need %s of GPU buffers, over the %s "+
		"shared-memory window llama.cpp's API Remoting maps them through under spec.executor %q; "+
		"lower spec.contextSize or use a smaller quantization, or set spec.executor to %q",
		formatMemory(gpuBufferBytes), formatMemory(vm.SharedMemoryWindowBytes),
		inferencev1alpha1.ExecutorVZ, inferencev1alpha1.ExecutorNative)
}

// vzExperimentalRefusal is why a service with spec.executor vz is refused by
// an agent started without --enable-experimental-vz.
const vzExperimentalRefusal = "spec.executor vz is experimental: start the metal-agent with --enable-experimental-vz"

// buildVMExecutor registers the VM executor when --enable-experimental-vz is
// set and this agent carries the guest kernel (pkg/vm), and otherwise
// records why the vz executor is unavailable.
func (a *MetalAgent) buildVMExecutor() {
	if !a.config.EnableExperimentalVZ {
		a.vmUnavailable = vzExperimentalRefusal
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
	for _, err := range vm.RemoveStaleKernels(a.vmKernelDir, a.vmKernel) {
		a.logger.Warnw("failed to remove a stale VM guest kernel", "error", err)
	}
	if a.apirPayload == nil {
		return
	}
	payload, err := a.apirPayload()
	if err != nil {
		return
	}
	for _, err := range vm.RemoveStaleAPIRHostLibraries(a.vmKernelDir, payload) {
		a.logger.Warnw("failed to remove stale API Remoting host libraries", "error", err)
	}
}
