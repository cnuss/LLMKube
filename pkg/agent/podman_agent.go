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
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	goruntime "runtime"
	"slices"
	"strings"
	"time"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/pkg/agent/policy"
)

// podmanProgramName is the program the agent looks for on its $PATH when
// --podman-bin is not set.
const podmanProgramName = "podman"

// podmanCgroupMemoryController is the cgroup controller podman sets
// --memory with.
const podmanCgroupMemoryController = "memory"

// ParseAllowedVolumeRoots resolves --allowed-volume-roots: each entry must be
// an absolute path to an existing directory.
func ParseAllowedVolumeRoots(entries []string) (policy.Roots, error) {
	var roots []string
	for _, entry := range entries {
		entry = strings.TrimSpace(entry)
		if entry == "" {
			continue
		}
		if !filepath.IsAbs(entry) {
			return policy.Roots{}, fmt.Errorf("allowed volume root %q must be an absolute path", entry)
		}
		info, err := os.Stat(entry)
		if err != nil {
			return policy.Roots{}, fmt.Errorf("allowed volume root %q: %w", entry, err)
		}
		if !info.IsDir() {
			return policy.Roots{}, fmt.Errorf("allowed volume root %q is not a directory", entry)
		}
		roots = append(roots, entry)
	}
	resolved, _, err := policy.NewRoots(roots, "")
	return resolved, err
}

// podmanProgram is the podman that runs engine containers on goos, or why
// there is none: podmanBin when set, otherwise podman on the agent's $PATH.
func podmanProgram(goos, podmanBin string, lookPath func(string) (string, error)) (program, unavailable string) {
	if goos != "linux" {
		return "", fmt.Sprintf("spec.executor %s runs on Linux hosts only; set spec.executor to %s",
			inferencev1alpha1.ExecutorPodman, inferencev1alpha1.ExecutorNative)
	}
	program, err := findPodman(podmanBin, lookPath)
	if err != nil {
		return "", err.Error()
	}
	return program, ""
}

// findPodman is podmanBin when set, otherwise podman on the agent's $PATH.
func findPodman(podmanBin string, lookPath func(string) (string, error)) (string, error) {
	if podmanBin != "" {
		return podmanBin, nil
	}
	found, err := lookPath(podmanProgramName)
	if err != nil {
		return "", fmt.Errorf("spec.executor %s needs podman, which is not on the agent's $PATH: install "+
			"podman, or start the agent with --podman-bin", inferencev1alpha1.ExecutorPodman)
	}
	return found, nil
}

// buildContainerRuntime makes podman the agent's container runtime when it
// is available and answers podman info, and otherwise records why
// spec.executor podman is unavailable.
func (a *MetalAgent) buildContainerRuntime() {
	program, unavailable := podmanProgram(goruntime.GOOS, a.config.PodmanBin, exec.LookPath)
	if unavailable != "" {
		a.containersUnavailable = unavailable
		return
	}
	stateDir, err := resolveStateDir(a.config.StateDir, a.home)
	if err != nil {
		a.containersUnavailable = fmt.Sprintf("the agent's state directory, which labels its containers, "+
			"is not resolved: %v", err)
		a.logger.Warnw("podman executor unavailable", "reason", a.containersUnavailable)
		return
	}
	containers := podmanCLI{program: program}
	ctx, cancel := context.WithTimeout(context.Background(), podmanCommandTimeout)
	defer cancel()
	controllers, err := containers.CgroupControllers(ctx)
	if err != nil {
		a.containersUnavailable = fmt.Sprintf("podman at %s does not answer podman info: %v", program, err)
		a.logger.Warnw("podman executor unavailable", "reason", a.containersUnavailable)
		return
	}
	a.containers = containers
	a.containerStateDir = stateDir
	a.containerMemoryLimited = slices.Contains(controllers, podmanCgroupMemoryController)
	a.logger.Infow("podman executor available", "podman", program, "cgroupControllers", controllers,
		"memoryLimits", a.containerMemoryLimited)
}

// podmanExecutorRefusal is why this agent cannot run a service of runtime
// under spec.executor podman, or "" when it can.
func (a *MetalAgent) podmanExecutorRefusal(runtime string) string {
	if !inferencev1alpha1.IsMetalRuntimeName(runtime) {
		return fmt.Sprintf("spec.executor %s runs MetalRuntime engines only, and runtime %q is built in: "+
			"name a MetalRuntime whose engine is the service's spec.image (a llama.cpp server image, for "+
			"one), or set spec.executor to %s", inferencev1alpha1.ExecutorPodman, runtime,
			inferencev1alpha1.ExecutorNative)
	}
	if a.containers == nil {
		return a.containersUnavailable
	}
	return ""
}

// refuseContainerEngine refuses a spec.executor podman start of isvc under
// rt, or returns nil: ExecutorNotAvailable for a daemon, which runs in no
// container, MetalRuntimeNeedsImage for a service with no spec.image, and
// VolumeNotAllowed for a spec.volumes hostPath outside
// --allowed-volume-roots, and VolumeNotAvailable for one that fails its
// hostPath.type check or that a writable mount cannot write to.
func (a *MetalAgent) refuseContainerEngine(
	ctx context.Context, isvc *inferencev1alpha1.InferenceService, rt *resolvedMetalRuntime,
) error {
	if !isPodmanExecutor(isvc) {
		return nil
	}
	switch {
	case rt.isDaemon():
		return a.refuseStart(ctx, isvc, EventReasonExecutorNotAvailable, fmt.Sprintf("MetalRuntime %q is a "+
			"daemon, which the agent loads models into and runs in no container: set spec.executor to %s",
			rt.Name, inferencev1alpha1.ExecutorNative))
	case isvc.Spec.Image == "":
		return a.refuseStart(ctx, isvc, EventReasonMetalRuntimeNeedsImage, fmt.Sprintf("spec.executor %s "+
			"runs the service's spec.image as MetalRuntime %q's engine: set spec.image",
			inferencev1alpha1.ExecutorPodman, rt.Name))
	}
	if _, err := resolveContainerVolumes(rt, a.config.AllowedVolumeRoots, a.home, false); err != nil {
		var notAvailable *VolumeNotAvailableError
		if errors.As(err, &notAvailable) {
			return a.refuseStart(ctx, isvc, EventReasonVolumeNotAvailable, err.Error())
		}
		return a.refuseStart(ctx, isvc, EventReasonVolumeNotAllowed, err.Error())
	}
	return nil
}

// containerMemoryLimitBytes is the cgroup memory limit of isvc's container,
// charged charge bytes: the engine memory limit (engineMemoryLimitBytes),
// which the kernel then enforces too. It is 0, no limit, for any executor
// but podman, when podman cannot set one for the agent's user, when the
// engine memory limit is off or the service opts out, and with no charge.
func (a *MetalAgent) containerMemoryLimitBytes(isvc *inferencev1alpha1.InferenceService, charge uint64) uint64 {
	if !isPodmanExecutor(isvc) || !a.containerMemoryLimited || a.config.EngineMemoryLimit == nil || charge == 0 {
		return 0
	}
	factor := a.config.EngineMemoryLimit.Factor
	if override := isvc.Spec.EngineMemoryLimit; override != nil {
		if override.Disabled {
			return 0
		}
		if override.Factor != nil {
			factor = *override.Factor
		}
	}
	return engineMemoryLimitBytes(charge, factor)
}

// stopContainerEngine stops and removes an engine's container within grace.
func (a *MetalAgent) stopContainerEngine(container *engineContainer, grace time.Duration) error {
	if a.containers == nil {
		return fmt.Errorf("no podman to stop container %s: %s", container.Name, a.containersUnavailable)
	}
	if err := stopEngineContainer(context.Background(), a.containers, container.Name, grace); err != nil {
		return fmt.Errorf("failed to stop container %s: %w", container.Name, err)
	}
	return nil
}

// containerFootprint is the watchdog's footprint of an engine's container.
func (a *MetalAgent) containerFootprint(container string) (uint64, error) {
	if a.containers == nil {
		return 0, fmt.Errorf("no podman to measure container %s", container)
	}
	root := a.containerCgroupRoot
	if root == "" {
		root = defaultCgroupRoot
	}
	ctx, cancel := context.WithTimeout(context.Background(), podmanCommandTimeout)
	defer cancel()
	return measureContainerFootprint(ctx, a.containers, container, root, a.memoryProvider)
}
