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
	"path/filepath"
	"strings"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/pkg/ociimage"
)

// engineImagesDirName is the directory under the agent's state directory
// that engine images are unpacked into.
const engineImagesDirName = "images"

// metalRuntimeEngineImage is the image a service of rt runs as its engine:
// spec.image of a spec.executor native service whose MetalRuntime is not a
// daemon, and "" otherwise. The built-in runtimes never run spec.image on the
// host.
func metalRuntimeEngineImage(isvc *inferencev1alpha1.InferenceService, rt *resolvedMetalRuntime) string {
	if rt == nil || rt.isDaemon() || isVZExecutor(isvc) {
		return ""
	}
	return isvc.Spec.Image
}

// refuseEngineImage refuses a start of isvc under rt for its image, or
// returns nil: RuntimeNotAvailable for a daemon with spec.image and for an
// agent with no image store, MetalRuntimeNeedsImage for a MetalRuntime with
// neither binary nor daemon and a service with no image, and
// ImagePlatformNotAvailable for an image with no entry for this host's
// platform. An image that cannot be resolved for another reason is left to
// the start, which retries it on the restart backoff.
func (a *MetalAgent) refuseEngineImage(
	ctx context.Context, isvc *inferencev1alpha1.InferenceService, rt *resolvedMetalRuntime,
) error {
	reference := metalRuntimeEngineImage(isvc, rt)
	switch {
	case rt.isDaemon() && isvc.Spec.Image != "" && !isVZExecutor(isvc):
		return a.refuseStart(ctx, isvc, EventReasonRuntimeNotAvailable, fmt.Sprintf("MetalRuntime %q is a "+
			"daemon, which runs no spec.image: remove spec.image, or name a MetalRuntime with no daemon", rt.Name))
	case !rt.isDaemon() && rt.Spec.Binary == "" && reference == "":
		return a.refuseStart(ctx, isvc, EventReasonMetalRuntimeNeedsImage, fmt.Sprintf("MetalRuntime %q sets "+
			"neither binary nor daemon, so its engine is the InferenceService's spec.image: set spec.image", rt.Name))
	case reference == "":
		return nil
	case a.engineImages == nil:
		return a.refuseStart(ctx, isvc, EventReasonRuntimeNotAvailable, fmt.Sprintf("spec.image %s needs the "+
			"agent's state directory, which images are unpacked into, and it is not resolved", reference))
	}
	_, err := a.engineImages.Resolve(ctx, reference)
	var platformErr *ociimage.PlatformNotAvailableError
	if errors.As(err, &platformErr) {
		return a.refuseStart(ctx, isvc, EventReasonImagePlatformNotAvailable, platformErr.Error())
	}
	return nil
}

// sameEngineImage reports whether the engine p runs for isvc runs the image
// its spec names now: the manifest digest spec.image resolves to on this host
// is the one p started from, and an engine that runs no image is one whose
// service names none. A record that predates the digest holds none, as no
// engine of an older agent ran an image. A reference that cannot be resolved,
// or a MetalRuntime that does not resolve, keeps the engine: the start path
// reports either.
func (a *MetalAgent) sameEngineImage(
	ctx context.Context, isvc *inferencev1alpha1.InferenceService, key string, p *ManagedProcess,
) bool {
	rt, err := a.metalRuntimeOf(isvc)
	if err != nil {
		return true
	}
	reference := metalRuntimeEngineImage(isvc, rt)
	if reference == "" {
		return p.EngineImageDigest == ""
	}
	if a.engineImages == nil {
		return p.EngineImageDigest == ""
	}
	digest, err := a.engineImages.Resolve(ctx, reference)
	if err != nil {
		var platformErr *ociimage.PlatformNotAvailableError
		if errors.As(err, &platformErr) {
			return false
		}
		a.logger.Warnw("cannot resolve the engine image; keeping the running engine", "key", key,
			"image", reference, "error", err)
		return true
	}
	return digest.String() == p.EngineImageDigest
}

// newEngineImageStore is the store engine images are unpacked into, under
// the agent's state directory, or nil when that is not resolved.
func (a *MetalAgent) newEngineImageStore() *ociimage.Store {
	stateDir, err := resolveStateDir(a.config.StateDir, a.home)
	if err != nil {
		a.logger.Warnw("engine images unavailable: the agent's state directory is not resolved", "error", err)
		return nil
	}
	return ociimage.NewStore(filepath.Join(stateDir, engineImagesDirName))
}

// removeUnusedEngineImages deletes the unpacked engine images no adopted
// engine runs. startAdoption runs it before the watcher starts any engine.
func (a *MetalAgent) removeUnusedEngineImages() {
	if a.engineImages == nil {
		return
	}
	inUse := map[string]bool{}
	a.mu.RLock()
	for _, p := range a.processes {
		if p.EngineImageDigest != "" {
			inUse[p.EngineImageDigest] = true
		}
	}
	a.mu.RUnlock()
	for _, err := range a.engineImages.RemoveUnused(inUse) {
		a.logger.Warnw("failed to remove an unused engine image", "error", err)
	}
}

// metalRuntimeExtraArgsRefusal is why spec.extraArgs cannot be appended to
// the engine command line of a MetalRuntime service, or "": a placeholder
// spec.args does not take, or a flag the MetalRuntime passes the engine's
// {bindHost} or {port} with, which decide where the engine listens.
func (a *MetalAgent) metalRuntimeExtraArgsRefusal(isvc *inferencev1alpha1.InferenceService, extraArgs []string) string {
	if err := checkPlaceholders("spec.extraArgs", extraArgs, argsPlaceholderNames); err != nil {
		return err.Error()
	}
	rt, err := a.metalRuntimeOf(isvc)
	if err != nil || rt == nil {
		return ""
	}
	if rt.Spec.ServiceAccountToken == nil && usesServiceAccountTokenPath(extraArgs) {
		return fmt.Sprintf("spec.extraArgs passes {%s} and MetalRuntime %q sets no spec.serviceAccountToken",
			placeholderServiceAccountTokenPath, rt.Name)
	}
	listenerFlags := metalRuntimeListenerFlags(rt.Spec.Args)
	for _, arg := range extraArgs {
		flag, _, _ := strings.Cut(arg, "=")
		if listenerFlags[flag] {
			return fmt.Sprintf("spec.extraArgs %q sets %s, which MetalRuntime %q passes the engine's listen "+
				"address or port with", arg, flag, rt.Name)
		}
	}
	return ""
}

// metalRuntimeListenerFlags are the flags of args whose value carries
// {bindHost} or {port}, as "--flag value" or "--flag=value".
func metalRuntimeListenerFlags(args []string) map[string]bool {
	carriesListener := func(value string) bool {
		return strings.Contains(value, "{"+placeholderBindHost+"}") || strings.Contains(value, "{"+placeholderPort+"}")
	}
	flags := map[string]bool{}
	for i, arg := range args {
		if !strings.HasPrefix(arg, "-") {
			continue
		}
		if flag, value, inline := strings.Cut(arg, "="); inline {
			if carriesListener(value) {
				flags[flag] = true
			}
			continue
		}
		if i+1 < len(args) && carriesListener(args[i+1]) {
			flags[arg] = true
		}
	}
	return flags
}

// metalRuntimeCommand is the program a binary MetalRuntime engine runs and
// what it runs with.
type metalRuntimeCommand struct {
	Program string
	Args    []string
	// Dir is the working directory: the image's WorkingDir inside its root
	// filesystem, or the model store.
	Dir string
	// ImageEnv is the image config's environment without PATH.
	ImageEnv []string
	// ImageDigest is the manifest digest of the image the program is in; ""
	// for spec.binary.
	ImageDigest string
}

// engineCommand builds the command line of a binary MetalRuntime engine:
// spec.binary with spec.args, or, for a service with an engine image, the
// image's entrypoint with spec.args (the image's Cmd when spec.args is
// empty). spec.extraArgs comes last. Placeholders in spec.args and
// spec.extraArgs are replaced; the image's Entrypoint and Cmd are literal.
func (e *MetalRuntimeExecutor) engineCommand(ctx context.Context, config ExecutorConfig, rt *resolvedMetalRuntime,
	values templateValues) (metalRuntimeCommand, error) {
	runtimeArgs, err := renderTemplate(rt.Spec.Args, values)
	if err != nil {
		return metalRuntimeCommand{}, err
	}
	extraArgs, err := renderTemplate(config.ExtraArgs, values)
	if err != nil {
		return metalRuntimeCommand{}, err
	}
	if config.EngineImage == "" {
		program := rt.ProgramPaths[rt.Spec.Binary]
		if program == "" {
			return metalRuntimeCommand{}, fmt.Errorf("MetalRuntime %q: binary %q was not resolved", rt.Name, rt.Spec.Binary)
		}
		return metalRuntimeCommand{Program: program, Args: append(runtimeArgs, extraArgs...), Dir: e.modelStorePath}, nil
	}
	if e.engineImages == nil {
		return metalRuntimeCommand{}, fmt.Errorf("image %s: this agent has no image store", config.EngineImage)
	}
	digest, err := e.engineImages.Resolve(ctx, config.EngineImage)
	if err != nil {
		return metalRuntimeCommand{}, err
	}
	unpacked, err := e.engineImages.Unpack(ctx, config.EngineImage, digest)
	if err != nil {
		return metalRuntimeCommand{}, err
	}
	argv := append(unpacked.Argv(runtimeArgs), extraArgs...)
	var programName string
	if len(argv) > 0 {
		programName = argv[0]
	}
	program, err := unpacked.ProgramPath(programName)
	if err != nil {
		return metalRuntimeCommand{}, fmt.Errorf("image %s: %w", config.EngineImage, err)
	}
	dir := unpacked.WorkingDir()
	if dir == "" {
		dir = e.modelStorePath
	}
	return metalRuntimeCommand{
		Program: program, Args: argv[1:], Dir: dir, ImageEnv: unpacked.Env(), ImageDigest: digest.String(),
	}, nil
}
