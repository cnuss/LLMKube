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
	"io"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/google/go-containerregistry/pkg/name"
	v1 "github.com/google/go-containerregistry/pkg/v1"
	"golang.org/x/sys/unix"
	corev1 "k8s.io/api/core/v1"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/pkg/agent/policy"
)

// containerModelDir is where an engine container sees the model's directory,
// mounted read-only; {modelDir} and {modelPath} in its args are under it.
const containerModelDir = "/models"

// Labels on every engine container the agent runs. containerLabelStateDir
// scopes the containers to the agent whose state directory holds their
// records, so two agents of one user leave each other's alone.
const (
	containerLabelNamespace          = "llmkube.ai/namespace"
	containerLabelName               = "llmkube.ai/name"
	containerLabelSpecHash           = "llmkube.ai/spec-hash"
	containerLabelImageDigest        = "llmkube.ai/image-digest"
	containerLabelModelWeightsDigest = "llmkube.ai/model-weights-digest"
	containerLabelStateDir           = "llmkube.ai/agent-state-dir"
)

// containerGoneTimeout bounds the wait for podman to stop listing a
// container it removed.
const containerGoneTimeout = 30 * time.Second

// containerLogDriver is the podman log driver of engine containers: podman
// keeps their output in a file of its own, which podman logs reads whatever
// the host's journald keeps for the user.
const containerLogDriver = "k8s-file"

// containerLogDriverNone is the podman log driver of an engine container
// with a Discard stream: podman keeps none of its output, which the agent
// reads attached to the container.
const containerLogDriverNone = "none"

// engineContainer names the container a MetalRuntime engine runs in under
// spec.executor podman.
type engineContainer struct {
	Name string `json:"name"`
	ID   string `json:"id"`
}

// isPodmanExecutor reports whether the service's engine runs in a podman
// container.
func isPodmanExecutor(isvc *inferencev1alpha1.InferenceService) bool {
	return isvc.Spec.Executor == inferencev1alpha1.ExecutorPodman
}

// engineContainerName is the name of the container that runs the engine of
// the InferenceService namespace/service.
func engineContainerName(namespace, service string) string {
	return "llmkube-" + namespace + "-" + service
}

// containerVolume is a MetalRuntime volumeMount with its volume's hostPath
// resolved.
type containerVolume struct {
	HostPath      string
	ContainerPath string
	ReadOnly      bool
}

// VolumeNotAllowedError is a MetalRuntime volume whose hostPath resolves
// outside the agent's --allowed-volume-roots, or does not resolve.
type VolumeNotAllowedError struct {
	MetalRuntime string
	HostPath     string
	Resolved     string
	Roots        []string
	Err          error
}

func (e *VolumeNotAllowedError) Error() string {
	if e.Err != nil {
		return fmt.Sprintf("MetalRuntime %q spec.volumes hostPath %s does not resolve: %v",
			e.MetalRuntime, e.HostPath, e.Err)
	}
	roots := "none"
	if len(e.Roots) > 0 {
		roots = strings.Join(e.Roots, ", ")
	}
	return fmt.Sprintf("MetalRuntime %q spec.volumes hostPath %s resolves to %s, outside the agent's "+
		"--allowed-volume-roots (%s); start the agent with --allowed-volume-roots naming a directory that holds it",
		e.MetalRuntime, e.HostPath, e.Resolved, roots)
}

// VolumeNotAvailableError is a MetalRuntime volume whose hostPath fails the
// check its hostPath.type asks for, or that a writable volumeMount cannot
// write to. The engine does not start without it.
type VolumeNotAvailableError struct {
	MetalRuntime string
	Volume       string
	HostPath     string
	// Problem says what is wrong with HostPath, for example "does not
	// exist, and hostPath.type Directory needs a directory".
	Problem string
}

func (e *VolumeNotAvailableError) Error() string {
	return fmt.Sprintf("MetalRuntime %q spec.volumes %s hostPath %s %s; the engine does not start without it",
		e.MetalRuntime, e.Volume, e.HostPath, e.Problem)
}

// hostPathDirectoryMode and hostPathFileMode are the modes the kubelet
// creates a missing DirectoryOrCreate directory and FileOrCreate file with.
const (
	hostPathDirectoryMode os.FileMode = 0o755
	hostPathFileMode      os.FileMode = 0o644
)

// resolveContainerVolumes resolves rt's spec.volumes, symlinks followed,
// checks each as its hostPath.type asks, and returns spec.volumeMounts as the
// container mounts them. A hostPath outside roots is a
// *VolumeNotAllowedError; one that fails its check, or that a writable mount
// cannot write to, a *VolumeNotAvailableError. With createMissing a missing
// DirectoryOrCreate directory or FileOrCreate file is created, as the kubelet
// creates it; without, it passes, for the start to create it.
func resolveContainerVolumes(rt *resolvedMetalRuntime, roots policy.Roots, home string,
	createMissing bool) ([]containerVolume, error) {
	hostPaths := make(map[string]string, len(rt.Spec.Volumes))
	for _, v := range rt.Spec.Volumes {
		if v.HostPath == nil {
			return nil, &VolumeNotAvailableError{MetalRuntime: rt.Name, Volume: v.Name,
				Problem: "is not set: hostPath is a MetalRuntime volume's only source"}
		}
		resolved, err := policy.ResolvePath(v.HostPath.Path, "/", home)
		if err != nil {
			return nil, &VolumeNotAllowedError{MetalRuntime: rt.Name, HostPath: v.HostPath.Path, Err: err}
		}
		if !roots.Contains(resolved) || strings.Contains(resolved, ",") {
			return nil, &VolumeNotAllowedError{MetalRuntime: rt.Name, HostPath: v.HostPath.Path, Resolved: resolved,
				Roots: roots.Dirs()}
		}
		pathType := corev1.HostPathUnset
		if v.HostPath.Type != nil {
			pathType = *v.HostPath.Type
		}
		if problem := checkHostPathType(resolved, pathType, createMissing); problem != "" {
			return nil, &VolumeNotAvailableError{MetalRuntime: rt.Name, Volume: v.Name, HostPath: v.HostPath.Path,
				Problem: problem}
		}
		hostPaths[v.Name] = resolved
	}
	volumes := make([]containerVolume, 0, len(rt.Spec.VolumeMounts))
	for _, m := range rt.Spec.VolumeMounts {
		resolved, ok := hostPaths[m.Name]
		if !ok {
			return nil, fmt.Errorf("MetalRuntime %q spec.volumeMounts %s names no volume of spec.volumes",
				rt.Name, m.MountPath)
		}
		if !m.ReadOnly {
			if problem := hostPathWritableProblem(resolved); problem != "" {
				return nil, &VolumeNotAvailableError{MetalRuntime: rt.Name, Volume: m.Name, HostPath: resolved,
					Problem: problem + ", and spec.volumeMounts mounts it writable at " + m.MountPath}
			}
		}
		volumes = append(volumes, containerVolume{HostPath: resolved, ContainerPath: m.MountPath,
			ReadOnly: m.ReadOnly})
	}
	return volumes, nil
}

// checkHostPathType returns what keeps hostPath from passing the check
// pathType asks for, as the kubelet checks a hostPath volume, or "". With
// createMissing a missing DirectoryOrCreate or FileOrCreate path is created;
// without, it passes.
func checkHostPathType(hostPath string, pathType corev1.HostPathType, createMissing bool) string {
	if pathType == corev1.HostPathUnset {
		return ""
	}
	info, err := os.Stat(hostPath)
	if errors.Is(err, os.ErrNotExist) {
		switch pathType {
		case corev1.HostPathDirectoryOrCreate:
			if !createMissing {
				return ""
			}
			if err := os.MkdirAll(hostPath, hostPathDirectoryMode); err != nil {
				return fmt.Sprintf("does not exist and cannot be created as hostPath.type %s asks: %v", pathType, err)
			}
			return ""
		case corev1.HostPathFileOrCreate:
			if !createMissing {
				return ""
			}
			file, err := os.OpenFile(hostPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, hostPathFileMode)
			if err != nil {
				return fmt.Sprintf("does not exist and cannot be created as hostPath.type %s asks: %v", pathType, err)
			}
			if err := file.Close(); err != nil {
				return fmt.Sprintf("was created as hostPath.type %s asks, and closing it failed: %v", pathType, err)
			}
			return ""
		}
		return fmt.Sprintf("does not exist, and hostPath.type %s needs one", pathType)
	}
	if err != nil {
		return fmt.Sprintf("cannot be checked as hostPath.type %s asks: %v", pathType, err)
	}
	mode := info.Mode()
	var matches bool
	switch pathType {
	case corev1.HostPathDirectory, corev1.HostPathDirectoryOrCreate:
		matches = mode.IsDir()
	case corev1.HostPathFile, corev1.HostPathFileOrCreate:
		matches = mode.IsRegular()
	case corev1.HostPathSocket:
		matches = mode&os.ModeSocket != 0
	case corev1.HostPathCharDev:
		matches = mode&os.ModeDevice != 0 && mode&os.ModeCharDevice != 0
	case corev1.HostPathBlockDev:
		matches = mode&os.ModeDevice != 0 && mode&os.ModeCharDevice == 0
	default:
		return fmt.Sprintf("has hostPath.type %s, which the agent does not check", pathType)
	}
	if !matches {
		return fmt.Sprintf("is a %s, and hostPath.type %s needs another kind", hostPathKind(mode), pathType)
	}
	return ""
}

// hostPathWritableProblem returns why the agent's user, which the engine's
// container runs as, cannot write to the existing hostPath, or "". A missing
// hostPath is left to the mount, as an unset hostPath.type leaves it.
func hostPathWritableProblem(hostPath string) string {
	err := unix.Access(hostPath, unix.W_OK)
	switch {
	case err == nil, errors.Is(err, unix.ENOENT):
		return ""
	case errors.Is(err, unix.EROFS):
		return "is on a read-only filesystem"
	}
	return fmt.Sprintf("is not writable by the agent's user (uid %d): %v", os.Getuid(), err)
}

// hostPathKind names the kind of file mode is, as a refusal says it.
func hostPathKind(mode os.FileMode) string {
	switch {
	case mode.IsDir():
		return "directory"
	case mode.IsRegular():
		return "regular file"
	case mode&os.ModeSocket != 0:
		return "socket"
	case mode&os.ModeCharDevice != 0:
		return "character device"
	case mode&os.ModeDevice != 0:
		return "block device"
	case mode&os.ModeNamedPipe != 0:
		return "named pipe"
	}
	return "file of mode " + mode.String()
}

// containerRunSpec is what podmanRunArgs starts one engine container with.
type containerRunSpec struct {
	Name   string
	Labels map[string]string
	// Image is the image reference, pinned by digest.
	Image string
	// ModelDir is the host directory mounted read-only at
	// containerModelDir; empty mounts none.
	ModelDir string
	// ServiceAccountTokenDir is the engine's token directory on the host,
	// mounted read-only at containerServiceAccountTokenDir: a directory, so
	// the renamed file of a renewal shows in the container; empty mounts
	// none.
	ServiceAccountTokenDir string
	Volumes                []containerVolume
	// Devices are fully qualified CDI device names.
	Devices []string
	// Env is NAME=value entries; PassthroughEnv names variables podman
	// passes on from its own environment.
	Env            []string
	PassthroughEnv []string
	// MemoryLimitBytes is the container's cgroup memory limit; 0 sets none.
	MemoryLimitBytes uint64
	// Args follow the image: they replace its Cmd and go to its entrypoint.
	Args []string
}

// podmanRunArgs is the podman command line that starts spec's container:
// detached, with no restart policy, so only the agent restarts it; on the
// host's network with no published port, so the engine listens on loopback
// as a host process does; with a read-only root and tmpfs on /tmp, /var/tmp
// and /run, so the engine writes only there and to its volumes; and as the
// agent's own uid and gid (keep-id), so a volume's files keep the host
// owner.
func podmanRunArgs(spec containerRunSpec) []string {
	return podmanContainerArgs([]string{"run", "--detach"}, containerLogDriver, spec)
}

// podmanCreateArgs is the podman command line that creates spec's container
// as podmanRunArgs starts it, with the none log driver, for a start attached
// to its output.
func podmanCreateArgs(spec containerRunSpec) []string {
	return podmanContainerArgs([]string{"create"}, containerLogDriverNone, spec)
}

// podmanContainerArgs is subcommand followed by the flags, image and args
// of spec's container, logging with logDriver.
func podmanContainerArgs(subcommand []string, logDriver string, spec containerRunSpec) []string {
	args := append(subcommand, "--name", spec.Name, "--network", "host", "--pull", "never",
		"--log-driver", logDriver, "--read-only", "--read-only-tmpfs=true", "--userns", "keep-id")
	labelKeys := make([]string, 0, len(spec.Labels))
	for key := range spec.Labels {
		labelKeys = append(labelKeys, key)
	}
	slices.Sort(labelKeys)
	for _, key := range labelKeys {
		args = append(args, "--label", key+"="+spec.Labels[key])
	}
	if spec.ModelDir != "" {
		args = append(args, "--mount", bindMount(spec.ModelDir, containerModelDir, true))
	}
	if spec.ServiceAccountTokenDir != "" {
		args = append(args, "--mount", bindMount(spec.ServiceAccountTokenDir, containerServiceAccountTokenDir, true))
	}
	for _, v := range spec.Volumes {
		args = append(args, "--mount", bindMount(v.HostPath, v.ContainerPath, v.ReadOnly))
	}
	for _, device := range spec.Devices {
		args = append(args, "--device", device)
	}
	for _, entry := range spec.Env {
		args = append(args, "--env", entry)
	}
	for _, envName := range spec.PassthroughEnv {
		args = append(args, "--env", envName)
	}
	if spec.MemoryLimitBytes > 0 {
		args = append(args, "--memory", strconv.FormatUint(spec.MemoryLimitBytes, 10))
	}
	return append(append(args, spec.Image), spec.Args...)
}

// bindMount is podman's --mount value binding hostPath at containerPath.
func bindMount(hostPath, containerPath string, readOnly bool) string {
	mount := "type=bind,source=" + hostPath + ",destination=" + containerPath
	if readOnly {
		mount += ",ro=true"
	}
	return mount
}

// pinnedImageReference is reference's repository at digest.
func pinnedImageReference(reference string, digest v1.Hash) (string, error) {
	ref, err := name.ParseReference(reference)
	if err != nil {
		return "", fmt.Errorf("image reference %q: %w", reference, err)
	}
	return ref.Context().Digest(digest.String()).String(), nil
}

// containerTemplateValues are values with {modelPath}, {modelDir} and
// {serviceAccountTokenPath} as the container sees them: model's directory is
// containerModelDir, and token's directory is containerServiceAccountTokenDir.
func containerTemplateValues(values templateValues, model metalRuntimeModel,
	token *serviceAccountTokenProjection) templateValues {
	if token != nil {
		values.ServiceAccountTokenPath = token.containerTokenPath()
	}
	if model.Dir == "" {
		return values
	}
	values.ModelDir = containerModelDir
	values.ModelPath = containerModelDir
	if rel, err := filepath.Rel(model.Dir, model.Path); err == nil && filepath.IsLocal(rel) {
		values.ModelPath = path.Join(containerModelDir, filepath.ToSlash(rel))
	}
	return values
}

// containerLabels are the labels of the container that runs config's engine
// from the image at imageDigest.
func (e *MetalRuntimeExecutor) containerLabels(config ExecutorConfig, imageDigest string) map[string]string {
	labels := map[string]string{
		inferencev1alpha1.LabelManagedBy: inferencev1alpha1.ManagedByMetalAgent,
		containerLabelNamespace:          config.Namespace,
		containerLabelName:               config.Name,
		containerLabelImageDigest:        imageDigest,
		containerLabelStateDir:           e.containerStateDir,
	}
	if config.SpecHash != "" {
		labels[containerLabelSpecHash] = config.SpecHash
	}
	if config.ModelWeightsDigest != "" {
		labels[containerLabelModelWeightsDigest] = config.ModelWeightsDigest
	}
	return labels
}

// passthroughEnvNames are the --engine-env-passthrough names set in the
// agent's environment, which podman passes on to the container.
func (e *MetalRuntimeExecutor) passthroughEnvNames() []string {
	var names []string
	for _, n := range e.envPassthrough {
		if _, ok := os.LookupEnv(n); ok {
			names = append(names, n)
		}
	}
	return names
}

// containerArgs are the args after the image: spec.args, then spec.extraArgs,
// placeholders replaced with values; the image's Cmd stands in for spec.args
// when it is empty, as for an image engine on the host.
func (e *MetalRuntimeExecutor) containerArgs(ctx context.Context, config ExecutorConfig, rt *resolvedMetalRuntime,
	image string, values templateValues) ([]string, error) {
	runtimeArgs, err := renderTemplate(rt.Spec.Args, values)
	if err != nil {
		return nil, err
	}
	extraArgs, err := renderTemplate(config.ExtraArgs, values)
	if err != nil {
		return nil, err
	}
	if len(runtimeArgs) == 0 && len(extraArgs) > 0 {
		if runtimeArgs, err = e.containers.ImageCommand(ctx, image); err != nil {
			return nil, err
		}
	}
	return append(runtimeArgs, extraArgs...), nil
}

// startContainer runs the service's spec.image as a podman container, then
// lifecycle.postStart next to the startup probe, as startBinary does for a
// host process. The service's previous container is stopped and removed
// first, since a device the engine uses may admit one process at a time. A
// failed postStart or probe stops and removes the container.
func (e *MetalRuntimeExecutor) startContainer(ctx context.Context, config ExecutorConfig, rt *resolvedMetalRuntime,
	engine *metalRuntimeEngine, postStart *corev1.LifecycleHandler, target metalRuntimeProbeTarget,
	model metalRuntimeModel,
) (*ManagedProcess, error) {
	switch {
	case e.containers == nil:
		return nil, errors.New("this agent runs no podman")
	case config.EngineImage == "":
		return nil, fmt.Errorf("MetalRuntime %q: spec.executor %s runs the service's spec.image, and it sets none",
			rt.Name, inferencev1alpha1.ExecutorPodman)
	case e.engineImages == nil:
		return nil, fmt.Errorf("image %s: this agent has no image store", config.EngineImage)
	}
	digest, err := e.engineImages.Resolve(ctx, config.EngineImage)
	if err != nil {
		return nil, err
	}
	image, err := pinnedImageReference(config.EngineImage, digest)
	if err != nil {
		return nil, err
	}
	volumes, err := resolveContainerVolumes(rt, e.volumeRoots, e.home, true)
	if err != nil {
		return nil, err
	}
	if strings.Contains(model.Dir, ",") {
		return nil, fmt.Errorf("model directory %s holds a comma, which a podman bind mount cannot carry", model.Dir)
	}
	containerName := engineContainerName(config.Namespace, config.Name)
	grace := rt.gracePeriod()
	if err := stopEngineContainer(ctx, e.containers, containerName, grace); err != nil {
		return nil, fmt.Errorf("stop the service's previous container %s: %w", containerName, err)
	}
	if err := e.containers.Pull(ctx, image); err != nil {
		return nil, err
	}
	containerValues := containerTemplateValues(target.Values, model, engine.ServiceAccountToken)
	args, err := e.containerArgs(ctx, config, rt, image, containerValues)
	if err != nil {
		return nil, err
	}
	spec := containerRunSpec{
		Name: containerName, Labels: e.containerLabels(config, digest.String()), Image: image, ModelDir: model.Dir,
		Volumes: volumes, Devices: rt.Spec.Devices, PassthroughEnv: e.passthroughEnvNames(),
		MemoryLimitBytes: config.ContainerMemoryLimitBytes, Args: args,
		Env: metalRuntimeEnvEntries(rt.Spec, containerValues.ServiceAccountTokenPath),
	}
	if token := engine.ServiceAccountToken; token != nil {
		spec.ServiceAccountTokenDir = token.Dir
		if strings.Contains(spec.ServiceAccountTokenDir, ",") {
			return nil, fmt.Errorf("ServiceAccount token directory %s holds a comma, which a podman bind mount "+
				"cannot carry", spec.ServiceAccountTokenDir)
		}
	}
	port := target.Port
	e.logger.Infow("starting MetalRuntime engine container",
		"metalRuntime", rt.Name, "container", containerName, "image", image, "args", args,
		"modelDir", model.Dir, "devices", rt.Spec.Devices, "memoryLimitBytes", spec.MemoryLimitBytes, "port", port)

	streams := newEngineStreams(rt.Spec.Output)
	var logPath string
	var logFile *os.File
	if streams.anyToLogFile() {
		logPath = e.processLogPath(rt.Name, config.Namespace, config.Name)
		if logFile, err = openEngineLog("MetalRuntime "+rt.Name, logPath); err != nil {
			return nil, err
		}
		defer func() { _ = logFile.Close() }()
	}
	runArgs := podmanRunArgs(spec)
	if streams.anyDiscarded() {
		runArgs = podmanCreateArgs(spec)
	}
	containerID, err := e.containers.Run(ctx, runArgs)
	if err != nil {
		return nil, err
	}
	removeContainer := func() {
		if stopErr := stopEngineContainer(context.Background(), e.containers, containerName, grace); stopErr != nil {
			e.logger.Warnw("failed to remove a MetalRuntime engine container whose start failed",
				"metalRuntime", rt.Name, "container", containerName, "error", stopErr)
		}
	}
	engine.Container = &engineContainer{Name: containerName, ID: containerID}
	config.metalRuntimeEngine = engine
	if config.OnSpawned != nil {
		if err := config.OnSpawned(SpawnedProcess{
			Port: port, ModelPath: target.Values.ModelPath, LogPath: logPath, BindHost: bindHost(config),
			MetalRuntime: engine, Executor: inferencev1alpha1.ExecutorPodman,
		}); err != nil {
			removeContainer()
			return nil, fmt.Errorf("record spawned container: %w", err)
		}
	}
	var exit *childExit
	var discarded *discardedOutputTail
	if streams.anyDiscarded() {
		discarded = newDiscardedOutputTail()
		stdout, stderr := containerOutputWriters(streams, logFile, discarded)
		if exit, err = e.containers.StartAttached(containerName, stdout, stderr); err != nil {
			removeContainer()
			return nil, err
		}
		go func() { <-exit.done; discarded.endSource() }()
	} else {
		if err := e.containers.FollowLogs(containerName, time.Time{}, logFile); err != nil {
			e.logger.Warnw("cannot copy the engine container's output to its log",
				"container", containerName, "log", logPath, "error", err)
		}
		if exit, err = e.containers.WatchExit(containerName); err != nil {
			removeContainer()
			return nil, err
		}
	}

	process := &ManagedProcess{
		Name:              config.Name,
		Namespace:         config.Namespace,
		Port:              port,
		ModelPath:         target.Values.ModelPath,
		ModelID:           target.Values.ServedModel,
		MetalRuntime:      engine,
		Executor:          inferencev1alpha1.ExecutorPodman,
		StartedAt:         time.Now(),
		exit:              exit,
		logPath:           logPath,
		discardedOutput:   discarded,
		EngineImageDigest: digest.String(),
	}
	if err := startWithPostStart(engine.Probes, postStart, target, exit.done); err != nil {
		removeContainer()
		if errors.Is(err, errChildExited) {
			return nil, withOutputTail(fmt.Errorf("MetalRuntime %q engine container %w (%s)", rt.Name, err,
				exit.status()), logPath, discarded)
		}
		return nil, withOutputTail(fmt.Errorf("MetalRuntime %q engine container failed its %w", rt.Name, err),
			logPath, discarded)
	}
	if discarded != nil {
		discarded.stopKeepingTail()
	}
	process.Healthy = true
	e.logger.Infow("MetalRuntime engine container ready",
		"metalRuntime", rt.Name, "container", containerName, "port", port, "modelID", process.ModelID)
	return process, nil
}

// containerOutputWriters are where a container's stdout and stderr are
// copied to: logFile for a LogFile stream and discarded for a Discard one.
func containerOutputWriters(streams engineStreams, logFile *os.File,
	discarded *discardedOutputTail) (stdout, stderr io.Writer) {
	writerOf := func(destination inferencev1alpha1.MetalRuntimeStreamDestination) io.Writer {
		if destination == inferencev1alpha1.MetalRuntimeStreamDiscard {
			return discarded
		}
		return logFile
	}
	return writerOf(streams.stdout), writerOf(streams.stderr)
}

// stopEngineContainer stops container within grace, removes it, and returns
// once podman no longer has it, so a replacement that needs a device only one
// process may hold starts after it is free. A container that does not exist
// is stopped.
func stopEngineContainer(
	ctx context.Context, containers containerRuntime, container string, grace time.Duration,
) error {
	if err := containers.Stop(ctx, container, grace); err != nil && !errors.Is(err, errContainerNotFound) {
		return err
	}
	if err := containers.Remove(ctx, container); err != nil {
		return err
	}
	deadline := time.Now().Add(containerGoneTimeout)
	for {
		_, err := containers.Inspect(ctx, container)
		switch {
		case errors.Is(err, errContainerNotFound):
			return nil
		case err != nil:
			return err
		case !time.Now().Before(deadline):
			return fmt.Errorf("container %s still exists %s after its removal", container, containerGoneTimeout)
		}
		sleepUntil(deadline, stopPollInterval)
	}
}

// containerMemoryCurrentFile is the cgroup v2 file holding a cgroup's
// memory use.
const containerMemoryCurrentFile = "memory.current"

// defaultCgroupRoot is the cgroup v2 mount.
const defaultCgroupRoot = "/sys/fs/cgroup"

// measureContainerFootprint is the memory container uses: its cgroup's
// memory.current when the memory controller is on for it, otherwise the sum
// of the RSS of the processes in it.
func measureContainerFootprint(ctx context.Context, containers containerRuntime, container, cgroupRoot string,
	processes MemoryProvider) (uint64, error) {
	state, err := containers.Inspect(ctx, container)
	if err != nil {
		return 0, err
	}
	if !state.Running {
		return 0, fmt.Errorf("container %s is not running", container)
	}
	if state.CgroupPath != "" {
		raw, err := os.ReadFile(filepath.Join(cgroupRoot, state.CgroupPath, containerMemoryCurrentFile))
		if err == nil {
			if current, err := strconv.ParseUint(strings.TrimSpace(string(raw)), 10, 64); err == nil {
				return current, nil
			}
		}
	}
	pids, err := containers.ProcessIDs(ctx, container)
	if err != nil {
		return 0, err
	}
	var total uint64
	var measured int
	for _, pid := range pids {
		rss, err := processes.ProcessFootprint(pid)
		if err != nil {
			continue // exited since podman top listed it
		}
		total += rss
		measured++
	}
	if measured == 0 {
		return 0, fmt.Errorf("container %s: no process in it could be measured", container)
	}
	return total, nil
}
