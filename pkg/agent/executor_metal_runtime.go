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
	"slices"
	"strings"
	"syscall"
	"time"

	"go.uber.org/zap"
	corev1 "k8s.io/api/core/v1"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/pkg/agent/ingress"
	"github.com/defilantech/llmkube/pkg/agent/policy"
	"github.com/defilantech/llmkube/pkg/ociimage"
)

// modelDownloader fetches a downloaded Model source, or stages its spec.files,
// into the model store and returns where they are. MetalExecutor implements
// it.
type modelDownloader interface {
	ensureRecordedModel(ctx context.Context, config ExecutorConfig) (stagedModelFiles, error)
}

// metalRuntimeEngine is what the agent keeps about one MetalRuntime service's
// engine, on its process and its record: enough to probe it, stop it, and
// tell whether its MetalRuntime changed.
type metalRuntimeEngine struct {
	// Name is the MetalRuntime's name.
	Name string `json:"name"`
	// Digest is resolvedMetalRuntime.digest at the start.
	Digest string `json:"digest"`
	// Daemon is true for a model loaded into a daemon, which has no process.
	Daemon bool `json:"daemon,omitempty"`
	// APIPrefix is the daemon's apiPrefix when it is not /v1.
	APIPrefix string `json:"apiPrefix,omitempty"`
	// Routes are the MetalRuntime's spec.routes, which the ingress and the
	// client proxy allow for this engine.
	Routes []ingress.EngineRoute `json:"routes,omitempty"`
	// Env is the MetalRuntime's spec.env as NAME=value entries.
	Env []string `json:"env,omitempty"`
	// Probes are the probes the service runs under after its start.
	Probes metalRuntimeProbes `json:"probes"`
	// PreStop is lifecycle.preStop with its placeholders filled in.
	PreStop *corev1.LifecycleHandler `json:"preStop,omitempty"`
	// GracePeriodSeconds bounds a stop: preStop, then SIGTERM to SIGKILL.
	GracePeriodSeconds int64 `json:"gracePeriodSeconds"`
	// Container is the podman container of a spec.executor podman engine,
	// which has no process of the agent's; nil for a host process and a
	// daemon.
	Container *engineContainer `json:"container,omitempty"`
	// Output is the MetalRuntime's spec.output; nil sends both streams to
	// the log file.
	Output *inferencev1alpha1.MetalRuntimeOutput `json:"output,omitempty"`
	// DiscardedOutputPipe is the named pipe a host process writes its
	// Discard streams to, which a restarted agent reopens; empty when it
	// has none.
	DiscardedOutputPipe string `json:"discardedOutputPipe,omitempty"`
	// ServiceAccountToken is the token the agent keeps current for the
	// engine; nil when its MetalRuntime asks for none.
	ServiceAccountToken *serviceAccountTokenProjection `json:"serviceAccountToken,omitempty"`
}

// gracePeriod is GracePeriodSeconds, or stopGracePeriod when unset.
func (e *metalRuntimeEngine) gracePeriod() time.Duration {
	if e.GracePeriodSeconds > 0 {
		return time.Duration(e.GracePeriodSeconds) * time.Second
	}
	return stopGracePeriod
}

// metalRuntimeProcessExecutor starts MetalRuntime services and stops a binary
// engine it spawned within a grace period. MetalRuntimeExecutor implements it.
type metalRuntimeProcessExecutor interface {
	ProcessExecutor
	stopChildWithin(pid int, grace time.Duration) error
}

// MetalRuntimeExecutor serves the InferenceServices whose spec.runtime names a
// MetalRuntime: for a binary it runs one engine process per service, and for
// a daemon it loads each service's model with lifecycle.postStart.
type MetalRuntimeExecutor struct {
	modelStorePath string
	downloader     modelDownloader
	programs       binaryRules
	logger         *zap.SugaredLogger
	// engineImages unpacks the images MetalRuntime services run; nil when
	// the agent's state directory is not resolved.
	engineImages *ociimage.Store
	// containers runs spec.executor podman engines; nil when podman is not
	// available to the agent.
	containers containerRuntime
	// containerStateDir labels the containers this agent runs.
	containerStateDir string
	// volumeRoots is --allowed-volume-roots, which every spec.volumes
	// hostPath must resolve into, and home expands a "~" in one.
	volumeRoots policy.Roots
	home        string

	// allocatePort picks each engine's port; a seam so tests can point the
	// probes at a fake server.
	allocatePort func() (int, error)

	childTracker
	engineEnv
}

// NewMetalRuntimeExecutor creates the MetalRuntime executor. downloader
// fetches http(s)://, hf:// and s3:// sources; programs resolves exec
// lifecycle handlers.
func NewMetalRuntimeExecutor(
	modelStorePath string, downloader modelDownloader, programs binaryRules, logger *zap.SugaredLogger,
) *MetalRuntimeExecutor {
	return &MetalRuntimeExecutor{
		modelStorePath: modelStorePath,
		downloader:     downloader,
		programs:       programs,
		logger:         logger,
		allocatePort:   allocateLoopbackPort,
	}
}

// StartProcess starts config.MetalRuntime for one InferenceService and blocks
// until its startup and readiness probes pass, its lifecycle.postStart or a
// probe fails, or a started engine exits.
func (e *MetalRuntimeExecutor) StartProcess(ctx context.Context, config ExecutorConfig) (*ManagedProcess, error) {
	rt := config.MetalRuntime
	if rt == nil {
		return nil, errors.New("no MetalRuntime was resolved for this start")
	}
	probes := rt.Probes
	if config.MetalRuntimeProbes != nil {
		probes = *config.MetalRuntimeProbes
	}
	var model metalRuntimeModel
	if usesModelPlaceholder(rt, config.ExtraArgs) {
		var err error
		if model, err = e.resolveModel(ctx, config); err != nil {
			return nil, err
		}
	}
	values := templateValues{
		ModelPath:   model.Path,
		ModelDir:    model.Dir,
		BindHost:    bindHost(config),
		ContextSize: config.ContextSize,
		ServedModel: metalRuntimeServedName(config),
		Name:        config.Name,
		Namespace:   config.Namespace,
		MemoryBytes: config.AdmittedMemoryBytes,
	}
	var serviceAccountToken *serviceAccountTokenProjection
	if token := config.ServiceAccountToken; token != nil {
		projection := token.Projection
		if err := writeServiceAccountTokenFile(projection.hostTokenPath(), token.Token); err != nil {
			return nil, fmt.Errorf("write the engine's ServiceAccount token: %w", err)
		}
		serviceAccountToken = &projection
		values.ServiceAccountTokenPath = projection.hostTokenPath()
	}
	if rt.isDaemon() {
		values.Port = rt.enginePort()
	} else {
		port, err := e.allocatePort()
		if err != nil {
			return nil, fmt.Errorf("failed to allocate port: %w", err)
		}
		values.Port = port
	}
	postStart, err := renderLifecycleHandler(rt.PostStart, values)
	if err != nil {
		return nil, err
	}
	preStop, err := renderLifecycleHandler(rt.PreStop, values)
	if err != nil {
		return nil, err
	}
	engine := &metalRuntimeEngine{
		Name:               rt.Name,
		Digest:             rt.digest(),
		Daemon:             rt.isDaemon(),
		APIPrefix:          rt.apiPrefix(),
		Routes:             rt.engineRoutes(),
		Env:                metalRuntimeEnvEntries(rt.Spec, values.ServiceAccountTokenPath),
		Probes:             probes,
		PreStop:            preStop,
		GracePeriodSeconds: int64(rt.gracePeriod() / time.Second),
		Output:             rt.Spec.Output.DeepCopy(),

		ServiceAccountToken: serviceAccountToken,
	}
	target := metalRuntimeProbeTarget{
		Port: values.Port, Values: values, Env: e.childEnv(engine.Env...), Programs: e.programs,
	}
	if rt.isDaemon() {
		return e.loadIntoDaemon(config, rt, engine, postStart, target)
	}
	if config.Executor == inferencev1alpha1.ExecutorPodman {
		return e.startContainer(ctx, config, rt, engine, postStart, target, model)
	}
	return e.startBinary(ctx, config, rt, engine, postStart, target)
}

// startBinary spawns the engine process, then runs lifecycle.postStart next to
// the startup probe, as the kubelet runs it next to a container's probes. A
// failed postStart or probe stops the engine.
func (e *MetalRuntimeExecutor) startBinary(ctx context.Context, config ExecutorConfig, rt *resolvedMetalRuntime,
	engine *metalRuntimeEngine, postStart *corev1.LifecycleHandler, target metalRuntimeProbeTarget,
) (*ManagedProcess, error) {
	command, err := e.engineCommand(ctx, config, rt, target.Values)
	if err != nil {
		return nil, err
	}
	program, args := command.Program, command.Args
	port := target.Port
	e.logger.Infow("starting MetalRuntime engine",
		"metalRuntime", rt.Name, "program", program, "args", args, "image", config.EngineImage,
		"imageDigest", command.ImageDigest, "modelPath", target.Values.ModelPath, "port", port)

	cmd := exec.Command(program, args...)
	// Its own process group, so launchd's termination of the agent's group does
	// not reach the engine and a restarted agent can adopt it (#2079).
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Dir = command.Dir // relative paths in engine flags resolve inside the model store, or the image's WorkingDir
	cmd.Env = e.childEnv(append(command.ImageEnv, engine.Env...)...)

	output, err := openHostProcessOutput("MetalRuntime "+rt.Name,
		e.processLogPath(rt.Name, config.Namespace, config.Name),
		e.discardedOutputPipePath(rt.Name, config.Namespace, config.Name), newEngineStreams(rt.Spec.Output))
	if err != nil {
		return nil, err
	}
	cmd.Stdout = output.stdout()
	cmd.Stderr = output.stderr()

	if err := cmd.Start(); err != nil {
		output.close()
		return nil, fmt.Errorf("failed to start MetalRuntime %q engine %s: %w", rt.Name, program, err)
	}
	// The child holds the fds; close our handles.
	output.closeEngineEnds()
	logPath, discarded := output.logPath, output.drain()
	engine.DiscardedOutputPipe = output.pipePath
	exit := e.trackChild(cmd)
	config.metalRuntimeEngine = engine
	config.discardedOutput = discarded
	if err := e.afterSpawn(config, cmd, exit, port, target.Values.ModelPath, logPath); err != nil {
		return nil, err
	}

	process := &ManagedProcess{
		Name:              config.Name,
		Namespace:         config.Namespace,
		PID:               cmd.Process.Pid,
		Port:              port,
		ModelPath:         target.Values.ModelPath,
		ModelID:           target.Values.ServedModel,
		MetalRuntime:      engine,
		StartedAt:         time.Now(),
		exit:              exit,
		logPath:           logPath,
		discardedOutput:   discarded,
		EngineImageDigest: command.ImageDigest,
	}

	if err := startWithPostStart(engine.Probes, postStart, target, exit.done); err != nil {
		if errors.Is(err, errChildExited) {
			// Already reaped: nothing to stop, and its PID may be reused.
			e.untrackChild(process.PID)
			return nil, withOutputTail(fmt.Errorf("MetalRuntime %q engine %w (%s)", rt.Name, err, exit.status()),
				logPath, discarded)
		}
		if stopErr := e.StopProcess(process.PID); stopErr != nil {
			e.logger.Warnw("failed to stop a MetalRuntime engine whose start failed",
				"metalRuntime", rt.Name, "pid", process.PID, "port", port, "error", stopErr)
		}
		return nil, withOutputTail(fmt.Errorf("MetalRuntime %q engine failed its %w", rt.Name, err), logPath,
			discarded)
	}

	if discarded != nil {
		discarded.stopKeepingTail()
	}
	process.Healthy = true
	e.logger.Infow("MetalRuntime engine ready",
		"metalRuntime", rt.Name, "pid", process.PID, "port", port, "modelID", process.ModelID)
	return process, nil
}

// startWithPostStart runs postStart and waitForMetalRuntimeStartup at once,
// both within the startup budget, and returns the first failure, which ends
// the other.
func startWithPostStart(probes metalRuntimeProbes, postStart *corev1.LifecycleHandler,
	target metalRuntimeProbeTarget, exited <-chan struct{}) error {
	ctx, cancel := context.WithTimeout(context.Background(), probes.startupBudget())
	defer cancel()
	postStartErr := make(chan error, 1)
	if postStart == nil {
		postStartErr <- nil
	} else {
		go func() { postStartErr <- runLifecycleHandler(ctx, lifecycleHookPostStart, postStart, target) }()
	}
	probeErr := make(chan error, 1)
	go func() { probeErr <- waitForMetalRuntimeStartup(ctx, probes, target, exited) }()
	var first error
	for range 2 {
		select {
		case err := <-postStartErr:
			if err != nil && first == nil {
				first = err
				cancel()
			}
		case err := <-probeErr:
			if err != nil && first == nil {
				first = err
				cancel()
			}
		}
	}
	return first
}

// loadIntoDaemon runs lifecycle.postStart, which loads the service's model
// into the daemon, then waits for the startup and readiness probes, all
// within the startup budget. A model that loaded but failed its probes is
// unloaded with lifecycle.preStop.
func (e *MetalRuntimeExecutor) loadIntoDaemon(config ExecutorConfig, rt *resolvedMetalRuntime,
	engine *metalRuntimeEngine, postStart *corev1.LifecycleHandler, target metalRuntimeProbeTarget,
) (*ManagedProcess, error) {
	e.logger.Infow("loading a model into a MetalRuntime daemon",
		"metalRuntime", rt.Name, "port", target.Port, "modelID", target.Values.ServedModel)
	ctx, cancel := context.WithTimeout(context.Background(), engine.Probes.startupBudget())
	defer cancel()
	if err := runLifecycleHandler(ctx, lifecycleHookPostStart, postStart, target); err != nil {
		return nil, fmt.Errorf("MetalRuntime %q daemon failed its lifecycle.postStart, which loads model %q: %w",
			rt.Name, target.Values.ServedModel, err)
	}
	if err := waitForMetalRuntimeStartup(ctx, engine.Probes, target, nil); err != nil {
		if unloadErr := runPreStop(engine, target); unloadErr != nil {
			e.logger.Warnw("failed to unload a model whose start failed",
				"metalRuntime", rt.Name, "modelID", target.Values.ServedModel, "error", unloadErr)
		}
		return nil, fmt.Errorf("MetalRuntime %q daemon loaded model %q, which then failed its %w",
			rt.Name, target.Values.ServedModel, err)
	}
	e.logger.Infow("MetalRuntime daemon serves the model",
		"metalRuntime", rt.Name, "port", target.Port, "modelID", target.Values.ServedModel)
	return &ManagedProcess{
		Name:         config.Name,
		Namespace:    config.Namespace,
		Port:         target.Port,
		ModelPath:    target.Values.ModelPath,
		ModelID:      target.Values.ServedModel,
		MetalRuntime: engine,
		StartedAt:    time.Now(),
		Healthy:      true,
	}, nil
}

// runPreStop runs the engine's lifecycle.preStop within its grace period.
func runPreStop(engine *metalRuntimeEngine, target metalRuntimeProbeTarget) error {
	if engine.PreStop == nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), engine.gracePeriod())
	defer cancel()
	return runLifecycleHandler(ctx, lifecycleHookPreStop, engine.PreStop, target)
}

// StopProcess sends SIGTERM with a 10s grace period before SIGKILL, through
// the reaper for a child this executor spawned.
func (e *MetalRuntimeExecutor) StopProcess(pid int) error {
	return e.stopChild(pid)
}

// processLogPath returns the per-process log for a MetalRuntime engine's
// stdout/stderr, named like the other engine logs beside it.
func (e *MetalRuntimeExecutor) processLogPath(metalRuntime, namespace, name string) string {
	return filepath.Join(e.modelStorePath, fmt.Sprintf("metalruntime-%s-%s-%s.log", metalRuntime, namespace, name))
}

// discardedOutputPipePath returns the named pipe a MetalRuntime engine's
// Discard streams are written to, beside its log.
func (e *MetalRuntimeExecutor) discardedOutputPipePath(metalRuntime, namespace, name string) string {
	return filepath.Join(e.modelStorePath,
		fmt.Sprintf("metalruntime-%s-%s-%s.discarded.fifo", metalRuntime, namespace, name))
}

// usesModelPlaceholder reports whether the MetalRuntime's templates or
// extraArgs carry {modelPath} or {modelDir}, so the model must be resolved.
func usesModelPlaceholder(rt *resolvedMetalRuntime, extraArgs []string) bool {
	for _, placeholder := range []string{placeholderModelPath, placeholderModelDir} {
		token := "{" + placeholder + "}"
		if rt.usesPlaceholder(placeholder) || slices.ContainsFunc(extraArgs, func(arg string) bool {
			return strings.Contains(arg, token)
		}) {
			return true
		}
	}
	return false
}

// metalRuntimeModel is the model a MetalRuntime serves: Path as {modelPath}
// and Dir as {modelDir}.
type metalRuntimeModel struct {
	Path string
	Dir  string
}

// resolveModel returns the model a MetalRuntime serves. {modelPath} is an
// empty spec.source as <store>/<Model name>, a local source (absolute path or
// file://) as is, a downloaded source (http(s)://, hf://, s3://) at its model
// store cache slot after the download, and any other source under the model
// store; for a staged spec.files set it is files[0]. {modelDir} is the staged
// directory of a set, a {modelPath} that is a directory, or the directory
// holding the file. The path must exist.
func (e *MetalRuntimeExecutor) resolveModel(ctx context.Context, config ExecutorConfig) (metalRuntimeModel, error) {
	source := config.ModelSource
	var modelPath string
	switch {
	case source == "":
		modelPath = filepath.Join(e.modelStorePath, config.ModelName)
	case isLocalModelSource(source):
		modelPath = filepath.Clean(localSourcePath(source))
		if !filepath.IsAbs(modelPath) {
			return metalRuntimeModel{}, fmt.Errorf("local model source %q must be an absolute path on this host", modelPath)
		}
	case isDownloadedModelSource(source):
		if e.downloader == nil {
			return metalRuntimeModel{}, fmt.Errorf("model source %q needs a download and this agent has no downloader",
				source)
		}
		staged, err := e.downloader.ensureRecordedModel(ctx, config)
		if err != nil {
			return metalRuntimeModel{}, fmt.Errorf("failed to ensure model: %w", err)
		}
		return metalRuntimeModel{Path: staged.PrimaryPath, Dir: staged.ModelDir()}, nil
	case strings.Contains(source, "://"):
		return metalRuntimeModel{}, fmt.Errorf("model source %q has a scheme MetalRuntimes do not serve as {modelPath} "+
			"(they serve local paths, model store paths, http(s)://, hf:// and s3://)", source)
	default:
		modelPath = filepath.Join(e.modelStorePath, source)
	}
	info, err := os.Stat(modelPath)
	if err != nil {
		return metalRuntimeModel{}, fmt.Errorf("MetalRuntime model not found at %s: %w", modelPath, err)
	}
	if info.IsDir() {
		return metalRuntimeModel{Path: modelPath, Dir: modelPath}, nil
	}
	return metalRuntimeModel{Path: modelPath, Dir: filepath.Dir(modelPath)}, nil
}

// isDownloadedModelSource reports whether the agent downloads source into
// the model store before an engine loads it.
func isDownloadedModelSource(source string) bool {
	lower := strings.ToLower(source)
	return strings.HasPrefix(lower, "http://") || strings.HasPrefix(lower, "https://") ||
		strings.HasPrefix(lower, "hf://") || isS3Source(source)
}

// metalRuntimeServedName is the model ID a MetalRuntime is told to serve as
// {servedModel}: config.ServedModelName (spec.modelRef for a binary,
// inferencev1alpha1.MetalRuntimeDaemonModelID for a daemon), or the
// InferenceService name.
func metalRuntimeServedName(config ExecutorConfig) string {
	if config.ServedModelName != "" {
		return config.ServedModelName
	}
	return config.Name
}
