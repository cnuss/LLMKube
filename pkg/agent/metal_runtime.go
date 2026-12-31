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
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"path"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/pkg/agent/ingress"
)

// Placeholders a MetalRuntime template may carry, each replaced by the value
// of the InferenceService it serves.
const (
	placeholderModelPath   = "modelPath"
	placeholderModelDir    = "modelDir"
	placeholderPort        = "port"
	placeholderBindHost    = "bindHost"
	placeholderContextSize = "contextSize"
	placeholderServedModel = "servedModel"
	placeholderName        = "name"
	placeholderNamespace   = "namespace"
	placeholderMemoryMiB   = "memoryMiB"
	// placeholderServiceAccountTokenPath is the file holding the token
	// spec.serviceAccountToken asks for.
	placeholderServiceAccountTokenPath = "serviceAccountTokenPath"
)

// argsPlaceholderNames are the placeholders spec.args takes.
var argsPlaceholderNames = []string{
	placeholderModelPath, placeholderModelDir, placeholderPort, placeholderBindHost, placeholderContextSize,
	placeholderServedModel, placeholderName, placeholderNamespace, placeholderMemoryMiB,
	placeholderServiceAccountTokenPath,
}

// lifecyclePlaceholderNames are the placeholders an exec lifecycle handler
// takes: spec.args's but {bindHost}, which only a process the agent starts
// binds.
var lifecyclePlaceholderNames = []string{
	placeholderModelPath, placeholderModelDir, placeholderPort, placeholderContextSize, placeholderServedModel,
	placeholderName, placeholderNamespace, placeholderMemoryMiB,
}

// execProbePlaceholderNames are the placeholders an exec probe takes: the
// values a probe of an adopted engine can still be given.
var execProbePlaceholderNames = []string{
	placeholderPort, placeholderServedModel, placeholderModelPath, placeholderName, placeholderNamespace,
}

// placeholderRE matches a placeholder in a template element. Braces around
// anything but an identifier (a JSON object, for example) are literal.
var placeholderRE = regexp.MustCompile(`\{([A-Za-z][A-Za-z0-9]*)\}`)

// minimumGraceAfterPreStop is the least time an engine gets between SIGTERM
// and SIGKILL when preStop used up its grace period, as the kubelet gives.
const minimumGraceAfterPreStop = 2 * time.Second

// resolvedMetalRuntime is a MetalRuntime as this host runs it: its spec, its
// probes with the probe defaults applied, its lifecycle handlers, and the path
// each program it runs resolved to.
type resolvedMetalRuntime struct {
	Name string
	Spec inferencev1alpha1.MetalRuntimeSpec
	// Probes are the spec's probes, or defaultMetalRuntimeProbes when it
	// sets none, with the kubelet's field defaults.
	Probes metalRuntimeProbes
	// PostStart and PreStop are the spec's lifecycle handlers.
	PostStart *corev1.LifecycleHandler
	PreStop   *corev1.LifecycleHandler
	// ProgramPaths maps spec.binary and the command[0] of every exec probe
	// and exec lifecycle handler to the path it resolved to.
	ProgramPaths map[string]string
}

// newResolvedMetalRuntime copies spec's probes and lifecycle handlers and
// validates the result; ProgramPaths is left for the caller to fill.
func newResolvedMetalRuntime(name string, spec inferencev1alpha1.MetalRuntimeSpec) (resolvedMetalRuntime, error) {
	rt := resolvedMetalRuntime{
		Name: name,
		Spec: *spec.DeepCopy(),
		Probes: withMetalRuntimeProbeDefaults(metalRuntimeProbes{
			Startup:   spec.StartupProbe.DeepCopy(),
			Readiness: spec.ReadinessProbe.DeepCopy(),
			Liveness:  spec.LivenessProbe.DeepCopy(),
		}),
	}
	if lc := spec.Lifecycle; lc != nil {
		rt.PostStart, rt.PreStop = lc.PostStart.DeepCopy(), lc.PreStop.DeepCopy()
	}
	if err := validateMetalRuntime(rt); err != nil {
		return resolvedMetalRuntime{}, err
	}
	return rt, nil
}

// isDaemon reports whether the MetalRuntime is a daemon the agent loads
// models into rather than a binary it starts.
func (rt resolvedMetalRuntime) isDaemon() bool {
	return rt.Spec.Daemon != nil
}

// digest is a hash of the spec and the resolved program paths, so an edit to
// the MetalRuntime, or a program moving on the host, changes it.
func (rt resolvedMetalRuntime) digest() string {
	b, err := json.Marshal(struct {
		Spec         inferencev1alpha1.MetalRuntimeSpec
		ProgramPaths map[string]string
	}{rt.Spec, rt.ProgramPaths})
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// gracePeriod is spec.terminationGracePeriodSeconds, or stopGracePeriod.
func (rt resolvedMetalRuntime) gracePeriod() time.Duration {
	if s := rt.Spec.TerminationGracePeriodSeconds; s != nil && *s > 0 {
		return time.Duration(*s) * time.Second
	}
	return stopGracePeriod
}

// enginePort is the daemon's port, or 0 for a binary, whose port the agent
// picks.
func (rt resolvedMetalRuntime) enginePort() int {
	if rt.Spec.Daemon != nil {
		return int(rt.Spec.Daemon.Port)
	}
	return 0
}

// apiPrefix is the daemon's spec.daemon.apiPrefix, "" for /v1 and for a
// binary.
func (rt resolvedMetalRuntime) apiPrefix() string {
	if rt.Spec.Daemon == nil || rt.Spec.Daemon.APIPrefix == openAIPathPrefix {
		return ""
	}
	return rt.Spec.Daemon.APIPrefix
}

// engineRoutes returns spec.routes as the ingress takes them.
func (rt resolvedMetalRuntime) engineRoutes() []ingress.EngineRoute {
	if len(rt.Spec.Routes) == 0 {
		return nil
	}
	routes := make([]ingress.EngineRoute, 0, len(rt.Spec.Routes))
	for _, route := range rt.Spec.Routes {
		routes = append(routes, ingress.EngineRoute{Method: route.Method, Path: route.Path})
	}
	return routes
}

// openAIPathPrefix is the path prefix of the OpenAI-compatible routes clients
// and the router send.
const openAIPathPrefix = "/v1"

// templates returns every template the MetalRuntime runs: its args and the
// command of each exec lifecycle handler and exec probe.
func (rt resolvedMetalRuntime) templates() [][]string {
	out := [][]string{rt.Spec.Args}
	for _, h := range []*corev1.LifecycleHandler{rt.PostStart, rt.PreStop} {
		if h != nil && h.Exec != nil {
			out = append(out, h.Exec.Command)
		}
	}
	for _, p := range []*corev1.Probe{rt.Probes.Startup, rt.Probes.Readiness, rt.Probes.Liveness} {
		if p != nil && p.Exec != nil {
			out = append(out, p.Exec.Command)
		}
	}
	return out
}

// usesPlaceholder reports whether any template of the MetalRuntime carries
// {placeholder}.
func (rt resolvedMetalRuntime) usesPlaceholder(placeholder string) bool {
	token := "{" + placeholder + "}"
	for _, template := range rt.templates() {
		for _, element := range template {
			if strings.Contains(element, token) {
				return true
			}
		}
	}
	return false
}

// validateMetalRuntime refuses a MetalRuntime the agent cannot run as
// written: the CRD's own rules, for a server that predates them, and the
// placeholder, env, memory, probe and lifecycle rules the CRD does not check.
func validateMetalRuntime(rt resolvedMetalRuntime) error {
	spec := rt.Spec
	switch {
	case spec.Binary != "" && spec.Daemon != nil:
		return errors.New("set at most one of spec.binary and spec.daemon")
	case spec.Daemon != nil && len(spec.Args) > 0:
		return errors.New("spec.args is the argument template of spec.binary; a daemon takes none")
	case spec.Daemon != nil && (spec.Lifecycle == nil || spec.Lifecycle.PostStart == nil ||
		spec.Lifecycle.PreStop == nil):
		return errors.New("a daemon needs lifecycle.postStart, which loads a model into it, " +
			"and lifecycle.preStop, which unloads it")
	case spec.Lifecycle != nil && spec.Lifecycle.StopSignal != nil:
		return errors.New("lifecycle.stopSignal is not supported for a MetalRuntime: the agent stops a binary " +
			"with SIGTERM")
	case spec.Daemon != nil && spec.Output != nil:
		return errors.New("spec.output is where the agent sends the stdout and stderr of an engine it starts; " +
			"the agent starts no daemon")
	}
	if err := validateMetalRuntimeOutput(spec.Output); err != nil {
		return err
	}
	if err := checkPlaceholders("spec.args", spec.Args, argsPlaceholderNames); err != nil {
		return err
	}
	if err := validateMetalRuntimeExecutors(spec.Executors); err != nil {
		return err
	}
	if err := validateMetalRuntimeDevices(spec.Devices); err != nil {
		return err
	}
	if err := validateMetalRuntimeVolumes(spec.Volumes, spec.VolumeMounts); err != nil {
		return err
	}
	if err := validateMetalRuntimeServiceAccountToken(spec); err != nil {
		return err
	}
	for i, route := range spec.Routes {
		if err := validateMetalRuntimeRoute(route); err != nil {
			return fmt.Errorf("spec.routes[%d]: %w", i, err)
		}
	}
	if err := validateMetalRuntimeEnv(spec.Env); err != nil {
		return err
	}
	if err := validateMetalRuntimeMemory(spec.Memory); err != nil {
		return err
	}
	for _, p := range []struct {
		kind  string
		probe *corev1.Probe
	}{{probeKindStartup, rt.Probes.Startup}, {probeKindReadiness, rt.Probes.Readiness},
		{probeKindLiveness, rt.Probes.Liveness}} {
		if err := validateMetalRuntimeProbe(p.kind, p.probe, probeFromMetalRuntime); err != nil {
			return err
		}
	}
	if err := validateLifecycleHandler(lifecycleHookPostStart, rt.PostStart); err != nil {
		return err
	}
	return validateLifecycleHandler(lifecycleHookPreStop, rt.PreStop)
}

// validateMetalRuntimeEnv refuses a spec.env the CRD would: a name listed
// twice, a valueFrom, or more than maxMetalRuntimeEnvVars variables; and a
// name that is not a POSIX environment variable name.
func validateMetalRuntimeEnv(env []corev1.EnvVar) error {
	if len(env) > maxMetalRuntimeEnvVars {
		return fmt.Errorf("spec.env sets %d variables; at most %d", len(env), maxMetalRuntimeEnvVars)
	}
	for i, variable := range env {
		if !envNameRE.MatchString(variable.Name) {
			return fmt.Errorf("spec.env[%d] name %q must match %s", i, variable.Name, envNameRE.String())
		}
		if variable.ValueFrom != nil {
			return fmt.Errorf("spec.env[%d] %s sets valueFrom, which a MetalRuntime does not support; set value",
				i, variable.Name)
		}
		if slices.ContainsFunc(env[:i], func(other corev1.EnvVar) bool { return other.Name == variable.Name }) {
			return fmt.Errorf("spec.env lists %s twice", variable.Name)
		}
	}
	return nil
}

// maxMetalRuntimeEnvVars is the CRD's spec.env MaxItems.
const maxMetalRuntimeEnvVars = 64

// validateMetalRuntimeOutput refuses a spec.output stream destination the
// CRD would: one other than LogFile and Discard.
func validateMetalRuntimeOutput(output *inferencev1alpha1.MetalRuntimeOutput) error {
	if output == nil {
		return nil
	}
	for _, stream := range []struct {
		field       string
		destination inferencev1alpha1.MetalRuntimeStreamDestination
	}{{"spec.output.stdout", output.Stdout}, {"spec.output.stderr", output.Stderr}} {
		switch stream.destination {
		case "", inferencev1alpha1.MetalRuntimeStreamLogFile, inferencev1alpha1.MetalRuntimeStreamDiscard:
		default:
			return fmt.Errorf("%s %q must be %s or %s", stream.field, stream.destination,
				inferencev1alpha1.MetalRuntimeStreamLogFile, inferencev1alpha1.MetalRuntimeStreamDiscard)
		}
	}
	return nil
}

// metalRuntimeExecutorNames are the executors spec.executors may list.
var metalRuntimeExecutorNames = []string{
	inferencev1alpha1.ExecutorNative, inferencev1alpha1.ExecutorVZ, inferencev1alpha1.ExecutorPodman,
}

// validateMetalRuntimeExecutors refuses a spec.executors the CRD would: an
// executor other than native, vz and podman, or one listed twice.
func validateMetalRuntimeExecutors(executors []string) error {
	for i, executor := range executors {
		if !slices.Contains(metalRuntimeExecutorNames, executor) {
			return fmt.Errorf("spec.executors[%d] %q must be one of %s", i, executor,
				strings.Join(metalRuntimeExecutorNames, ", "))
		}
		if slices.Contains(executors[:i], executor) {
			return fmt.Errorf("spec.executors lists %q twice", executor)
		}
	}
	return nil
}

// cdiDeviceNameRE matches a fully qualified CDI device name,
// vendor/class=device, as the MetalRuntime CRD's spec.devices pattern does.
var cdiDeviceNameRE = regexp.MustCompile(`^[A-Za-z]([A-Za-z0-9_.-]*[A-Za-z0-9])?` + // vendor
	`/[A-Za-z]([A-Za-z0-9_.-]*[A-Za-z0-9])?` + // class
	`=[A-Za-z0-9]([A-Za-z0-9_.:-]*[A-Za-z0-9])?$`) // device

// validateMetalRuntimeDevices refuses a spec.devices the CRD would: a name
// that is not a fully qualified CDI device name, or one listed twice.
func validateMetalRuntimeDevices(devices []string) error {
	for i, device := range devices {
		if !cdiDeviceNameRE.MatchString(device) {
			return fmt.Errorf("spec.devices[%d] %q is not a fully qualified CDI device name, vendor/class=device",
				i, device)
		}
		if slices.Contains(devices[:i], device) {
			return fmt.Errorf("spec.devices lists %q twice", device)
		}
	}
	return nil
}

// metalRuntimeHostPathTypes are the hostPath.type values the agent checks.
var metalRuntimeHostPathTypes = []corev1.HostPathType{
	corev1.HostPathUnset, corev1.HostPathDirectory, corev1.HostPathDirectoryOrCreate, corev1.HostPathFile,
	corev1.HostPathFileOrCreate, corev1.HostPathSocket, corev1.HostPathCharDev, corev1.HostPathBlockDev,
}

// volumeNameRE matches a DNS label, the form of a volume's name.
var volumeNameRE = regexp.MustCompile(`^[a-z0-9]([-a-z0-9]*[a-z0-9])?$`)

// validateMetalRuntimeVolumes refuses a spec.volumes and spec.volumeMounts
// the CRD would: a volume whose name is not a DNS label or whose source is
// not hostPath alone, a hostPath.path that is not absolute and canonical or
// holds a comma, a hostPath.type the agent does not check, and a mount that
// names no volume, whose mountPath is not absolute and canonical, holds a
// comma or is / or /models and below, that sets subPath or subPathExpr, a
// mountPropagation other than None or a recursiveReadOnly other than
// Disabled; and a name or mountPath listed twice.
func validateMetalRuntimeVolumes(volumes []corev1.Volume, mounts []corev1.VolumeMount) error {
	for i, v := range volumes {
		field := fmt.Sprintf("spec.volumes[%d]", i)
		if len(v.Name) > 63 || !volumeNameRE.MatchString(v.Name) {
			return fmt.Errorf("%s.name %q must be a DNS label", field, v.Name)
		}
		if slices.ContainsFunc(volumes[:i], func(other corev1.Volume) bool { return other.Name == v.Name }) {
			return fmt.Errorf("spec.volumes lists %s twice", v.Name)
		}
		if v.HostPath == nil || (v.VolumeSource != corev1.VolumeSource{HostPath: v.HostPath}) {
			return fmt.Errorf("%s %s: a MetalRuntime volume's only source is hostPath", field, v.Name)
		}
		if p := v.HostPath.Path; !isCanonicalBindMountPath(p) {
			return fmt.Errorf("%s.hostPath.path %q must be an absolute, canonical path with no comma", field, p)
		}
		if t := v.HostPath.Type; t != nil && !slices.Contains(metalRuntimeHostPathTypes, *t) {
			return fmt.Errorf("%s.hostPath.type %s is not one the agent checks", field, *t)
		}
	}
	for i, m := range mounts {
		field := fmt.Sprintf("spec.volumeMounts[%d]", i)
		switch {
		case !slices.ContainsFunc(volumes, func(v corev1.Volume) bool { return v.Name == m.Name }):
			return fmt.Errorf("%s.name %q is the name of no volume of spec.volumes", field, m.Name)
		case !isCanonicalBindMountPath(m.MountPath):
			return fmt.Errorf("%s.mountPath %q must be an absolute, canonical path with no comma", field, m.MountPath)
		case m.MountPath == "/" || m.MountPath == containerModelDir ||
			strings.HasPrefix(m.MountPath, containerModelDir+"/"):
			return fmt.Errorf("%s.mountPath %q must not be / or %s and below, where the agent mounts the model",
				field, m.MountPath, containerModelDir)
		case m.SubPath != "" || m.SubPathExpr != "":
			return fmt.Errorf("%s sets subPath or subPathExpr, which a MetalRuntime does not support", field)
		case m.MountPropagation != nil && *m.MountPropagation != corev1.MountPropagationNone:
			return fmt.Errorf("%s.mountPropagation %s must be None or unset", field, *m.MountPropagation)
		case m.RecursiveReadOnly != nil && *m.RecursiveReadOnly != corev1.RecursiveReadOnlyDisabled:
			return fmt.Errorf("%s.recursiveReadOnly %s must be Disabled or unset", field, *m.RecursiveReadOnly)
		case slices.ContainsFunc(mounts[:i], func(other corev1.VolumeMount) bool {
			return other.MountPath == m.MountPath
		}):
			return fmt.Errorf("spec.volumeMounts mounts two volumes at %q", m.MountPath)
		}
	}
	return nil
}

// isCanonicalBindMountPath reports whether p is an absolute, canonical path with
// no comma, which a podman bind mount cannot carry.
func isCanonicalBindMountPath(p string) bool {
	return path.IsAbs(p) && path.Clean(p) == p && !strings.Contains(p, ",")
}

// validateMetalRuntimeServiceAccountToken refuses a spec.serviceAccountToken
// the CRD would, one on a daemon, and a {serviceAccountTokenPath} in
// spec.args or spec.env with no spec.serviceAccountToken.
func validateMetalRuntimeServiceAccountToken(spec inferencev1alpha1.MetalRuntimeSpec) error {
	token := spec.ServiceAccountToken
	if token == nil {
		if usesServiceAccountTokenPath(spec.Args) || usesServiceAccountTokenPath(metalRuntimeEnvValues(spec.Env)) {
			return fmt.Errorf("spec.args or spec.env passes {%s} and spec.serviceAccountToken is not set",
				placeholderServiceAccountTokenPath)
		}
		return nil
	}
	switch {
	case spec.Daemon != nil:
		return errors.New("spec.serviceAccountToken is a token for each engine the agent starts; " +
			"the agent starts no daemon")
	case token.Audience == "":
		// An empty audience would give a host engine a token valid against
		// the Kubernetes API.
		return errors.New("spec.serviceAccountToken.audience is empty")
	case token.ExpirationSeconds != nil && *token.ExpirationSeconds < minimumServiceAccountTokenExpirationSeconds:
		return fmt.Errorf("spec.serviceAccountToken.expirationSeconds %d is under the minimum of %d",
			*token.ExpirationSeconds, minimumServiceAccountTokenExpirationSeconds)
	case token.ExpirationSeconds != nil && *token.ExpirationSeconds > maximumServiceAccountTokenExpirationSeconds:
		return fmt.Errorf("spec.serviceAccountToken.expirationSeconds %d is over the maximum of %d",
			*token.ExpirationSeconds, maximumServiceAccountTokenExpirationSeconds)
	case token.User != nil:
		return errors.New("spec.serviceAccountToken.user is not supported: the token file is owned by the user " +
			"the agent runs as")
	}
	if err := validateServiceAccountTokenPath(token.Path); err != nil {
		return fmt.Errorf("spec.serviceAccountToken.path: %w", err)
	}
	for i, m := range spec.VolumeMounts {
		if m.MountPath == containerServiceAccountTokenDir ||
			strings.HasPrefix(m.MountPath, containerServiceAccountTokenDir+"/") {
			return fmt.Errorf("spec.volumeMounts[%d].mountPath %q must not be %s or under it, where the agent "+
				"mounts the serviceAccountToken", i, m.MountPath, containerServiceAccountTokenDir)
		}
	}
	return nil
}

// metalRuntimeEnvValues returns the value of each spec.env variable, in list
// order.
func metalRuntimeEnvValues(env []corev1.EnvVar) []string {
	values := make([]string, 0, len(env))
	for _, variable := range env {
		values = append(values, variable.Value)
	}
	return values
}

// usesServiceAccountTokenPath reports whether an element of template carries
// {serviceAccountTokenPath}.
func usesServiceAccountTokenPath(template []string) bool {
	return slices.ContainsFunc(template, func(element string) bool {
		return strings.Contains(element, "{"+placeholderServiceAccountTokenPath+"}")
	})
}

// checkPlaceholders refuses a template element carrying a placeholder not in
// allowed.
func checkPlaceholders(field string, template, allowed []string) error {
	for i, element := range template {
		for _, m := range placeholderRE.FindAllStringSubmatch(element, -1) {
			if !slices.Contains(allowed, m[1]) {
				return fmt.Errorf("%s[%d] %q has unknown placeholder {%s}; %s takes {%s}",
					field, i, element, m[1], field, strings.Join(allowed, "} {"))
			}
		}
	}
	return nil
}

// validateMetalRuntimeRoute refuses a route the CRD would: a method other
// than GET or POST, or a path that is not absolute and canonical or carries a
// query.
func validateMetalRuntimeRoute(route inferencev1alpha1.MetalRuntimeRoute) error {
	if route.Method != http.MethodGet && route.Method != http.MethodPost {
		return fmt.Errorf("method %q must be GET or POST", route.Method)
	}
	if !strings.HasPrefix(route.Path, "/") || route.Path == "/" || route.Path != path.Clean(route.Path) ||
		strings.ContainsAny(route.Path, "?#%") {
		return fmt.Errorf("path %q must be absolute and canonical, with no trailing slash or query", route.Path)
	}
	return nil
}

func validateMetalRuntimeMemory(memory inferencev1alpha1.MetalRuntimeMemory) error {
	switch {
	case memory.ResidentBytes == nil && memory.ModelFileFraction == "":
		return errors.New("spec.memory sets neither residentBytes nor modelFileFraction")
	case memory.ResidentBytes != nil && memory.ModelFileFraction != "":
		return errors.New("spec.memory sets both residentBytes and modelFileFraction; set one")
	case memory.ResidentBytes != nil:
		if memory.ResidentBytes.Sign() <= 0 {
			return fmt.Errorf("spec.memory.residentBytes %s is not positive", memory.ResidentBytes.String())
		}
		return nil
	}
	if _, err := parseModelFileFraction(memory.ModelFileFraction); err != nil {
		return err
	}
	return nil
}

func parseModelFileFraction(value string) (float64, error) {
	fraction, err := strconv.ParseFloat(value, 64)
	if err != nil || math.IsNaN(fraction) || math.IsInf(fraction, 0) || fraction <= 0 {
		return 0, fmt.Errorf("spec.memory.modelFileFraction %q is not a positive number", value)
	}
	return fraction, nil
}

// withMetalRuntimeProbeDefaults gives a MetalRuntime that sets no probe the
// default probes, and every probe it sets the kubelet's field defaults.
func withMetalRuntimeProbeDefaults(probes metalRuntimeProbes) metalRuntimeProbes {
	if probes.Startup == nil && probes.Readiness == nil && probes.Liveness == nil {
		return defaultMetalRuntimeProbes()
	}
	return metalRuntimeProbes{
		Startup:   withProbeDefaults(probes.Startup),
		Readiness: withProbeDefaults(probes.Readiness),
		Liveness:  withProbeDefaults(probes.Liveness),
	}
}

// templateValues are the values the placeholders of a MetalRuntime's
// templates take for one InferenceService.
type templateValues struct {
	// ModelPath is the model's file: files[0] of a staged set, or the single
	// file.
	ModelPath string
	// ModelDir is the directory holding the model's files: the staged
	// directory of a set, or the directory holding the single file.
	ModelDir    string
	Port        int
	BindHost    string
	ContextSize int
	ServedModel string
	Name        string
	Namespace   string
	// MemoryBytes is the charge memory admission took for the service.
	MemoryBytes uint64
	// ServiceAccountTokenPath is the file holding the engine's
	// spec.serviceAccountToken; empty when the MetalRuntime asks for none.
	ServiceAccountTokenPath string
}

// renderTemplate returns template with every placeholder replaced by its
// value. A {contextSize} with no context size, or a {memoryMiB} with no
// memory charge, is an error.
func renderTemplate(template []string, values templateValues) ([]string, error) {
	for _, element := range template {
		if strings.Contains(element, "{"+placeholderContextSize+"}") && values.ContextSize <= 0 {
			return nil, fmt.Errorf("the MetalRuntime passes {%s} and the InferenceService sets no spec.contextSize",
				placeholderContextSize)
		}
		if strings.Contains(element, "{"+placeholderMemoryMiB+"}") && values.MemoryBytes == 0 {
			return nil, fmt.Errorf("the MetalRuntime passes {%s} and memory admission charged it nothing "+
				"(--memory-check-mode warn after a failed estimate)", placeholderMemoryMiB)
		}
		if strings.Contains(element, "{"+placeholderServiceAccountTokenPath+"}") && values.ServiceAccountTokenPath == "" {
			return nil, fmt.Errorf("{%s} names the token of spec.serviceAccountToken, and the MetalRuntime sets none",
				placeholderServiceAccountTokenPath)
		}
	}
	placeholderValues := map[string]string{
		placeholderModelPath:   values.ModelPath,
		placeholderModelDir:    values.ModelDir,
		placeholderPort:        strconv.Itoa(values.Port),
		placeholderBindHost:    values.BindHost,
		placeholderContextSize: strconv.Itoa(values.ContextSize),
		placeholderServedModel: values.ServedModel,
		placeholderName:        values.Name,
		placeholderNamespace:   values.Namespace,
		placeholderMemoryMiB:   strconv.FormatUint(values.MemoryBytes/(1024*1024), 10),

		placeholderServiceAccountTokenPath: values.ServiceAccountTokenPath,
	}
	rendered := make([]string, len(template))
	for i, element := range template {
		rendered[i] = placeholderRE.ReplaceAllStringFunc(element, func(token string) string {
			if v, ok := placeholderValues[token[1:len(token)-1]]; ok {
				return v
			}
			return token
		})
	}
	return rendered, nil
}

// metalRuntimeMemoryEstimate is the charge memory admission takes for a
// MetalRuntime service: ResidentBytes as is, or ModelFileFraction of
// modelFileBytes plus engineOverheadBytes.
func metalRuntimeMemoryEstimate(memory inferencev1alpha1.MetalRuntimeMemory, modelFileBytes uint64) MemoryEstimate {
	if memory.ResidentBytes != nil {
		resident := uint64(memory.ResidentBytes.Value()) //nolint:gosec // G115: validated positive
		return MemoryEstimate{WeightsBytes: resident, TotalBytes: resident}
	}
	fraction, _ := parseModelFileFraction(memory.ModelFileFraction)
	weights := uint64(math.Ceil(float64(modelFileBytes) * fraction))
	return MemoryEstimate{
		WeightsBytes:  weights,
		OverheadBytes: engineOverheadBytes,
		TotalBytes:    weights + engineOverheadBytes,
	}
}

// metalRuntimeEnvEntries returns spec.env as NAME=value entries, in list
// order, with {serviceAccountTokenPath} replaced by serviceAccountTokenPath.
// No other placeholder is replaced: env values are literal.
func metalRuntimeEnvEntries(spec inferencev1alpha1.MetalRuntimeSpec, serviceAccountTokenPath string) []string {
	entries := make([]string, 0, len(spec.Env))
	for _, variable := range spec.Env {
		value := strings.ReplaceAll(variable.Value, "{"+placeholderServiceAccountTokenPath+"}", serviceAccountTokenPath)
		entries = append(entries, variable.Name+"="+value)
	}
	return entries
}
