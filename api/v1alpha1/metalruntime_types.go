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

package v1alpha1

import (
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// MetalRuntimeSpec describes how a metal-agent host serves a model with an
// inference engine LLMKube has no built-in executor for, in one of two
// shapes. With binary, or with an InferenceService that sets spec.image, the
// agent starts one engine process per InferenceService, in its own process
// group, on a port it chooses. With daemon, the operator runs one long-lived
// server that the agent loads each InferenceService's model into and unloads
// it from.
//
// An InferenceService with spec.executor native that sets spec.image runs the
// entry of that OCI image for the host's OS and architecture: the agent pulls
// it, unpacks its filesystem on the host and runs its entrypoint as a host
// process, with args appended (or the image's Cmd when args is empty), in
// place of binary. With spec.executor podman, on a Linux host, the agent runs
// the same image entry as a rootless podman container on the host's network,
// with the model's directory mounted read-only at /models, devices added and
// volumeMounts mounted. A MetalRuntime that sets neither binary nor daemon serves
// only InferenceServices that set spec.image.
//
// The argument template takes these placeholders, each replaced by the value
// for the InferenceService: {modelPath}, {modelDir}, {port}, {bindHost},
// {contextSize}, {servedModel}, {memoryMiB}, {name} and {namespace}.
// {modelPath} is the model's file (files[0] of a staged spec.files set) and
// {modelDir} the directory holding its files (the staged directory of a set);
// in args and extraArgs under spec.executor podman both are paths inside the
// container, under /models.
// An exec lifecycle handler takes the same ones but {bindHost}; an exec probe
// takes {port}, {servedModel}, {modelPath}, {name} and {namespace}.
// {serviceAccountTokenPath}, in args, extraArgs and env values, is the file
// holding the token spec.serviceAccountToken asks for: a host path for a host
// process, a path inside the container under spec.executor podman.
// +kubebuilder:validation:XValidation:rule="!(has(self.binary) && has(self.daemon))",message="set at most one of binary and daemon; with neither, each InferenceService's spec.image is the engine"
// +kubebuilder:validation:XValidation:rule="!has(self.daemon) || !has(self.args)",message="args are the argument template of binary; a daemon loads and unloads models with lifecycle.postStart and lifecycle.preStop"
// +kubebuilder:validation:XValidation:rule="!has(self.daemon) || (has(self.lifecycle) && has(self.lifecycle.postStart) && has(self.lifecycle.preStop))",message="a daemon needs lifecycle.postStart, which loads a model into it, and lifecycle.preStop, which unloads it"
// +kubebuilder:validation:XValidation:rule="!has(self.daemon) || !has(self.output)",message="output is where the agent sends the stdout and stderr of an engine it starts; the agent starts no daemon"
// +kubebuilder:validation:XValidation:rule="!has(self.daemon) || !has(self.serviceAccountToken)",message="serviceAccountToken is a token for each engine the agent starts; a daemon serves every model loaded into it, and the agent starts no daemon"
// +kubebuilder:validation:XValidation:rule="!has(self.serviceAccountToken) || !has(self.volumeMounts) || self.volumeMounts.all(m, m.mountPath != '/run/llmkube/serviceaccount' && !m.mountPath.startsWith('/run/llmkube/serviceaccount/'))",message="a volumeMount's mountPath must not be /run/llmkube/serviceaccount or under it, where the agent mounts the serviceAccountToken"
type MetalRuntimeSpec struct {
	// Binary is the engine's program: a bare name, looked up on the agent's
	// $PATH with symlinks followed. A binary that resolves into a system
	// directory (/bin, /sbin, /usr/bin, /usr/sbin, and on macOS /System and
	// /Library/Apple) is refused unless the agent's --allowed-binary-roots
	// names that directory. An InferenceService that sets spec.image runs the
	// image's entrypoint instead; every host must still resolve a binary that
	// is set.
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:MaxLength=255
	// +kubebuilder:validation:Pattern=`^[A-Za-z0-9_][A-Za-z0-9._+-]*$`
	// +optional
	Binary string `json:"binary,omitempty"`

	// Args is the argument template binary, or the image's entrypoint, is
	// started with. The InferenceService's spec.extraArgs follows them, with
	// the same placeholders replaced; extraArgs may not set a flag args passes
	// {bindHost} or {port} with. {modelPath} is the model's file (files[0] of a
	// staged spec.files set) and {modelDir} the directory holding its files
	// (the staged directory of a set).
	// +kubebuilder:validation:MaxItems=256
	// +listType=atomic
	// +optional
	Args []string `json:"args,omitempty"`

	// Executors are the InferenceService spec.executor values the engine
	// runs under. A service whose spec.executor (native when unset) is not
	// listed is refused with ExecutorNotSupportedByRuntime. Unset leaves the
	// choice to the agent, which runs a MetalRuntime service with executor
	// native or, on a Linux host, podman, and refuses vz with
	// ExecutorNotAvailable; listing vz does not change that until the agent
	// runs MetalRuntimes in a VM.
	// +kubebuilder:validation:MinItems=1
	// +kubebuilder:validation:MaxItems=3
	// +kubebuilder:validation:items:Enum=native;vz;podman
	// +listType=set
	// +optional
	Executors []string `json:"executors,omitempty"`

	// Devices are the CDI (Container Device Interface) devices the engine's
	// container gets under spec.executor podman, each a fully qualified CDI
	// name, vendor/class=device, for example vendor.example/accelerator=0. The
	// host's CDI spec, in /etc/cdi or /run/cdi, says what a device brings into
	// the container: device nodes, host libraries and environment. A device
	// the host's CDI specs do not define refuses the start with
	// DeviceNotAvailable. The native executor ignores devices: a host process
	// opens the host's devices itself.
	// +kubebuilder:validation:MaxItems=16
	// +kubebuilder:validation:items:MaxLength=253
	// +kubebuilder:validation:items:Pattern=`^[A-Za-z]([A-Za-z0-9_.-]*[A-Za-z0-9])?/[A-Za-z]([A-Za-z0-9_.-]*[A-Za-z0-9])?=[A-Za-z0-9]([A-Za-z0-9_.:-]*[A-Za-z0-9])?$`
	// +listType=set
	// +optional
	Devices []string `json:"devices,omitempty"`

	// Volumes are the host directories and files spec.volumeMounts mounts
	// into the engine's container under spec.executor podman, for state the
	// engine keeps across restarts, as a Pod's volumes are. name is a DNS
	// label, which the agent checks. hostPath is the only source: an absolute, canonical path with no comma, which must
	// resolve, symlinks followed, inside one of the agent's
	// --allowed-volume-roots, or the start is refused with VolumeNotAllowed.
	// hostPath.type is checked before the engine starts, as the kubelet
	// checks it: Directory and File must exist as one, Socket, CharDevice
	// and BlockDevice too, DirectoryOrCreate creates a missing directory
	// (mode 0755) and FileOrCreate a missing file (mode 0644), and unset
	// checks nothing. A volume that fails its check, or that a writable
	// mount cannot write to, refuses the start with VolumeNotAvailable. The
	// native executor ignores volumes: a host process reaches the host's
	// directories itself.
	// +kubebuilder:validation:MaxItems=8
	// +listType=map
	// +listMapKey=name
	// +kubebuilder:validation:XValidation:rule="self.all(v, has(v.hostPath) && !has(v.emptyDir) && !has(v.gcePersistentDisk) && !has(v.awsElasticBlockStore) && !has(v.gitRepo) && !has(v.secret) && !has(v.nfs) && !has(v.iscsi) && !has(v.glusterfs) && !has(v.persistentVolumeClaim) && !has(v.rbd) && !has(v.flexVolume) && !has(v.cinder) && !has(v.cephfs) && !has(v.flocker) && !has(v.downwardAPI) && !has(v.fc) && !has(v.azureFile) && !has(v.configMap) && !has(v.vsphereVolume) && !has(v.quobyte) && !has(v.azureDisk) && !has(v.photonPersistentDisk) && !has(v.projected) && !has(v.portworxVolume) && !has(v.scaleIO) && !has(v.storageos) && !has(v.csi) && !has(v.ephemeral) && !has(v.image))",message="a MetalRuntime volume's only source is hostPath, a directory or file on the host"
	// +kubebuilder:validation:XValidation:rule="self.all(v, !has(v.hostPath) || (v.hostPath.path.startsWith('/') && !v.hostPath.path.contains(',') && !v.hostPath.path.contains('//')))",message="hostPath.path must be an absolute, canonical path with no comma: no empty, '.' or '..' segment and no trailing slash"
	// +kubebuilder:validation:XValidation:rule="self.all(v, !has(v.hostPath) || (!v.hostPath.path.contains('/./') && !v.hostPath.path.contains('/../') && (v.hostPath.path == '/' || !v.hostPath.path.endsWith('/'))))",message="hostPath.path must be an absolute, canonical path with no comma: no empty, '.' or '..' segment and no trailing slash"
	// +kubebuilder:validation:XValidation:rule="self.all(v, !has(v.hostPath) || (!v.hostPath.path.endsWith('/.') && !v.hostPath.path.endsWith('/..')))",message="hostPath.path must be an absolute, canonical path with no comma: no empty, '.' or '..' segment and no trailing slash"
	// +kubebuilder:validation:XValidation:rule="self.all(v, !has(v.hostPath) || !has(v.hostPath.type) || v.hostPath.type in ['', 'Directory', 'DirectoryOrCreate', 'File', 'FileOrCreate', 'Socket', 'CharDevice', 'BlockDevice'])",message="hostPath.type must be unset, Directory, DirectoryOrCreate, File, FileOrCreate, Socket, CharDevice or BlockDevice"
	// +optional
	Volumes []corev1.Volume `json:"volumes,omitempty"`

	// VolumeMounts mount spec.volumes into the engine's container under
	// spec.executor podman, as a container's volumeMounts do: name is the
	// name of one of spec.volumes, which the agent checks, mountPath is absolute, canonical, with no comma, and not / or
	// /models and under it, where the agent mounts the model, and readOnly
	// mounts it read-only. subPath, subPathExpr, a mountPropagation other
	// than None and a recursiveReadOnly other than Disabled are not
	// supported.
	// +kubebuilder:validation:MaxItems=8
	// +listType=map
	// +listMapKey=mountPath
	// +kubebuilder:validation:XValidation:rule="self.all(m, m.mountPath.startsWith('/') && !m.mountPath.contains(',') && !m.mountPath.contains('//'))",message="mountPath must be an absolute, canonical path other than / with no comma: no empty, '.' or '..' segment and no trailing slash"
	// +kubebuilder:validation:XValidation:rule="self.all(m, !m.mountPath.contains('/./') && !m.mountPath.contains('/../') && !m.mountPath.endsWith('/'))",message="mountPath must be an absolute, canonical path other than / with no comma: no empty, '.' or '..' segment and no trailing slash"
	// +kubebuilder:validation:XValidation:rule="self.all(m, !m.mountPath.endsWith('/.') && !m.mountPath.endsWith('/..'))",message="mountPath must be an absolute, canonical path other than / with no comma: no empty, '.' or '..' segment and no trailing slash"
	// +kubebuilder:validation:XValidation:rule="self.all(m, m.mountPath != '/models' && !m.mountPath.startsWith('/models/'))",message="mountPath must not be /models or under it, where the agent mounts the model"
	// +kubebuilder:validation:XValidation:rule="self.all(m, (!has(m.subPath) || m.subPath == '') && (!has(m.subPathExpr) || m.subPathExpr == ''))",message="subPath and subPathExpr are not supported for a MetalRuntime: mount the directory itself as a volume"
	// +kubebuilder:validation:XValidation:rule="self.all(m, !has(m.mountPropagation) || m.mountPropagation == 'None')",message="mountPropagation must be None or unset: the agent mounts a volume with no propagation"
	// +kubebuilder:validation:XValidation:rule="self.all(m, !has(m.recursiveReadOnly) || m.recursiveReadOnly == 'Disabled')",message="recursiveReadOnly must be Disabled or unset: readOnly mounts the volume read-only"
	// +optional
	VolumeMounts []corev1.VolumeMount `json:"volumeMounts,omitempty"`

	// Daemon is a server the operator runs, which serves every model loaded
	// into it. The agent starts no process for it: lifecycle.postStart loads
	// each InferenceService's model and lifecycle.preStop unloads it. For a
	// daemon, {servedModel} is the daemon's id for the Model:
	// hf:<owner>/<repo>/<path> for an hf://<owner>/<repo>/<path> source (or an
	// hf://<owner>/<repo> source with spec.files), as Magnitude names Hugging
	// Face files, and the Model's name for any other source. The agent does
	// not download a daemon's model.
	// +optional
	Daemon *MetalRuntimeDaemon `json:"daemon,omitempty"`

	// Routes are the requests the engine serves beyond the common
	// OpenAI-compatible routes the agent's ingress forwards to every
	// MetalRuntime (GET /health, GET /v1/models, POST /v1/chat/completions,
	// /v1/completions, /v1/embeddings and /v1/responses, GET /metrics): each
	// a method and an exact path, as clients send it.
	// +kubebuilder:validation:MaxItems=32
	// +listType=atomic
	// +optional
	Routes []MetalRuntimeRoute `json:"routes,omitempty"`

	// Env is added to the environment the engine, exec lifecycle handlers and
	// exec probes run with. Each variable sets a name and a literal value:
	// unlike a container's, a value's $(VAR_NAME) references are not
	// expanded, and valueFrom is not supported. Names are unique. A value's
	// {serviceAccountTokenPath} is the engine's token file: the path inside
	// the container for a podman engine's own environment, the host path for
	// everything else.
	// +kubebuilder:validation:MaxItems=64
	// +listType=map
	// +listMapKey=name
	// +kubebuilder:validation:XValidation:rule="self.all(e, !has(e.valueFrom))",message="env valueFrom is not supported for a MetalRuntime: the agent resolves no ConfigMap, Secret, field, resource or file reference; set value"
	// +optional
	Env []corev1.EnvVar `json:"env,omitempty"`

	// Output is where the engine's stdout and stderr go. LogFile, the
	// default, writes a stream to the engine's log file on the host,
	// <model store>/metalruntime-<runtime>-<namespace>-<name>.log (mode 0600;
	// the previous run's is kept as <log>.1), and the agent copies its last
	// lines into the agent's own log when the engine fails its start or
	// exits. Discard writes nothing of a stream to any file, the agent's log
	// included. Until the engine is first ready, when it has served no
	// request, the agent keeps the stream's last 64 KiB in memory and puts
	// its last lines in the error of a failed start; once the engine is ready
	// it keeps nothing of the stream, and an exit logs only how many bytes
	// it discarded. An engine that logs request or response content writes
	// that content to the host's disk unless the stream it logs on is
	// Discard.
	//
	// A host process writes a Discard stream to a named pipe beside the log
	// file. While the agent is not running the pipe holds what the engine
	// writes, 8 KiB on macOS and 64 KiB on Linux, and the engine then blocks
	// writing to the stream until the agent runs again. Under spec.executor
	// podman a Discard stream runs the container with podman's none log
	// driver, so podman logs shows nothing of the container, and what the
	// engine writes while the agent is not running is lost.
	// +optional
	Output *MetalRuntimeOutput `json:"output,omitempty"`

	// Memory is what memory admission charges each InferenceService. An
	// InferenceService's spec.resources.memory, when set, replaces it.
	// +required
	Memory MetalRuntimeMemory `json:"memory"`

	// StartupProbe holds back the other probes until it passes, as the
	// kubelet does; failureThreshold x periodSeconds is the startup budget.
	// With no probe set the agent probes GET /health: a startup probe every
	// 2s for up to 10 minutes, and a readiness probe with the kubelet's
	// defaults. A probe is exactly one of exec, httpGet (an HTTP/1.1 GET to
	// 127.0.0.1; 200-399 passes) and tcpSocket (a connection to 127.0.0.1).
	// An httpGet or tcpSocket port is engine, the engine's port: the one the
	// agent chooses for a binary, daemon.port for a daemon. grpc and
	// terminationGracePeriodSeconds are not supported.
	// +kubebuilder:validation:XValidation:rule="!has(self.grpc)",message="grpc probes are not supported for a MetalRuntime; use httpGet, tcpSocket or exec"
	// +kubebuilder:validation:XValidation:rule="has(self.grpc) || (has(self.exec) ? 1 : 0) + (has(self.httpGet) ? 1 : 0) + (has(self.tcpSocket) ? 1 : 0) == 1",message="a probe needs exactly one of exec, httpGet and tcpSocket"
	// +kubebuilder:validation:XValidation:rule="!has(self.exec) || (has(self.exec.command) && size(self.exec.command) > 0 && size(self.exec.command[0]) > 0)",message="exec needs a command whose first element, the program, is not empty"
	// +kubebuilder:validation:XValidation:rule="!has(self.httpGet) || !has(self.httpGet.host) || self.httpGet.host == ''",message="httpGet.host must be empty: the agent sends the GET to 127.0.0.1"
	// +kubebuilder:validation:XValidation:rule="!has(self.httpGet) || !has(self.httpGet.scheme) || self.httpGet.scheme == '' || self.httpGet.scheme == 'HTTP'",message="httpGet.scheme must be HTTP or empty: the agent sends the GET over plain HTTP to 127.0.0.1"
	// +kubebuilder:validation:XValidation:rule="!has(self.httpGet) || !has(self.httpGet.protocol) || self.httpGet.protocol == 'HTTP1'",message="httpGet.protocol must be HTTP1 or unset: the agent sends the GET over HTTP/1.1"
	// +kubebuilder:validation:XValidation:rule="!has(self.httpGet) || !has(self.httpGet.port) || self.httpGet.port == 'engine'",message="httpGet.port must be engine, the name of the engine's port: the agent chooses a binary's port, and a daemon's is daemon.port"
	// +kubebuilder:validation:XValidation:rule="!has(self.tcpSocket) || !has(self.tcpSocket.host) || self.tcpSocket.host == ''",message="tcpSocket.host must be empty: the agent connects to 127.0.0.1"
	// +kubebuilder:validation:XValidation:rule="!has(self.tcpSocket) || !has(self.tcpSocket.port) || self.tcpSocket.port == 'engine'",message="tcpSocket.port must be engine, the name of the engine's port: the agent chooses a binary's port, and a daemon's is daemon.port"
	// +kubebuilder:validation:XValidation:rule="!has(self.terminationGracePeriodSeconds)",message="a MetalRuntime probe cannot set terminationGracePeriodSeconds: spec.terminationGracePeriodSeconds bounds every stop"
	// +kubebuilder:validation:XValidation:rule="(!has(self.initialDelaySeconds) || self.initialDelaySeconds >= 0) && (!has(self.timeoutSeconds) || self.timeoutSeconds >= 0) && (!has(self.periodSeconds) || self.periodSeconds >= 0) && (!has(self.successThreshold) || self.successThreshold >= 0) && (!has(self.failureThreshold) || self.failureThreshold >= 0)",message="a probe's initialDelaySeconds, timeoutSeconds, periodSeconds, successThreshold and failureThreshold cannot be negative"
	// +optional
	StartupProbe *corev1.Probe `json:"startupProbe,omitempty"`

	// ReadinessProbe withdraws the host's endpoint while it fails, without
	// a restart or a load, and restores it when it passes again. It takes
	// the handlers and port of startupProbe.
	// +kubebuilder:validation:XValidation:rule="!has(self.grpc)",message="grpc probes are not supported for a MetalRuntime; use httpGet, tcpSocket or exec"
	// +kubebuilder:validation:XValidation:rule="has(self.grpc) || (has(self.exec) ? 1 : 0) + (has(self.httpGet) ? 1 : 0) + (has(self.tcpSocket) ? 1 : 0) == 1",message="a probe needs exactly one of exec, httpGet and tcpSocket"
	// +kubebuilder:validation:XValidation:rule="!has(self.exec) || (has(self.exec.command) && size(self.exec.command) > 0 && size(self.exec.command[0]) > 0)",message="exec needs a command whose first element, the program, is not empty"
	// +kubebuilder:validation:XValidation:rule="!has(self.httpGet) || !has(self.httpGet.host) || self.httpGet.host == ''",message="httpGet.host must be empty: the agent sends the GET to 127.0.0.1"
	// +kubebuilder:validation:XValidation:rule="!has(self.httpGet) || !has(self.httpGet.scheme) || self.httpGet.scheme == '' || self.httpGet.scheme == 'HTTP'",message="httpGet.scheme must be HTTP or empty: the agent sends the GET over plain HTTP to 127.0.0.1"
	// +kubebuilder:validation:XValidation:rule="!has(self.httpGet) || !has(self.httpGet.protocol) || self.httpGet.protocol == 'HTTP1'",message="httpGet.protocol must be HTTP1 or unset: the agent sends the GET over HTTP/1.1"
	// +kubebuilder:validation:XValidation:rule="!has(self.httpGet) || !has(self.httpGet.port) || self.httpGet.port == 'engine'",message="httpGet.port must be engine, the name of the engine's port: the agent chooses a binary's port, and a daemon's is daemon.port"
	// +kubebuilder:validation:XValidation:rule="!has(self.tcpSocket) || !has(self.tcpSocket.host) || self.tcpSocket.host == ''",message="tcpSocket.host must be empty: the agent connects to 127.0.0.1"
	// +kubebuilder:validation:XValidation:rule="!has(self.tcpSocket) || !has(self.tcpSocket.port) || self.tcpSocket.port == 'engine'",message="tcpSocket.port must be engine, the name of the engine's port: the agent chooses a binary's port, and a daemon's is daemon.port"
	// +kubebuilder:validation:XValidation:rule="!has(self.terminationGracePeriodSeconds)",message="a MetalRuntime probe cannot set terminationGracePeriodSeconds: spec.terminationGracePeriodSeconds bounds every stop"
	// +kubebuilder:validation:XValidation:rule="(!has(self.initialDelaySeconds) || self.initialDelaySeconds >= 0) && (!has(self.timeoutSeconds) || self.timeoutSeconds >= 0) && (!has(self.periodSeconds) || self.periodSeconds >= 0) && (!has(self.successThreshold) || self.successThreshold >= 0) && (!has(self.failureThreshold) || self.failureThreshold >= 0)",message="a probe's initialDelaySeconds, timeoutSeconds, periodSeconds, successThreshold and failureThreshold cannot be negative"
	// +optional
	ReadinessProbe *corev1.Probe `json:"readinessProbe,omitempty"`

	// LivenessProbe restarts the engine, on the agent's restart backoff,
	// when it fails failureThreshold times in a row; for a daemon, it runs
	// preStop and then postStart. It takes the handlers and port of
	// startupProbe.
	// +kubebuilder:validation:XValidation:rule="!has(self.grpc)",message="grpc probes are not supported for a MetalRuntime; use httpGet, tcpSocket or exec"
	// +kubebuilder:validation:XValidation:rule="has(self.grpc) || (has(self.exec) ? 1 : 0) + (has(self.httpGet) ? 1 : 0) + (has(self.tcpSocket) ? 1 : 0) == 1",message="a probe needs exactly one of exec, httpGet and tcpSocket"
	// +kubebuilder:validation:XValidation:rule="!has(self.exec) || (has(self.exec.command) && size(self.exec.command) > 0 && size(self.exec.command[0]) > 0)",message="exec needs a command whose first element, the program, is not empty"
	// +kubebuilder:validation:XValidation:rule="!has(self.httpGet) || !has(self.httpGet.host) || self.httpGet.host == ''",message="httpGet.host must be empty: the agent sends the GET to 127.0.0.1"
	// +kubebuilder:validation:XValidation:rule="!has(self.httpGet) || !has(self.httpGet.scheme) || self.httpGet.scheme == '' || self.httpGet.scheme == 'HTTP'",message="httpGet.scheme must be HTTP or empty: the agent sends the GET over plain HTTP to 127.0.0.1"
	// +kubebuilder:validation:XValidation:rule="!has(self.httpGet) || !has(self.httpGet.protocol) || self.httpGet.protocol == 'HTTP1'",message="httpGet.protocol must be HTTP1 or unset: the agent sends the GET over HTTP/1.1"
	// +kubebuilder:validation:XValidation:rule="!has(self.httpGet) || !has(self.httpGet.port) || self.httpGet.port == 'engine'",message="httpGet.port must be engine, the name of the engine's port: the agent chooses a binary's port, and a daemon's is daemon.port"
	// +kubebuilder:validation:XValidation:rule="!has(self.tcpSocket) || !has(self.tcpSocket.host) || self.tcpSocket.host == ''",message="tcpSocket.host must be empty: the agent connects to 127.0.0.1"
	// +kubebuilder:validation:XValidation:rule="!has(self.tcpSocket) || !has(self.tcpSocket.port) || self.tcpSocket.port == 'engine'",message="tcpSocket.port must be engine, the name of the engine's port: the agent chooses a binary's port, and a daemon's is daemon.port"
	// +kubebuilder:validation:XValidation:rule="!has(self.terminationGracePeriodSeconds)",message="a MetalRuntime probe cannot set terminationGracePeriodSeconds: spec.terminationGracePeriodSeconds bounds every stop"
	// +kubebuilder:validation:XValidation:rule="(!has(self.initialDelaySeconds) || self.initialDelaySeconds >= 0) && (!has(self.timeoutSeconds) || self.timeoutSeconds >= 0) && (!has(self.periodSeconds) || self.periodSeconds >= 0) && (!has(self.successThreshold) || self.successThreshold >= 0) && (!has(self.failureThreshold) || self.failureThreshold >= 0)",message="a probe's initialDelaySeconds, timeoutSeconds, periodSeconds, successThreshold and failureThreshold cannot be negative"
	// +optional
	LivenessProbe *corev1.Probe `json:"livenessProbe,omitempty"`

	// Lifecycle holds the hooks the agent runs, as the kubelet runs a
	// container's. With binary, postStart runs once the engine process has
	// started, alongside the startup probe, and a failure stops the engine
	// and fails the start; preStop runs before SIGTERM. With daemon, both are
	// required: postStart loads the InferenceService's model into the daemon
	// and preStop unloads it. A handler is exactly one of exec, httpGet (an
	// HTTP/1.1 GET to 127.0.0.1 on port engine, which must answer 200-399)
	// and sleep. tcpSocket handlers are not supported, nor is stopSignal:
	// the agent stops a binary with SIGTERM.
	// +kubebuilder:validation:XValidation:rule="!has(self.postStart) || !has(self.postStart.tcpSocket)",message="tcpSocket lifecycle handlers are deprecated in Kubernetes and not supported for a MetalRuntime; use exec, httpGet or sleep",fieldPath=".postStart"
	// +kubebuilder:validation:XValidation:rule="!has(self.postStart) || has(self.postStart.tcpSocket) || (has(self.postStart.exec) ? 1 : 0) + (has(self.postStart.httpGet) ? 1 : 0) + (has(self.postStart.sleep) ? 1 : 0) == 1",message="a lifecycle handler needs exactly one of exec, httpGet and sleep",fieldPath=".postStart"
	// +kubebuilder:validation:XValidation:rule="!has(self.postStart) || !has(self.postStart.exec) || (has(self.postStart.exec.command) && size(self.postStart.exec.command) > 0 && size(self.postStart.exec.command[0]) > 0)",message="exec needs a command whose first element, the program, is not empty",fieldPath=".postStart"
	// +kubebuilder:validation:XValidation:rule="!has(self.postStart) || !has(self.postStart.httpGet) || !has(self.postStart.httpGet.host) || self.postStart.httpGet.host == ''",message="httpGet.host must be empty: the agent sends the GET to 127.0.0.1",fieldPath=".postStart"
	// +kubebuilder:validation:XValidation:rule="!has(self.postStart) || !has(self.postStart.httpGet) || !has(self.postStart.httpGet.scheme) || self.postStart.httpGet.scheme == '' || self.postStart.httpGet.scheme == 'HTTP'",message="httpGet.scheme must be HTTP or empty: the agent sends the GET over plain HTTP to 127.0.0.1",fieldPath=".postStart"
	// +kubebuilder:validation:XValidation:rule="!has(self.postStart) || !has(self.postStart.httpGet) || !has(self.postStart.httpGet.protocol) || self.postStart.httpGet.protocol == 'HTTP1'",message="httpGet.protocol must be HTTP1 or unset: the agent sends the GET over HTTP/1.1",fieldPath=".postStart"
	// +kubebuilder:validation:XValidation:rule="!has(self.postStart) || !has(self.postStart.httpGet) || !has(self.postStart.httpGet.port) || self.postStart.httpGet.port == 'engine'",message="httpGet.port must be engine, the name of the engine's port: the agent chooses a binary's port, and a daemon's is daemon.port",fieldPath=".postStart"
	// +kubebuilder:validation:XValidation:rule="!has(self.preStop) || !has(self.preStop.tcpSocket)",message="tcpSocket lifecycle handlers are deprecated in Kubernetes and not supported for a MetalRuntime; use exec, httpGet or sleep",fieldPath=".preStop"
	// +kubebuilder:validation:XValidation:rule="!has(self.preStop) || has(self.preStop.tcpSocket) || (has(self.preStop.exec) ? 1 : 0) + (has(self.preStop.httpGet) ? 1 : 0) + (has(self.preStop.sleep) ? 1 : 0) == 1",message="a lifecycle handler needs exactly one of exec, httpGet and sleep",fieldPath=".preStop"
	// +kubebuilder:validation:XValidation:rule="!has(self.preStop) || !has(self.preStop.exec) || (has(self.preStop.exec.command) && size(self.preStop.exec.command) > 0 && size(self.preStop.exec.command[0]) > 0)",message="exec needs a command whose first element, the program, is not empty",fieldPath=".preStop"
	// +kubebuilder:validation:XValidation:rule="!has(self.preStop) || !has(self.preStop.httpGet) || !has(self.preStop.httpGet.host) || self.preStop.httpGet.host == ''",message="httpGet.host must be empty: the agent sends the GET to 127.0.0.1",fieldPath=".preStop"
	// +kubebuilder:validation:XValidation:rule="!has(self.preStop) || !has(self.preStop.httpGet) || !has(self.preStop.httpGet.scheme) || self.preStop.httpGet.scheme == '' || self.preStop.httpGet.scheme == 'HTTP'",message="httpGet.scheme must be HTTP or empty: the agent sends the GET over plain HTTP to 127.0.0.1",fieldPath=".preStop"
	// +kubebuilder:validation:XValidation:rule="!has(self.preStop) || !has(self.preStop.httpGet) || !has(self.preStop.httpGet.protocol) || self.preStop.httpGet.protocol == 'HTTP1'",message="httpGet.protocol must be HTTP1 or unset: the agent sends the GET over HTTP/1.1",fieldPath=".preStop"
	// +kubebuilder:validation:XValidation:rule="!has(self.preStop) || !has(self.preStop.httpGet) || !has(self.preStop.httpGet.port) || self.preStop.httpGet.port == 'engine'",message="httpGet.port must be engine, the name of the engine's port: the agent chooses a binary's port, and a daemon's is daemon.port",fieldPath=".preStop"
	// +kubebuilder:validation:XValidation:rule="!has(self.stopSignal)",message="lifecycle.stopSignal is not supported for a MetalRuntime: the agent stops a binary with SIGTERM, then SIGKILL once the grace period ends, and a daemon is not stopped"
	// +optional
	Lifecycle *corev1.Lifecycle `json:"lifecycle,omitempty"`

	// ServiceAccountToken is a token for the InferenceService's
	// spec.serviceAccountName, in the InferenceService's namespace, that the
	// agent requests through the TokenRequest API for each engine it starts
	// and keeps current, as the kubelet keeps a Pod's projected
	// serviceAccountToken volume. path is the token's file relative to the
	// engine's token directory, as a projected volume's path is relative to
	// its mount; {serviceAccountTokenPath} names the file, which the agent
	// replaces with a renewed token once 80% of its lifetime has passed or it
	// is 24 hours old, and removes when the engine stops: re-read it rather
	// than cache it. audience is required: an empty audience would give a
	// host engine a token valid against the Kubernetes API. expirationSeconds
	// is 3600 when unset, which the agent applies, and at least 600. user is
	// not supported. A service with no
	// spec.serviceAccountName, or whose agent may not create a token for it,
	// is refused with ServiceAccountTokenNotAvailable.
	// +kubebuilder:validation:XValidation:rule="has(self.audience) && self.audience != ''",message="audience is required: an empty audience would give a host engine a token valid against the Kubernetes API"
	// +kubebuilder:validation:XValidation:rule="!has(self.expirationSeconds) || (self.expirationSeconds >= 600 && self.expirationSeconds <= 4294967296)",message="expirationSeconds must be at least 600 (10 minutes) and at most 4294967296 (2^32)"
	// +kubebuilder:validation:XValidation:rule="self.path != '' && !self.path.startsWith('/') && !self.path.startsWith('..') && !self.path.endsWith('/..') && !self.path.contains('/../')",message="path must be a relative path with no '..' segment that does not start with '..'"
	// +kubebuilder:validation:XValidation:rule="!has(self.user)",message="user is not supported: the token file is owned by the user the agent runs as"
	// +optional
	ServiceAccountToken *corev1.ServiceAccountTokenProjection `json:"serviceAccountToken,omitempty"`

	// TerminationGracePeriodSeconds bounds a stop, as on a Pod: preStop and
	// then, for binary, the wait between SIGTERM and SIGKILL share it.
	// +kubebuilder:default=10
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:validation:Maximum=3600
	// +optional
	TerminationGracePeriodSeconds *int64 `json:"terminationGracePeriodSeconds,omitempty"`
}

// MetalRuntimeEnginePortName is the port name a MetalRuntime probe or hook
// gives for the engine's port: the port the agent chooses for a binary, or
// daemon.port.
const MetalRuntimeEnginePortName = "engine"

// MetalRuntimeDaemon is a long-lived server on the host, run by the operator,
// that models are loaded into by lifecycle.postStart and unloaded from by
// lifecycle.preStop.
type MetalRuntimeDaemon struct {
	// Port is the daemon's port on 127.0.0.1.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:validation:Maximum=65535
	// +required
	Port int32 `json:"port"`

	// APIPrefix is the path the daemon serves its OpenAI-compatible routes
	// under. The agent's ingress forwards each allowed /v1/<route> to
	// <apiPrefix>/<route>, so clients and the router keep using /v1. Its
	// segments cannot be . or .. (the current or the parent directory).
	// +kubebuilder:default="/v1"
	// +kubebuilder:validation:MinLength=2
	// +kubebuilder:validation:MaxLength=128
	// +kubebuilder:validation:Pattern=`^(/[A-Za-z0-9._~-]+)+$`
	// +kubebuilder:validation:XValidation:rule="!self.split('/').exists(s, s == '.' || s == '..')",message="apiPrefix cannot have . or .. segments: a dirty prefix would forward requests somewhere other than what admission checked"
	// +optional
	APIPrefix string `json:"apiPrefix,omitempty"`
}

// MetalRuntimeOutput is where an engine's stdout and stderr go, each on its
// own.
type MetalRuntimeOutput struct {
	// Stdout is where the engine's standard output goes.
	// +kubebuilder:default=LogFile
	// +optional
	Stdout MetalRuntimeStreamDestination `json:"stdout,omitempty"`

	// Stderr is where the engine's standard error goes.
	// +kubebuilder:default=LogFile
	// +optional
	Stderr MetalRuntimeStreamDestination `json:"stderr,omitempty"`
}

// MetalRuntimeStreamDestination is where one output stream of an engine goes.
// +kubebuilder:validation:Enum=LogFile;Discard
type MetalRuntimeStreamDestination string

const (
	// MetalRuntimeStreamLogFile writes the stream to the engine's log file
	// on the host. The default, and what an empty value means.
	MetalRuntimeStreamLogFile MetalRuntimeStreamDestination = "LogFile"

	// MetalRuntimeStreamDiscard writes nothing of the stream to any file;
	// the agent keeps its last 64 KiB in memory until the engine is ready.
	MetalRuntimeStreamDiscard MetalRuntimeStreamDestination = "Discard"
)

// MetalRuntimeRoute is one request an engine serves: a method and an exact,
// canonical path, with no query.
// +kubebuilder:validation:XValidation:rule="!self.path.matches('(^|/)[.][.]?(/|$)')",message="path must be canonical: no '.' or '..' segment"
type MetalRuntimeRoute struct {
	// Method is GET or POST.
	// +kubebuilder:validation:Enum=GET;POST
	// +required
	Method string `json:"method"`

	// Path is the exact path, for example /v1/systemone: absolute, with no
	// empty segment, trailing slash or query.
	// +kubebuilder:validation:MinLength=2
	// +kubebuilder:validation:MaxLength=256
	// +kubebuilder:validation:Pattern=`^(/[A-Za-z0-9._~-]+)+$`
	// +required
	Path string `json:"path"`
}

// MetalRuntimeMemory is the memory charge of a MetalRuntime per
// InferenceService. Exactly one field is set.
// +kubebuilder:validation:XValidation:rule="has(self.residentBytes) != has(self.modelFileFraction)",message="set exactly one of residentBytes and modelFileFraction"
type MetalRuntimeMemory struct {
	// ResidentBytes is a fixed charge, for example 14Gi. It must be
	// positive.
	// +kubebuilder:validation:XValidation:rule="isQuantity(string(self)) && quantity(string(self)).isGreaterThan(quantity('0'))",message="residentBytes must be a positive quantity"
	// +optional
	ResidentBytes *resource.Quantity `json:"residentBytes,omitempty"`

	// ModelFileFraction charges this fraction of the model file's size, plus
	// the agent's fixed 512 MiB engine overhead, for example "0.25". It must
	// be greater than 0.
	// +kubebuilder:validation:MaxLength=32
	// +kubebuilder:validation:Pattern=`^([0-9]+(\.[0-9]*)?|\.[0-9]+)$`
	// +kubebuilder:validation:XValidation:rule="!self.matches('^([0-9]+([.][0-9]*)?|[.][0-9]+)$') || double(self) > 0.0",message="modelFileFraction must be greater than 0"
	// +optional
	ModelFileFraction string `json:"modelFileFraction,omitempty"`
}

// +kubebuilder:object:root=true
// +kubebuilder:resource:path=metalruntimes,shortName=mrt
// +kubebuilder:printcolumn:name="Binary",type=string,JSONPath=`.spec.binary`
// +kubebuilder:printcolumn:name="Daemon Port",type=integer,JSONPath=`.spec.daemon.port`
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`
// +kubebuilder:validation:XValidation:rule="!(self.metadata.name in ['llamacpp', 'llamacpp-router', 'personaplex', 'vllm', 'tgi', 'sglang', 'radiance', 'generic', 'mlx-server', 'omlx', 'vllm-swift', 'ollama', 'tensorfold', 'dluth', 'llama-server'])",message="metadata.name is a built-in runtime name, which an InferenceService's spec.runtime selects the built-in runtime by; choose another name"
// +kubebuilder:validation:XValidation:rule="size(self.metadata.name) <= 63 && self.metadata.name.matches('^[a-z0-9]([-a-z0-9]*[a-z0-9])?$')",message="metadata.name must be a DNS label (at most 63 lowercase letters, digits and '-'), the form of an InferenceService's spec.runtime"

// MetalRuntime is a host inference engine that metal-agent hosts run for the
// InferenceServices in its namespace whose Model is a Metal Model and whose
// spec.runtime names it. It picks programs and their arguments, so grant
// create and update on metalruntimes as you would the right to create
// privileged Pods.
type MetalRuntime struct {
	metav1.TypeMeta `json:",inline"`

	// metadata is a standard object metadata
	// +optional
	metav1.ObjectMeta `json:"metadata,omitempty,omitzero"`

	// spec defines how hosts run the engine
	// +required
	Spec MetalRuntimeSpec `json:"spec"`
}

// +kubebuilder:object:root=true

// MetalRuntimeList contains a list of MetalRuntime.
type MetalRuntimeList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []MetalRuntime `json:"items"`
}

func init() {
	SchemeBuilder.Register(&MetalRuntime{}, &MetalRuntimeList{})
}
