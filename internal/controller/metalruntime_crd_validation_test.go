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

package controller

import (
	"context"
	"fmt"
	"strconv"
	"strings"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// These specs run MetalRuntimes, and InferenceServices naming them, through
// the envtest apiserver, so they pin the CRDs' rules.
var _ = Describe("MetalRuntime CRD validation", func() {
	ctx := context.Background()

	resident := resource.MustParse("1Gi")
	binarySpec := func() inferencev1alpha1.MetalRuntimeSpec {
		return inferencev1alpha1.MetalRuntimeSpec{
			Binary: "strata",
			Args:   []string{"serve", "--profile", "{modelPath}", "--port", "{port}"},
			Memory: inferencev1alpha1.MetalRuntimeMemory{ResidentBytes: &resident},
		}
	}
	enginePort := intstr.FromString(inferencev1alpha1.MetalRuntimeEnginePortName)
	httpGetOnEnginePort := func(path string) *corev1.HTTPGetAction {
		return &corev1.HTTPGetAction{Path: path, Port: enginePort}
	}
	tcpSocketOnEnginePort := func() *corev1.TCPSocketAction {
		return &corev1.TCPSocketAction{Port: enginePort}
	}
	hostPathVolume := func(name, hostPath string, pathType corev1.HostPathType) corev1.Volume {
		source := &corev1.HostPathVolumeSource{Path: hostPath}
		if pathType != corev1.HostPathUnset {
			source.Type = &pathType
		}
		return corev1.Volume{Name: name, VolumeSource: corev1.VolumeSource{HostPath: source}}
	}
	execHandler := func(command ...string) *corev1.LifecycleHandler {
		return &corev1.LifecycleHandler{Exec: &corev1.ExecAction{Command: command}}
	}
	daemonSpec := func() inferencev1alpha1.MetalRuntimeSpec {
		return inferencev1alpha1.MetalRuntimeSpec{
			Daemon: &inferencev1alpha1.MetalRuntimeDaemon{Port: 10100, APIPrefix: "/inference/v1"},
			Lifecycle: &corev1.Lifecycle{
				PostStart: execHandler("magnitude", "models", "load", "{servedModel}"),
				PreStop:   execHandler("magnitude", "models", "stop", "{servedModel}"),
			},
			Memory: inferencev1alpha1.MetalRuntimeMemory{ResidentBytes: &resident},
		}
	}
	newMetalRuntime := func(name string, spec inferencev1alpha1.MetalRuntimeSpec) *inferencev1alpha1.MetalRuntime {
		return &inferencev1alpha1.MetalRuntime{
			ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "default"},
			Spec:       spec,
		}
	}
	// The typed client drops empty lists and strings (omitempty); these send
	// the spec verbatim.
	createUnstructuredMetalRuntime := func(name string, spec map[string]any) error {
		return k8sClient.Create(ctx, &unstructured.Unstructured{Object: map[string]any{
			"apiVersion": inferencev1alpha1.GroupVersion.String(),
			"kind":       "MetalRuntime",
			"metadata":   map[string]any{"name": name, "namespace": "default"},
			"spec":       spec,
		}})
	}
	unstructuredBinarySpec := func() map[string]any {
		return map[string]any{"binary": "strata", "memory": map[string]any{"residentBytes": "1Gi"}}
	}

	It("admits a binary MetalRuntime and defaults its grace period", func() {
		mr := newMetalRuntime("strata", binarySpec())
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(mr.Spec.TerminationGracePeriodSeconds).NotTo(BeNil())
		Expect(*mr.Spec.TerminationGracePeriodSeconds).To(Equal(int64(10)))
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	// Its engine is each InferenceService's spec.image, which the agent checks.
	It("admits a MetalRuntime with neither binary nor daemon", func() {
		spec := binarySpec()
		spec.Binary = ""
		mr := newMetalRuntime("image-engine", spec)
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	It("admits a daemon MetalRuntime and keeps its apiPrefix", func() {
		mr := newMetalRuntime("magnitude", daemonSpec())
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(mr.Spec.Daemon.APIPrefix).To(Equal("/inference/v1"))
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	It("admits probes and handlers on the engine port", func() {
		spec := binarySpec()
		spec.StartupProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{TCPSocket: tcpSocketOnEnginePort()},
			PeriodSeconds: 2, FailureThreshold: 450}
		spec.ReadinessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{
			Path: "/health", Port: enginePort, HTTPHeaders: []corev1.HTTPHeader{{Name: "Accept", Value: "application/json"}}}}}
		spec.Lifecycle = &corev1.Lifecycle{PostStart: &corev1.LifecycleHandler{HTTPGet: httpGetOnEnginePort("/warm")}}
		mr := newMetalRuntime("engine-ports", spec)
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(mr.Spec.StartupProbe.TCPSocket.Port).To(Equal(enginePort))
		Expect(mr.Spec.ReadinessProbe.HTTPGet.HTTPHeaders).To(HaveLen(1))
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	It("admits the executors the engine runs under", func() {
		spec := binarySpec()
		spec.Executors = []string{inferencev1alpha1.ExecutorNative, inferencev1alpha1.ExecutorVZ}
		mr := newMetalRuntime("with-executors", spec)
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(mr.Spec.Executors).To(Equal([]string{"native", "vz"}))
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	It("admits podman, CDI devices, hostPath volumes and their mounts", func() {
		spec := binarySpec()
		spec.Executors = []string{inferencev1alpha1.ExecutorPodman}
		spec.Devices = []string{"vendor.example/accelerator=0", "vendor.example/accelerator=all"}
		spec.Volumes = []corev1.Volume{
			hostPathVolume("state", "/srv/engine/state", corev1.HostPathDirectory),
			hostPathVolume("config", "/srv/engine/config", corev1.HostPathUnset),
			hostPathVolume("cache", "/srv/engine/cache", corev1.HostPathDirectoryOrCreate),
		}
		none := corev1.MountPropagationNone
		disabled := corev1.RecursiveReadOnlyDisabled
		spec.VolumeMounts = []corev1.VolumeMount{
			{Name: "state", MountPath: "/var/lib/engine"},
			{Name: "config", MountPath: "/etc/engine", ReadOnly: true, MountPropagation: &none,
				RecursiveReadOnly: &disabled},
			{Name: "cache", MountPath: "/var/cache/engine"},
		}
		mr := newMetalRuntime("with-podman", spec)
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(mr.Spec.Devices).To(HaveLen(2))
		Expect(mr.Spec.VolumeMounts).To(HaveLen(3))
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	for _, device := range []string{"accelerator=0", "vendor.example/accelerator", "vendor.example/=0",
		"vendor.example/accelerator=-0", "/vendor/accelerator=0"} {
		It("rejects the CDI device name "+device, func() {
			spec := binarySpec()
			spec.Devices = []string{device}
			err := k8sClient.Create(ctx, newMetalRuntime("bad-device", spec))
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("spec.devices"))
		})
	}

	for _, tc := range []struct {
		desc   string
		name   string
		mutate func(*inferencev1alpha1.MetalRuntimeSpec)
		want   string
	}{
		{"an emptyDir volume", "volume-emptydir", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{{Name: "scratch", VolumeSource: corev1.VolumeSource{
				EmptyDir: &corev1.EmptyDirVolumeSource{}}}}
		}, "a MetalRuntime volume's only source is hostPath"},
		{"a secret volume", "volume-secret", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{{Name: "creds", VolumeSource: corev1.VolumeSource{
				Secret: &corev1.SecretVolumeSource{SecretName: "hf"}}}}
		}, "a MetalRuntime volume's only source is hostPath"},
		{"a hostPath volume with a second source", "volume-two-sources", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			v := hostPathVolume("state", "/srv/state", corev1.HostPathDirectory)
			v.ConfigMap = &corev1.ConfigMapVolumeSource{LocalObjectReference: corev1.LocalObjectReference{Name: "x"}}
			s.Volumes = []corev1.Volume{v}
		}, "a MetalRuntime volume's only source is hostPath"},
		{"two volumes with one name", "volume-name-twice", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{hostPathVolume("state", "/srv/a", corev1.HostPathUnset),
				hostPathVolume("state", "/srv/b", corev1.HostPathUnset)}
		}, "spec.volumes[1]: Duplicate value"},
		{"a relative hostPath", "volume-relative", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{hostPathVolume("state", "relative/dir", corev1.HostPathUnset)}
		}, "hostPath.path must be an absolute, canonical path"},
		{"a hostPath with a comma", "volume-comma", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{hostPathVolume("state", "/srv/a,b", corev1.HostPathUnset)}
		}, "hostPath.path must be an absolute, canonical path"},
		{"a hostPath with a .. segment", "volume-dotdot", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{hostPathVolume("state", "/srv/../etc", corev1.HostPathUnset)}
		}, "hostPath.path must be an absolute, canonical path"},
		{"an unknown hostPath type", "volume-type", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{hostPathVolume("state", "/srv/state", corev1.HostPathType("Pipe"))}
		}, "hostPath.type must be unset, Directory"},
		{"a mount at /models", "mount-models", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{hostPathVolume("state", "/srv/state", corev1.HostPathDirectory)}
			s.VolumeMounts = []corev1.VolumeMount{{Name: "state", MountPath: "/models"}}
		}, "mountPath must not be /models or under it"},
		{"a mount under /models", "mount-models-under", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{hostPathVolume("state", "/srv/state", corev1.HostPathDirectory)}
			s.VolumeMounts = []corev1.VolumeMount{{Name: "state", MountPath: "/models/extra"}}
		}, "mountPath must not be /models or under it"},
		{"a mount at /", "mount-root", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{hostPathVolume("state", "/srv/state", corev1.HostPathDirectory)}
			s.VolumeMounts = []corev1.VolumeMount{{Name: "state", MountPath: "/"}}
		}, "mountPath must be an absolute, canonical path other than /"},
		{"a relative mount path", "mount-relative", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{hostPathVolume("state", "/srv/state", corev1.HostPathDirectory)}
			s.VolumeMounts = []corev1.VolumeMount{{Name: "state", MountPath: "var/lib/engine"}}
		}, "mountPath must be an absolute, canonical path other than /"},
		{"two mounts at one path", "mount-twice", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{hostPathVolume("state", "/srv/state", corev1.HostPathDirectory)}
			s.VolumeMounts = []corev1.VolumeMount{{Name: "state", MountPath: "/data"}, {Name: "state", MountPath: "/data"}}
		}, "spec.volumeMounts[1]: Duplicate value"},
		{"a mount with a subPath", "mount-subpath", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{hostPathVolume("state", "/srv/state", corev1.HostPathDirectory)}
			s.VolumeMounts = []corev1.VolumeMount{{Name: "state", MountPath: "/data", SubPath: "labels"}}
		}, "subPath and subPathExpr are not supported"},
		{"a mount with a subPathExpr", "mount-subpathexpr", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Volumes = []corev1.Volume{hostPathVolume("state", "/srv/state", corev1.HostPathDirectory)}
			s.VolumeMounts = []corev1.VolumeMount{{Name: "state", MountPath: "/data", SubPathExpr: "$(NAME)"}}
		}, "subPath and subPathExpr are not supported"},
		{"a bidirectional mount", "mount-propagation", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			propagation := corev1.MountPropagationBidirectional
			s.Volumes = []corev1.Volume{hostPathVolume("state", "/srv/state", corev1.HostPathDirectory)}
			s.VolumeMounts = []corev1.VolumeMount{{Name: "state", MountPath: "/data", MountPropagation: &propagation}}
		}, "mountPropagation must be None or unset"},
		{"a recursive read-only mount", "mount-rro", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			recursive := corev1.RecursiveReadOnlyEnabled
			s.Volumes = []corev1.Volume{hostPathVolume("state", "/srv/state", corev1.HostPathDirectory)}
			s.VolumeMounts = []corev1.VolumeMount{{Name: "state", MountPath: "/data", ReadOnly: true,
				RecursiveReadOnly: &recursive}}
		}, "recursiveReadOnly must be Disabled or unset"},
	} {
		It("rejects "+tc.desc, func() {
			spec := binarySpec()
			tc.mutate(&spec)
			err := k8sClient.Create(ctx, newMetalRuntime(tc.name, spec))
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring(tc.want))
		})
	}

	// The typed client omits an empty list, so it is sent as JSON.
	It("rejects an empty executor list", func() {
		mr := &unstructured.Unstructured{Object: map[string]any{
			"apiVersion": inferencev1alpha1.GroupVersion.String(),
			"kind":       "MetalRuntime",
			"metadata":   map[string]any{"name": "mr-executors-empty", "namespace": "default"},
			"spec": map[string]any{
				"binary":    "strata",
				"executors": []any{},
				"memory":    map[string]any{"residentBytes": "1Gi"},
			},
		}}
		err := k8sClient.Create(ctx, mr)
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("spec.executors"))
	})

	It("admits a route the engine serves", func() {
		spec := binarySpec()
		spec.Routes = []inferencev1alpha1.MetalRuntimeRoute{{Method: "POST", Path: "/v1/systemone"}}
		mr := newMetalRuntime("with-routes", spec)
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	It("admits a Discard stream and defaults the other stream to LogFile", func() {
		spec := binarySpec()
		spec.Output = &inferencev1alpha1.MetalRuntimeOutput{Stdout: inferencev1alpha1.MetalRuntimeStreamDiscard}
		mr := newMetalRuntime("discard-stdout", spec)
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(mr.Spec.Output.Stdout).To(Equal(inferencev1alpha1.MetalRuntimeStreamDiscard))
		Expect(mr.Spec.Output.Stderr).To(Equal(inferencev1alpha1.MetalRuntimeStreamLogFile))
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	It("leaves an unset output unset", func() {
		mr := newMetalRuntime("no-output", binarySpec())
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(mr.Spec.Output).To(BeNil())
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	It("admits a daemon's httpGet hooks and probe on the engine port", func() {
		spec := daemonSpec()
		spec.Lifecycle = &corev1.Lifecycle{
			PostStart: &corev1.LifecycleHandler{HTTPGet: httpGetOnEnginePort("/load")},
			PreStop:   &corev1.LifecycleHandler{HTTPGet: httpGetOnEnginePort("/unload")},
		}
		spec.ReadinessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: httpGetOnEnginePort("/health")}}
		mr := newMetalRuntime("daemon-http-hooks", spec)
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	It("admits env names with literal values and keeps their order", func() {
		spec := binarySpec()
		spec.Env = []corev1.EnvVar{{Name: "STRATA_HOME", Value: "/opt/strata"}, {Name: "STRATA_LOG", Value: "$(STRATA_HOME)/log"}}
		mr := newMetalRuntime("env-literal", spec)
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(mr.Spec.Env).To(Equal(spec.Env))
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	It("admits an exec probe and a sleep hook", func() {
		spec := binarySpec()
		spec.LivenessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{
			Exec: &corev1.ExecAction{Command: []string{"strata", "ping", "{port}"}}}}
		spec.Lifecycle = &corev1.Lifecycle{PreStop: &corev1.LifecycleHandler{
			Sleep: &corev1.SleepAction{Seconds: 2}}}
		mr := newMetalRuntime("exec-probe-sleep-hook", spec)
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	for _, tc := range []struct{ name, apiPrefix string }{
		{"daemon-prefix-v1", "/v1"},
		{"daemon-prefix-dotted-name", "/api.v2"},
		{"daemon-prefix-dots-in-name", "/v1/..x/x.."},
	} {
		It("admits the apiPrefix "+tc.apiPrefix, func() {
			spec := daemonSpec()
			spec.Daemon.APIPrefix = tc.apiPrefix
			mr := newMetalRuntime(tc.name, spec)
			Expect(k8sClient.Create(ctx, mr)).To(Succeed())
			Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
		})
	}

	It("admits an httpGet with scheme HTTP, protocol HTTP1 and an explicitly empty host", func() {
		spec := unstructuredBinarySpec()
		spec["readinessProbe"] = map[string]any{"httpGet": map[string]any{
			"path": "/health", "port": "engine", "host": "", "scheme": "HTTP", "protocol": "HTTP1"}}
		spec["lifecycle"] = map[string]any{"postStart": map[string]any{
			"httpGet": map[string]any{"path": "/warm", "port": "engine", "host": "", "scheme": "HTTP"}}}
		Expect(createUnstructuredMetalRuntime("http-scheme-host", spec)).To(Succeed())
		Expect(k8sClient.Delete(ctx, newMetalRuntime("http-scheme-host", binarySpec()))).To(Succeed())
	})

	for _, tc := range []struct {
		name   string
		memory map[string]any
	}{
		{"memory-resident-integer", map[string]any{"residentBytes": int64(1073741824)}},
		{"memory-fraction-leading-dot", map[string]any{"modelFileFraction": ".25"}},
		{"memory-fraction-over-one", map[string]any{"modelFileFraction": "1.5"}},
	} {
		It("admits the memory charge "+tc.name, func() {
			spec := unstructuredBinarySpec()
			spec["memory"] = tc.memory
			Expect(createUnstructuredMetalRuntime(tc.name, spec)).To(Succeed())
			Expect(k8sClient.Delete(ctx, newMetalRuntime(tc.name, binarySpec()))).To(Succeed())
		})
	}

	It("refuses a fraction that is not a number by its pattern alone", func() {
		spec := binarySpec()
		spec.Memory = inferencev1alpha1.MetalRuntimeMemory{ModelFileFraction: "a quarter"}
		err := k8sClient.Create(ctx, newMetalRuntime("mr-fraction-words", spec))
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("spec.memory.modelFileFraction in body should match"))
		Expect(err.Error()).NotTo(ContainSubstring("evaluating rule"))
	})

	It("defaults a daemon's apiPrefix to /v1", func() {
		spec := daemonSpec()
		spec.Daemon.APIPrefix = ""
		mr := newMetalRuntime("daemon-default-prefix", spec)
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(mr.Spec.Daemon.APIPrefix).To(Equal("/v1"))
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	for _, reserved := range inferencev1alpha1.ReservedRuntimeNames {
		It("rejects the built-in runtime name "+reserved, func() {
			err := k8sClient.Create(ctx, newMetalRuntime(reserved, binarySpec()))
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("metadata.name is a built-in runtime name"))
		})
	}

	It("rejects a name that is not a DNS label", func() {
		err := k8sClient.Create(ctx, newMetalRuntime("strata.v2", binarySpec()))
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("metadata.name must be a DNS label"))
	})

	for _, tc := range []struct {
		desc   string
		name   string
		mutate func(*inferencev1alpha1.MetalRuntimeSpec)
		want   string
	}{
		{"both binary and daemon", "mr-both", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Daemon = daemonSpec().Daemon
			s.Lifecycle = daemonSpec().Lifecycle
		}, "set at most one of binary and daemon"},
		{"a binary with a directory", "mr-binary-path", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Binary = "/usr/bin/sh"
		}, "spec.binary"},
		{"a binary with a placeholder", "mr-binary-placeholder", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Binary = "{modelPath}"
		}, "spec.binary"},
		{"both memory charges", "mr-memory-both", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Memory.ModelFileFraction = "0.25"
		}, "set exactly one of residentBytes and modelFileFraction"},
		{"no memory charge", "mr-memory-none", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Memory = inferencev1alpha1.MetalRuntimeMemory{}
		}, "set exactly one of residentBytes and modelFileFraction"},
		{"a fraction that is not a number", "mr-memory-fraction", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Memory = inferencev1alpha1.MetalRuntimeMemory{ModelFileFraction: "a quarter"}
		}, "spec.memory.modelFileFraction"},
		{"a zero residentBytes", "mr-resident-zero", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			zero := resource.MustParse("0")
			s.Memory = inferencev1alpha1.MetalRuntimeMemory{ResidentBytes: &zero}
		}, "residentBytes must be a positive quantity"},
		{"a negative residentBytes", "mr-resident-negative", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			negative := resource.MustParse("-10Gi")
			s.Memory = inferencev1alpha1.MetalRuntimeMemory{ResidentBytes: &negative}
		}, "residentBytes must be a positive quantity"},
		{"a zero fraction", "mr-fraction-zero", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Memory = inferencev1alpha1.MetalRuntimeMemory{ModelFileFraction: "0"}
		}, "modelFileFraction must be greater than 0"},
		{"a zero fraction with decimals", "mr-fraction-zero-decimal", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Memory = inferencev1alpha1.MetalRuntimeMemory{ModelFileFraction: "0.0"}
		}, "modelFileFraction must be greater than 0"},
		{"a grpc probe", "mr-grpc", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ReadinessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{GRPC: &corev1.GRPCAction{Port: 50051}}}
		}, "grpc probes are not supported for a MetalRuntime"},
		{"a grpc startup probe", "mr-grpc-startup", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.StartupProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{GRPC: &corev1.GRPCAction{Port: 50051}}}
		}, "grpc probes are not supported for a MetalRuntime"},
		{"a grpc liveness probe", "mr-grpc-liveness", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.LivenessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{GRPC: &corev1.GRPCAction{Port: 50051}}}
		}, "grpc probes are not supported for a MetalRuntime"},
		{"a tcpSocket postStart", "mr-tcp-poststart", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle = &corev1.Lifecycle{PostStart: &corev1.LifecycleHandler{TCPSocket: tcpSocketOnEnginePort()}}
		}, "spec.lifecycle.postStart: Invalid value: tcpSocket lifecycle handlers are deprecated"},
		{"a tcpSocket preStop", "mr-tcp-prestop", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle = &corev1.Lifecycle{PreStop: &corev1.LifecycleHandler{TCPSocket: tcpSocketOnEnginePort()}}
		}, "spec.lifecycle.preStop: Invalid value: tcpSocket lifecycle handlers are deprecated"},
		{"a probe with no handler", "mr-probe-empty", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ReadinessProbe = &corev1.Probe{PeriodSeconds: 5}
		}, "a probe needs exactly one of exec, httpGet and tcpSocket"},
		{"a probe with two handlers", "mr-probe-two", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.StartupProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{
				Exec:      &corev1.ExecAction{Command: []string{"true"}},
				TCPSocket: tcpSocketOnEnginePort()}}
		}, "a probe needs exactly one of exec, httpGet and tcpSocket"},
		{"a grpc probe with another handler", "mr-grpc-and-exec", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ReadinessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{
				GRPC: &corev1.GRPCAction{Port: 50051},
				Exec: &corev1.ExecAction{Command: []string{"true"}}}}
		}, "grpc probes are not supported for a MetalRuntime"},
		{"an exec probe with no command", "mr-probe-exec-empty", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.LivenessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{Exec: &corev1.ExecAction{}}}
		}, "exec needs a command whose first element, the program, is not empty"},
		{"an exec probe with an empty program", "mr-probe-exec-blank", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.LivenessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{Exec: &corev1.ExecAction{Command: []string{""}}}}
		}, "exec needs a command whose first element, the program, is not empty"},
		{"a probe with its own grace period", "mr-probe-grace", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			grace := int64(30)
			s.LivenessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{TCPSocket: tcpSocketOnEnginePort()},
				TerminationGracePeriodSeconds: &grace}
		}, "a MetalRuntime probe cannot set terminationGracePeriodSeconds"},
		{"a probe with a negative period", "mr-probe-negative-period", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ReadinessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{TCPSocket: tcpSocketOnEnginePort()},
				PeriodSeconds: -1}
		}, "cannot be negative"},
		{"a probe with a negative failure threshold", "mr-probe-negative-failures", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.StartupProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{TCPSocket: tcpSocketOnEnginePort()},
				FailureThreshold: -3}
		}, "cannot be negative"},
		{"a postStart with no handler", "mr-poststart-empty", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle = &corev1.Lifecycle{PostStart: &corev1.LifecycleHandler{}}
		}, "a lifecycle handler needs exactly one of exec, httpGet and sleep"},
		{"a preStop with two handlers", "mr-prestop-two", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle = &corev1.Lifecycle{PreStop: &corev1.LifecycleHandler{
				Exec:  &corev1.ExecAction{Command: []string{"true"}},
				Sleep: &corev1.SleepAction{Seconds: 1}}}
		}, "a lifecycle handler needs exactly one of exec, httpGet and sleep"},
		{"a tcpSocket hook with another handler", "mr-tcp-and-sleep", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle = &corev1.Lifecycle{PreStop: &corev1.LifecycleHandler{
				TCPSocket: tcpSocketOnEnginePort(),
				Sleep:     &corev1.SleepAction{Seconds: 1}}}
		}, "tcpSocket lifecycle handlers are deprecated"},
		{"a route with a .. segment", "mr-route-dotdot", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Routes = []inferencev1alpha1.MetalRuntimeRoute{{Method: "POST", Path: "/v1/../admin"}}
		}, "spec.routes[0]"},
		{"a route with an empty segment", "mr-route-empty", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Routes = []inferencev1alpha1.MetalRuntimeRoute{{Method: "POST", Path: "/v1//systemone"}}
		}, "spec.routes[0].path"},
		{"a route with a trailing slash", "mr-route-slash", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Routes = []inferencev1alpha1.MetalRuntimeRoute{{Method: "POST", Path: "/v1/systemone/"}}
		}, "spec.routes[0].path"},
		{"a route with a query", "mr-route-query", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Routes = []inferencev1alpha1.MetalRuntimeRoute{{Method: "POST", Path: "/v1/systemone?x=1"}}
		}, "spec.routes[0].path"},
		{"a route with a relative path", "mr-route-relative", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Routes = []inferencev1alpha1.MetalRuntimeRoute{{Method: "POST", Path: "v1/systemone"}}
		}, "spec.routes[0].path"},
		{"a route with a PUT method", "mr-route-put", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Routes = []inferencev1alpha1.MetalRuntimeRoute{{Method: "PUT", Path: "/v1/systemone"}}
		}, "spec.routes[0].method"},
		{"an unknown executor", "mr-executor-unknown", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Executors = []string{"docker"}
		}, "spec.executors[0]"},
		{"an executor listed twice", "mr-executor-twice", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Executors = []string{"native", "native"}
		}, "spec.executors[1]: Duplicate value"},
		{"an unknown stdout destination", "mr-stdout-unknown", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Output = &inferencev1alpha1.MetalRuntimeOutput{Stdout: "Journal"}
		}, "spec.output.stdout"},
		{"an unknown stderr destination", "mr-stderr-unknown", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Output = &inferencev1alpha1.MetalRuntimeOutput{Stderr: "discard"}
		}, "spec.output.stderr"},
		{"an exec hook with no command", "mr-hook-exec-empty", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle = &corev1.Lifecycle{PostStart: &corev1.LifecycleHandler{Exec: &corev1.ExecAction{}}}
		}, "exec needs a command whose first element, the program, is not empty"},
		{"an exec hook with an empty program", "mr-hook-exec-blank", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle = &corev1.Lifecycle{PostStart: execHandler("", "load")}
		}, "exec needs a command whose first element, the program, is not empty"},
		{"an exec preStop with an empty program", "mr-prestop-exec-blank", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle = &corev1.Lifecycle{PreStop: execHandler("", "unload")}
		}, "exec needs a command whose first element, the program, is not empty"},
		{"a stop signal", "mr-stop-signal", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			signal := corev1.SIGINT
			s.Lifecycle = &corev1.Lifecycle{StopSignal: &signal}
		}, "lifecycle.stopSignal is not supported for a MetalRuntime"},
		{"an httpGet probe with a host", "mr-probe-http-host", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ReadinessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{
				Path: "/health", Port: enginePort, Host: "169.254.169.254"}}}
		}, "httpGet.host must be empty"},
		{"an httpGet probe over HTTPS", "mr-probe-http-https", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ReadinessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{
				Path: "/health", Port: enginePort, Scheme: corev1.URISchemeHTTPS}}}
		}, "httpGet.scheme must be HTTP or empty"},
		{"an httpGet hook with a host", "mr-hook-http-host", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle = &corev1.Lifecycle{PostStart: &corev1.LifecycleHandler{HTTPGet: &corev1.HTTPGetAction{
				Path: "/warm", Port: enginePort, Host: "example.com"}}}
		}, "httpGet.host must be empty"},
		{"an httpGet hook over HTTPS", "mr-hook-http-https", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle = &corev1.Lifecycle{PreStop: &corev1.LifecycleHandler{HTTPGet: &corev1.HTTPGetAction{
				Path: "/unload", Port: enginePort, Scheme: corev1.URISchemeHTTPS}}}
		}, "httpGet.scheme must be HTTP or empty"},
		{"an httpGet probe over HTTP/2", "mr-probe-http2", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			http2 := corev1.HTTPProtocolHTTP2
			s.ReadinessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{
				Path: "/health", Port: enginePort, Protocol: &http2}}}
		}, "httpGet.protocol must be HTTP1 or unset"},
		{"an httpGet hook over HTTP/2", "mr-hook-http2", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			http2 := corev1.HTTPProtocolHTTP2
			s.Lifecycle = &corev1.Lifecycle{PostStart: &corev1.LifecycleHandler{HTTPGet: &corev1.HTTPGetAction{
				Path: "/warm", Port: enginePort, Protocol: &http2}}}
		}, "httpGet.protocol must be HTTP1 or unset"},
		{"a tcpSocket probe with a host", "mr-probe-tcp-host", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.StartupProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{TCPSocket: &corev1.TCPSocketAction{
				Port: enginePort, Host: "10.0.0.1"}}}
		}, "tcpSocket.host must be empty"},
		{"an httpGet probe on a numbered port", "mr-probe-http-port-number", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ReadinessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{
				Path: "/health", Port: intstr.FromInt32(8080)}}}
		}, "httpGet.port must be engine"},
		{"an httpGet probe on another port name", "mr-probe-http-port-name", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ReadinessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{
				Path: "/health", Port: intstr.FromString("http")}}}
		}, "httpGet.port must be engine"},
		{"a tcpSocket probe on a numbered port", "mr-probe-tcp-port-number", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.LivenessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{TCPSocket: &corev1.TCPSocketAction{
				Port: intstr.FromInt32(8080)}}}
		}, "tcpSocket.port must be engine"},
		{"an httpGet hook on a numbered port", "mr-hook-http-port-number", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle = &corev1.Lifecycle{PreStop: &corev1.LifecycleHandler{HTTPGet: &corev1.HTTPGetAction{
				Path: "/drain", Port: intstr.FromInt32(8080)}}}
		}, "httpGet.port must be engine"},
		{"an env variable from a Secret", "mr-env-secret", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Env = []corev1.EnvVar{{Name: "HF_TOKEN", ValueFrom: &corev1.EnvVarSource{
				SecretKeyRef: &corev1.SecretKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "hf"}, Key: "token"}}}}
		}, "env valueFrom is not supported for a MetalRuntime"},
		{"an env variable from a field", "mr-env-field", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Env = []corev1.EnvVar{{Name: "POD_NAME", ValueFrom: &corev1.EnvVarSource{
				FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.name"}}}}
		}, "env valueFrom is not supported for a MetalRuntime"},
		{"two env variables with one name", "mr-env-duplicate", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Env = []corev1.EnvVar{{Name: "STRATA_LOG", Value: "info"}, {Name: "STRATA_LOG", Value: "debug"}}
		}, "spec.env[1]: Duplicate value"},
		{"more than 64 env variables", "mr-env-too-many", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			for i := range 65 {
				s.Env = append(s.Env, corev1.EnvVar{Name: "VAR_" + strconv.Itoa(i), Value: "x"})
			}
		}, "spec.env: Too many"},
		{"a zero grace period", "mr-grace-zero", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			zero := int64(0)
			s.TerminationGracePeriodSeconds = &zero
		}, "spec.terminationGracePeriodSeconds"},
	} {
		It("rejects "+tc.desc, func() {
			spec := binarySpec()
			tc.mutate(&spec)
			err := k8sClient.Create(ctx, newMetalRuntime(tc.name, spec))
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring(tc.want))
		})
	}

	It("admits a serviceAccountToken and leaves an unset expirationSeconds to the agent", func() {
		spec := binarySpec()
		spec.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "code.nuss.io", Path: "token"}
		mr := newMetalRuntime("with-token", spec)
		Expect(k8sClient.Create(ctx, mr)).To(Succeed())
		Expect(mr.Spec.ServiceAccountToken.ExpirationSeconds).To(BeNil())
		Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
	})

	for _, tc := range []struct {
		name       string
		tokenPath  string
		expiration int64
	}{
		{"token-minimum", "token", 600},
		{"token-maximum", "token", 1 << 32},
		{"token-nested", "auth/token", 3600},
		{"token-dots-in-name", "a..b/token", 3600},
	} {
		It(fmt.Sprintf("admits a serviceAccountToken at path %q lasting %d seconds", tc.tokenPath, tc.expiration),
			func() {
				spec := binarySpec()
				expiration := tc.expiration
				spec.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "code.nuss.io",
					ExpirationSeconds: &expiration, Path: tc.tokenPath}
				mr := newMetalRuntime(tc.name, spec)
				Expect(k8sClient.Create(ctx, mr)).To(Succeed())
				Expect(k8sClient.Delete(ctx, mr)).To(Succeed())
			})
	}

	for _, tc := range []struct {
		desc   string
		name   string
		mutate func(*inferencev1alpha1.MetalRuntimeSpec)
		want   string
	}{
		{"a serviceAccountToken under 600 seconds", "token-short", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			short := int64(599)
			s.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a", Path: "token",
				ExpirationSeconds: &short}
		}, "expirationSeconds must be at least 600"},
		{"a serviceAccountToken over 2^32 seconds", "token-long", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			long := int64(1<<32 + 1)
			s.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a", Path: "token",
				ExpirationSeconds: &long}
		}, "expirationSeconds must be at least 600"},
		{"a serviceAccountToken with no audience", "token-no-audience", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Path: "token"}
		}, "audience is required"},
		{"a serviceAccountToken with no path", "token-no-path", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a"}
		}, "path must be a relative path"},
		{"a serviceAccountToken at an absolute path", "token-absolute", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a", Path: "/etc/token"}
		}, "path must be a relative path"},
		{"a serviceAccountToken path out of its directory", "token-backstep",
			func(s *inferencev1alpha1.MetalRuntimeSpec) {
				s.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a", Path: "../token"}
			}, "path must be a relative path"},
		{"a serviceAccountToken path with an inner '..'", "token-inner-backstep",
			func(s *inferencev1alpha1.MetalRuntimeSpec) {
				s.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a", Path: "a/../../token"}
			}, "path must be a relative path"},
		{"a serviceAccountToken path ending in '..'", "token-trailing-backstep",
			func(s *inferencev1alpha1.MetalRuntimeSpec) {
				s.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a", Path: "a/.."}
			}, "path must be a relative path"},
		{"a serviceAccountToken path starting with '..'", "token-reserved",
			func(s *inferencev1alpha1.MetalRuntimeSpec) {
				s.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a", Path: "..data"}
			}, "path must be a relative path"},
		{"a serviceAccountToken with a user", "token-user", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			user := int64(1000)
			s.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a", Path: "token", User: &user}
		}, "user is not supported"},
		{"a volume at the token's directory", "token-volume", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a", Path: "token"}
			s.Volumes = []corev1.Volume{hostPathVolume("engine", "/srv/engine", corev1.HostPathDirectory)}
			s.VolumeMounts = []corev1.VolumeMount{{Name: "engine", MountPath: "/run/llmkube/serviceaccount"}}
		}, "where the agent mounts the serviceAccountToken"},
		{"a volume under the token's directory", "token-volume-under", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a", Path: "token"}
			s.Volumes = []corev1.Volume{hostPathVolume("engine", "/srv/engine", corev1.HostPathDirectory)}
			s.VolumeMounts = []corev1.VolumeMount{{Name: "engine", MountPath: "/run/llmkube/serviceaccount/token"}}
		}, "where the agent mounts the serviceAccountToken"},
	} {
		It("rejects "+tc.desc, func() {
			spec := binarySpec()
			tc.mutate(&spec)
			err := k8sClient.Create(ctx, newMetalRuntime(tc.name, spec))
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring(tc.want))
		})
	}

	for _, tc := range []struct {
		desc   string
		name   string
		mutate func(*inferencev1alpha1.MetalRuntimeSpec)
		want   string
	}{
		{"a daemon with a serviceAccountToken", "daemon-token", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a", Path: "token"}
		}, "the agent starts no daemon"},
		{"a daemon without postStart", "daemon-no-poststart", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle.PostStart = nil
		}, "a daemon needs lifecycle.postStart"},
		{"a daemon without preStop", "daemon-no-prestop", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle.PreStop = nil
		}, "a daemon needs lifecycle.postStart"},
		{"a daemon without lifecycle", "daemon-no-lifecycle", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle = nil
		}, "a daemon needs lifecycle.postStart"},
		{"a daemon with an empty postStart", "daemon-poststart-empty", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle.PostStart = &corev1.LifecycleHandler{}
		}, "a lifecycle handler needs exactly one of exec, httpGet and sleep"},
		{"a daemon with an empty preStop", "daemon-prestop-empty", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Lifecycle.PreStop = &corev1.LifecycleHandler{}
		}, "a lifecycle handler needs exactly one of exec, httpGet and sleep"},
		{"a daemon with args", "daemon-args", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Args = []string{"serve"}
		}, "args are the argument template of binary"},
		{"a daemon with output", "daemon-output", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Output = &inferencev1alpha1.MetalRuntimeOutput{Stdout: inferencev1alpha1.MetalRuntimeStreamDiscard}
		}, "the agent starts no daemon"},
		{"a daemon without a port", "daemon-no-port", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Daemon.Port = 0
		}, "spec.daemon.port"},
		{"an apiPrefix that does not start with /", "daemon-prefix-relative", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Daemon.APIPrefix = "inference/v1"
		}, "spec.daemon.apiPrefix"},
		{"an apiPrefix ending in /", "daemon-prefix-slash", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Daemon.APIPrefix = "/inference/v1/"
		}, "spec.daemon.apiPrefix"},
		{"an apiPrefix of /..", "daemon-prefix-dotdot", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Daemon.APIPrefix = "/.."
		}, "apiPrefix cannot have . or .. segments"},
		{"an apiPrefix with a .. segment", "daemon-prefix-dotdot-mid", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Daemon.APIPrefix = "/v1/../x"
		}, "apiPrefix cannot have . or .. segments"},
		{"an apiPrefix with a . segment", "daemon-prefix-dot", func(s *inferencev1alpha1.MetalRuntimeSpec) {
			s.Daemon.APIPrefix = "/v1/./x"
		}, "apiPrefix cannot have . or .. segments"},
	} {
		It("rejects "+tc.desc, func() {
			spec := daemonSpec()
			tc.mutate(&spec)
			err := k8sClient.Create(ctx, newMetalRuntime(tc.name, spec))
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring(tc.want))
		})
	}

	for _, tc := range []struct {
		desc   string
		name   string
		mutate func(map[string]any)
		want   string
	}{
		{"an exec probe with an empty command list", "raw-probe-exec-none", func(s map[string]any) {
			s["readinessProbe"] = map[string]any{"exec": map[string]any{"command": []any{}}}
		}, "exec needs a command whose first element, the program, is not empty"},
		{"an exec hook with an empty command list", "raw-hook-exec-none", func(s map[string]any) {
			s["lifecycle"] = map[string]any{"postStart": map[string]any{"exec": map[string]any{"command": []any{}}}}
		}, "exec needs a command whose first element, the program, is not empty"},
		{"an httpGet probe with no port", "raw-probe-http-no-port", func(s map[string]any) {
			s["readinessProbe"] = map[string]any{"httpGet": map[string]any{"path": "/health"}}
		}, "spec.readinessProbe.httpGet.port: Required value"},
		{"a tcpSocket probe with no port", "raw-probe-tcp-no-port", func(s map[string]any) {
			s["startupProbe"] = map[string]any{"tcpSocket": map[string]any{}}
		}, "spec.startupProbe.tcpSocket.port: Required value"},
	} {
		It("rejects "+tc.desc, func() {
			spec := unstructuredBinarySpec()
			tc.mutate(spec)
			err := createUnstructuredMetalRuntime(tc.name, spec)
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring(tc.want))
		})
	}
})

// runtimesTheEnumAccepted is the spec.runtime enum the DNS-label pattern
// replaced, copied literally so a narrowed pattern fails here.
var runtimesTheEnumAccepted = []string{
	"llamacpp", "llamacpp-router", "personaplex", "vllm", "tgi", "sglang", "radiance", "generic",
	"mlx-server", "omlx", "vllm-swift", "ollama", "tensorfold", "dluth",
}

var _ = Describe("InferenceService spec.runtime naming a MetalRuntime", func() {
	ctx := context.Background()

	newRuntimeISvc := func(name, runtime string) *inferencev1alpha1.InferenceService {
		return &inferencev1alpha1.InferenceService{
			ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "default"},
			Spec:       inferencev1alpha1.InferenceServiceSpec{ModelRef: "runtime-pattern-model", Runtime: runtime},
		}
	}

	// An object stored under the enum is updated under the pattern, so an
	// update that leaves spec.runtime alone must still be admitted.
	for _, runtime := range runtimesTheEnumAccepted {
		It("keeps the runtime "+runtime+" valid on create and on update", func() {
			isvc := newRuntimeISvc("rt-"+runtime, runtime)
			if runtime == RuntimeRadiance {
				isvc.Spec.Image = "example.com/radiance:1"
			}
			Expect(k8sClient.Create(ctx, isvc)).To(Succeed())
			replicas := int32(2)
			isvc.Spec.Replicas = &replicas
			Expect(k8sClient.Update(ctx, isvc)).To(Succeed())

			stored := &inferencev1alpha1.InferenceService{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: isvc.Name, Namespace: "default"}, stored)).To(Succeed())
			Expect(stored.Spec.Runtime).To(Equal(runtime))
			Expect(k8sClient.Delete(ctx, isvc)).To(Succeed())
		})
	}

	for _, runtime := range inferencev1alpha1.BuiltInRuntimes {
		It("admits the built-in runtime "+runtime, func() {
			isvc := newRuntimeISvc("rt-"+runtime, runtime)
			if runtime == RuntimeRadiance {
				isvc.Spec.Image = "example.com/radiance:1"
			}
			Expect(k8sClient.Create(ctx, isvc)).To(Succeed())
			Expect(k8sClient.Delete(ctx, isvc)).To(Succeed())
		})
	}

	It("admits a serviceAccountName and rejects one that is not a DNS-1123 subdomain", func() {
		isvc := newRuntimeISvc("rt-sa", "strata")
		isvc.Spec.ServiceAccountName = "laya"
		Expect(k8sClient.Create(ctx, isvc)).To(Succeed())
		Expect(k8sClient.Delete(ctx, isvc)).To(Succeed())

		bad := newRuntimeISvc("rt-sa-bad", "strata")
		bad.Spec.ServiceAccountName = "Laya_SA"
		err := k8sClient.Create(ctx, bad)
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("spec.serviceAccountName"))
	})

	It("admits a runtime that names a MetalRuntime", func() {
		isvc := newRuntimeISvc("rt-strata", "strata")
		Expect(k8sClient.Create(ctx, isvc)).To(Succeed())
		Expect(k8sClient.Delete(ctx, isvc)).To(Succeed())
	})

	for _, tc := range []struct{ desc, name, runtime string }{
		{"an uppercase runtime", "rt-upper", "Strata"},
		{"a runtime with a dot", "rt-dot", "strata.v2"},
		{"a runtime over 63 characters", "rt-long", strings.Repeat("a", 64)},
	} {
		It("rejects "+tc.desc, func() {
			err := k8sClient.Create(ctx, newRuntimeISvc(tc.name, tc.runtime))
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("spec.runtime"))
		})
	}
})
