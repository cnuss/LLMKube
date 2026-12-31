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
	"reflect"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/util/intstr"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// TestResolveMetalRuntime_RealEngines: the MetalRuntimes of #2759 for
// Strata, colibri, SwiftLM and Magnitude validate, and each program they run
// resolves: the agent's own binary for the completion probe.
func TestResolveMetalRuntime_RealEngines(t *testing.T) {
	a, _, dir := metalRuntimeAgent(t)
	for _, tc := range []struct {
		name     string
		programs []string
	}{
		{"strata", []string{"strata", agentBinaryName}},
		{"colibri", []string{"coli"}},
		{"swiftlm", []string{"SwiftLM", agentBinaryName}},
		{"magnitude", []string{"magnitude", agentBinaryName}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rt, err := a.resolveMetalRuntime(realEngineMetalRuntime(t, tc.name))
			if err != nil {
				t.Fatalf("resolve: %v", err)
			}
			for _, program := range tc.programs {
				if !strings.HasPrefix(rt.ProgramPaths[program], dir) {
					t.Errorf("%s resolved to %q, want the fake $PATH %s", program, rt.ProgramPaths[program], dir)
				}
			}
			if rt.Probes.Readiness == nil || rt.Probes.Readiness.FailureThreshold == 0 {
				t.Errorf("readiness probe %+v, want the kubelet's field defaults applied", rt.Probes.Readiness)
			}
		})
	}
	magnitude, _ := a.resolveMetalRuntime(realEngineMetalRuntime(t, "magnitude"))
	if !magnitude.isDaemon() || magnitude.enginePort() != 10100 || magnitude.apiPrefix() != "/inference/v1" {
		t.Errorf("magnitude = daemon %v port %d prefix %q, want the daemon on 10100 under /inference/v1",
			magnitude.isDaemon(), magnitude.enginePort(), magnitude.apiPrefix())
	}
}

// TestRenderTemplate_RealEngines: each real engine's template renders with
// the service's values.
func TestRenderTemplate_RealEngines(t *testing.T) {
	values := templateValues{ModelPath: "/m/profile.json", Port: 8123, BindHost: "127.0.0.1", ContextSize: 4096,
		ServedModel: "qwen-moe", Name: "big-moe", Namespace: "home-lab", MemoryBytes: 7 << 30}
	for _, tc := range []struct {
		name string
		want []string
	}{
		{"strata", []string{"serve", "--profile", "/m/profile.json", "--host", "127.0.0.1", "--port", "8123",
			"--output", "jsonl"}},
		{"colibri", []string{"serve", "--model", "/m/profile.json", "--host", "127.0.0.1", "--port", "8123",
			"--model-id", "qwen-moe"}},
		{"swiftlm", []string{"--model", "/m/profile.json", "--host", "127.0.0.1", "--port", "8123",
			"--no-vision", "--stream-experts", "--prefill-size", "4096"}},
	} {
		got, err := renderTemplate(realEngineMetalRuntime(t, tc.name).Spec.Args, values)
		if err != nil || !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s args = %q, %v; want %q", tc.name, got, err, tc.want)
		}
	}
	postStart := realEngineMetalRuntime(t, "magnitude").Spec.Lifecycle.PostStart
	rendered, err := renderLifecycleHandler(postStart, values)
	if err != nil || !reflect.DeepEqual(rendered.Exec.Command, []string{"magnitude", "models", "load", "qwen-moe"}) {
		t.Errorf("magnitude postStart = %+v, %v; want the load of qwen-moe", rendered, err)
	}
	if postStart.Exec.Command[3] != "{servedModel}" {
		t.Error("rendering changed the MetalRuntime's own handler")
	}
}

// TestRenderTemplate_ModelPathAndModelDir: {modelPath} and {modelDir} expand
// on their own and inside longer elements; an unknown placeholder is left
// alone.
func TestRenderTemplate_ModelPathAndModelDir(t *testing.T) {
	values := templateValues{ModelPath: "/store/m/key/model.safetensors", ModelDir: "/store/m/key"}
	got, err := renderTemplate([]string{"--model", "{modelPath}", "--root={modelDir}", "{modelDir}/tokenizer",
		"{modelFolder}"}, values)
	want := []string{"--model", "/store/m/key/model.safetensors", "--root=/store/m/key", "/store/m/key/tokenizer",
		"{modelFolder}"}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("rendered = %q, %v; want %q", got, err, want)
	}
	if err := checkPlaceholders("spec.args", []string{"{modelDir}"}, argsPlaceholderNames); err != nil {
		t.Errorf("spec.args refuses {modelDir}: %v", err)
	}
	if err := checkPlaceholders("spec.args", []string{"{modelFolder}"}, argsPlaceholderNames); err == nil {
		t.Error("spec.args takes the unknown placeholder {modelFolder}")
	}
}

func TestRenderTemplate_RefusesMissingValues(t *testing.T) {
	if _, err := renderTemplate([]string{"--ctx", "{contextSize}"}, templateValues{}); err == nil ||
		!strings.Contains(err.Error(), "spec.contextSize") {
		t.Errorf("{contextSize} with no context size: %v", err)
	}
	if _, err := renderTemplate([]string{"--mem-limit", "{memoryMiB}"}, templateValues{}); err == nil ||
		!strings.Contains(err.Error(), "charged it nothing") {
		t.Errorf("{memoryMiB} with no charge: %v", err)
	}
	got, err := renderTemplate([]string{`{"json": 1}`, "{unknown}"}, templateValues{})
	if err != nil || !reflect.DeepEqual(got, []string{`{"json": 1}`, "{unknown}"}) {
		t.Errorf("literal braces = %q, %v; want them left alone", got, err)
	}
}

func TestValidateMetalRuntimeSpec_Errors(t *testing.T) {
	base := func() inferencev1alpha1.MetalRuntimeSpec { return testMetalRuntime("x", "fake-engine").Spec }
	daemon := func() inferencev1alpha1.MetalRuntimeSpec {
		return testDaemonMetalRuntime("d", 10100, "/v1").Spec
	}
	for _, tc := range []struct {
		name string
		spec inferencev1alpha1.MetalRuntimeSpec
		want string
	}{
		{"an unknown args placeholder", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.Args = []string{"--model", "{modelFile}"}
			return s
		}(), "unknown placeholder {modelFile}"},
		{"an env name", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.Env = []corev1.EnvVar{{Name: "BAD-NAME", Value: "1"}}
			return s
		}(), "spec.env[0] name"},
		{"an env valueFrom", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.Env = []corev1.EnvVar{{Name: "POD_NAME", ValueFrom: &corev1.EnvVarSource{
				FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.name"}}}}
			return s
		}(), "sets valueFrom"},
		{"an env name listed twice", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.Env = []corev1.EnvVar{{Name: "STRATA_LOG", Value: "info"}, {Name: "STRATA_LOG", Value: "debug"}}
			return s
		}(), "spec.env lists STRATA_LOG twice"},
		{"an unknown stream destination", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.Output = &inferencev1alpha1.MetalRuntimeOutput{Stderr: "Journal"}
			return s
		}(), "spec.output.stderr"},
		{"a daemon with output", func() inferencev1alpha1.MetalRuntimeSpec {
			s := daemon()
			s.Output = &inferencev1alpha1.MetalRuntimeOutput{Stdout: inferencev1alpha1.MetalRuntimeStreamDiscard}
			return s
		}(), "the agent starts no daemon"},
		{"no memory", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.Memory = inferencev1alpha1.MetalRuntimeMemory{}
			return s
		}(), "sets neither"},
		{"a zero resident charge", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			zero := resource.MustParse("0")
			s.Memory = inferencev1alpha1.MetalRuntimeMemory{ResidentBytes: &zero}
			return s
		}(), "is not positive"},
		{"a grpc probe", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.LivenessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{GRPC: &corev1.GRPCAction{Port: 1}}}
			return s
		}(), "grpc"},
		{"a tcpSocket lifecycle handler", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.Lifecycle = &corev1.Lifecycle{
				PreStop: &corev1.LifecycleHandler{TCPSocket: &corev1.TCPSocketAction{Port: enginePortName}},
			}
			return s
		}(), "deprecated"},
		{"an httpGet probe on a numbered port", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.ReadinessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{
				Path: "/health", Port: intstr.FromInt32(8080)}}}
			return s
		}(), "readiness probe httpGet port 8080 must be engine"},
		{"a tcpSocket probe with no port", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.StartupProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{TCPSocket: &corev1.TCPSocketAction{}}}
			return s
		}(), "startup probe tcpSocket port 0 must be engine"},
		{"an httpGet hook on another port name", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.Lifecycle = &corev1.Lifecycle{PostStart: &corev1.LifecycleHandler{HTTPGet: &corev1.HTTPGetAction{
				Path: "/warm", Port: intstr.FromString("http")}}}
			return s
		}(), "lifecycle.postStart httpGet port http must be engine"},
		{"a probe with its own grace period", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			grace := int64(30)
			s.LivenessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{
				TCPSocket: &corev1.TCPSocketAction{Port: enginePortName}}, TerminationGracePeriodSeconds: &grace}
			return s
		}(), "sets terminationGracePeriodSeconds"},
		{"a stop signal", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			signal := corev1.SIGINT
			s.Lifecycle = &corev1.Lifecycle{StopSignal: &signal}
			return s
		}(), "lifecycle.stopSignal is not supported"},
		{"a negative sleep", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.Lifecycle = &corev1.Lifecycle{PreStop: &corev1.LifecycleHandler{Sleep: &corev1.SleepAction{Seconds: -1}}}
			return s
		}(), "sleep seconds -1 is negative"},
		{"a route that is not canonical", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.Routes = []inferencev1alpha1.MetalRuntimeRoute{{Method: "POST", Path: "/v1/../admin"}}
			return s
		}(), "spec.routes[0]"},
		{"a daemon without preStop", func() inferencev1alpha1.MetalRuntimeSpec {
			s := daemon()
			s.Lifecycle.PreStop = nil
			return s
		}(), "a daemon needs lifecycle.postStart"},
		{"an unknown executor", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.Executors = []string{"docker"}
			return s
		}(), `spec.executors[0] "docker"`},
		{"an executor listed twice", func() inferencev1alpha1.MetalRuntimeSpec {
			s := base()
			s.Executors = []string{"native", "native"}
			return s
		}(), `lists "native" twice`},
		{"binary and daemon", func() inferencev1alpha1.MetalRuntimeSpec {
			s := daemon()
			s.Binary = "fake-engine"
			return s
		}(), "at most one of spec.binary and spec.daemon"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := newResolvedMetalRuntime("x", tc.spec); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("validate = %v, want an error containing %q", err, tc.want)
			}
		})
	}
}

// TestResolveMetalRuntime_RefusesTheAgentAsItsBinary: the agent's own binary
// runs only as an exec probe.
func TestResolveMetalRuntime_RefusesTheAgentAsItsBinary(t *testing.T) {
	a, _, _ := metalRuntimeAgent(t)
	if _, err := a.resolveMetalRuntime(*testMetalRuntime("self", agentBinaryName, "stop-engines")); err == nil ||
		!strings.Contains(err.Error(), "the agent's own binary") {
		t.Fatalf("resolve = %v, want the agent's binary refused as spec.binary", err)
	}
}

func TestMetalRuntimeMemoryEstimate(t *testing.T) {
	resident := resource.MustParse("14Gi")
	got := metalRuntimeMemoryEstimate(inferencev1alpha1.MetalRuntimeMemory{ResidentBytes: &resident}, 0)
	if got.TotalBytes != 14<<30 {
		t.Errorf("residentBytes 14Gi charged %d", got.TotalBytes)
	}
	fraction := metalRuntimeMemoryEstimate(inferencev1alpha1.MetalRuntimeMemory{ModelFileFraction: "0.25"}, 100<<30)
	if want := uint64(25<<30) + engineOverheadBytes; fraction.TotalBytes != want {
		t.Errorf("modelFileFraction 0.25 of 100 GiB charged %d, want %d", fraction.TotalBytes, want)
	}
}

// TestResolvedMetalRuntimeDigest: the digest follows the spec and the
// resolved program paths.
func TestResolvedMetalRuntimeDigest(t *testing.T) {
	rt := resolvedMetalRuntime{Name: "strata", Spec: realEngineMetalRuntime(t, "strata").Spec,
		ProgramPaths: map[string]string{"strata": "/opt/homebrew/bin/strata"}}
	before := rt.digest()
	moved := rt
	moved.ProgramPaths = map[string]string{"strata": "/usr/local/bin/strata"}
	if moved.digest() == before {
		t.Error("a binary moving left the digest unchanged")
	}
	edited := rt
	edited.Spec = *rt.Spec.DeepCopy()
	edited.Spec.Args = append(edited.Spec.Args, "--no-expert-cache")
	if edited.digest() == before {
		t.Error("an args edit left the digest unchanged")
	}
	if rt.digest() != before {
		t.Error("the digest is not stable")
	}
}
