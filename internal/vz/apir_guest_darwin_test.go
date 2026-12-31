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

package vz

import (
	"slices"
	"testing"

	v1 "github.com/google/go-containerregistry/pkg/v1"

	"github.com/defilantech/llmkube/internal/vz/guestrun"
)

func TestEngineGuestAdditions(t *testing.T) {
	p := testAPIRPayload(t, "metal")
	upstream := v1.Config{Labels: map[string]string{
		ociImageSourceLabel: llamaCppImageSource, ociImageRevisionLabel: testLlamaCppRevision,
	}}
	init := []byte("init")

	additions, err := engineGuestAdditions(init, "ghcr.io/ggml-org/llama.cpp:server-b11854", p, upstream)
	if err != nil {
		t.Fatal(err)
	}
	files := map[string]initramfsFile{}
	for _, f := range additions.Files {
		files[f.Name] = f
	}
	if f := files[guestrun.InitPath[1:]]; string(f.Contents) != "init" || f.Mode != 0o755 {
		t.Errorf("guest init = %+v", f)
	}
	for name, want := range map[string]string{
		".llmkube/gpu/libggml-virtgpu.so": "guest backend", ".llmkube/gpu/libdrm.so.2": "libdrm",
	} {
		if f := files[name]; string(f.Contents) != want || f.Mode != 0o755 {
			t.Errorf("%s = %+v, want %q", name, f, want)
		}
	}
	wantEnv := []string{"GGML_BACKEND_PATH=/.llmkube/gpu/libggml-virtgpu.so", "GGML_REMOTING_USE_APIR_CAPSET=1"}
	if !slices.Equal(additions.Env, wantEnv) || !additions.UsesAPIR {
		t.Errorf("env = %q (UsesAPIR %t), want %q", additions.Env, additions.UsesAPIR, wantEnv)
	}

	if additions, err := engineGuestAdditions(init, "r", p, v1.Config{}); err != nil || len(additions.Files) != 1 ||
		additions.Env != nil {
		t.Errorf("an image that brings its own GPU backend: additions = %+v, %v; want the guest init only",
			additions, err)
	}
	if additions, err := engineGuestAdditions(init, "r", nil, upstream); err != nil || len(additions.Files) != 1 {
		t.Errorf("no Metal GPU: additions = %+v, %v; want the guest init only", additions, err)
	}
	mismatched := v1.Config{Labels: map[string]string{
		ociImageSourceLabel: llamaCppImageSource, ociImageRevisionLabel: "0123",
	}}
	if _, err := engineGuestAdditions(init, "r", p, mismatched); err == nil {
		t.Error("an upstream image at another revision was not refused")
	}
}

func TestEngineEnvServiceOverridesTheGuestBackend(t *testing.T) {
	env := engineEnv([]string{"PATH=/bin", "LLAMA_ARG_HOST=0.0.0.0"},
		append(apirGuestEnv(), "GGML_REMOTING_USE_APIR_CAPSET=0"))
	want := []string{"PATH=/bin", "LLAMA_ARG_HOST=0.0.0.0", "GGML_BACKEND_PATH=/.llmkube/gpu/libggml-virtgpu.so",
		"GGML_REMOTING_USE_APIR_CAPSET=0"}
	if !slices.Equal(env, want) {
		t.Errorf("env = %q, want %q", env, want)
	}
}

func TestGuestMemoryAddsTheRootFilesystem(t *testing.T) {
	if got := guestMemoryMiB(3072, 818500*1024); got != 3072+800 {
		t.Errorf("guest memory = %d MiB, want the engine's 3072 plus the 800 MiB initramfs", got)
	}
	if got := guestMemoryMiB(3072, 1); got != 3073 {
		t.Errorf("guest memory = %d MiB, want a partial MiB rounded up", got)
	}
}
