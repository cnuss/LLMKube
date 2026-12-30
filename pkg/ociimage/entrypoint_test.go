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

package ociimage

import (
	"bytes"
	"errors"
	"io/fs"
	"path/filepath"
	"slices"
	"testing"

	v1 "github.com/google/go-containerregistry/pkg/v1"
)

func unpackedTestImage(t *testing.T, config v1.Config, entries ...tarEntry) *UnpackedImage {
	t.Helper()
	rootFS := filepath.Join(t.TempDir(), rootFSDirName)
	if err := writeFilesystem(rootFS, bytes.NewReader(tarStream(t, entries...))); err != nil {
		t.Fatal(err)
	}
	return &UnpackedImage{RootFS: rootFS, Config: config}
}

func TestArgvIsTheEntrypointWithArgsOrCmd(t *testing.T) {
	image := &UnpackedImage{Config: v1.Config{
		Entrypoint: []string{"/usr/local/bin/engine", "serve"}, Cmd: []string{"--help"},
	}}
	if got, want := image.Argv(nil), []string{"/usr/local/bin/engine", "serve", "--help"}; !slices.Equal(got, want) {
		t.Fatalf("Argv(nil) = %v, want %v", got, want)
	}
	args := []string{"--port", "8080"}
	want := []string{"/usr/local/bin/engine", "serve", "--port", "8080"}
	if got := image.Argv(args); !slices.Equal(got, want) {
		t.Fatalf("Argv(args) = %v, want %v: args replace Cmd", got, want)
	}
	cmdOnly := &UnpackedImage{Config: v1.Config{Cmd: []string{"/bin/engine"}}}
	if got := cmdOnly.Argv(args); !slices.Equal(got, args) {
		t.Fatalf("Argv with no Entrypoint = %v, want the args %v", got, args)
	}
}

func TestProgramPathResolvesInsideTheRootFS(t *testing.T) {
	image := unpackedTestImage(t, v1.Config{Env: []string{"PATH=/opt/engine/bin:/usr/bin"}, WorkingDir: "/opt/engine"},
		regularFile("usr/local/bin/engine", 0o755, "engine"),
		regularFile("opt/engine/bin/serve", 0o755, "serve"),
		regularFile("opt/engine/run.sh", 0o755, "run"),
		regularFile("opt/engine/README", 0o644, "readme"),
		symlink("usr/bin/engine-link", "/usr/local/bin/engine"),
	)
	for program, want := range map[string]string{
		"/usr/local/bin/engine": "usr/local/bin/engine",
		"serve":                 "opt/engine/bin/serve",
		"./run.sh":              "opt/engine/run.sh",
		"engine-link":           "usr/bin/engine-link",
	} {
		got, err := image.ProgramPath(program)
		if err != nil {
			t.Fatalf("ProgramPath(%q): %v", program, err)
		}
		if want := filepath.Join(image.RootFS, want); got != want {
			t.Fatalf("ProgramPath(%q) = %s, want %s", program, got, want)
		}
	}
	for _, program := range []string{"/../../bin/sh", "../../../bin/sh", "README", "/opt/engine/README", "sh", ""} {
		got, err := image.ProgramPath(program)
		if err == nil {
			t.Fatalf("ProgramPath(%q) = %s, want an error: it is not an executable file in the image", program, got)
		}
		if program != "" && !errors.Is(err, fs.ErrNotExist) {
			t.Fatalf("ProgramPath(%q) error = %v, want fs.ErrNotExist", program, err)
		}
	}
}

func TestProgramPathLooksUpTheDefaultPath(t *testing.T) {
	image := unpackedTestImage(t, v1.Config{}, regularFile("usr/local/bin/engine", 0o755, "engine"))
	got, err := image.ProgramPath("engine")
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(image.RootFS, "usr/local/bin/engine"); got != want {
		t.Fatalf("ProgramPath = %s, want %s", got, want)
	}
}

func TestWorkingDirAndEnvMapTheConfig(t *testing.T) {
	image := &UnpackedImage{RootFS: "/state/images/sha256-abc/rootfs", Config: v1.Config{
		WorkingDir: "/opt/engine", Env: []string{"PATH=/opt/engine/bin", "ENGINE_THREADS=4"},
	}}
	if got, want := image.WorkingDir(), "/state/images/sha256-abc/rootfs/opt/engine"; got != want {
		t.Fatalf("WorkingDir = %s, want %s", got, want)
	}
	if got, want := image.Env(), []string{"ENGINE_THREADS=4"}; !slices.Equal(got, want) {
		t.Fatalf("Env = %v, want %v: PATH names directories inside the image", got, want)
	}
	if got := (&UnpackedImage{RootFS: image.RootFS}).WorkingDir(); got != "" {
		t.Fatalf("WorkingDir with none set = %q, want empty", got)
	}
}
