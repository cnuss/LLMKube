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
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"
)

// defaultImagePath is the PATH a program name is looked up on in an image
// whose config sets none, as container runtimes default it.
const defaultImagePath = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

// Argv is the command line the image runs with args, as a container runtime
// builds it: the config's Entrypoint followed by args, or by the config's Cmd
// when args is empty.
func (u *UnpackedImage) Argv(args []string) []string {
	argv := append([]string{}, u.Config.Entrypoint...)
	if len(args) > 0 {
		return append(argv, args...)
	}
	return append(argv, u.Config.Cmd...)
}

// ProgramPath is the host path of program, argv[0] of the image's command
// line, inside the root filesystem: an absolute program under RootFS, a
// relative one with a slash under the working directory, and a bare name
// looked up on the config's PATH. The program must be an executable regular
// file inside RootFS.
func (u *UnpackedImage) ProgramPath(program string) (string, error) {
	if program == "" {
		return "", errors.New("the image sets no Entrypoint or Cmd, and no arguments name a program")
	}
	var candidates []string
	switch {
	case path.IsAbs(program):
		candidates = []string{program}
	case strings.Contains(program, "/"):
		candidates = []string{path.Join(u.workingDir(), program)}
	default:
		for _, dir := range filepath.SplitList(u.imageEnvValue("PATH", defaultImagePath)) {
			if path.IsAbs(dir) {
				candidates = append(candidates, path.Join(dir, program))
			}
		}
	}
	root, err := os.OpenRoot(u.RootFS)
	if err != nil {
		return "", err
	}
	defer func() { _ = root.Close() }()
	for _, candidate := range candidates {
		relative, err := rootFSPath(candidate)
		if err != nil {
			continue
		}
		info, err := root.Stat(relative)
		if err != nil || !info.Mode().IsRegular() || info.Mode().Perm()&0o111 == 0 {
			continue
		}
		return filepath.Join(u.RootFS, filepath.FromSlash(relative)), nil
	}
	return "", fmt.Errorf("program %q is not an executable file in the image: %w", program, fs.ErrNotExist)
}

// WorkingDir is the host path of the config's WorkingDir inside the root
// filesystem, or "" when the config sets none.
func (u *UnpackedImage) WorkingDir() string {
	if u.Config.WorkingDir == "" {
		return ""
	}
	relative, err := rootFSPath(u.Config.WorkingDir)
	if err != nil {
		return ""
	}
	return filepath.Join(u.RootFS, filepath.FromSlash(relative))
}

// Env is the config's environment without PATH: PATH holds directories
// inside the image, which on the host name the host's own.
func (u *UnpackedImage) Env() []string {
	var env []string
	for _, entry := range u.Config.Env {
		if strings.HasPrefix(entry, "PATH=") {
			continue
		}
		env = append(env, entry)
	}
	return env
}

func (u *UnpackedImage) workingDir() string {
	if u.Config.WorkingDir == "" {
		return "/"
	}
	return path.Clean("/" + u.Config.WorkingDir)
}

func (u *UnpackedImage) imageEnvValue(key, fallback string) string {
	for _, entry := range u.Config.Env {
		if value, ok := strings.CutPrefix(entry, key+"="); ok {
			return value
		}
	}
	return fallback
}
