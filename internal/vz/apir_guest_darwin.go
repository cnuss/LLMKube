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
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"path"
	"sort"
	"strings"
)

// apirGuestDir is where the guest backend sits in the VM's root filesystem.
// libggml-virtgpu.so finds the libdrm beside it through its $ORIGIN runpath.
const apirGuestDir = "/.llmkube/gpu"

// guestInitramfsFiles are the guest backend's files for the VM's root
// filesystem.
func (p *APIRPayload) guestInitramfsFiles() ([]initramfsFile, error) {
	files := make([]initramfsFile, 0, len(p.guestFiles))
	for _, f := range p.guestFiles {
		contents, err := f.Bytes()
		if err != nil {
			return nil, err
		}
		files = append(files, initramfsFile{
			Name: strings.TrimPrefix(path.Join(apirGuestDir, f.name), "/"), Mode: 0o755, Contents: contents,
		})
	}
	return files, nil
}

// apirGuestEnv is the engine environment that has ggml load the guest
// backend and talk to the device's APIR capset.
func apirGuestEnv() []string {
	return []string{
		"GGML_BACKEND_PATH=" + path.Join(apirGuestDir, apirGuestBackendFileName),
		"GGML_REMOTING_USE_APIR_CAPSET=1",
	}
}

// initramfsFile is a regular file the agent adds to the VM's root
// filesystem; Name is relative to the root.
type initramfsFile struct {
	Name     string
	Mode     uint32
	Contents []byte
}

// initramfsFilesDigest identifies a set of added files, for the initramfs
// cache key.
func initramfsFilesDigest(files []initramfsFile) string {
	sorted := append([]initramfsFile{}, files...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Name < sorted[j].Name })
	sum := sha256.New()
	for _, f := range sorted {
		contents := sha256.Sum256(f.Contents)
		_, _ = fmt.Fprintf(sum, "%s %o %x\n", f.Name, f.Mode, contents)
	}
	return hex.EncodeToString(sum.Sum(nil))
}
