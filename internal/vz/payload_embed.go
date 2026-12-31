//go:build llmkube_vm_embed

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
	"embed"
	"io/fs"
	"path"
	"strings"
)

var (
	//go:embed payload/llmkube-vm-kernel.gz
	guestKernelGzip []byte
	//go:embed payload/llmkube-vm-init.gz
	guestInitGzip []byte
	//go:embed payload/apir
	apirPayloadFiles embed.FS
)

// GuestKernel is the guest kernel this agent carries.
func GuestKernel() (*EmbeddedFile, error) {
	return NewEmbeddedFile(guestKernelName, 0o400, guestKernelGzip)
}

// EmbeddedAPIRPayload is the API Remoting pair this agent carries.
func EmbeddedAPIRPayload() (*APIRPayload, error) {
	buildRecord, err := apirPayloadFiles.ReadFile("payload/apir/llama-cpp-build.json")
	if err != nil {
		return nil, err
	}
	hostLibraries, err := embeddedFilesIn("payload/apir/host", 0o500)
	if err != nil {
		return nil, err
	}
	guestFiles, err := embeddedFilesIn("payload/apir/guest", 0o755)
	if err != nil {
		return nil, err
	}
	return NewAPIRPayload(buildRecord, hostLibraries, guestFiles)
}

// embeddedFilesIn is every NAME.gz in dir as NAME.
func embeddedFilesIn(dir string, mode fs.FileMode) ([]*EmbeddedFile, error) {
	entries, err := apirPayloadFiles.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var files []*EmbeddedFile
	for _, entry := range entries {
		name, isGzip := strings.CutSuffix(entry.Name(), ".gz")
		if !isGzip {
			continue
		}
		gzipped, err := apirPayloadFiles.ReadFile(path.Join(dir, entry.Name()))
		if err != nil {
			return nil, err
		}
		f, err := NewEmbeddedFile(name, mode, gzipped)
		if err != nil {
			return nil, err
		}
		files = append(files, f)
	}
	return files, nil
}
