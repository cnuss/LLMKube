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
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// An upstream llama.cpp image reaches the Metal GPU through llama.cpp's API
// Remoting: its ggml-virtgpu backend in the guest, which the agent adds to
// the VM's root filesystem, and libggml-virtgpu-backend with libggml-metal
// on the host, which the device calls. The darwin/arm64 agent carries both,
// built by hack/build-llmkube-vm-guest.sh from one llama.cpp commit: the
// two ends share ggml's op numbering and tensor layout, so they work only
// as a pair.

// Host library file names: libggml-virtgpu-backend and libggml-metal find
// libggml-base through @loader_path, so the three keep these names in one
// directory.
const (
	apirBackendLibraryFileName = "libggml-virtgpu-backend.0.dylib"
	ggmlMetalLibraryFileName   = "libggml-metal.0.dylib"
	ggmlBaseLibraryFileName    = "libggml-base.0.dylib"
)

// apirHostLibraryDirPrefix prefixes the directory the host libraries are
// extracted to.
const apirHostLibraryDirPrefix = "llmkube-vm-apir-"

// Guest file names.
const (
	apirGuestBackendFileName = "libggml-virtgpu.so"
	apirGuestLibdrmFileName  = "libdrm.so.2"
)

// OCI image labels llama.cpp's image workflow sets.
const (
	ociImageSourceLabel   = "org.opencontainers.image.source"
	ociImageRevisionLabel = "org.opencontainers.image.revision"
	ociImageVersionLabel  = "org.opencontainers.image.version"
	llamaCppImageSource   = "https://github.com/ggml-org/llama.cpp"
)

// SharedMemoryWindowBytes is the Metal GPU device's host-visible window
// guest-mappable blobs live in, which llama.cpp's API Remoting maps every
// buffer into, the weights included. A 12 or 16 GiB window was longer than
// the PCI BAR VZ gave it on an M6 with macOS 27.3 (Linux:
// "vp_get_shm_region: bar shorter than cap offset+len", then
// -host_visible); 8 GiB works.
const SharedMemoryWindowBytes = 8 << 30

// llamaCppImageRepository is upstream's llama.cpp image repository.
const llamaCppImageRepository = "ghcr.io/ggml-org/llama.cpp"

// IsUpstreamLlamaCppImage reports whether an image is one of upstream's
// llama.cpp images, which reach the GPU through API Remoting: by its
// org.opencontainers.image.source label when its config is known, or by
// its repository before any VM on this host has resolved it.
func IsUpstreamLlamaCppImage(reference string, labels map[string]string, configKnown bool) bool {
	if configKnown {
		return strings.TrimSuffix(labels[ociImageSourceLabel], ".git") == llamaCppImageSource
	}
	repository, _, _ := strings.Cut(reference, "@")
	if slash := strings.LastIndex(repository, "/"); strings.LastIndex(repository, ":") > slash {
		repository = repository[:strings.LastIndex(repository, ":")]
	}
	return repository == llamaCppImageRepository
}

// LlamaCppBuild is the llama.cpp build a pair of API Remoting libraries
// comes from.
type LlamaCppBuild struct {
	// Version is the build's release name, as in b11854.
	Version string `json:"version"`
	// Revision is its commit.
	Revision string `json:"revision"`
}

// APIRPayload is the API Remoting pair the agent carries.
type APIRPayload struct {
	Build LlamaCppBuild
	// hostLibraries are named by their file names.
	hostLibraries []*EmbeddedFile
	// guestFiles are named by their file names under apirGuestDir.
	guestFiles []*EmbeddedFile
}

// NewAPIRPayload is the pair from its build record (JSON LlamaCppBuild) and
// its files.
func NewAPIRPayload(buildRecord []byte, hostLibraries, guestFiles []*EmbeddedFile) (*APIRPayload, error) {
	var build LlamaCppBuild
	if err := json.Unmarshal(buildRecord, &build); err != nil {
		return nil, fmt.Errorf("API Remoting build record: %w", err)
	}
	if build.Version == "" || build.Revision == "" {
		return nil, errors.New("API Remoting build record has no version or revision")
	}
	return &APIRPayload{Build: build, hostLibraries: hostLibraries, guestFiles: guestFiles}, nil
}

// HostLibraryDirName is the directory the host libraries are extracted to:
// the build's version and the libraries' digest, so two agent versions'
// libraries sit side by side.
func (p *APIRPayload) HostLibraryDirName() string {
	sum := sha256.New()
	for _, library := range p.hostLibraries {
		_, _ = fmt.Fprintf(sum, "%s %s\n", library.name, library.SHA256)
	}
	return apirHostLibraryDirPrefix + p.Build.Version + "-" + hex.EncodeToString(sum.Sum(nil))[:16]
}

// EnsureHostLibraries extracts the host libraries into their directory
// under dir, checking each one's sha256, and returns that directory.
func (p *APIRPayload) EnsureHostLibraries(dir string) (string, error) {
	libraryDir := filepath.Join(dir, p.HostLibraryDirName())
	for _, library := range p.hostLibraries {
		if err := library.ensureExtractedAt(libraryDir, library.name); err != nil {
			return "", err
		}
	}
	return libraryDir, nil
}

// RemoveStaleAPIRHostLibraries deletes host library directories in dir
// other than current's: a VM loads them once, when its guest asks.
func RemoveStaleAPIRHostLibraries(dir string, current *APIRPayload) []error {
	entries, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return []error{err}
	}
	keep := current.HostLibraryDirName()
	var errs []error
	for _, entry := range entries {
		if !entry.IsDir() || !strings.HasPrefix(entry.Name(), apirHostLibraryDirPrefix) || entry.Name() == keep {
			continue
		}
		if err := os.RemoveAll(filepath.Join(dir, entry.Name())); err != nil {
			errs = append(errs, err)
		}
	}
	return errs
}

// UsesAPIR reports whether the image's engine gets the guest backend. An
// upstream llama.cpp image (by its org.opencontainers.image.source label)
// does when its revision is the pair's; one at another revision is refused,
// since it would load a backend whose wire format differs. Any other image
// brings its own GPU backend, as the mtlv image does.
func (p *APIRPayload) UsesAPIR(reference string, labels map[string]string) (bool, error) {
	if !IsUpstreamLlamaCppImage(reference, labels, true) {
		return false, nil
	}
	revision := labels[ociImageRevisionLabel]
	if revision == p.Build.Revision {
		return true, nil
	}
	imageBuild := labels[ociImageVersionLabel]
	if imageBuild == "" {
		imageBuild = "an unlabeled build"
	}
	return false, fmt.Errorf("image %s is llama.cpp %s (revision %q), but this agent's Metal GPU path for "+
		"upstream llama.cpp images is llama.cpp %s (revision %s), and the two ends must come from one build: "+
		"use ghcr.io/ggml-org/llama.cpp:server-%s",
		reference, imageBuild, revision, p.Build.Version, p.Build.Revision, p.Build.Version)
}
