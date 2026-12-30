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

// Package ociimage pulls the entry of an OCI image for the host's platform
// and unpacks its filesystem into a directory on the host, so a host agent
// can run the image's entrypoint as a host process.
package ociimage

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/google/go-containerregistry/pkg/authn"
	"github.com/google/go-containerregistry/pkg/name"
	v1 "github.com/google/go-containerregistry/pkg/v1"
	"github.com/google/go-containerregistry/pkg/v1/mutate"
	"github.com/google/go-containerregistry/pkg/v1/remote"
)

// Store keeps the images a host has unpacked, under dir:
//
//	references/<sha256 of the reference>.json  the digest a reference resolved to
//	<algorithm>-<hex>/config.json               the image config
//	<algorithm>-<hex>/rootfs/                   the image's filesystem
type Store struct {
	dir           string
	platform      v1.Platform
	remoteOptions []remote.Option
}

// NewStore keeps images under dir and pulls the entries for the host's
// platform, with the credentials of authn.DefaultKeychain (anonymous when it
// has none for a registry). remoteOptions are added to every pull.
func NewStore(dir string, remoteOptions ...remote.Option) *Store {
	return &Store{
		dir:           dir,
		platform:      HostPlatform(),
		remoteOptions: append([]remote.Option{remote.WithAuthFromKeychain(authn.DefaultKeychain)}, remoteOptions...),
	}
}

// HostPlatform is the platform of the images this host runs: its GOOS and
// GOARCH, with the variant OCI gives that architecture by default.
func HostPlatform() v1.Platform {
	platform := v1.Platform{OS: runtime.GOOS, Architecture: runtime.GOARCH}
	if runtime.GOARCH == "arm64" {
		platform.Variant = "v8"
	}
	return platform
}

// PlatformNotAvailableError is a reference with no image for the host's
// platform.
type PlatformNotAvailableError struct {
	Reference string
	Platform  v1.Platform
	// Available are the platforms the reference has images for.
	Available []v1.Platform
}

func (e *PlatformNotAvailableError) Error() string {
	available := make([]string, 0, len(e.Available))
	for _, p := range e.Available {
		available = append(available, platformString(p))
	}
	if len(available) == 0 {
		return fmt.Sprintf("image %s has no %s entry", e.Reference, platformString(e.Platform))
	}
	return fmt.Sprintf("image %s has no %s entry; it has %s", e.Reference, platformString(e.Platform),
		strings.Join(available, ", "))
}

func platformString(p v1.Platform) string {
	s := p.OS + "/" + p.Architecture
	if p.Variant != "" {
		s += "/" + p.Variant
	}
	return s
}

// UnpackedImage is an image's filesystem on the host and its config.
type UnpackedImage struct {
	// Digest is the digest of the image manifest.
	Digest v1.Hash
	// RootFS is the directory the image's filesystem is unpacked into.
	RootFS string
	Config v1.Config
}

// referenceRecord is the digest a reference resolved to.
type referenceRecord struct {
	Reference string `json:"reference"`
	Digest    string `json:"digest"`
}

// Recorded returns the manifest digest reference resolved to on this host,
// if it is recorded.
func (s *Store) Recorded(reference string) (v1.Hash, bool) {
	raw, err := os.ReadFile(s.referenceRecordPath(reference))
	if err != nil {
		return v1.Hash{}, false
	}
	var record referenceRecord
	if err := json.Unmarshal(raw, &record); err != nil || record.Reference != reference {
		return v1.Hash{}, false
	}
	digest, err := v1.NewHash(record.Digest)
	if err != nil {
		return v1.Hash{}, false
	}
	return digest, true
}

// Resolve returns the digest of reference's image manifest for the host's
// platform. A reference resolves once: the digest is recorded, and later
// calls return the recorded digest without reaching the registry, so a tag
// stays on the image it first named on this host. A reference with no image
// for the host's platform is a *PlatformNotAvailableError.
func (s *Store) Resolve(ctx context.Context, reference string) (v1.Hash, error) {
	if digest, ok := s.Recorded(reference); ok {
		return digest, nil
	}
	ref, err := name.ParseReference(reference)
	if err != nil {
		return v1.Hash{}, fmt.Errorf("image reference %q: %w", reference, err)
	}
	descriptor, err := remote.Get(ref, s.pullOptions(ctx)...)
	if err != nil {
		return v1.Hash{}, fmt.Errorf("pull %s: %w", reference, err)
	}
	var digest v1.Hash
	switch {
	case descriptor.MediaType.IsIndex():
		index, err := descriptor.ImageIndex()
		if err != nil {
			return v1.Hash{}, fmt.Errorf("pull %s: %w", reference, err)
		}
		manifest, err := index.IndexManifest()
		if err != nil {
			return v1.Hash{}, fmt.Errorf("pull %s: %w", reference, err)
		}
		entry, err := selectPlatformEntry(reference, manifest.Manifests, s.platform)
		if err != nil {
			return v1.Hash{}, err
		}
		digest = entry.Digest
	case descriptor.MediaType.IsImage():
		img, err := descriptor.Image()
		if err != nil {
			return v1.Hash{}, fmt.Errorf("pull %s: %w", reference, err)
		}
		configFile, err := img.ConfigFile()
		if err != nil {
			return v1.Hash{}, fmt.Errorf("image %s config: %w", reference, err)
		}
		if err := s.checkConfigPlatform(reference, configFile); err != nil {
			return v1.Hash{}, err
		}
		digest = descriptor.Digest
	default:
		return v1.Hash{}, fmt.Errorf("image %s has media type %s, which is neither an image nor an index",
			reference, descriptor.MediaType)
	}
	if err := s.recordReference(reference, digest); err != nil {
		return v1.Hash{}, fmt.Errorf("record the digest of %s: %w", reference, err)
	}
	return digest, nil
}

// selectPlatformEntry is the index entry for platform: the first whose OS
// and architecture are platform's and whose variant is platform's, else the
// first whose OS and architecture are platform's and that names no variant.
func selectPlatformEntry(reference string, entries []v1.Descriptor, platform v1.Platform) (v1.Descriptor, error) {
	var unvariantEntry *v1.Descriptor
	var available []v1.Platform
	for i := range entries {
		entry := entries[i]
		if entry.Platform == nil || !entry.MediaType.IsImage() {
			continue
		}
		available = append(available, *entry.Platform)
		if entry.Platform.OS != platform.OS || entry.Platform.Architecture != platform.Architecture {
			continue
		}
		if entry.Platform.Variant == platform.Variant {
			return entry, nil
		}
		if entry.Platform.Variant == "" && unvariantEntry == nil {
			unvariantEntry = &entries[i]
		}
	}
	if unvariantEntry != nil {
		return *unvariantEntry, nil
	}
	return v1.Descriptor{}, &PlatformNotAvailableError{Reference: reference, Platform: platform, Available: available}
}

// checkConfigPlatform refuses an image whose config names another OS or
// architecture than the host's.
func (s *Store) checkConfigPlatform(reference string, configFile *v1.ConfigFile) error {
	if configFile.OS == s.platform.OS && configFile.Architecture == s.platform.Architecture {
		return nil
	}
	return &PlatformNotAvailableError{
		Reference: reference,
		Platform:  s.platform,
		Available: []v1.Platform{{OS: configFile.OS, Architecture: configFile.Architecture, Variant: configFile.Variant}},
	}
}

// Unpack returns the image of reference's repository whose manifest digest is
// digest, pulling and unpacking it first when this host has not. The unpack
// is atomic: an image directory under the store is complete or absent.
func (s *Store) Unpack(ctx context.Context, reference string, digest v1.Hash) (*UnpackedImage, error) {
	imageDir := s.imageDir(digest)
	if unpacked, err := readUnpackedImage(imageDir, digest); err == nil {
		return unpacked, nil
	}
	ref, err := name.ParseReference(reference)
	if err != nil {
		return nil, fmt.Errorf("image reference %q: %w", reference, err)
	}
	img, err := remote.Image(ref.Context().Digest(digest.String()), s.pullOptions(ctx)...)
	if err != nil {
		return nil, fmt.Errorf("pull %s@%s: %w", ref.Context().Name(), digest, err)
	}
	configFile, err := img.ConfigFile()
	if err != nil {
		return nil, fmt.Errorf("image %s config: %w", reference, err)
	}
	if err := s.checkConfigPlatform(reference, configFile); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(s.dir, 0o700); err != nil {
		return nil, err
	}
	unpackDir, err := os.MkdirTemp(s.dir, unpackDirPrefix)
	if err != nil {
		return nil, err
	}
	defer func() { _ = os.RemoveAll(unpackDir) }()
	if err := unpackFilesystem(filepath.Join(unpackDir, rootFSDirName), img); err != nil {
		return nil, fmt.Errorf("unpack %s: %w", reference, err)
	}
	rawConfig, err := json.Marshal(configFile.Config)
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(unpackDir, configFileName), rawConfig, 0o600); err != nil {
		return nil, err
	}
	if err := os.Rename(unpackDir, imageDir); err != nil {
		// Another start unpacked the same digest first.
		if unpacked, readErr := readUnpackedImage(imageDir, digest); readErr == nil {
			return unpacked, nil
		}
		return nil, err
	}
	return readUnpackedImage(imageDir, digest)
}

// RemoveUnused deletes every unpacked image whose manifest digest is not in
// inUse, the reference records that resolve to one, and unpacks an earlier
// process left unfinished. It must not run alongside Unpack.
func (s *Store) RemoveUnused(inUse map[string]bool) []error {
	entries, err := os.ReadDir(s.dir)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return []error{err}
	}
	var errs []error
	removed := map[string]bool{}
	for _, entry := range entries {
		entryName := entry.Name()
		if !entry.IsDir() || entryName == referencesDirName {
			continue
		}
		if strings.HasPrefix(entryName, unpackDirPrefix) {
			if err := os.RemoveAll(filepath.Join(s.dir, entryName)); err != nil {
				errs = append(errs, err)
			}
			continue
		}
		algorithm, encoded, found := strings.Cut(entryName, "-")
		if !found {
			continue
		}
		digest := algorithm + ":" + encoded
		if inUse[digest] {
			continue
		}
		if err := os.RemoveAll(filepath.Join(s.dir, entryName)); err != nil {
			errs = append(errs, err)
			continue
		}
		removed[digest] = true
	}
	return append(errs, s.removeReferenceRecords(removed)...)
}

// removeReferenceRecords deletes the reference records that resolve to a
// digest in digests.
func (s *Store) removeReferenceRecords(digests map[string]bool) []error {
	if len(digests) == 0 {
		return nil
	}
	recordsDir := filepath.Join(s.dir, referencesDirName)
	entries, err := os.ReadDir(recordsDir)
	if err != nil {
		return nil
	}
	var errs []error
	for _, entry := range entries {
		recordPath := filepath.Join(recordsDir, entry.Name())
		raw, err := os.ReadFile(recordPath)
		if err != nil {
			continue
		}
		var record referenceRecord
		if json.Unmarshal(raw, &record) != nil || !digests[record.Digest] {
			continue
		}
		if err := os.Remove(recordPath); err != nil {
			errs = append(errs, err)
		}
	}
	return errs
}

const (
	referencesDirName = "references"
	rootFSDirName     = "rootfs"
	configFileName    = "config.json"
	unpackDirPrefix   = ".unpack-"
)

func (s *Store) pullOptions(ctx context.Context) []remote.Option {
	return append([]remote.Option{remote.WithContext(ctx)}, s.remoteOptions...)
}

func (s *Store) imageDir(digest v1.Hash) string {
	return filepath.Join(s.dir, digest.Algorithm+"-"+digest.Hex)
}

func (s *Store) referenceRecordPath(reference string) string {
	sum := sha256.Sum256([]byte(reference))
	return filepath.Join(s.dir, referencesDirName, hex.EncodeToString(sum[:])+".json")
}

func (s *Store) recordReference(reference string, digest v1.Hash) error {
	recordPath := s.referenceRecordPath(reference)
	if err := os.MkdirAll(filepath.Dir(recordPath), 0o700); err != nil {
		return err
	}
	raw, err := json.Marshal(referenceRecord{Reference: reference, Digest: digest.String()})
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(recordPath), ".record-*")
	if err != nil {
		return err
	}
	defer func() { _ = os.Remove(tmp.Name()) }()
	if _, err := tmp.Write(raw); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), recordPath)
}

func readUnpackedImage(imageDir string, digest v1.Hash) (*UnpackedImage, error) {
	raw, err := os.ReadFile(filepath.Join(imageDir, configFileName))
	if err != nil {
		return nil, err
	}
	var config v1.Config
	if err := json.Unmarshal(raw, &config); err != nil {
		return nil, fmt.Errorf("unpacked image %s config: %w", digest, err)
	}
	return &UnpackedImage{Digest: digest, RootFS: filepath.Join(imageDir, rootFSDirName), Config: config}, nil
}

// unpackFilesystem writes img's flattened filesystem, its layers applied in
// order with their whiteouts, into rootFS.
func unpackFilesystem(rootFS string, img v1.Image) error {
	flattened := mutate.Extract(img)
	defer func() { _ = flattened.Close() }()
	return writeFilesystem(rootFS, flattened)
}
