//go:build darwin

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
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"

	"github.com/google/go-containerregistry/pkg/authn"
	"github.com/google/go-containerregistry/pkg/name"
	v1 "github.com/google/go-containerregistry/pkg/v1"
	"github.com/google/go-containerregistry/pkg/v1/layout"
	"github.com/google/go-containerregistry/pkg/v1/remote"
)

// guestPlatform is the only platform a VM runs: Apple silicon guests are
// linux/arm64.
var guestPlatform = v1.Platform{OS: "linux", Architecture: "arm64"}

// engineImage is what a VM boots: its initramfs and the config its engine
// command line comes from.
type engineImage struct {
	Digest v1.Hash
	Config v1.Config
	// Additions is what the agent added to the image.
	Additions guestAdditions
	// Initramfs is the cached initramfs path.
	Initramfs string
}

// guestAdditions is what the agent adds to an engine image: files in its
// root filesystem and entries in its environment, under the service's.
type guestAdditions struct {
	Files []initramfsFile
	Env   []string
	// UsesAPIR is set when the engine gets the API Remoting guest backend.
	UsesAPIR bool
}

// guestAdditionsForImage is the additions for an image with config; an
// error refuses the image.
type guestAdditionsForImage func(config v1.Config) (guestAdditions, error)

// engineGuestAdditions is the guest init, plus the API Remoting guest
// backend and its environment when apirPayload is set (the VM has the Metal
// GPU) and the image is an upstream llama.cpp image at the payload's
// revision.
func engineGuestAdditions(guestInit []byte, reference string, apirPayload *APIRPayload,
	config v1.Config) (guestAdditions, error) {
	additions := guestAdditions{Files: []initramfsFile{guestInitFile(guestInit)}}
	if apirPayload == nil {
		return additions, nil
	}
	usesAPIR, err := apirPayload.UsesAPIR(reference, config.Labels)
	if err != nil || !usesAPIR {
		return additions, err
	}
	guestFiles, err := apirPayload.guestInitramfsFiles()
	if err != nil {
		return additions, err
	}
	additions.Files = append(additions.Files, guestFiles...)
	additions.Env = apirGuestEnv()
	additions.UsesAPIR = true
	return additions, nil
}

// resolveEngineImage pulls reference for linux/arm64 (or reads it from
// ociLayout, when set) and returns its cached initramfs with additionsFor's
// additions. When the registry cannot be reached, the image last resolved
// for reference is used if its initramfs is still cached.
func resolveEngineImage(ctx context.Context, imageStore, reference, ociLayout string,
	additionsFor guestAdditionsForImage) (*engineImage, error) {
	img, err := fetchEngineImage(ctx, reference, ociLayout)
	if err != nil {
		cached, cacheErr := cachedEngineImage(imageStore, reference, additionsFor)
		if cacheErr != nil {
			if errors.As(cacheErr, new(imageRefusedError)) {
				return nil, cacheErr
			}
			return nil, err
		}
		return cached, nil
	}
	digest, err := img.Digest()
	if err != nil {
		return nil, fmt.Errorf("image digest: %w", err)
	}
	configFile, err := img.ConfigFile()
	if err != nil {
		return nil, fmt.Errorf("image config: %w", err)
	}
	if configFile.OS != "" &&
		(configFile.OS != guestPlatform.OS || configFile.Architecture != guestPlatform.Architecture) {
		return nil, fmt.Errorf("image %s is %s/%s; a VM runs %s/%s", reference,
			configFile.OS, configFile.Architecture, guestPlatform.OS, guestPlatform.Architecture)
	}
	additions, err := additionsFor(configFile.Config)
	if err != nil {
		return nil, imageRefusedError{err}
	}
	initramfs, err := ensureInitramfs(imageStore, img, additions.Files)
	if err != nil {
		return nil, fmt.Errorf("build initramfs for %s: %w", reference, err)
	}
	initramfsInfo, err := os.Stat(initramfs)
	if err != nil {
		return nil, err
	}
	if err := RecordResolvedImage(imageStore, reference, ResolvedImage{
		Digest: digest.String(), Config: configFile.Config, InitramfsBytes: initramfsInfo.Size(),
		Initramfs: initramfs,
	}); err != nil {
		return nil, err
	}
	return &engineImage{Digest: digest, Config: configFile.Config, Additions: additions, Initramfs: initramfs}, nil
}

// imageRefusedError is an image the VM will not run.
type imageRefusedError struct{ err error }

func (e imageRefusedError) Error() string { return e.err.Error() }
func (e imageRefusedError) Unwrap() error { return e.err }

func fetchEngineImage(ctx context.Context, reference, ociLayout string) (v1.Image, error) {
	if ociLayout != "" {
		return imageFromLayout(ociLayout)
	}
	ref, err := name.ParseReference(reference)
	if err != nil {
		return nil, fmt.Errorf("image reference %q: %w", reference, err)
	}
	img, err := remote.Image(ref, remote.WithContext(ctx), remote.WithPlatform(guestPlatform),
		remote.WithAuthFromKeychain(authn.DefaultKeychain))
	if err != nil {
		return nil, fmt.Errorf("pull %s: %w", reference, err)
	}
	return img, nil
}

// imageFromLayout is the linux/arm64 image in the OCI layout at dir.
func imageFromLayout(dir string) (v1.Image, error) {
	index, err := layout.ImageIndexFromPath(dir)
	if err != nil {
		return nil, fmt.Errorf("OCI layout %s: %w", dir, err)
	}
	manifest, err := index.IndexManifest()
	if err != nil {
		return nil, fmt.Errorf("OCI layout %s: %w", dir, err)
	}
	for _, descriptor := range manifest.Manifests {
		if descriptor.MediaType.IsIndex() {
			child, err := index.ImageIndex(descriptor.Digest)
			if err != nil {
				return nil, err
			}
			childManifest, err := child.IndexManifest()
			if err != nil {
				return nil, err
			}
			for _, platformDescriptor := range childManifest.Manifests {
				if platformDescriptor.Platform != nil && platformDescriptor.Platform.Satisfies(guestPlatform) {
					return child.Image(platformDescriptor.Digest)
				}
			}
			continue
		}
		if descriptor.MediaType.IsImage() && (descriptor.Platform == nil || descriptor.Platform.Satisfies(guestPlatform)) {
			return index.Image(descriptor.Digest)
		}
	}
	return nil, fmt.Errorf("OCI layout %s has no %s/%s image", dir, guestPlatform.OS, guestPlatform.Architecture)
}

func cachedEngineImage(imageStore, reference string, additionsFor guestAdditionsForImage) (*engineImage, error) {
	raw, err := os.ReadFile(resolvedImageRecordPath(imageStore, reference))
	if err != nil {
		return nil, err
	}
	var record ResolvedImage
	if err := json.Unmarshal(raw, &record); err != nil {
		return nil, err
	}
	digest, err := v1.NewHash(record.Digest)
	if err != nil {
		return nil, err
	}
	additions, err := additionsFor(record.Config)
	if err != nil {
		return nil, imageRefusedError{err}
	}
	initramfs := initramfsPath(imageStore, digest, initramfsFilesDigest(additions.Files))
	if _, err := os.Stat(initramfs); err != nil {
		return nil, err
	}
	if record.Initramfs != initramfs {
		record.Initramfs = initramfs
		if err := RecordResolvedImage(imageStore, reference, record); err != nil {
			return nil, err
		}
	}
	return &engineImage{Digest: digest, Config: record.Config, Additions: additions, Initramfs: initramfs}, nil
}
