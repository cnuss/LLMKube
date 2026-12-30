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
	"archive/tar"
	"bytes"
	"context"
	"errors"
	"io"
	"log"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-containerregistry/pkg/name"
	"github.com/google/go-containerregistry/pkg/registry"
	v1 "github.com/google/go-containerregistry/pkg/v1"
	"github.com/google/go-containerregistry/pkg/v1/empty"
	"github.com/google/go-containerregistry/pkg/v1/mutate"
	"github.com/google/go-containerregistry/pkg/v1/remote"
	"github.com/google/go-containerregistry/pkg/v1/tarball"
)

// tarEntry is one entry of a test layer.
type tarEntry struct {
	header   tar.Header
	contents string
}

func regularFile(entryName string, mode int64, contents string) tarEntry {
	return tarEntry{header: tar.Header{Typeflag: tar.TypeReg, Name: entryName, Mode: mode,
		Size: int64(len(contents))}, contents: contents}
}

func directory(entryName string, mode int64) tarEntry {
	return tarEntry{header: tar.Header{Typeflag: tar.TypeDir, Name: entryName, Mode: mode}}
}

func symlink(entryName, target string) tarEntry {
	return tarEntry{header: tar.Header{Typeflag: tar.TypeSymlink, Name: entryName, Linkname: target, Mode: 0o777}}
}

func tarStream(t *testing.T, entries ...tarEntry) []byte {
	t.Helper()
	var buf bytes.Buffer
	writer := tar.NewWriter(&buf)
	for _, entry := range entries {
		header := entry.header
		if err := writer.WriteHeader(&header); err != nil {
			t.Fatalf("write header %s: %v", header.Name, err)
		}
		if _, err := writer.Write([]byte(entry.contents)); err != nil {
			t.Fatalf("write %s: %v", header.Name, err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func testLayer(t *testing.T, entries ...tarEntry) v1.Layer {
	t.Helper()
	raw := tarStream(t, entries...)
	layer, err := tarball.LayerFromOpener(func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(raw)), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return layer
}

// testImage is an image for platform with layers, applied in order.
func testImage(t *testing.T, platform v1.Platform, config v1.Config, layers ...v1.Layer) v1.Image {
	t.Helper()
	img, err := mutate.AppendLayers(empty.Image, layers...)
	if err != nil {
		t.Fatal(err)
	}
	configFile, err := img.ConfigFile()
	if err != nil {
		t.Fatal(err)
	}
	configFile = configFile.DeepCopy()
	configFile.OS, configFile.Architecture, configFile.Variant = platform.OS, platform.Architecture, platform.Variant
	configFile.Config = config
	img, err = mutate.ConfigFile(img, configFile)
	if err != nil {
		t.Fatal(err)
	}
	return img
}

// testIndex is an index of images, each entry with its platform.
// images is keyed by platformString.
func testIndex(t *testing.T, images map[string]v1.Image, order []v1.Platform) v1.ImageIndex {
	t.Helper()
	addenda := make([]mutate.IndexAddendum, 0, len(order))
	for _, platform := range order {
		p := platform
		addenda = append(addenda, mutate.IndexAddendum{Add: images[platformString(p)],
			Descriptor: v1.Descriptor{Platform: &p}})
	}
	return mutate.AppendManifests(empty.Index, addenda...)
}

// testRegistry is an in-memory registry; its host is the returned prefix.
func testRegistry(t *testing.T) (host string, stop func()) {
	t.Helper()
	server := httptest.NewServer(registry.New(registry.Logger(log.New(io.Discard, "", 0))))
	t.Cleanup(server.Close)
	return strings.TrimPrefix(server.URL, "http://"), server.Close
}

func pushImage(t *testing.T, reference string, img v1.Image) {
	t.Helper()
	ref, err := name.ParseReference(reference)
	if err != nil {
		t.Fatal(err)
	}
	if err := remote.Write(ref, img); err != nil {
		t.Fatalf("push %s: %v", reference, err)
	}
}

func pushIndex(t *testing.T, reference string, index v1.ImageIndex) {
	t.Helper()
	ref, err := name.ParseReference(reference)
	if err != nil {
		t.Fatal(err)
	}
	if err := remote.WriteIndex(ref, index); err != nil {
		t.Fatalf("push %s: %v", reference, err)
	}
}

func imageDigest(t *testing.T, img v1.Image) v1.Hash {
	t.Helper()
	digest, err := img.Digest()
	if err != nil {
		t.Fatal(err)
	}
	return digest
}

func testStore(t *testing.T, platform v1.Platform) *Store {
	t.Helper()
	store := NewStore(filepath.Join(t.TempDir(), "images"))
	store.platform = platform
	return store
}

var (
	linuxAMD64     = v1.Platform{OS: "linux", Architecture: "amd64"}
	linuxARM64     = v1.Platform{OS: "linux", Architecture: "arm64"}
	linuxARM64V8   = v1.Platform{OS: "linux", Architecture: "arm64", Variant: "v8"}
	darwinARM64    = v1.Platform{OS: "darwin", Architecture: "arm64"}
	darwinARM64V8  = v1.Platform{OS: "darwin", Architecture: "arm64", Variant: "v8"}
	enginePrograms = v1.Config{Entrypoint: []string{"/usr/local/bin/engine"}}
)

func engineImage(t *testing.T, platform v1.Platform, contents string) v1.Image {
	t.Helper()
	return testImage(t, platform, enginePrograms,
		testLayer(t, regularFile("usr/local/bin/engine", 0o755, contents)))
}

func TestResolveSelectsTheHostPlatformEntry(t *testing.T) {
	host, _ := testRegistry(t)
	images := map[string]v1.Image{
		platformString(linuxAMD64):  engineImage(t, linuxAMD64, "linux amd64"),
		platformString(linuxARM64):  engineImage(t, linuxARM64, "linux arm64"),
		platformString(darwinARM64): engineImage(t, darwinARM64, "darwin arm64"),
	}
	reference := host + "/engine:1"
	pushIndex(t, reference, testIndex(t, images, []v1.Platform{linuxAMD64, linuxARM64, darwinARM64}))

	for _, platform := range []v1.Platform{linuxARM64V8, darwinARM64V8, linuxAMD64} {
		t.Run(platformString(platform), func(t *testing.T) {
			store := testStore(t, platform)
			digest, err := store.Resolve(context.Background(), reference)
			if err != nil {
				t.Fatal(err)
			}
			entryPlatform := platform
			entryPlatform.Variant = ""
			if want := imageDigest(t, images[platformString(entryPlatform)]); digest != want {
				t.Fatalf("Resolve = %s, want the %s entry %s", digest, platformString(entryPlatform), want)
			}
		})
	}
}

func TestResolvePrefersTheHostVariant(t *testing.T) {
	host, _ := testRegistry(t)
	images := map[string]v1.Image{
		platformString(linuxARM64):   engineImage(t, linuxARM64, "no variant"),
		platformString(linuxARM64V8): engineImage(t, linuxARM64V8, "v8"),
	}
	reference := host + "/engine:1"
	pushIndex(t, reference, testIndex(t, images, []v1.Platform{linuxARM64, linuxARM64V8}))

	digest, err := testStore(t, linuxARM64V8).Resolve(context.Background(), reference)
	if err != nil {
		t.Fatal(err)
	}
	if want := imageDigest(t, images[platformString(linuxARM64V8)]); digest != want {
		t.Fatalf("Resolve = %s, want the arm64/v8 entry %s", digest, want)
	}
}

func TestResolveRefusesAnIndexWithNoHostPlatformEntry(t *testing.T) {
	host, _ := testRegistry(t)
	images := map[string]v1.Image{platformString(linuxARM64): engineImage(t, linuxARM64, "linux arm64")}
	reference := host + "/engine:1"
	pushIndex(t, reference, testIndex(t, images, []v1.Platform{linuxARM64}))

	store := testStore(t, darwinARM64V8)
	_, err := store.Resolve(context.Background(), reference)
	var platformErr *PlatformNotAvailableError
	if !errors.As(err, &platformErr) {
		t.Fatalf("Resolve error = %v, want a *PlatformNotAvailableError", err)
	}
	if len(platformErr.Available) != 1 || !platformErr.Available[0].Equals(linuxARM64) {
		t.Fatalf("Available = %v, want [linux/arm64]", platformErr.Available)
	}
	if _, recorded := store.Recorded(reference); recorded {
		t.Fatal("a reference with no host platform entry was recorded")
	}
}

func TestResolveRefusesASingleImageOfAnotherPlatform(t *testing.T) {
	host, _ := testRegistry(t)
	reference := host + "/engine:linux"
	pushImage(t, reference, engineImage(t, linuxARM64, "linux arm64"))

	_, err := testStore(t, darwinARM64V8).Resolve(context.Background(), reference)
	var platformErr *PlatformNotAvailableError
	if !errors.As(err, &platformErr) {
		t.Fatalf("Resolve error = %v, want a *PlatformNotAvailableError", err)
	}
}

func TestResolvePinsATagToItsFirstDigest(t *testing.T) {
	host, _ := testRegistry(t)
	reference := host + "/engine:latest"
	first := engineImage(t, darwinARM64, "first")
	pushImage(t, reference, first)

	dir := filepath.Join(t.TempDir(), "images")
	store := NewStore(dir)
	store.platform = darwinARM64V8
	digest, err := store.Resolve(context.Background(), reference)
	if err != nil {
		t.Fatal(err)
	}
	if digest != imageDigest(t, first) {
		t.Fatalf("Resolve = %s, want %s", digest, imageDigest(t, first))
	}

	pushImage(t, reference, engineImage(t, darwinARM64, "second"))
	restarted := NewStore(dir)
	restarted.platform = darwinARM64V8
	again, err := restarted.Resolve(context.Background(), reference)
	if err != nil {
		t.Fatal(err)
	}
	if again != digest {
		t.Fatalf("Resolve after the tag moved = %s, want the recorded %s", again, digest)
	}
	unpacked, err := restarted.Unpack(context.Background(), reference, again)
	if err != nil {
		t.Fatal(err)
	}
	contents, err := os.ReadFile(filepath.Join(unpacked.RootFS, "usr/local/bin/engine"))
	if err != nil {
		t.Fatal(err)
	}
	if string(contents) != "first" {
		t.Fatalf("unpacked engine = %q, want the pinned image's %q", contents, "first")
	}
}

func TestUnpackAppliesLayersInOrderWithWhiteouts(t *testing.T) {
	host, _ := testRegistry(t)
	lower := testLayer(t,
		directory("etc", 0o755),
		regularFile("etc/kept", 0o640, "lower"),
		regularFile("etc/deleted", 0o644, "deleted"),
		regularFile("etc/replaced", 0o644, "lower"),
		directory("opaque", 0o755),
		regularFile("opaque/hidden", 0o644, "hidden"),
		regularFile("usr/local/bin/engine", 0o4755, "engine"),
	)
	upper := testLayer(t,
		regularFile("etc/.wh.deleted", 0o644, ""),
		regularFile("etc/replaced", 0o600, "upper"),
		regularFile("opaque/.wh..wh..opq", 0o644, ""),
		regularFile("opaque/visible", 0o644, "visible"),
	)
	img := testImage(t, darwinARM64, enginePrograms, lower, upper)
	reference := host + "/engine:1"
	pushImage(t, reference, img)

	store := testStore(t, darwinARM64V8)
	unpacked, err := store.Unpack(context.Background(), reference, imageDigest(t, img))
	if err != nil {
		t.Fatal(err)
	}
	for file, want := range map[string]string{
		"etc/kept": "lower", "etc/replaced": "upper", "opaque/visible": "visible", "usr/local/bin/engine": "engine",
	} {
		contents, err := os.ReadFile(filepath.Join(unpacked.RootFS, file))
		if err != nil {
			t.Fatalf("read %s: %v", file, err)
		}
		if string(contents) != want {
			t.Fatalf("%s = %q, want %q", file, contents, want)
		}
	}
	for _, file := range []string{"etc/deleted", "etc/.wh.deleted", "opaque/hidden", "opaque/.wh..wh..opq"} {
		if _, err := os.Lstat(filepath.Join(unpacked.RootFS, file)); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%s exists after its whiteout (err %v)", file, err)
		}
	}
	for file, want := range map[string]os.FileMode{
		"etc/kept": 0o640, "etc/replaced": 0o600, "usr/local/bin/engine": 0o755,
	} {
		info, err := os.Stat(filepath.Join(unpacked.RootFS, file))
		if err != nil {
			t.Fatal(err)
		}
		if got := info.Mode() & (os.ModePerm | os.ModeSetuid | os.ModeSetgid | os.ModeSticky); got != want {
			t.Fatalf("%s mode = %v, want %v", file, got, want)
		}
	}
	if !slices.Equal(unpacked.Config.Entrypoint, enginePrograms.Entrypoint) {
		t.Fatalf("config Entrypoint = %v, want %v", unpacked.Config.Entrypoint, enginePrograms.Entrypoint)
	}
}

func TestUnpackReusesAnUnpackedDigestWithoutTheRegistry(t *testing.T) {
	host, stopRegistry := testRegistry(t)
	img := engineImage(t, darwinARM64, "engine")
	reference := host + "/engine:1"
	pushImage(t, reference, img)

	store := testStore(t, darwinARM64V8)
	digest := imageDigest(t, img)
	first, err := store.Unpack(context.Background(), reference, digest)
	if err != nil {
		t.Fatal(err)
	}
	stopRegistry()
	again, err := store.Unpack(context.Background(), reference, digest)
	if err != nil {
		t.Fatalf("Unpack of an unpacked digest reached the registry: %v", err)
	}
	if again.RootFS != first.RootFS {
		t.Fatalf("RootFS = %s, want %s", again.RootFS, first.RootFS)
	}
	leftovers, err := filepath.Glob(filepath.Join(store.dir, unpackDirPrefix+"*"))
	if err != nil || len(leftovers) != 0 {
		t.Fatalf("unpack left temporary directories %v (err %v)", leftovers, err)
	}
}

func TestUnpackRefusesAManifestOfAnotherPlatform(t *testing.T) {
	host, _ := testRegistry(t)
	img := engineImage(t, linuxARM64, "linux")
	reference := host + "/engine:1"
	pushImage(t, reference, img)

	store := testStore(t, darwinARM64V8)
	_, err := store.Unpack(context.Background(), reference, imageDigest(t, img))
	var platformErr *PlatformNotAvailableError
	if !errors.As(err, &platformErr) {
		t.Fatalf("Unpack error = %v, want a *PlatformNotAvailableError", err)
	}
	if _, err := os.Stat(store.imageDir(imageDigest(t, img))); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("a refused image was unpacked (err %v)", err)
	}
}

func TestRemoveUnusedKeepsOnlyImagesInUse(t *testing.T) {
	host, _ := testRegistry(t)
	used := engineImage(t, darwinARM64, "used")
	unused := engineImage(t, darwinARM64, "unused")
	pushImage(t, host+"/engine:used", used)
	pushImage(t, host+"/engine:unused", unused)

	store := testStore(t, darwinARM64V8)
	for _, reference := range []string{host + "/engine:used", host + "/engine:unused"} {
		digest, err := store.Resolve(context.Background(), reference)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := store.Unpack(context.Background(), reference, digest); err != nil {
			t.Fatal(err)
		}
	}
	leftover := filepath.Join(store.dir, unpackDirPrefix+"interrupted")
	if err := os.MkdirAll(filepath.Join(leftover, rootFSDirName), 0o700); err != nil {
		t.Fatal(err)
	}

	if errs := store.RemoveUnused(map[string]bool{imageDigest(t, used).String(): true}); len(errs) != 0 {
		t.Fatalf("RemoveUnused: %v", errs)
	}
	if _, err := os.Stat(store.imageDir(imageDigest(t, used))); err != nil {
		t.Fatalf("the image in use was removed: %v", err)
	}
	for _, removed := range []string{store.imageDir(imageDigest(t, unused)), leftover} {
		if _, err := os.Stat(removed); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%s survived RemoveUnused (err %v)", removed, err)
		}
	}
	if _, recorded := store.Recorded(host + "/engine:unused"); recorded {
		t.Fatal("the reference record of a removed image survived")
	}
	if _, recorded := store.Recorded(host + "/engine:used"); !recorded {
		t.Fatal("the reference record of the image in use was removed")
	}
}
