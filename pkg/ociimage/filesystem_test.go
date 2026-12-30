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
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestWriteFilesystemRefusesEntriesOutsideTheRootFS(t *testing.T) {
	for _, tc := range []struct {
		name    string
		entries []tarEntry
		refusal string
	}{
		{"a parent traversal", []tarEntry{regularFile("../escaped", 0o644, "x")}, "leaves the root filesystem"},
		{"a nested traversal", []tarEntry{regularFile("usr/../../escaped", 0o644, "x")}, "leaves the root filesystem"},
		{"a relative symlink out", []tarEntry{symlink("usr/escape", "../../outside")}, "leaves the root filesystem"},
		{"a write through an escaping link", []tarEntry{
			symlink("escape", "/"), regularFile("escape/../../escaped", 0o644, "x"),
		}, "leaves the root filesystem"},
		{"a hard link out", []tarEntry{{header: tar.Header{Typeflag: tar.TypeLink, Name: "linked",
			Linkname: "../outside"}}}, "leaves the root filesystem"},
		{"a character device", []tarEntry{{header: tar.Header{Typeflag: tar.TypeChar, Name: "dev/null",
			Mode: 0o666, Devmajor: 1, Devminor: 3}}}, "character device"},
		{"a block device", []tarEntry{{header: tar.Header{Typeflag: tar.TypeBlock, Name: "dev/disk",
			Mode: 0o600}}}, "block device"},
		{"a FIFO", []tarEntry{{header: tar.Header{Typeflag: tar.TypeFifo, Name: "run/pipe", Mode: 0o600}}}, "FIFO"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			parent := t.TempDir()
			rootFS := filepath.Join(parent, "image", rootFSDirName)
			if err := os.MkdirAll(filepath.Dir(rootFS), 0o700); err != nil {
				t.Fatal(err)
			}
			err := writeFilesystem(rootFS, bytes.NewReader(tarStream(t, tc.entries...)))
			if err == nil || !strings.Contains(err.Error(), tc.refusal) {
				t.Fatalf("writeFilesystem error = %v, want one containing %q", err, tc.refusal)
			}
			for _, outside := range []string{filepath.Join(parent, "escaped"), filepath.Join(parent, "image", "escaped"),
				filepath.Join(parent, "outside")} {
				if _, err := os.Lstat(outside); !errors.Is(err, os.ErrNotExist) {
					t.Fatalf("%s was written outside the root filesystem (err %v)", outside, err)
				}
			}
		})
	}
}

func TestWriteFilesystemKeepsAbsoluteSymlinksInsideTheRootFS(t *testing.T) {
	rootFS := filepath.Join(t.TempDir(), rootFSDirName)
	err := writeFilesystem(rootFS, bytes.NewReader(tarStream(t,
		regularFile("usr/lib/libengine.so.1", 0o644, "library"),
		symlink("usr/lib64/libengine.so", "/usr/lib/libengine.so.1"),
		symlink("root", "/"),
		regularFile("root/usr/share/through-root", 0o644, "through"),
	)))
	if err != nil {
		t.Fatal(err)
	}
	target, err := os.Readlink(filepath.Join(rootFS, "usr/lib64/libengine.so"))
	if err != nil {
		t.Fatal(err)
	}
	if target != "../lib/libengine.so.1" {
		t.Fatalf("symlink target = %q, want the relative %q", target, "../lib/libengine.so.1")
	}
	contents, err := os.ReadFile(filepath.Join(rootFS, "usr/lib64/libengine.so"))
	if err != nil || string(contents) != "library" {
		t.Fatalf("the symlink reads %q (err %v), want the image's library", contents, err)
	}
	if _, err := os.Stat(filepath.Join(rootFS, "usr/share/through-root")); err != nil {
		t.Fatalf("a file written through a link to / is not inside the root filesystem: %v", err)
	}
}

func TestWriteFilesystemLinksAHardLinkToALaterTarget(t *testing.T) {
	rootFS := filepath.Join(t.TempDir(), rootFSDirName)
	err := writeFilesystem(rootFS, bytes.NewReader(tarStream(t,
		tarEntry{header: tar.Header{Typeflag: tar.TypeLink, Name: "usr/bin/engine-alias",
			Linkname: "usr/bin/engine"}},
		regularFile("usr/bin/engine", 0o755, "engine"),
	)))
	if err != nil {
		t.Fatal(err)
	}
	contents, err := os.ReadFile(filepath.Join(rootFS, "usr/bin/engine-alias"))
	if err != nil || string(contents) != "engine" {
		t.Fatalf("hard link reads %q (err %v), want %q", contents, err, "engine")
	}
}

func TestWriteFilesystemKeepsDirectoriesOwnerWritable(t *testing.T) {
	rootFS := filepath.Join(t.TempDir(), rootFSDirName)
	err := writeFilesystem(rootFS, bytes.NewReader(tarStream(t,
		regularFile("licenses/LICENSE", 0o444, "license"),
		directory("licenses", 0o555),
	)))
	if err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(filepath.Join(rootFS, "licenses"))
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != 0o755 {
		t.Fatalf("licenses mode = %v, want 0755 (the image's 0555 and owner-writable)", got)
	}
	if err := os.RemoveAll(rootFS); err != nil {
		t.Fatalf("the unpacked root filesystem cannot be removed: %v", err)
	}
}
