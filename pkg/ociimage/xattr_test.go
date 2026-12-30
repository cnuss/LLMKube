//go:build darwin || linux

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
	"path/filepath"
	"testing"

	"golang.org/x/sys/unix"
)

func TestWriteFilesystemSetsNoExtendedAttributes(t *testing.T) {
	rootFS := filepath.Join(t.TempDir(), rootFSDirName)
	quarantined := regularFile("usr/local/bin/engine", 0o755, "engine")
	quarantined.header.PAXRecords = map[string]string{
		"SCHILY.xattr.com.apple.quarantine": "0081;00000000;Safari;",
		"SCHILY.xattr.user.engine":          "attribute",
	}
	quarantined.header.Format = tar.FormatPAX
	if err := writeFilesystem(rootFS, bytes.NewReader(tarStream(t, quarantined))); err != nil {
		t.Fatal(err)
	}
	engine := filepath.Join(rootFS, "usr/local/bin/engine")
	for _, attribute := range []string{"com.apple.quarantine", "user.engine"} {
		if size, err := unix.Getxattr(engine, attribute, nil); err == nil {
			t.Fatalf("the unpacked engine carries %s (%d bytes), which its archive entry names", attribute, size)
		}
	}
}
