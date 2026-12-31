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
	"os"
	"path/filepath"

	v1 "github.com/google/go-containerregistry/pkg/v1"
)

// ResolvedImage is what an image reference last resolved to on this host,
// which the VM records in its image store.
type ResolvedImage struct {
	Digest string    `json:"digest"`
	Config v1.Config `json:"config"`
	// InitramfsBytes is the size of the root filesystem the VM booted, which
	// the guest's memory holds (guestMemoryMiB); 0 in a record older than
	// it.
	InitramfsBytes int64 `json:"initramfsBytes,omitempty"`
	// Initramfs is the path of that root filesystem in the image store; ""
	// in a record older than it.
	Initramfs string `json:"initramfs,omitempty"`
}

// resolvedImageRecordsDir holds one ResolvedImage record per image
// reference.
func resolvedImageRecordsDir(imageStore string) string {
	return filepath.Join(imageStore, "references")
}

func resolvedImageRecordPath(imageStore, reference string) string {
	sum := sha256.Sum256([]byte(reference))
	return filepath.Join(resolvedImageRecordsDir(imageStore), hex.EncodeToString(sum[:])+".json")
}

// RecordResolvedImage records what reference resolved to in imageStore.
func RecordResolvedImage(imageStore, reference string, record ResolvedImage) error {
	recordPath := resolvedImageRecordPath(imageStore, reference)
	if err := os.MkdirAll(filepath.Dir(recordPath), 0o700); err != nil {
		return err
	}
	raw, err := json.Marshal(record)
	if err != nil {
		return err
	}
	tmp := recordPath + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, recordPath)
}

// LastResolvedImage is what reference last resolved to in imageStore, or
// false when no VM on this host has resolved it.
func LastResolvedImage(imageStore, reference string) (ResolvedImage, bool) {
	raw, err := os.ReadFile(resolvedImageRecordPath(imageStore, reference))
	if err != nil {
		return ResolvedImage{}, false
	}
	var record ResolvedImage
	if err := json.Unmarshal(raw, &record); err != nil {
		return ResolvedImage{}, false
	}
	return record, true
}
