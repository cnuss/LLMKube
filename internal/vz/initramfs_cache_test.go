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
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

// writeCachedInitramfs writes an initramfs file of size bytes named name in
// imageStore's cache and returns its path.
func writeCachedInitramfs(t *testing.T, imageStore, name string, size int) string {
	t.Helper()
	cacheDir := initramfsCacheDir(imageStore)
	if err := os.MkdirAll(cacheDir, 0o700); err != nil {
		t.Fatal(err)
	}
	initramfsPath := filepath.Join(cacheDir, name)
	if err := os.WriteFile(initramfsPath, make([]byte, size), 0o600); err != nil {
		t.Fatal(err)
	}
	return initramfsPath
}

func TestRemoveUnusedInitramfs(t *testing.T) {
	imageStore := t.TempDir()
	stalePath := writeCachedInitramfs(t, imageStore, "aaaa-1111111111111111.cpio", 3)
	bootedPath := writeCachedInitramfs(t, imageStore, "bbbb-2222222222222222.cpio", 5)
	referencedPath := writeCachedInitramfs(t, imageStore, "cccc-3333333333333333.cpio", 7)
	beingWrittenPath := writeCachedInitramfs(t, imageStore, ".initramfs-123456", 11)
	if err := RecordResolvedImage(imageStore, "ghcr.io/ggml-org/llama.cpp:server", ResolvedImage{
		Digest: "sha256:cccc", Initramfs: referencedPath,
	}); err != nil {
		t.Fatal(err)
	}
	if err := RecordResolvedImage(imageStore, "example.com/older:record", ResolvedImage{
		Digest: "sha256:dddd",
	}); err != nil {
		t.Fatal(err)
	}

	removed, errs := RemoveUnusedInitramfs(imageStore, []string{bootedPath})
	if len(errs) != 0 {
		t.Fatal(errs)
	}
	if want := []RemovedInitramfs{{Path: stalePath, Bytes: 3}}; !reflect.DeepEqual(removed, want) {
		t.Errorf("removed = %+v, want %+v", removed, want)
	}
	if _, err := os.Stat(stalePath); !os.IsNotExist(err) {
		t.Errorf("unused initramfs kept: %v", err)
	}
	for _, kept := range []string{bootedPath, referencedPath, beingWrittenPath} {
		if _, err := os.Stat(kept); err != nil {
			t.Errorf("%s removed: %v", kept, err)
		}
	}
}

func TestRemoveUnusedInitramfs_NoStore(t *testing.T) {
	removed, errs := RemoveUnusedInitramfs(filepath.Join(t.TempDir(), "images"), nil)
	if len(removed) != 0 || len(errs) != 0 {
		t.Errorf("RemoveUnusedInitramfs without a store = %+v, %v; want nothing", removed, errs)
	}
}

func TestBootedInitramfsRecord(t *testing.T) {
	stateDir := t.TempDir()
	if _, ok := ReadBootedInitramfs(stateDir); ok {
		t.Fatal("a state directory without a record reads as booted")
	}
	initramfsPath := "/var/db/llmkube/agent/vm/images/initramfs/aaaa-1111111111111111.cpio"
	if err := RecordBootedInitramfs(stateDir, initramfsPath); err != nil {
		t.Fatal(err)
	}
	if got, ok := ReadBootedInitramfs(stateDir); !ok || got != initramfsPath {
		t.Errorf("ReadBootedInitramfs = %q, %v; want %q", got, ok, initramfsPath)
	}
}

func TestBootedInitramfsFromVMLog(t *testing.T) {
	logPath := filepath.Join(t.TempDir(), "llmkube-vm-default-svc.log")
	initramfsPath := "/var/db/llmkube/agent/vm/images/initramfs/aaaa-1111111111111111.cpio"
	vmLog := "llmkube-vm: the agent cannot attribute this VM's guest memory to it: denied\n" +
		"llmkube-vm: image ghcr.io/ggml-org/llama.cpp:server (sha256:aaaa), initramfs " + initramfsPath + "\n" +
		"llmkube-vm: VM started in 1.2s\n"
	if err := os.WriteFile(logPath, []byte(vmLog), 0o600); err != nil {
		t.Fatal(err)
	}
	if got, ok := BootedInitramfsFromVMLog(logPath); !ok || got != initramfsPath {
		t.Errorf("BootedInitramfsFromVMLog = %q, %v; want %q", got, ok, initramfsPath)
	}

	engineLogPath := filepath.Join(t.TempDir(), "llama-server.log")
	if err := os.WriteFile(engineLogPath, []byte("main: server is listening\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got, ok := BootedInitramfsFromVMLog(engineLogPath); ok {
		t.Errorf("a log without the image line names initramfs %q", got)
	}
}
