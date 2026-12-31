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

package vm

import (
	"bufio"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
)

// BootedInitramfsFileName is the file in the VM's state directory that
// holds the path of the initramfs the VM booted.
const BootedInitramfsFileName = "booted-initramfs"

// initramfsCacheDir is where the image store keeps initramfs files.
func initramfsCacheDir(imageStore string) string {
	return filepath.Join(imageStore, "initramfs")
}

// RecordBootedInitramfs replaces stateDir's booted initramfs record with
// initramfsPath.
func RecordBootedInitramfs(stateDir, initramfsPath string) error {
	recordPath := filepath.Join(stateDir, BootedInitramfsFileName)
	tmp := recordPath + ".tmp"
	if err := os.WriteFile(tmp, []byte(initramfsPath+"\n"), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, recordPath)
}

// ReadBootedInitramfs is the initramfs path the VM with stateDir recorded
// booting, or false when it recorded none.
func ReadBootedInitramfs(stateDir string) (string, bool) {
	raw, err := os.ReadFile(filepath.Join(stateDir, BootedInitramfsFileName))
	if err != nil {
		return "", false
	}
	initramfsPath := strings.TrimSpace(string(raw))
	return initramfsPath, initramfsPath != ""
}

// vmLogInitramfsMarker precedes the initramfs path in the line Run logs once
// the engine image resolves: "llmkube-vm: image REF (DIGEST), initramfs
// PATH".
const vmLogInitramfsMarker = "), initramfs "

// BootedInitramfsFromVMLog is the initramfs path in the VM log at logPath
// (the vm subcommand's own output, one file per run), or false when the log
// names none. It identifies the initramfs of a VM that predates
// BootedInitramfsFileName.
func BootedInitramfsFromVMLog(logPath string) (string, bool) {
	logFile, err := os.Open(logPath)
	if err != nil {
		return "", false
	}
	defer func() { _ = logFile.Close() }()
	scanner := bufio.NewScanner(logFile)
	scanner.Buffer(make([]byte, 0, 64<<10), 1<<20)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "llmkube-vm: image ") {
			continue
		}
		if _, initramfsPath, found := strings.Cut(line, vmLogInitramfsMarker); found && initramfsPath != "" {
			return initramfsPath, true
		}
	}
	return "", false
}

// RemovedInitramfs is one initramfs file RemoveUnusedInitramfs deleted.
type RemovedInitramfs struct {
	Path  string
	Bytes int64
}

// RemoveUnusedInitramfs deletes the initramfs files in imageStore other
// than bootedInitramfsPaths (what running VMs booted) and the initramfs each
// image reference last resolved to, which a VM started next boots. Files
// being written (dot-prefixed) are left alone, and a missing store is no
// error.
func RemoveUnusedInitramfs(imageStore string, bootedInitramfsPaths []string) ([]RemovedInitramfs, []error) {
	cacheDir := initramfsCacheDir(imageStore)
	entries, err := os.ReadDir(cacheDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, []error{err}
	}
	keptNames := map[string]bool{}
	for _, initramfsPath := range bootedInitramfsPaths {
		keptNames[filepath.Base(initramfsPath)] = true
	}
	referencedNames, err := referencedInitramfsNames(imageStore)
	if err != nil {
		return nil, []error{err}
	}
	for name := range referencedNames {
		keptNames[name] = true
	}
	var removed []RemovedInitramfs
	var errs []error
	for _, entry := range entries {
		name := entry.Name()
		if strings.HasPrefix(name, ".") || !entry.Type().IsRegular() || keptNames[name] {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			errs = append(errs, err)
			continue
		}
		initramfsPath := filepath.Join(cacheDir, name)
		if err := os.Remove(initramfsPath); err != nil {
			errs = append(errs, err)
			continue
		}
		removed = append(removed, RemovedInitramfs{Path: initramfsPath, Bytes: info.Size()})
	}
	return removed, errs
}

// referencedInitramfsNames is the file name of the initramfs each image
// reference in imageStore last resolved to. A record that cannot be read
// names none, as LastResolvedImage finds none in it.
func referencedInitramfsNames(imageStore string) (map[string]bool, error) {
	recordsDir := resolvedImageRecordsDir(imageStore)
	entries, err := os.ReadDir(recordsDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	names := map[string]bool{}
	for _, entry := range entries {
		if filepath.Ext(entry.Name()) != ".json" {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(recordsDir, entry.Name()))
		if err != nil {
			continue
		}
		var record ResolvedImage
		if json.Unmarshal(raw, &record) != nil || record.Initramfs == "" {
			continue
		}
		names[filepath.Base(record.Initramfs)] = true
	}
	return names, nil
}
