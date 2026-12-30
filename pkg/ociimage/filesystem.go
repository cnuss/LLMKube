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
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"strings"
)

// writeFilesystem writes the entries of the tar stream filesystem into the
// new directory rootFS. Every path stays inside rootFS: an entry name or a
// link target that leaves it is refused, and an absolute symlink target is
// rewritten relative to the link, so it names the same file inside rootFS
// and not the host's. Device nodes and FIFOs are refused. Files keep their
// permission bits without setuid, setgid and sticky; directories are also
// writable by their owner, so the store can delete them. Ownership and
// extended attributes are not applied, so no file carries a quarantine
// attribute.
func writeFilesystem(rootFS string, filesystem io.Reader) error {
	if err := os.Mkdir(rootFS, 0o755); err != nil {
		return err
	}
	root, err := os.OpenRoot(rootFS)
	if err != nil {
		return err
	}
	defer func() { _ = root.Close() }()

	directoryModes := map[string]os.FileMode{}
	var hardLinks []*tar.Header
	reader := tar.NewReader(filesystem)
	for {
		header, err := reader.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return fmt.Errorf("read image layers: %w", err)
		}
		entryName, err := rootFSPath(header.Name)
		if err != nil {
			return err
		}
		if entryName == "." {
			continue
		}
		if parent := path.Dir(entryName); parent != "." {
			if err := root.MkdirAll(parent, 0o755); err != nil {
				return fmt.Errorf("create %s: %w", parent, err)
			}
		}
		permissions := header.FileInfo().Mode().Perm()
		switch header.Typeflag {
		case tar.TypeDir:
			if err := root.MkdirAll(entryName, 0o755); err != nil {
				return fmt.Errorf("create %s: %w", entryName, err)
			}
			directoryModes[entryName] = permissions | 0o700
		case tar.TypeReg:
			if err := writeRegularFile(root, entryName, permissions, reader); err != nil {
				return err
			}
		case tar.TypeSymlink:
			target, err := rootFSSymlinkTarget(entryName, header.Linkname)
			if err != nil {
				return err
			}
			if err := root.Symlink(target, entryName); err != nil {
				return fmt.Errorf("create symlink %s: %w", entryName, err)
			}
		case tar.TypeLink:
			hardLinks = append(hardLinks, header)
		default:
			return fmt.Errorf("%s is a %s, which an image a host runs may not carry",
				entryName, tarEntryKind(header.Typeflag))
		}
	}
	// A hard link's target may come later in the flattened stream, which
	// lists the upper layers first.
	for _, header := range hardLinks {
		entryName, _ := rootFSPath(header.Name)
		target, err := rootFSPath(header.Linkname)
		if err != nil {
			return err
		}
		if err := root.Link(target, entryName); err != nil {
			return fmt.Errorf("create hard link %s: %w", entryName, err)
		}
	}
	for directory, mode := range directoryModes {
		if err := root.Chmod(directory, mode); err != nil {
			return fmt.Errorf("set the mode of %s: %w", directory, err)
		}
	}
	return nil
}

func writeRegularFile(root *os.Root, entryName string, permissions os.FileMode, contents io.Reader) error {
	file, err := root.OpenFile(entryName, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return fmt.Errorf("create %s: %w", entryName, err)
	}
	if _, err := io.Copy(file, contents); err != nil {
		_ = file.Close()
		return fmt.Errorf("write %s: %w", entryName, err)
	}
	if err := file.Close(); err != nil {
		return fmt.Errorf("write %s: %w", entryName, err)
	}
	if err := root.Chmod(entryName, permissions); err != nil {
		return fmt.Errorf("set the mode of %s: %w", entryName, err)
	}
	return nil
}

// rootFSPath is an archive entry name as a clean path relative to the root
// filesystem, "." for the root itself. A name that leaves the root is
// refused.
func rootFSPath(archiveName string) (string, error) {
	cleaned := path.Clean(strings.TrimLeft(archiveName, "/"))
	if cleaned == ".." || strings.HasPrefix(cleaned, "../") {
		return "", fmt.Errorf("image entry %q leaves the root filesystem", archiveName)
	}
	return cleaned, nil
}

// rootFSSymlinkTarget is the target written for a symlink at entryName: a
// relative target as it is, an absolute one relative to the link's directory.
// A target that resolves outside the root filesystem is refused.
func rootFSSymlinkTarget(entryName, target string) (string, error) {
	linkDir := path.Dir(entryName)
	if path.IsAbs(target) {
		relative, err := filepath.Rel("/"+linkDir, path.Clean(target))
		if err != nil {
			return "", fmt.Errorf("symlink %s -> %s: %w", entryName, target, err)
		}
		return filepath.ToSlash(relative), nil
	}
	resolved := path.Join(linkDir, target)
	if resolved == ".." || strings.HasPrefix(resolved, "../") {
		return "", fmt.Errorf("symlink %s -> %s leaves the root filesystem", entryName, target)
	}
	return target, nil
}

func tarEntryKind(typeflag byte) string {
	switch typeflag {
	case tar.TypeChar:
		return "character device"
	case tar.TypeBlock:
		return "block device"
	case tar.TypeFifo:
		return "FIFO"
	}
	return fmt.Sprintf("tar entry of type %q", typeflag)
}
