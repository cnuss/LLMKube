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

package agent

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// modelFilePlacements are the ways a file already in the model store is placed
// at another path, tried in order: a copy-on-write clone where the filesystem
// has one, a hard link on the same filesystem, a copy.
var modelFilePlacements = []struct {
	name  string
	place func(src, dst string) error
}{
	{"clone", func(src, dst string) error { return cloneModelFile(src, dst) }},
	{"hard link", os.Link},
	{"copy", copyModelFile},
}

// reusableModelFile is a regular file under modelStoreDir, other than
// localPath, whose SHA-256 stamp records expectedSHA256 and still describes
// it (size and modification time), or "".
func reusableModelFile(modelStoreDir, localPath, expectedSHA256 string) string {
	var found string
	_ = filepath.WalkDir(modelStoreDir, func(path string, entry fs.DirEntry, err error) error {
		if err != nil || found != "" {
			return nil
		}
		if !entry.Type().IsRegular() || path == localPath {
			return nil
		}
		info, err := entry.Info()
		if err != nil || info.Size() == 0 {
			return nil
		}
		stamp := readSHA256Stamp(path)
		if stamp != "" && strings.EqualFold(stamp, sha256StampValue(expectedSHA256, info)) {
			found = path
			return fs.SkipAll
		}
		return nil
	})
	return found
}

// placeReusableModelFile places a file of the Model's own store directory
// whose recorded SHA-256 is expectedSHA256 at localPath, so a file the Model
// already holds under another path (a single-file cache slot, another staged
// set) is not downloaded again. The placed file is verified like a download.
// It reports false, leaving localPath absent, when there is no such file or
// it cannot be placed or verified; the caller downloads then.
func (e *MetalExecutor) placeReusableModelFile(modelStoreDir, localPath, expectedSHA256 string) bool {
	src := reusableModelFile(modelStoreDir, localPath, expectedSHA256)
	if src == "" {
		return false
	}
	placedPath := localPath + ".placing"
	for _, placement := range modelFilePlacements {
		_ = os.Remove(placedPath)
		if err := placement.place(src, placedPath); err != nil {
			continue
		}
		err := e.verifyAndPublish(placedPath, localPath, expectedSHA256)
		var mismatch *ModelDigestMismatchError
		if errors.As(err, &mismatch) {
			e.logger.Warnw("a stamped model file does not match its stamp; downloading instead",
				"path", src, "error", err)
			return false
		}
		if err != nil {
			e.logger.Warnw("could not place a model file already in the model store; downloading instead",
				"path", src, "destination", localPath, "error", err)
			return false
		}
		e.logger.Infow("placed a model file already in the model store instead of downloading it",
			"path", src, "destination", localPath, "placement", placement.name)
		return true
	}
	_ = os.Remove(placedPath)
	return false
}

// copyModelFile copies src to a new file dst, mode 0600.
func copyModelFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer func() { _ = in.Close() }()
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		_ = os.Remove(dst)
		return fmt.Errorf("copy %s: %w", src, err)
	}
	return out.Close()
}
