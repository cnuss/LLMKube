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
	"bytes"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

func TestNewEngineStreams(t *testing.T) {
	discard, logFile := inferencev1alpha1.MetalRuntimeStreamDiscard, inferencev1alpha1.MetalRuntimeStreamLogFile
	for _, tc := range []struct {
		desc   string
		output *inferencev1alpha1.MetalRuntimeOutput
		want   engineStreams
	}{
		{"no output", nil, engineStreams{stdout: logFile, stderr: logFile}},
		{"empty streams", &inferencev1alpha1.MetalRuntimeOutput{}, engineStreams{stdout: logFile, stderr: logFile}},
		{"stdout discarded", &inferencev1alpha1.MetalRuntimeOutput{Stdout: discard},
			engineStreams{stdout: discard, stderr: logFile}},
		{"both discarded", &inferencev1alpha1.MetalRuntimeOutput{Stdout: discard, Stderr: discard},
			engineStreams{stdout: discard, stderr: discard}},
	} {
		if got := newEngineStreams(tc.output); got != tc.want {
			t.Errorf("%s: streams = %+v, want %+v", tc.desc, got, tc.want)
		}
	}
}

// TestDiscardedOutputTail_KeepsTheLastBytes: past processLogTailBytes, the
// tail holds the latest bytes, whichever write sizes brought them.
func TestDiscardedOutputTail_KeepsTheLastBytes(t *testing.T) {
	for _, chunk := range []int{1, 1000, processLogTailBytes, 3 * processLogTailBytes} {
		tail := newDiscardedOutputTail()
		var written bytes.Buffer
		for i := 0; written.Len() < 2*processLogTailBytes+17; i++ {
			line := []byte(fmt.Sprintf("line %06d\n", i))
			for len(line) < chunk {
				line = append(line, line...)
			}
			if n, err := tail.Write(line[:chunk]); n != chunk || err != nil {
				t.Fatalf("Write = %d, %v; want %d, nil", n, err, chunk)
			}
			written.Write(line[:chunk])
		}
		tail.endSource()
		all := written.Bytes()
		want := lastLinesOf(all[len(all)-processLogTailBytes:], 3)
		if got := tail.lastLines(3); got != want {
			t.Errorf("chunk %d: lastLines = %q, want %q", chunk, got, want)
		}
	}
}

// TestDiscardedOutputTail_StopKeepingTail: once the engine is ready the tail
// drops what it held and keeps only the count of what follows.
func TestDiscardedOutputTail_StopKeepingTail(t *testing.T) {
	tail := newDiscardedOutputTail()
	_, _ = tail.Write([]byte("before ready\n"))
	tail.stopKeepingTail()
	_, _ = tail.Write([]byte("an answer\n"))
	tail.endSource()
	if got := tail.lastLines(processLogTailLines); got != "" {
		t.Errorf("lastLines = %q, want nothing kept", got)
	}
	if got, want := tail.countOnceEnded(), int64(len("before ready\nan answer\n")); got != want {
		t.Errorf("count = %d, want %d", got, want)
	}
}

func TestDiscardedOutputTail_ShortOutput(t *testing.T) {
	tail := newDiscardedOutputTail()
	_, _ = tail.Write([]byte("one\ntwo\nthree\n"))
	tail.endSource()
	if got := tail.lastLines(2); got != "two\nthree" {
		t.Errorf("lastLines = %q, want the last two lines", got)
	}
}

// TestEngineLogError_DiscardedTail: the tail of the Discard streams follows
// a newline, so an Event's summary never carries it, and an error with no
// log file names none.
func TestEngineLogError_DiscardedTail(t *testing.T) {
	tail := newDiscardedOutputTail()
	_, _ = tail.Write([]byte("srv  log_server_r: response: the answer\n"))
	tail.endSource()
	err := withOutputTail(errors.New("MetalRuntime \"swiftlm\" engine exited"), "", tail)
	if !strings.Contains(err.Error(), "the answer") || strings.Contains(err.Error(), "log:") {
		t.Errorf("error = %q, want the discarded tail and no log file", err)
	}
	summary, logPath := summarizeForEvent(err)
	if strings.Contains(summary, "the answer") || logPath != "" {
		t.Errorf("summary = %q, log %q; want neither the tail nor a log", summary, logPath)
	}
}

func TestOpenDiscardedOutputReader_RefusesARegularFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "planted.fifo")
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if reader, err := openDiscardedOutputReader(path); err == nil {
		_ = reader.Close()
		t.Fatal("opened a regular file as the discarded output pipe")
	}
}

// TestOpenDiscardedOutputPipe_ReplacesAPlantedSymlink: a symlink at the
// pipe's path is replaced, not followed.
func TestOpenDiscardedOutputPipe_ReplacesAPlantedSymlink(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "target")
	if err := os.WriteFile(target, []byte("keep"), 0o600); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "engine.fifo")
	if err := os.Symlink(target, path); err != nil {
		t.Fatal(err)
	}
	reader, engineEnd, err := openDiscardedOutputPipe("test", path)
	if err != nil {
		t.Fatalf("openDiscardedOutputPipe: %v", err)
	}
	defer func() { _ = reader.Close(); _ = engineEnd.Close() }()
	info, err := os.Lstat(path)
	if err != nil || info.Mode()&os.ModeNamedPipe == 0 || info.Mode().Perm() != 0o600 {
		t.Errorf("pipe = %v, %v; want a named pipe, mode 0600", info, err)
	}
	if content, _ := os.ReadFile(target); string(content) != "keep" {
		t.Errorf("symlink target = %q, want it untouched", content)
	}
}

// TestFollowAdoptedDiscardedOutput_ReopensThePipe: a restarted agent reopens
// an adopted engine's pipe and drains what the engine wrote while no agent
// ran, and what it writes after, counting it and keeping none of it.
func TestFollowAdoptedDiscardedOutput_ReopensThePipe(t *testing.T) {
	path := filepath.Join(t.TempDir(), "engine.discarded.fifo")
	reader, engineEnd, err := openDiscardedOutputPipe("test", path)
	if err != nil {
		t.Fatal(err)
	}
	marker := filepath.Join(t.TempDir(), "gap-written")
	cmd := exec.Command("sh", "-c",
		"echo while no agent ran; touch "+marker+"; sleep 0.3; echo after the restart; exec sleep 60")
	cmd.Stdout, cmd.Stderr = engineEnd, engineEnd
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	_ = engineEnd.Close()
	// The previous agent process exits.
	_ = reader.Close()
	waitForFile(t, marker)

	proc := &ManagedProcess{Name: "svc", Namespace: "ns", Adopted: true, PID: cmd.Process.Pid,
		MetalRuntime: &metalRuntimeEngine{Name: "swiftlm", DiscardedOutputPipe: path}}
	a := &MetalAgent{processes: map[string]*ManagedProcess{"ns/svc": proc}, logger: newNopLogger()}
	a.followAdoptedDiscardedOutput()
	if proc.discardedOutput == nil {
		t.Fatal("no tail of the adopted engine's discarded output")
	}
	time.Sleep(500 * time.Millisecond)
	_ = cmd.Process.Kill()
	_ = cmd.Wait()
	if got, want := proc.discardedOutput.countOnceEnded(),
		int64(len("while no agent ran\nafter the restart\n")); got != want {
		t.Errorf("discarded bytes = %d, want %d, what the engine wrote before and after the restart", got, want)
	}
	if tail := proc.discardedOutput.lastLines(processLogTailLines); tail != "" {
		t.Errorf("tail of an adopted engine = %q, want none kept", tail)
	}
	waitForPathGone(t, path)
}

// waitForFile waits until path exists.
func waitForFile(t *testing.T, path string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(path); err == nil {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("%s was not created", path)
}

// waitForPathGone waits until nothing is at path.
func waitForPathGone(t *testing.T, path string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Lstat(path); errors.Is(err, os.ErrNotExist) {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Errorf("%s is still there", path)
}
