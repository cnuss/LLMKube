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
	"os"
	"sync"
	"syscall"
	"time"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// discardedOutputSourceEndWait bounds how long a reader of a
// discardedOutputTail waits for the engine's last writes, which reach the
// tail after the engine's exit is seen.
const discardedOutputSourceEndWait = 2 * time.Second

// engineStreams is where an engine's stdout and stderr go, each LogFile or
// Discard.
type engineStreams struct {
	stdout inferencev1alpha1.MetalRuntimeStreamDestination
	stderr inferencev1alpha1.MetalRuntimeStreamDestination
}

// newEngineStreams reads spec.output; an unset output or stream is LogFile.
func newEngineStreams(output *inferencev1alpha1.MetalRuntimeOutput) engineStreams {
	streams := engineStreams{
		stdout: inferencev1alpha1.MetalRuntimeStreamLogFile,
		stderr: inferencev1alpha1.MetalRuntimeStreamLogFile,
	}
	if output == nil {
		return streams
	}
	if output.Stdout != "" {
		streams.stdout = output.Stdout
	}
	if output.Stderr != "" {
		streams.stderr = output.Stderr
	}
	return streams
}

// anyToLogFile reports whether a stream goes to the engine's log file.
func (s engineStreams) anyToLogFile() bool {
	return s.stdout == inferencev1alpha1.MetalRuntimeStreamLogFile ||
		s.stderr == inferencev1alpha1.MetalRuntimeStreamLogFile
}

// anyDiscarded reports whether a stream is Discard.
func (s engineStreams) anyDiscarded() bool {
	return s.stdout == inferencev1alpha1.MetalRuntimeStreamDiscard ||
		s.stderr == inferencev1alpha1.MetalRuntimeStreamDiscard
}

// discardedOutputTail counts what an engine writes to its Discard streams
// and, until stopKeepingTail, holds the last processLogTailBytes of it, in
// memory only.
type discardedOutputTail struct {
	mu      sync.Mutex
	ring    []byte
	next    int
	wrapped bool
	// discardedBytes is every byte written, kept or not.
	discardedBytes int64

	sourceEnded     chan struct{}
	sourceEndedOnce sync.Once
}

func newDiscardedOutputTail() *discardedOutputTail {
	return &discardedOutputTail{ring: make([]byte, processLogTailBytes), sourceEnded: make(chan struct{})}
}

// Write counts what it is given and keeps its last processLogTailBytes
// while the tail is kept.
func (t *discardedOutputTail) Write(p []byte) (int, error) {
	written := len(p)
	t.mu.Lock()
	defer t.mu.Unlock()
	t.discardedBytes += int64(written)
	if t.ring == nil {
		return written, nil
	}
	if len(p) > len(t.ring) {
		p = p[len(p)-len(t.ring):]
	}
	for len(p) > 0 {
		n := copy(t.ring[t.next:], p)
		p = p[n:]
		t.next += n
		if t.next == len(t.ring) {
			t.next, t.wrapped = 0, true
		}
	}
	return written, nil
}

// stopKeepingTail drops what the tail holds and keeps nothing written from
// now on, only its count. Called once the engine is ready: from then on it
// serves requests, and its Discard streams may carry their content.
func (t *discardedOutputTail) stopKeepingTail() {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.ring, t.next, t.wrapped = nil, 0, false
}

// countOnceEnded returns how many bytes were discarded, once the source has
// ended or discardedOutputSourceEndWait has passed.
func (t *discardedOutputTail) countOnceEnded() int64 {
	t.waitForSourceEnd()
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.discardedBytes
}

func (t *discardedOutputTail) waitForSourceEnd() {
	select {
	case <-t.sourceEnded:
	case <-time.After(discardedOutputSourceEndWait):
	}
}

// endSource marks that nothing writes to the tail any more.
func (t *discardedOutputTail) endSource() {
	t.sourceEndedOnce.Do(func() { close(t.sourceEnded) })
}

// lastLines returns the tail's last n lines, once its source has ended or
// discardedOutputSourceEndWait has passed; "" after stopKeepingTail.
func (t *discardedOutputTail) lastLines(n int) string {
	t.waitForSourceEnd()
	t.mu.Lock()
	var kept []byte
	if t.wrapped {
		kept = append(append(kept, t.ring[t.next:]...), t.ring[:t.next]...)
	} else {
		kept = append(kept, t.ring[:t.next]...)
	}
	t.mu.Unlock()
	return lastLinesOf(kept, n)
}

// hostProcessOutput is the files a host process engine's stdout and stderr
// are written to: the log file for its LogFile streams and the named pipe
// for its Discard streams.
type hostProcessOutput struct {
	streams engineStreams
	// logPath and logFile are empty when no stream is LogFile.
	logPath string
	logFile *os.File
	// pipePath, pipeReader and pipeEngineEnd are empty when no stream is
	// Discard. The agent reads pipeReader; the engine writes pipeEngineEnd.
	pipePath      string
	pipeReader    *os.File
	pipeEngineEnd *os.File
}

// openHostProcessOutput opens what streams needs: the engine log at logPath
// (openEngineLog) and the named pipe at pipePath (openDiscardedOutputPipe).
func openHostProcessOutput(engine, logPath, pipePath string, streams engineStreams) (*hostProcessOutput, error) {
	output := &hostProcessOutput{streams: streams}
	if streams.anyToLogFile() {
		logFile, err := openEngineLog(engine, logPath)
		if err != nil {
			return nil, err
		}
		output.logPath, output.logFile = logPath, logFile
	}
	if streams.anyDiscarded() {
		reader, engineEnd, err := openDiscardedOutputPipe(engine, pipePath)
		if err != nil {
			output.close()
			return nil, err
		}
		output.pipePath, output.pipeReader, output.pipeEngineEnd = pipePath, reader, engineEnd
	}
	return output, nil
}

// stdout and stderr are the files the engine's streams are written to.
func (o *hostProcessOutput) stdout() *os.File { return o.fileOf(o.streams.stdout) }
func (o *hostProcessOutput) stderr() *os.File { return o.fileOf(o.streams.stderr) }

func (o *hostProcessOutput) fileOf(destination inferencev1alpha1.MetalRuntimeStreamDestination) *os.File {
	if destination == inferencev1alpha1.MetalRuntimeStreamDiscard {
		return o.pipeEngineEnd
	}
	return o.logFile
}

// closeEngineEnds closes the agent's handles on what the started engine
// holds: the log file and the pipe's engine end.
func (o *hostProcessOutput) closeEngineEnds() {
	if o.logFile != nil {
		_ = o.logFile.Close()
	}
	if o.pipeEngineEnd != nil {
		_ = o.pipeEngineEnd.Close()
	}
}

// close closes every handle and removes the pipe, for an engine that did not
// start.
func (o *hostProcessOutput) close() {
	o.closeEngineEnds()
	if o.pipeReader != nil {
		_ = o.pipeReader.Close()
		_ = os.Remove(o.pipePath)
	}
}

// drain copies the pipe into a new discardedOutputTail until the engine
// closes it, and returns the tail; nil when no stream is Discard.
func (o *hostProcessOutput) drain() *discardedOutputTail {
	if o.pipeReader == nil {
		return nil
	}
	tail := newDiscardedOutputTail()
	go drainDiscardedOutputPipe(o.pipeReader, o.pipePath, tail)
	return tail
}

// openDiscardedOutputPipe makes a named pipe, mode 0600, at path in place of
// what is there, and opens it twice: reader for the agent, and engineEnd for
// the engine. engineEnd is open for reading too, so the pipe keeps a reader
// while the agent is not running and the engine's writes wait instead of
// failing with EPIPE.
func openDiscardedOutputPipe(engine, path string) (reader, engineEnd *os.File, err error) {
	if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, nil, fmt.Errorf("failed to remove %s output pipe %s: %w", engine, path, err)
	}
	if err := syscall.Mkfifo(path, 0o600); err != nil {
		return nil, nil, fmt.Errorf("failed to make %s output pipe %s: %w", engine, path, err)
	}
	reader, err = openDiscardedOutputReader(path)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to open %s output pipe %s: %w", engine, path, err)
	}
	fd, err := syscall.Open(path, syscall.O_RDWR|syscall.O_NOFOLLOW|syscall.O_CLOEXEC, 0)
	if err != nil {
		_ = reader.Close()
		return nil, nil, fmt.Errorf("failed to open %s output pipe %s: %w", engine, path, err)
	}
	engineEnd = os.NewFile(uintptr(fd), path)
	readerInfo, readerErr := reader.Stat()
	engineEndInfo, engineEndErr := engineEnd.Stat()
	if readerErr != nil || engineEndErr != nil || !os.SameFile(readerInfo, engineEndInfo) {
		_ = reader.Close()
		_ = engineEnd.Close()
		return nil, nil, fmt.Errorf("%s output pipe %s was replaced while the agent opened it", engine, path)
	}
	return reader, engineEnd, nil
}

// openDiscardedOutputReader opens the named pipe at path for blocking reads
// without waiting for a writer to open it, and refuses a symlink or anything
// but a named pipe.
func openDiscardedOutputReader(path string) (*os.File, error) {
	fd, err := syscall.Open(path, syscall.O_RDONLY|syscall.O_NONBLOCK|syscall.O_NOFOLLOW|syscall.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	var stat syscall.Stat_t
	if err := syscall.Fstat(fd, &stat); err != nil {
		_ = syscall.Close(fd)
		return nil, err
	}
	if stat.Mode&syscall.S_IFMT != syscall.S_IFIFO {
		_ = syscall.Close(fd)
		return nil, fmt.Errorf("%s is not a named pipe", path)
	}
	if err := syscall.SetNonblock(fd, false); err != nil {
		_ = syscall.Close(fd)
		return nil, err
	}
	return os.NewFile(uintptr(fd), path), nil
}

// drainDiscardedOutputPipe copies reader into tail until every writer has
// closed the pipe, then removes the pipe at path unless a later start has
// replaced it.
func drainDiscardedOutputPipe(reader *os.File, path string, tail *discardedOutputTail) {
	_, _ = io.Copy(tail, reader)
	readerInfo, readerErr := reader.Stat()
	_ = reader.Close()
	if current, err := os.Lstat(path); readerErr == nil && err == nil && os.SameFile(readerInfo, current) {
		_ = os.Remove(path)
	}
	tail.endSource()
}

// followDiscardedOutputPipe opens the named pipe at path that an adopted
// engine, which has served requests, writes its Discard streams to, and
// drains it into a new tail that keeps only its count.
func followDiscardedOutputPipe(path string) (*discardedOutputTail, error) {
	reader, err := openDiscardedOutputReader(path)
	if err != nil {
		return nil, err
	}
	tail := newDiscardedOutputTail()
	tail.stopKeepingTail()
	go drainDiscardedOutputPipe(reader, path, tail)
	return tail, nil
}

// followAdoptedDiscardedOutput reopens the named pipe every adopted host
// process engine writes its Discard streams to, so the engine's writes stop
// waiting on a full pipe.
func (a *MetalAgent) followAdoptedDiscardedOutput() {
	a.mu.Lock()
	defer a.mu.Unlock()
	for key, p := range a.processes {
		if !p.Adopted || p.MetalRuntime == nil || p.MetalRuntime.DiscardedOutputPipe == "" ||
			p.discardedOutput != nil {
			continue
		}
		tail, err := followDiscardedOutputPipe(p.MetalRuntime.DiscardedOutputPipe)
		if err != nil {
			a.logger.Warnw("cannot reopen an adopted engine's discarded output pipe; "+
				"the engine blocks writing to it once the pipe is full",
				"key", key, "pipe", p.MetalRuntime.DiscardedOutputPipe, "error", err)
			continue
		}
		p.discardedOutput = tail
	}
}
