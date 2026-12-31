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
	"context"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"
)

// fakeContainers is containerRuntime over an in-memory set of containers.
// Every call is recorded in calls as "<command> <argument>".
type fakeContainers struct {
	mu         sync.Mutex
	calls      []string
	containers map[string]*containerState
	exits      map[string]*childExit
	runArgs    [][]string
	// runErr, when set, is what Run returns, creating no container.
	runErr error
	// exitOnRun makes a container stop as soon as it runs.
	exitOnRun bool
	// imageCommand is every image's Cmd.
	imageCommand []string
	pids         []int
	controllers  []string
	nextID       int
	// attaches are the copies Attach started, which end with the container.
	attaches map[string]*childExit
}

func newFakeContainers() *fakeContainers {
	return &fakeContainers{containers: map[string]*containerState{}, exits: map[string]*childExit{},
		attaches: map[string]*childExit{}}
}

func (f *fakeContainers) record(call string) {
	f.calls = append(f.calls, call)
}

// callLog is a copy of calls.
func (f *fakeContainers) callLog() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.calls...)
}

// add puts a container in the set, as a previous agent process left it.
func (f *fakeContainers) add(state containerState) {
	f.mu.Lock()
	defer f.mu.Unlock()
	copied := state
	f.containers[state.Name] = &copied
}

// lookupLocked finds container by name or ID.
func (f *fakeContainers) lookupLocked(container string) *containerState {
	if c, ok := f.containers[container]; ok {
		return c
	}
	for _, c := range f.containers {
		if c.ID == container {
			return c
		}
	}
	return nil
}

func (f *fakeContainers) Pull(_ context.Context, image string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.record("pull " + image)
	return nil
}

func (f *fakeContainers) ImageCommand(_ context.Context, image string) ([]string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.record("image-command " + image)
	return append([]string(nil), f.imageCommand...), nil
}

func (f *fakeContainers) Run(_ context.Context, args []string) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.runArgs = append(f.runArgs, append([]string(nil), args...))
	name := runArgValue(args, "--name")
	created := len(args) > 0 && args[0] == "create"
	if created {
		f.record("create " + name)
	} else {
		f.record("run " + name)
	}
	if f.runErr != nil {
		return "", f.runErr
	}
	if f.lookupLocked(name) != nil {
		return "", fmt.Errorf("podman run: the container name %q is already in use", name)
	}
	f.nextID++
	labels := map[string]string{}
	for i, arg := range args {
		if arg == "--label" && i+1 < len(args) {
			key, value, _ := strings.Cut(args[i+1], "=")
			labels[key] = value
		}
	}
	id := fmt.Sprintf("ctr-%d", f.nextID)
	f.containers[name] = &containerState{ID: id, Name: name, Running: !created && !f.exitOnRun, PID: 9000 + f.nextID,
		Labels: labels}
	return id, nil
}

// runArgValue is the value after flag in args.
func runArgValue(args []string, flag string) string {
	for i, arg := range args {
		if arg == flag && i+1 < len(args) {
			return args[i+1]
		}
	}
	return ""
}

func (f *fakeContainers) Inspect(_ context.Context, container string) (containerState, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	c := f.lookupLocked(container)
	if c == nil {
		return containerState{}, fmt.Errorf("container %s: %w", container, errContainerNotFound)
	}
	return *c, nil
}

func (f *fakeContainers) ListLabeled(_ context.Context, label string) ([]containerState, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	key, value, _ := strings.Cut(label, "=")
	var states []containerState
	for _, c := range f.containers {
		if c.Labels[key] == value {
			states = append(states, *c)
		}
	}
	return states, nil
}

func (f *fakeContainers) Stop(_ context.Context, container string, _ time.Duration) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.record("stop " + container)
	c := f.lookupLocked(container)
	if c == nil {
		return fmt.Errorf("container %s: %w", container, errContainerNotFound)
	}
	c.Running = false
	if exit, ok := f.exits[c.Name]; ok {
		select {
		case <-exit.done:
		default:
			exit.err = fmt.Errorf("container exit status 143")
			close(exit.done)
		}
	}
	f.endAttachLocked(c.Name)
	return nil
}

// endAttachLocked ends the copy Attach started for container.
func (f *fakeContainers) endAttachLocked(container string) {
	if attached, ok := f.attaches[container]; ok {
		select {
		case <-attached.done:
		default:
			close(attached.done)
		}
	}
}

func (f *fakeContainers) Remove(_ context.Context, container string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.record("rm " + container)
	if c := f.lookupLocked(container); c != nil {
		delete(f.containers, c.Name)
	}
	return nil
}

func (f *fakeContainers) WatchExit(container string) (*childExit, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	exit := &childExit{done: make(chan struct{})}
	if c := f.lookupLocked(container); c == nil || !c.Running {
		exit.err = fmt.Errorf("container exit status 1")
		close(exit.done)
	}
	f.exits[container] = exit
	return exit, nil
}

// exitContainer stops container as if its engine exited by itself.
func (f *fakeContainers) exitContainer(container string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if c := f.lookupLocked(container); c != nil {
		c.Running = false
	}
	if exit, ok := f.exits[container]; ok {
		exit.err = fmt.Errorf("container exit status 1")
		close(exit.done)
	}
	f.endAttachLocked(container)
}

// StartAttached starts a created container, writes "output of <container>"
// to stdout and "errors of <container>" to stderr, and reports the exit as
// WatchExit does.
func (f *fakeContainers) StartAttached(container string, stdout, stderr io.Writer) (*childExit, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.record("start-attached " + container)
	c := f.lookupLocked(container)
	if c == nil {
		return nil, fmt.Errorf("container %s: %w", container, errContainerNotFound)
	}
	c.Running = !f.exitOnRun
	_, _ = fmt.Fprintf(stdout, "output of %s\n", container)
	_, _ = fmt.Fprintf(stderr, "errors of %s\n", container)
	exit := &childExit{done: make(chan struct{})}
	if !c.Running {
		exit.err = fmt.Errorf("container exit status 1")
		close(exit.done)
	}
	f.exits[container] = exit
	return exit, nil
}

// Attach writes "attached output of <container>" to stdout and "attached
// errors of <container>" to stderr; the copy ends when the container stops.
func (f *fakeContainers) Attach(container string, stdout, stderr io.Writer) (*childExit, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.record("attach " + container)
	_, _ = fmt.Fprintf(stdout, "attached output of %s\n", container)
	_, _ = fmt.Fprintf(stderr, "attached errors of %s\n", container)
	attached := &childExit{done: make(chan struct{})}
	if c := f.lookupLocked(container); c == nil || !c.Running {
		close(attached.done)
	}
	f.attaches[container] = attached
	return attached, nil
}

func (f *fakeContainers) FollowLogs(container string, _ time.Time, log *os.File) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.record("logs " + container)
	_, err := fmt.Fprintf(log, "output of %s\n", container)
	return err
}

func (f *fakeContainers) ProcessIDs(_ context.Context, container string) ([]int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.record("top " + container)
	return append([]int(nil), f.pids...), nil
}

func (f *fakeContainers) CgroupControllers(context.Context) ([]string, error) {
	return f.controllers, nil
}
