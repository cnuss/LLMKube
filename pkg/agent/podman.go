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
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

// podmanCommandTimeout bounds each podman command that returns at once: an
// inspect, a list, a remove, podman info, podman top. A pull, a run and a stop
// get their own bounds.
const podmanCommandTimeout = 30 * time.Second

// podmanPullTimeout bounds one podman pull.
const podmanPullTimeout = 30 * time.Minute

// podmanRunTimeout bounds one podman run --detach, which creates and starts
// the container from a pulled image.
const podmanRunTimeout = 2 * time.Minute

// errContainerNotFound marks a container podman does not have.
var errContainerNotFound = errors.New("no such container")

// containerState is what podman inspect reports about one container.
type containerState struct {
	ID      string
	Name    string
	Running bool
	// PID is the host PID of the container's first process; 0 when it is
	// not running.
	PID int
	// CgroupPath is the container's cgroup below the cgroup v2 mount; empty
	// when podman gives it none.
	CgroupPath string
	ExitCode   int
	Labels     map[string]string
}

// containerRuntime runs engine containers. podmanCLI implements it with the
// podman command line, as the agent's own user.
type containerRuntime interface {
	// Pull pulls image, a reference pinned by digest.
	Pull(ctx context.Context, image string) error
	// ImageCommand is the Cmd of a pulled image's config.
	ImageCommand(ctx context.Context, image string) ([]string, error)
	// Run runs podman with args, podman run --detach or podman create, and
	// returns the container's ID. A CDI device no host CDI spec defines is a
	// *ContainerDeviceNotAvailableError.
	Run(ctx context.Context, args []string) (string, error)
	// StartAttached starts a created container attached to its output,
	// copied to stdout and stderr, and reports its exit: done closes once it
	// stops.
	StartAttached(container string, stdout, stderr io.Writer) (*childExit, error)
	// Attach copies a running container's output from now on to stdout and
	// stderr; done closes once the copy ends.
	Attach(container string, stdout, stderr io.Writer) (*childExit, error)
	// Inspect reports container, by name or ID, or errContainerNotFound.
	Inspect(ctx context.Context, container string) (containerState, error)
	// ListLabeled reports every container, running or not, that carries
	// label (key=value).
	ListLabeled(ctx context.Context, label string) ([]containerState, error)
	// Stop stops container: SIGTERM, and SIGKILL after grace. A stopped
	// container is no error; a missing one is errContainerNotFound.
	Stop(ctx context.Context, container string, grace time.Duration) error
	// Remove removes container; a missing one is no error.
	Remove(ctx context.Context, container string) error
	// WatchExit reports container's exit: done closes once it stops.
	WatchExit(container string) (*childExit, error)
	// FollowLogs appends container's output from since (all of it when
	// zero) to log until the container stops. log may be closed once it
	// returns.
	FollowLogs(container string, since time.Time, log *os.File) error
	// ProcessIDs are the host PIDs of the processes in container.
	ProcessIDs(ctx context.Context, container string) ([]int, error)
	// CgroupControllers are the cgroup controllers podman can set limits
	// with, for the agent's user.
	CgroupControllers(ctx context.Context) ([]string, error)
}

// ContainerDeviceNotAvailableError is a podman run refused because a CDI
// device it names is in no CDI spec on the host.
type ContainerDeviceNotAvailableError struct {
	Devices []string
	Message string
}

func (e *ContainerDeviceNotAvailableError) Error() string {
	return fmt.Sprintf("the host's CDI specs (/etc/cdi, /run/cdi) define no device %s: %s",
		strings.Join(e.Devices, ", "), e.Message)
}

// podmanUnresolvableDevices is how podman run reports a CDI device no spec
// defines.
const podmanUnresolvableDevices = "unresolvable CDI devices"

// podmanCommandError is a podman command that failed, with its stderr.
type podmanCommandError struct {
	Subcommand string
	Stderr     string
	Err        error
}

func (e *podmanCommandError) Error() string {
	if e.Stderr == "" {
		return fmt.Sprintf("podman %s: %v", e.Subcommand, e.Err)
	}
	return fmt.Sprintf("podman %s: %v: %s", e.Subcommand, e.Err, e.Stderr)
}

func (e *podmanCommandError) Unwrap() error { return e.Err }

// podmanCLI is containerRuntime over the podman command at program.
type podmanCLI struct {
	program string
}

// output runs podman with args and returns its stdout.
func (p podmanCLI) output(ctx context.Context, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, p.program, args...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	stdout, err := cmd.Output()
	if err != nil {
		return stdout, &podmanCommandError{Subcommand: args[0], Stderr: strings.TrimSpace(stderr.String()), Err: err}
	}
	return stdout, nil
}

func (p podmanCLI) Pull(ctx context.Context, image string) error {
	ctx, cancel := context.WithTimeout(ctx, podmanPullTimeout)
	defer cancel()
	_, err := p.output(ctx, "pull", "--quiet", image)
	return err
}

func (p podmanCLI) ImageCommand(ctx context.Context, image string) ([]string, error) {
	ctx, cancel := context.WithTimeout(ctx, podmanCommandTimeout)
	defer cancel()
	out, err := p.output(ctx, "image", "inspect", "--format", "{{json .Config.Cmd}}", image)
	if err != nil {
		return nil, err
	}
	var command []string
	if err := json.Unmarshal(bytes.TrimSpace(out), &command); err != nil {
		return nil, fmt.Errorf("podman image inspect %s: Cmd %q: %w", image, out, err)
	}
	return command, nil
}

func (p podmanCLI) Run(ctx context.Context, args []string) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, podmanRunTimeout)
	defer cancel()
	out, err := p.output(ctx, args...)
	var commandErr *podmanCommandError
	if errors.As(err, &commandErr) && strings.Contains(commandErr.Stderr, podmanUnresolvableDevices) {
		return "", &ContainerDeviceNotAvailableError{Devices: runArgsDevices(args), Message: commandErr.Stderr}
	}
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}

// runArgsDevices are the --device values of podman run's args.
func runArgsDevices(args []string) []string {
	var devices []string
	for i, arg := range args {
		if arg == "--device" && i+1 < len(args) {
			devices = append(devices, args[i+1])
		}
	}
	return devices
}

// podmanInspect is the part of podman container inspect's JSON the agent
// reads.
type podmanInspect struct {
	ID    string `json:"Id"`
	Name  string `json:"Name"`
	State struct {
		Running    bool   `json:"Running"`
		Pid        int    `json:"Pid"`
		ExitCode   int    `json:"ExitCode"`
		CgroupPath string `json:"CgroupPath"`
	} `json:"State"`
	Config struct {
		Labels map[string]string `json:"Labels"`
	} `json:"Config"`
}

func (p podmanCLI) inspect(ctx context.Context, containers ...string) ([]containerState, error) {
	ctx, cancel := context.WithTimeout(ctx, podmanCommandTimeout)
	defer cancel()
	out, err := p.output(ctx, append([]string{"container", "inspect"}, containers...)...)
	var commandErr *podmanCommandError
	if errors.As(err, &commandErr) && strings.Contains(strings.ToLower(commandErr.Stderr), errContainerNotFound.Error()) {
		return nil, fmt.Errorf("container %s: %w", strings.Join(containers, ", "), errContainerNotFound)
	}
	if err != nil {
		return nil, err
	}
	var inspected []podmanInspect
	if err := json.Unmarshal(out, &inspected); err != nil {
		return nil, fmt.Errorf("podman container inspect: %w", err)
	}
	states := make([]containerState, 0, len(inspected))
	for _, c := range inspected {
		states = append(states, containerState{
			ID: c.ID, Name: strings.TrimPrefix(c.Name, "/"), Running: c.State.Running, PID: c.State.Pid,
			CgroupPath: c.State.CgroupPath, ExitCode: c.State.ExitCode, Labels: c.Config.Labels,
		})
	}
	return states, nil
}

func (p podmanCLI) Inspect(ctx context.Context, container string) (containerState, error) {
	states, err := p.inspect(ctx, container)
	if err != nil {
		return containerState{}, err
	}
	if len(states) != 1 {
		return containerState{}, fmt.Errorf("container %s: %w", container, errContainerNotFound)
	}
	return states[0], nil
}

func (p podmanCLI) ListLabeled(ctx context.Context, label string) ([]containerState, error) {
	listCtx, cancel := context.WithTimeout(ctx, podmanCommandTimeout)
	defer cancel()
	out, err := p.output(listCtx, "ps", "--all", "--quiet", "--no-trunc", "--filter", "label="+label)
	if err != nil {
		return nil, err
	}
	ids := strings.Fields(string(out))
	if len(ids) == 0 {
		return nil, nil
	}
	return p.inspect(ctx, ids...)
}

func (p podmanCLI) Stop(ctx context.Context, container string, grace time.Duration) error {
	seconds := max(int(math.Ceil(grace.Seconds())), 1)
	ctx, cancel := context.WithTimeout(ctx, time.Duration(seconds)*time.Second+podmanCommandTimeout)
	defer cancel()
	_, err := p.output(ctx, "stop", "--time", strconv.Itoa(seconds), container)
	var commandErr *podmanCommandError
	if errors.As(err, &commandErr) && strings.Contains(strings.ToLower(commandErr.Stderr), errContainerNotFound.Error()) {
		return fmt.Errorf("container %s: %w", container, errContainerNotFound)
	}
	return err
}

func (p podmanCLI) Remove(ctx context.Context, container string) error {
	ctx, cancel := context.WithTimeout(ctx, podmanCommandTimeout)
	defer cancel()
	_, err := p.output(ctx, "rm", "--force", "--ignore", container)
	return err
}

func (p podmanCLI) WatchExit(container string) (*childExit, error) {
	cmd := exec.Command(p.program, "wait", container)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("podman wait %s: %w", container, err)
	}
	exit := &childExit{done: make(chan struct{})}
	go func() {
		err := cmd.Wait()
		code := strings.TrimSpace(stdout.String())
		switch {
		case err != nil:
			exit.err = &podmanCommandError{Subcommand: "wait", Stderr: strings.TrimSpace(stderr.String()), Err: err}
		case code != "0":
			exit.err = fmt.Errorf("container exit status %s", code)
		}
		close(exit.done)
	}()
	return exit, nil
}

func (p podmanCLI) StartAttached(container string, stdout, stderr io.Writer) (*childExit, error) {
	return p.attachedCommand(stdout, stderr, "start", "--attach", "--sig-proxy=false", container)
}

func (p podmanCLI) Attach(container string, stdout, stderr io.Writer) (*childExit, error) {
	return p.attachedCommand(stdout, stderr, "attach", "--no-stdin", "--sig-proxy=false", container)
}

// attachedCommand runs podman with args, a command attached to a
// container's output, with its stdout and stderr copied to stdout and
// stderr, and reports its end, whose exit status is the container's.
func (p podmanCLI) attachedCommand(stdout, stderr io.Writer, args ...string) (*childExit, error) {
	cmd := exec.Command(p.program, args...)
	cmd.Stdout, cmd.Stderr = stdout, stderr
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("podman %s: %w", strings.Join(args, " "), err)
	}
	exit := &childExit{done: make(chan struct{})}
	go func() {
		err := cmd.Wait()
		var exitErr *exec.ExitError
		switch {
		case errors.As(err, &exitErr):
			exit.err = fmt.Errorf("container exit status %d", exitErr.ExitCode())
		case err != nil:
			exit.err = &podmanCommandError{Subcommand: args[0], Err: err}
		}
		close(exit.done)
	}()
	return exit, nil
}

func (p podmanCLI) FollowLogs(container string, since time.Time, log *os.File) error {
	args := []string{"logs", "--follow"}
	if !since.IsZero() {
		args = append(args, "--since", since.UTC().Format(time.RFC3339))
	}
	cmd := exec.Command(p.program, append(args, container)...)
	cmd.Stdout, cmd.Stderr = log, log
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("podman logs %s: %w", container, err)
	}
	go func() { _ = cmd.Wait() }()
	return nil
}

func (p podmanCLI) ProcessIDs(ctx context.Context, container string) ([]int, error) {
	ctx, cancel := context.WithTimeout(ctx, podmanCommandTimeout)
	defer cancel()
	out, err := p.output(ctx, "top", container, "hpid")
	if err != nil {
		return nil, err
	}
	return parsePodmanTopPIDs(string(out))
}

// parsePodmanTopPIDs reads the PIDs of podman top's hpid column, below its
// HPID header.
func parsePodmanTopPIDs(out string) ([]int, error) {
	var pids []int
	for i, line := range strings.Split(strings.TrimSpace(out), "\n") {
		field := strings.TrimSpace(line)
		if i == 0 && field == "HPID" {
			continue
		}
		if field == "" {
			continue
		}
		pid, err := strconv.Atoi(field)
		if err != nil {
			return nil, fmt.Errorf("podman top: PID %q: %w", field, err)
		}
		pids = append(pids, pid)
	}
	return pids, nil
}

func (p podmanCLI) CgroupControllers(ctx context.Context) ([]string, error) {
	ctx, cancel := context.WithTimeout(ctx, podmanCommandTimeout)
	defer cancel()
	out, err := p.output(ctx, "info", "--format", "{{json .Host.CgroupControllers}}")
	if err != nil {
		return nil, err
	}
	var controllers []string
	if err := json.Unmarshal(bytes.TrimSpace(out), &controllers); err != nil {
		return nil, fmt.Errorf("podman info: cgroup controllers %q: %w", out, err)
	}
	return controllers, nil
}
