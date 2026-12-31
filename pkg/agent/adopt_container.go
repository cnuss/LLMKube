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
	"errors"
	"os"
	"time"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// adoptContainer adopts the container engine of rec, left by a previous
// agent process: podman's conmon, not the agent, supervises it, so it
// survives an agent restart, but not a host reboot. A container that is gone
// leaves nothing to adopt; one that stopped, whose labels say it runs another
// spec or image than its record, whose MetalRuntime was deleted, or that is
// bound for another agent mode is stopped and removed. A record that predates
// its engine's start takes the spec hash, image digest and Model weights
// digest from the container's labels.
func (a *MetalAgent) adoptContainer(ctx context.Context, rec engineRecord, hailoProbes *hailoDaemonProbes) (
	outcome string, keepRecord bool) {
	key := rec.Namespace + "/" + rec.Name
	container := rec.MetalRuntime.Container
	if a.containers == nil {
		a.logger.Warnw("cannot adopt a container engine without podman; keeping its record",
			"key", key, "container", container.Name, "reason", a.containersUnavailable)
		return adoptionDiscarded, true
	}
	state, err := a.containers.Inspect(ctx, container.Name)
	switch {
	case errors.Is(err, errContainerNotFound):
		return adoptionDiscarded, false
	case err != nil:
		if ctx.Err() != nil {
			return adoptionInterrupted, true
		}
		a.logger.Warnw("cannot inspect a container engine; keeping its record",
			"key", key, "container", container.Name, "error", err)
		return adoptionDiscarded, true
	case state.ID != container.ID:
		// Another container holds the name: removeStrayContainers judges it.
		return adoptionDiscarded, false
	case !state.Running:
		return a.stopUnwantedContainer(rec, "not running")
	case !containerLabelsMatch(state.Labels, &rec):
		return a.stopUnwantedContainer(rec, "labels differ from its record")
	case a.metalRuntimeGoneAtAdoption(ctx, rec):
		return a.stopUnwantedContainer(rec, "MetalRuntime deleted")
	case rec.BindHost != resolveBindHost(a.engineBindHost()):
		return a.stopUnwantedContainer(rec, "bound for another agent mode")
	}
	healthy := true
	if !a.serving(ctx, rec) {
		if ctx.Err() != nil {
			return adoptionInterrupted, true
		}
		if rec.State != engineRecordRunning {
			return a.stopUnwantedContainer(rec, "not serving")
		}
		healthy = false
	}
	a.storeAdopted(rec, healthy, adoptedHailo(rec, hailoProbes))
	return adoptionAdopted, false
}

// containerLabelsMatch reports whether a container's labels name rec's
// service and carry the spec hash, image digest and Model weights digest rec
// holds. A digest rec does not hold yet is taken from the labels.
func containerLabelsMatch(labels map[string]string, rec *engineRecord) bool {
	if labels[inferencev1alpha1.LabelManagedBy] != inferencev1alpha1.ManagedByMetalAgent ||
		labels[containerLabelNamespace] != rec.Namespace || labels[containerLabelName] != rec.Name {
		return false
	}
	for _, field := range []struct {
		recorded *string
		label    string
	}{
		{&rec.SpecHash, containerLabelSpecHash},
		{&rec.EngineImageDigest, containerLabelImageDigest},
		{&rec.ModelWeightsDigest, containerLabelModelWeightsDigest},
	} {
		switch {
		case *field.recorded == "":
			*field.recorded = labels[field.label]
		case *field.recorded != labels[field.label]:
			return false
		}
	}
	return true
}

// stopUnwantedContainer stops and removes a container engine that is ours
// but not adopted. Its record goes once the container is gone; one that may
// still run keeps its record for a later stop.
func (a *MetalAgent) stopUnwantedContainer(rec engineRecord, why string) (outcome string, keepRecord bool) {
	container := rec.MetalRuntime.Container
	if err := a.stopContainerEngine(container, rec.MetalRuntime.gracePeriod()); err != nil {
		a.logger.Warnw("failed to stop a container engine the agent does not adopt; keeping its record",
			"key", rec.Namespace+"/"+rec.Name, "container", container.Name, "reason", why, "error", err)
		return adoptionStopped, true
	}
	a.logger.Infow("stopped a container engine the agent does not adopt",
		"key", rec.Namespace+"/"+rec.Name, "container", container.Name, "reason", why)
	return adoptionStopped, false
}

// containerManagedByLabel selects the containers the agent runs.
var containerManagedByLabel = inferencev1alpha1.LabelManagedBy + "=" + inferencev1alpha1.ManagedByMetalAgent

// removeStrayContainers stops and removes every container labeled with this
// agent's state directory that no adopted engine runs in: one whose record is
// gone, or that a start left behind before its record was written.
// startAdoption runs it after adoption, before the watcher starts any engine.
func (a *MetalAgent) removeStrayContainers(ctx context.Context) {
	if a.containers == nil {
		return
	}
	labeled, err := a.containers.ListLabeled(ctx, containerManagedByLabel)
	if err != nil {
		a.logger.Warnw("cannot list the agent's containers to remove strays", "error", err)
		return
	}
	adopted := map[string]bool{}
	a.mu.RLock()
	for _, p := range a.processes {
		if p.MetalRuntime != nil && p.MetalRuntime.Container != nil {
			adopted[p.MetalRuntime.Container.ID] = true
		}
	}
	a.mu.RUnlock()
	for _, state := range labeled {
		if state.Labels[containerLabelStateDir] != a.containerStateDir || adopted[state.ID] {
			continue
		}
		if err := stopEngineContainer(ctx, a.containers, state.ID, stopGracePeriod); err != nil {
			a.logger.Warnw("failed to remove a container no engine record names",
				"container", state.Name, "error", err)
			continue
		}
		a.logger.Infow("removed a container no engine record names", "container", state.Name,
			"key", state.Labels[containerLabelNamespace]+"/"+state.Labels[containerLabelName])
	}
}

// watchAdoptedContainers follows the output and the exit of every adopted
// container engine, as startContainer does for one it starts: the output is
// appended to the engine's log from now on, and the exit is handled at once
// (watchEngineExit).
func (a *MetalAgent) watchAdoptedContainers(ctx context.Context) {
	if a.containers == nil {
		return
	}
	a.mu.RLock()
	adopted := map[string]*ManagedProcess{}
	for key, p := range a.processes {
		if p.Adopted && p.MetalRuntime != nil && p.MetalRuntime.Container != nil && p.exit == nil {
			adopted[key] = p
		}
	}
	a.mu.RUnlock()
	now := time.Now()
	for key, p := range adopted {
		container := p.MetalRuntime.Container.Name
		a.followAdoptedContainerLogs(key, p, container, now)
		exit, err := a.containers.WatchExit(container)
		if err != nil {
			a.logger.Warnw("no exit watch for an adopted container engine; its probes detect its exit",
				"key", key, "container", container, "error", err)
			continue
		}
		a.mu.Lock()
		tracked := a.processes[key] == p
		if tracked {
			p.exit = exit
		}
		a.mu.Unlock()
		if tracked {
			a.watchEngineExit(ctx, key, p)
		}
	}
}

// followAdoptedContainerLogs appends container's output from since to p's
// log. A container with a Discard stream, which podman keeps no log of, is
// attached to instead: its LogFile stream is appended to p's log and its
// Discard stream counted, from now on.
func (a *MetalAgent) followAdoptedContainerLogs(key string, p *ManagedProcess, container string, since time.Time) {
	streams := newEngineStreams(p.MetalRuntime.Output)
	if p.logPath == "" && !streams.anyDiscarded() {
		return
	}
	var logFile *os.File
	if p.logPath != "" {
		var err error
		if logFile, err = appendNoFollow(p.logPath); err != nil {
			a.logger.Warnw("cannot append to an adopted container engine's log",
				"key", key, "log", p.logPath, "error", err)
			return
		}
		defer func() { _ = logFile.Close() }()
	}
	if streams.anyDiscarded() {
		a.attachAdoptedContainer(key, p, container, streams, logFile)
		return
	}
	if err := a.containers.FollowLogs(container, since, logFile); err != nil {
		a.logger.Warnw("cannot copy an adopted container engine's output to its log",
			"key", key, "container", container, "error", err)
	}
}

// attachAdoptedContainer copies container's output to logFile and a new
// count of its Discard streams, which p keeps; the engine has served
// requests, so nothing of them is kept.
func (a *MetalAgent) attachAdoptedContainer(key string, p *ManagedProcess, container string, streams engineStreams,
	logFile *os.File) {
	discarded := newDiscardedOutputTail()
	discarded.stopKeepingTail()
	stdout, stderr := containerOutputWriters(streams, logFile, discarded)
	attached, err := a.containers.Attach(container, stdout, stderr)
	if err != nil {
		a.logger.Warnw("cannot attach to an adopted container engine's output",
			"key", key, "container", container, "error", err)
		return
	}
	go func() { <-attached.done; discarded.endSource() }()
	a.mu.Lock()
	if a.processes[key] == p {
		p.discardedOutput = discarded
	}
	a.mu.Unlock()
}
