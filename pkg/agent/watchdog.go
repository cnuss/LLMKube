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
	"time"

	"go.uber.org/zap"
)

// MemoryWatchdogConfig holds configuration for the MemoryWatchdog.
type MemoryWatchdogConfig struct {
	Interval          time.Duration
	WarningThreshold  float64 // available fraction below which we warn (e.g. 0.20)
	CriticalThreshold float64 // available fraction below which we go critical (e.g. 0.10)
}

// MemoryStats holds a point-in-time snapshot of system and process memory.
type MemoryStats struct {
	TotalMemory     uint64
	AvailableMemory uint64
	WiredMemory     uint64
	// ProcessFootprint is each managed process's MemoryProvider.ProcessFootprint,
	// keyed by its key in MetalAgent.processes (namespace/name).
	ProcessFootprint map[string]uint64
	TotalFootprint   uint64
	// UnattributedVMs names VM engines whose guest memory could not be
	// found: their ProcessFootprint and TotalFootprint hold the VM process
	// alone, or nothing when the VM process could not be measured either.
	UnattributedVMs []string
	PressureLevel   MemoryPressureLevel
}

// normalSamplesBeforeRecovery is how many consecutive Normal samples the
// watchdog needs before it reports a return to Normal (30s at the default
// 10s interval). A level hovering around the Warning threshold would
// otherwise flap, and every reported return to Normal can restart evicted
// services.
const normalSamplesBeforeRecovery = 3

// MemoryWatchdog periodically samples system memory and per-process footprint,
// computes a pressure level, and updates Prometheus metrics. It calls
// onPressure on every sample at Warning or above, and with Normal once
// normalSamplesBeforeRecovery consecutive samples have been Normal after a
// higher level. After that, steady Normal samples call it only while
// wantNormal reports true. A sample whose available memory cannot be read has
// no level and is skipped.
type MemoryWatchdog struct {
	provider   MemoryProvider
	processes  func() []processMemInfo
	onPressure func(level MemoryPressureLevel, stats MemoryStats)
	config     MemoryWatchdogConfig
	logger     *zap.SugaredLogger
	// wantNormal, when set, asks for steady Normal samples too: the agent
	// sets it while evicted services wait for headroom to restart. Nil
	// means steady Normal samples stay silent.
	wantNormal func() bool
	// onEngineFootprints, when set, is called with every sample's
	// MemoryStats.ProcessFootprint, available memory read or not.
	onEngineFootprints func(footprints map[string]uint64)
	// containerFootprint, when set, measures a container engine by its
	// container's name; nil leaves container engines unmeasured.
	containerFootprint func(container string) (uint64, error)
	// lastLevel is the level last delivered to onPressure, and normalStreak
	// counts the consecutive Normal samples since the last higher one. Only
	// the goroutine running sample touches them.
	lastLevel    MemoryPressureLevel
	normalStreak int
	// unattributedLogged holds the VM processes whose missing guest memory
	// was logged, so it is logged once per process.
	unattributedLogged map[int]bool
	// rssFallbackLogged holds the processes measured by their RSS because
	// their footprint was errFootprintNotPermitted, so each is logged once.
	rssFallbackLogged map[int]bool
}

// processMemInfo is the minimal info needed to sample a process's footprint.
type processMemInfo struct {
	// Key is the process's key in MetalAgent.processes (namespace/name).
	Key  string
	Name string
	PID  int
	// VM is set for a spec.executor vz engine, whose guest memory is in
	// its VirtualMachine service process.
	VM bool
	// Container names a spec.executor podman engine's container, which
	// holds its processes; PID is 0 then.
	Container string
}

// NewMemoryWatchdog creates a new watchdog.
func NewMemoryWatchdog(
	provider MemoryProvider,
	processes func() []processMemInfo,
	onPressure func(level MemoryPressureLevel, stats MemoryStats),
	config MemoryWatchdogConfig,
	logger *zap.SugaredLogger,
) *MemoryWatchdog {
	return &MemoryWatchdog{
		provider:   provider,
		processes:  processes,
		onPressure: onPressure,
		config:     config,
		logger:     logger,
	}
}

// Run starts the watchdog loop. It blocks until ctx is cancelled.
func (w *MemoryWatchdog) Run(ctx context.Context) {
	ticker := time.NewTicker(w.config.Interval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			w.sample()
		}
	}
}

// sample performs one memory check cycle.
func (w *MemoryWatchdog) sample() {
	stats := MemoryStats{
		ProcessFootprint: make(map[string]uint64),
	}

	total, err := w.provider.TotalMemory()
	if err != nil {
		w.logger.Warnw("watchdog: failed to get total memory", "error", err)
		return
	}
	stats.TotalMemory = total

	avail, err := w.provider.AvailableMemory()
	availKnown := err == nil
	if err != nil {
		w.logger.Warnw("watchdog: failed to get available memory", "error", err)
	} else {
		stats.AvailableMemory = avail
		systemMemoryAvailableBytes.Set(float64(avail))
	}

	wired, err := w.provider.WiredMemory()
	if err != nil {
		w.logger.Debugw("watchdog: failed to get wired memory", "error", err)
	} else {
		stats.WiredMemory = wired
		systemMemoryWiredBytes.Set(float64(wired))
	}

	processes := w.processes()
	guestProcesses := w.vmGuestProcesses(processes)
	for _, p := range processes {
		footprint, footprintErr := w.engineFootprint(p)
		if footprintErr != nil {
			w.logger.Debugw("watchdog: failed to get process footprint",
				"name", p.Name, "pid", p.PID, "container", p.Container, "error", footprintErr)
			if p.VM {
				stats.UnattributedVMs = append(stats.UnattributedVMs, p.Name)
			}
			continue
		}
		if p.VM {
			guestFootprint, attributed := w.vmGuestFootprint(p, guestProcesses)
			if attributed {
				footprint += guestFootprint
			} else {
				stats.UnattributedVMs = append(stats.UnattributedVMs, p.Name)
			}
		}
		stats.ProcessFootprint[p.Key] = footprint
		stats.TotalFootprint += footprint
		processFootprintBytes.WithLabelValues(p.Name).Set(float64(footprint))
	}
	if w.onEngineFootprints != nil {
		w.onEngineFootprints(stats.ProcessFootprint)
	}

	// Without available memory the level is unknown: computing it from a
	// zero reads as Critical, which could evict a process on a sensor
	// error. Skip pressure evaluation for this sample, leaving the level
	// gauge, lastLevel and the callback untouched, so the next good sample
	// still compares against the last real level. It neither counts toward
	// nor breaks a run of Normal samples.
	if !availKnown {
		return
	}

	// Compute pressure level
	stats.PressureLevel = w.computePressure(stats)
	memoryPressureLevelGauge.Set(float64(stats.PressureLevel))

	if stats.PressureLevel >= MemoryPressureWarning {
		w.normalStreak = 0
		w.lastLevel = stats.PressureLevel
		w.logger.Warnw("memory pressure detected",
			"level", stats.PressureLevel.String(),
			"available", formatMemory(stats.AvailableMemory),
			"total", formatMemory(stats.TotalMemory),
			"wired", formatMemory(stats.WiredMemory),
			"totalFootprint", formatMemory(stats.TotalFootprint),
			"unattributedVMs", stats.UnattributedVMs,
		)
		if w.onPressure != nil {
			w.onPressure(stats.PressureLevel, stats)
		}
		return
	}

	if w.normalStreak < normalSamplesBeforeRecovery {
		w.normalStreak++
	}
	switch {
	case w.lastLevel >= MemoryPressureWarning && w.normalStreak >= normalSamplesBeforeRecovery:
		// The callback needs the return to Normal to undo what it did
		// under pressure: clearing eviction blocks (otherwise held until
		// the agent restarts) and setting MemoryPressure conditions back
		// to Normal.
		w.logger.Infow("memory pressure returned to normal",
			"previous", w.lastLevel.String(),
			"available", formatMemory(stats.AvailableMemory),
			"total", formatMemory(stats.TotalMemory),
		)
		w.lastLevel = MemoryPressureNormal
	case w.lastLevel == MemoryPressureNormal && w.wantNormal != nil && w.wantNormal():
		// Steady Normal, delivered so evicted services waiting for
		// headroom can be retried against fresh numbers.
	default:
		return
	}
	if w.onPressure != nil {
		w.onPressure(stats.PressureLevel, stats)
	}
}

// computePressure determines the pressure level from available/total ratio.
func (w *MemoryWatchdog) computePressure(stats MemoryStats) MemoryPressureLevel {
	if stats.TotalMemory == 0 {
		return MemoryPressureNormal
	}
	availFraction := float64(stats.AvailableMemory) / float64(stats.TotalMemory)

	if availFraction < w.config.CriticalThreshold {
		return MemoryPressureCritical
	}
	if availFraction < w.config.WarningThreshold {
		return MemoryPressureWarning
	}
	return MemoryPressureNormal
}

// vmGuestProcesses maps the VM engines among processes to their
// VirtualMachine service processes, or nil when the provider cannot or the
// lookup failed.
func (w *MemoryWatchdog) vmGuestProcesses(processes []processMemInfo) map[int][]int {
	var vmPIDs []int
	for _, p := range processes {
		if p.VM {
			vmPIDs = append(vmPIDs, p.PID)
		}
	}
	finder, ok := w.provider.(VMGuestMemoryProvider)
	if len(vmPIDs) == 0 || !ok {
		return nil
	}
	guests, err := finder.VMGuestProcesses(vmPIDs)
	if err != nil {
		w.logger.Warnw("watchdog: failed to find the VMs' guest memory processes", "error", err)
		return nil
	}
	return guests
}

// vmGuestFootprint is the footprint of the VM engine p's VirtualMachine
// service processes; attributed is false when none was found or one could
// not be read, which is logged once per VM process.
func (w *MemoryWatchdog) vmGuestFootprint(
	p processMemInfo, guestProcesses map[int][]int,
) (footprint uint64, attributed bool) {
	services := guestProcesses[p.PID]
	for _, service := range services {
		serviceFootprint, err := w.processFootprint(service)
		if err != nil {
			services = nil
			break
		}
		footprint += serviceFootprint
	}
	if len(services) > 0 {
		return footprint, true
	}
	if w.unattributedLogged == nil {
		w.unattributedLogged = map[int]bool{}
	}
	if !w.unattributedLogged[p.PID] {
		w.unattributedLogged[p.PID] = true
		w.logger.Warnw("watchdog: no VirtualMachine service process found for a VM engine; "+
			"its guest memory is not counted", "name", p.Name, "pid", p.PID)
	}
	return 0, false
}

// engineFootprint is the footprint of p: its container's for a container
// engine, its process's otherwise.
func (w *MemoryWatchdog) engineFootprint(p processMemInfo) (uint64, error) {
	if p.Container == "" {
		return w.processFootprint(p.PID)
	}
	if w.containerFootprint == nil {
		return 0, errors.New("the watchdog measures no containers")
	}
	return w.containerFootprint(p.Container)
}

// processFootprint is the provider's ProcessFootprint of pid. A process whose
// footprint is errFootprintNotPermitted is measured by its RSS, when the
// provider has it, which leaves out its GPU memory; that is logged once per
// process.
func (w *MemoryWatchdog) processFootprint(pid int) (uint64, error) {
	footprint, err := w.provider.ProcessFootprint(pid)
	if !errors.Is(err, errFootprintNotPermitted) {
		return footprint, err
	}
	rssProvider, ok := w.provider.(processRSSProvider)
	if !ok {
		return 0, err
	}
	rss, rssErr := rssProvider.ProcessRSS(pid)
	if rssErr != nil {
		return 0, errors.Join(err, rssErr)
	}
	if w.rssFallbackLogged == nil {
		w.rssFallbackLogged = map[int]bool{}
	}
	if !w.rssFallbackLogged[pid] {
		w.rssFallbackLogged[pid] = true
		w.logger.Warnw("watchdog: measuring a process by its RSS, which leaves out its GPU memory",
			"pid", pid, "error", err)
	}
	return rss, nil
}
