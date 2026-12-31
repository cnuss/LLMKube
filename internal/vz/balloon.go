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
	"time"

	"github.com/defilantech/llmkube/internal/vz/guestrun"
)

// The VM's memory balloon takes guest memory the guest is not using back
// for the host. VZ exposes no free page reporting, only a target size, so
// the VM process sets the target from the guest's memory reports. It works
// from MemAvailable and from what the balloon actually holds in each
// report: MemTotal is no measure of the guest's use, since with
// deflate-on-OOM it still counts the balloon's pages.
//
// It takes memory only from an idle engine, a step at a time, each step
// after the guest took in the last: pages an engine touches while it serves
// stay touched, so a shrink under load reclaims nothing and leaves the
// guest short. It gives all the memory back at once when the guest runs
// short or its use jumps, and then holds off shrinking, longer each time
// that repeats.
const (
	// balloonMinimumMarginBytes and balloonMarginFraction set the memory the
	// guest keeps available: the larger of the two, of the VM's memory for
	// the fraction.
	balloonMinimumMarginBytes = 512 << 20
	balloonMarginFraction     = 8
	// balloonShrinkStepBytes is the memory one shrink takes. A shrink
	// waits until the guest has the margin, a step and
	// balloonShrinkHeadroomBytes available, so it leaves the guest above
	// the margin.
	balloonShrinkStepBytes     = 256 << 20
	balloonShrinkHeadroomBytes = 64 << 20
	// balloonShrinkInterval is the least time between shrinks, and after
	// the VM starts before the first.
	balloonShrinkInterval = 20 * time.Second
	// balloonSettledToleranceBytes is how far what the balloon holds may be
	// from what the target asks for and still count as settled.
	balloonSettledToleranceBytes = 64 << 20
	// balloonUseJumpBytes is a rise in the guest's use between two reports
	// that gives the memory back: a request taking memory faster than the
	// margin covers.
	balloonUseJumpBytes = 256 << 20
	// The engine is idle when its CPU time grew by at most
	// balloonIdleCPUFraction of one CPU over balloonIdleWindow: llama-server
	// burns CPU on every token it serves, even with the GPU doing the
	// math.
	balloonIdleWindow      = 30 * time.Second
	balloonIdleCPUFraction = 0.02
	// After a give-back no shrink comes for balloonGiveBackBackoff, doubled
	// for each give-back within balloonGiveBackResetAfter of the last, up
	// to balloonGiveBackBackoffMax.
	balloonGiveBackBackoff    = 5 * time.Minute
	balloonGiveBackBackoffMax = time.Hour
	balloonGiveBackResetAfter = time.Hour
	// balloonTargetGranularity is the unit VZ takes the target in.
	balloonTargetGranularity = 1 << 20
)

// balloonCPUSample is the engine's CPU time at a report.
type balloonCPUSample struct {
	at             time.Time
	cpuNanoseconds uint64
}

// balloonPolicy decides the balloon's target: the VM memory the guest
// keeps; the balloon holds the rest.
type balloonPolicy struct {
	// configuredBytes is the VM's memory, the target's ceiling.
	configuredBytes uint64
	// minimumBytes is VZ's minimumAllowedMemorySize, the target's floor.
	minimumBytes uint64
	targetBytes  uint64
	lastShrink   time.Time
	// lastUseBytes is the guest's use at the last report, MemAvailable and
	// the balloon aside; 0 before the first.
	lastUseBytes uint64
	cpuSamples   []balloonCPUSample
	// lastGiveBack, backoff and shrinkAfter hold shrinks off after a
	// give-back.
	lastGiveBack time.Time
	backoff      time.Duration
	shrinkAfter  time.Time
}

func newBalloonPolicy(configuredBytes, minimumBytes uint64, started time.Time) *balloonPolicy {
	return &balloonPolicy{
		configuredBytes: configuredBytes, minimumBytes: min(minimumBytes, configuredBytes),
		targetBytes: configuredBytes, lastShrink: started,
	}
}

// next is the target after memory, reported at now. changed is false when
// the target stays; shrink is set when it drops, so the guest compacts its
// memory first.
func (p *balloonPolicy) next(memory guestrun.GuestMemory, now time.Time) (targetBytes uint64, changed, shrink bool) {
	margin := max(uint64(balloonMinimumMarginBytes), p.configuredBytes/balloonMarginFraction)
	use := p.guestUse(memory)
	useJumped := p.lastUseBytes != 0 && use >= p.lastUseBytes+balloonUseJumpBytes
	p.lastUseBytes = use
	p.recordCPU(memory, now)

	target := p.targetBytes
	switch {
	case target < p.configuredBytes && (memory.AvailableBytes < margin || useJumped):
		target = p.configuredBytes
		p.holdOffShrinking(now)
	case p.settled(memory) && memory.AvailableBytes >= margin+balloonShrinkStepBytes+balloonShrinkHeadroomBytes &&
		now.Sub(p.lastShrink) >= balloonShrinkInterval && !now.Before(p.shrinkAfter) && p.engineIdle(now):
		target = p.clamp(p.targetBytes - min(p.targetBytes, balloonShrinkStepBytes))
	}
	if target == p.targetBytes {
		return target, false, false
	}
	shrink = target < p.targetBytes
	if shrink {
		p.lastShrink = now
	}
	p.targetBytes = target
	return target, true, shrink
}

// guestUse is the memory the guest uses: what it would have available with
// the balloon empty, taken from the VM's memory.
func (p *balloonPolicy) guestUse(memory guestrun.GuestMemory) uint64 {
	free := memory.AvailableBytes + memory.BalloonBytes
	if free >= p.configuredBytes {
		return 1
	}
	return p.configuredBytes - free
}

// holdOffShrinking starts or doubles the back-off after a give-back at now.
func (p *balloonPolicy) holdOffShrinking(now time.Time) {
	switch {
	case p.backoff == 0 || now.Sub(p.lastGiveBack) >= balloonGiveBackResetAfter:
		p.backoff = balloonGiveBackBackoff
	default:
		p.backoff = min(2*p.backoff, balloonGiveBackBackoffMax)
	}
	p.lastGiveBack = now
	p.shrinkAfter = now.Add(p.backoff)
}

// recordCPU keeps the engine's CPU samples of the last idle window.
func (p *balloonPolicy) recordCPU(memory guestrun.GuestMemory, now time.Time) {
	p.cpuSamples = append(p.cpuSamples, balloonCPUSample{at: now, cpuNanoseconds: memory.EngineCPUNanoseconds})
	keep := 0
	for keep < len(p.cpuSamples)-1 && now.Sub(p.cpuSamples[keep+1].at) >= balloonIdleWindow {
		keep++
	}
	p.cpuSamples = p.cpuSamples[keep:]
}

// engineIdle reports whether the engine used at most
// balloonIdleCPUFraction of one CPU over the last balloonIdleWindow.
func (p *balloonPolicy) engineIdle(now time.Time) bool {
	if len(p.cpuSamples) < 2 {
		return false
	}
	oldest, newest := p.cpuSamples[0], p.cpuSamples[len(p.cpuSamples)-1]
	elapsed := now.Sub(oldest.at)
	if elapsed < balloonIdleWindow || newest.cpuNanoseconds < oldest.cpuNanoseconds {
		return false
	}
	return float64(newest.cpuNanoseconds-oldest.cpuNanoseconds) <= balloonIdleCPUFraction*float64(elapsed)
}

// settled reports whether the balloon holds, in memory's report, what the
// current target asks of it.
func (p *balloonPolicy) settled(memory guestrun.GuestMemory) bool {
	asked := p.configuredBytes - p.targetBytes
	held := memory.BalloonBytes
	if held > asked {
		return held-asked <= balloonSettledToleranceBytes
	}
	return asked-held <= balloonSettledToleranceBytes
}

// clamp is bytes rounded down to VZ's granularity, between the floor and
// the ceiling.
func (p *balloonPolicy) clamp(bytes uint64) uint64 {
	bytes = bytes / balloonTargetGranularity * balloonTargetGranularity
	return min(max(bytes, p.minimumBytes), p.configuredBytes)
}
