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
	"time"

	"github.com/defilantech/llmkube/pkg/vm/guestrun"
)

// The VM's memory balloon takes guest memory the guest is not using back
// for the host. VZ exposes no free page reporting, only a target size, so
// the VM process sets the target from the guest's memory reports. It works
// from MemAvailable and from what the balloon actually holds in each
// report: MemTotal is no measure of the guest's use, since with
// deflate-on-OOM it still counts the balloon's pages. It gives all the
// memory back at once when the guest runs short, and takes it a step at a
// time, each step only after the guest has taken in the last.
const (
	// balloonMinimumMarginBytes and balloonMarginFraction set the memory the
	// guest keeps available: the larger of the two, of the VM's memory for
	// the fraction.
	balloonMinimumMarginBytes = 512 << 20
	balloonMarginFraction     = 8
	// balloonShrinkStepBytes is the memory one shrink takes. A shrink
	// waits until the guest has a step more than the margin available.
	balloonShrinkStepBytes = 256 << 20
	// balloonShrinkInterval is the least time between shrinks, and after
	// the VM starts before the first.
	balloonShrinkInterval = 20 * time.Second
	// balloonSettledToleranceBytes is how far what the balloon holds may be
	// from what the target asks for and still count as settled.
	balloonSettledToleranceBytes = 64 << 20
	// balloonTargetGranularity is the unit VZ takes the target in.
	balloonTargetGranularity = 1 << 20
)

// balloonPolicy decides the balloon's target: the VM memory the guest
// keeps; the balloon holds the rest.
type balloonPolicy struct {
	// configuredBytes is the VM's memory, the target's ceiling.
	configuredBytes uint64
	// minimumBytes is VZ's minimumAllowedMemorySize, the target's floor.
	minimumBytes uint64
	targetBytes  uint64
	lastShrink   time.Time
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
	target := p.targetBytes
	switch {
	case memory.AvailableBytes < margin/2:
		target = p.configuredBytes
	case p.settled(memory) && memory.AvailableBytes >= margin+balloonShrinkStepBytes &&
		now.Sub(p.lastShrink) >= balloonShrinkInterval:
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
