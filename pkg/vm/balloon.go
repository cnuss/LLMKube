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
// the VM process sets the target from the guest's memory reports: it gives
// memory back at once when the guest needs it, and takes it slowly.
const (
	// balloonMinimumMarginBytes and balloonMarginFraction set the margin
	// the guest keeps above what it uses: the larger of the two, of the
	// VM's memory for the fraction.
	balloonMinimumMarginBytes = 512 << 20
	balloonMarginFraction     = 8
	// balloonShrinkStepBytes is the most memory one shrink takes.
	balloonShrinkStepBytes = 256 << 20
	// balloonShrinkInterval is the least time between shrinks, and after
	// the VM starts before the first.
	balloonShrinkInterval = 20 * time.Second
	// balloonTargetGranularity is the unit VZ takes the target in.
	balloonTargetGranularity = 1 << 20
)

// balloonPolicy decides the balloon's target: the memory the guest keeps.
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
	used := uint64(0)
	if memory.TotalBytes > memory.AvailableBytes {
		used = memory.TotalBytes - memory.AvailableBytes
	}
	needed := p.clamp(used + margin)
	target := p.targetBytes
	switch {
	case memory.AvailableBytes < margin/2:
		target = p.configuredBytes
	case target < needed:
		target = p.clamp(needed + margin)
	case target > needed && now.Sub(p.lastShrink) >= balloonShrinkInterval:
		target = max(needed, target-min(target-needed, balloonShrinkStepBytes))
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

// clamp is bytes rounded down to VZ's granularity, between the floor and
// the ceiling.
func (p *balloonPolicy) clamp(bytes uint64) uint64 {
	bytes = bytes / balloonTargetGranularity * balloonTargetGranularity
	return min(max(bytes, p.minimumBytes), p.configuredBytes)
}
