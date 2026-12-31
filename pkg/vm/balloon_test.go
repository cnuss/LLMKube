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
	"testing"
	"time"

	"github.com/defilantech/llmkube/pkg/vm/guestrun"
)

const testMiB = uint64(1 << 20)

// balloonGuest is the mmm6 9B's guest: a 3872 MiB VM whose kernel reports
// MemTotal 3702 MiB whatever the balloon holds (deflate-on-OOM), and takes
// in a new target lagReports reports after it is set.
type balloonGuest struct {
	usedBytes  uint64
	balloon    uint64
	pending    []uint64
	lagReports int
}

func (g *balloonGuest) report() guestrun.GuestMemory {
	const memTotal = 3702 * testMiB
	available := uint64(0)
	if memTotal > g.usedBytes+g.balloon {
		available = memTotal - g.usedBytes - g.balloon
	}
	return guestrun.GuestMemory{TotalBytes: memTotal, AvailableBytes: available, BalloonBytes: g.balloon}
}

// advance applies a target set lagReports reports ago.
func (g *balloonGuest) advance(configured, target uint64) {
	g.pending = append(g.pending, configured-target)
	if len(g.pending) > g.lagReports {
		g.balloon, g.pending = g.pending[0], g.pending[1:]
	}
}

// runBalloon drives p with g's reports every 5 s for duration and returns
// the targets it set.
func runBalloon(p *balloonPolicy, g *balloonGuest, start time.Time, duration time.Duration) (targets []uint64) {
	for at := start; at.Before(start.Add(duration)); at = at.Add(guestrun.MemoryReportInterval) {
		target, changed, _ := p.next(g.report(), at)
		if changed {
			targets = append(targets, target)
		}
		g.advance(p.configuredBytes, target)
	}
	return targets
}

// TestBalloonPolicyConvergesWhileIdle replays the oscillation the mmm6 9B
// showed, where every shrink raised what MemTotal minus MemAvailable called
// used and the target jumped back up: an idle guest's target must only
// fall, then hold, with a step and the margin still available.
func TestBalloonPolicyConvergesWhileIdle(t *testing.T) {
	for _, lag := range []int{1, 2, 4} {
		started := time.Unix(1767100000, 0)
		p := newBalloonPolicy(3872*testMiB, 256*testMiB, started)
		guest := &balloonGuest{usedBytes: 3702*testMiB - 1743*testMiB, lagReports: lag}
		targets := runBalloon(p, guest, started, 10*time.Minute)
		for i := 1; i < len(targets); i++ {
			if targets[i] >= targets[i-1] {
				t.Fatalf("lag %d: idle targets %v rose at step %d", lag, mibs(targets), i)
			}
		}
		held := runBalloon(p, guest, started.Add(10*time.Minute), 5*time.Minute)
		if len(held) != 0 {
			t.Errorf("lag %d: an idle guest's target kept moving after converging: %v", lag, mibs(held))
		}
		available := guest.report().AvailableBytes
		if available < balloonMinimumMarginBytes || available >= balloonMinimumMarginBytes+balloonShrinkStepBytes {
			t.Errorf("lag %d: settled with %d MiB available, want the %d MiB margin and less than a step more",
				lag, available/testMiB, balloonMinimumMarginBytes/testMiB)
		}
		if len(targets) != 4 {
			t.Errorf("lag %d: idle targets %v, want four steps of 256 MiB from 1743 MiB available", lag, mibs(targets))
		}
	}
}

// TestBalloonPolicyGivesMemoryBackUnderLoad: a settled guest that suddenly
// needs memory gets the whole VM's back in the next report.
func TestBalloonPolicyGivesMemoryBackUnderLoad(t *testing.T) {
	started := time.Unix(1767100000, 0)
	p := newBalloonPolicy(3872*testMiB, 256*testMiB, started)
	guest := &balloonGuest{usedBytes: 3702*testMiB - 1743*testMiB, lagReports: 1}
	runBalloon(p, guest, started, 10*time.Minute)
	guest.usedBytes += 1000 * testMiB
	target, changed, shrink := p.next(guest.report(), started.Add(10*time.Minute))
	if !changed || shrink || target != 3872*testMiB {
		t.Errorf("under load the target = %d MiB (changed %t, shrink %t), want the VM's whole 3872 MiB at once",
			target/testMiB, changed, shrink)
	}
}

// TestBalloonPolicyWaitsForTheGuest: no second shrink while the balloon has
// not taken in the first.
func TestBalloonPolicyWaitsForTheGuest(t *testing.T) {
	started := time.Unix(1767100000, 0)
	p := newBalloonPolicy(3872*testMiB, 256*testMiB, started)
	idle := guestrun.GuestMemory{TotalBytes: 3702 * testMiB, AvailableBytes: 1743 * testMiB}
	if _, changed, shrink := p.next(idle, started.Add(balloonShrinkInterval)); !changed || !shrink {
		t.Fatal("an idle guest with 1743 MiB available was not shrunk")
	}
	if _, changed, _ := p.next(idle, started.Add(3*balloonShrinkInterval)); changed {
		t.Error("the balloon shrank again before the guest's report showed the first step taken in")
	}
}

func TestBalloonPolicyKeepsVZFloorAndGranularity(t *testing.T) {
	p := newBalloonPolicy(2048*testMiB, 1024*testMiB, time.Unix(0, 0))
	if got := p.clamp(100*testMiB + 12345); got != 1024*testMiB {
		t.Errorf("clamp under the floor = %d, want VZ's minimum", got)
	}
	if got := p.clamp(1500*testMiB + 12345); got != 1500*testMiB {
		t.Errorf("clamp = %d, want it rounded down to whole MiB", got)
	}
	if got := p.clamp(9000 * testMiB); got != 2048*testMiB {
		t.Errorf("clamp over the ceiling = %d, want the VM's memory", got)
	}
}

func mibs(bytes []uint64) []uint64 {
	out := make([]uint64, len(bytes))
	for i, b := range bytes {
		out[i] = b / testMiB
	}
	return out
}
