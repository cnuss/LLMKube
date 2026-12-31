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
	"testing"
	"time"

	"github.com/defilantech/llmkube/internal/vz/guestrun"
)

const testMiB = uint64(1 << 20)

// balloonGuest is the mmm6 9B's guest: a 3872 MiB VM whose kernel reports
// MemTotal 3702 MiB whatever the balloon holds (deflate-on-OOM), and takes
// in a new target lagReports reports after it is set. A busy engine burns
// cpuPerReport of CPU time between reports.
type balloonGuest struct {
	usedBytes    uint64
	balloon      uint64
	pending      []uint64
	lagReports   int
	cpu          uint64
	cpuPerReport time.Duration
}

const idleGuestUsedBytes = 3702*testMiB - 1743*testMiB

func (g *balloonGuest) report() guestrun.GuestMemory {
	const memTotal = 3702 * testMiB
	available := uint64(0)
	if memTotal > g.usedBytes+g.balloon {
		available = memTotal - g.usedBytes - g.balloon
	}
	return guestrun.GuestMemory{TotalBytes: memTotal, AvailableBytes: available, BalloonBytes: g.balloon,
		EngineCPUNanoseconds: g.cpu}
}

// advance applies a target set lagReports reports ago and the engine's CPU.
func (g *balloonGuest) advance(configured, target uint64) {
	g.pending = append(g.pending, configured-target)
	if len(g.pending) > g.lagReports {
		g.balloon, g.pending = g.pending[0], g.pending[1:]
	}
	g.cpu += uint64(g.cpuPerReport) //nolint:gosec // G115: a positive test duration
}

// runBalloon drives p with g's reports every 5 s from start for duration,
// calling load before each report when it is set, and returns the targets
// it set and the least memory the guest had available.
func runBalloon(p *balloonPolicy, g *balloonGuest, start time.Time, duration time.Duration,
	load func(report int)) (targets []uint64, leastAvailable uint64) {
	leastAvailable = ^uint64(0)
	report := 0
	for at := start; at.Before(start.Add(duration)); at = at.Add(guestrun.MemoryReportInterval) {
		if load != nil {
			load(report)
		}
		report++
		memory := g.report()
		leastAvailable = min(leastAvailable, memory.AvailableBytes)
		target, changed, _ := p.next(memory, at)
		if changed {
			targets = append(targets, target)
		}
		g.advance(p.configuredBytes, target)
	}
	return targets, leastAvailable
}

// TestBalloonPolicyConvergesWhileIdle replays the oscillation the mmm6 9B
// showed, where every shrink raised what MemTotal minus MemAvailable called
// used and the target jumped back up: an idle guest's target must only
// fall, then hold, above the margin.
func TestBalloonPolicyConvergesWhileIdle(t *testing.T) {
	for _, lag := range []int{1, 2, 4} {
		started := time.Unix(1767100000, 0)
		p := newBalloonPolicy(3872*testMiB, 256*testMiB, started)
		guest := &balloonGuest{usedBytes: idleGuestUsedBytes, lagReports: lag}
		targets, _ := runBalloon(p, guest, started, 10*time.Minute, nil)
		for i := 1; i < len(targets); i++ {
			if targets[i] >= targets[i-1] {
				t.Fatalf("lag %d: idle targets %v rose at step %d", lag, mibs(targets), i)
			}
		}
		if held, _ := runBalloon(p, guest, started.Add(10*time.Minute), 5*time.Minute, nil); len(held) != 0 {
			t.Errorf("lag %d: an idle guest's target kept moving after converging: %v", lag, mibs(held))
		}
		available := guest.report().AvailableBytes
		low := uint64(balloonMinimumMarginBytes + balloonShrinkHeadroomBytes)
		if available < low || available >= low+balloonShrinkStepBytes {
			t.Errorf("lag %d: settled with %d MiB available, want at least %d MiB and less than a step more",
				lag, available/testMiB, low/testMiB)
		}
		if len(targets) != 4 {
			t.Errorf("lag %d: idle targets %v, want four 256 MiB steps from 1743 MiB available", lag, mibs(targets))
		}
	}
}

// TestBalloonPolicyHoldsWhileServing replays the 15-minute soak that sawed
// between 3872 and 3104 MiB: while the engine serves, its memory swinging
// by 300 MiB a report, the balloon takes nothing, so the guest keeps the
// margin throughout.
func TestBalloonPolicyHoldsWhileServing(t *testing.T) {
	started := time.Unix(1767100000, 0)
	p := newBalloonPolicy(3872*testMiB, 256*testMiB, started)
	guest := &balloonGuest{usedBytes: idleGuestUsedBytes, lagReports: 1, cpuPerReport: 4 * time.Second}
	swing := []uint64{0, 300, 600, 900, 600, 300}
	targets, leastAvailable := runBalloon(p, guest, started, 15*time.Minute, func(report int) {
		guest.usedBytes = idleGuestUsedBytes + swing[report%len(swing)]*testMiB
	})
	if len(targets) != 0 {
		t.Errorf("a serving engine's balloon moved: %v", mibs(targets))
	}
	if leastAvailable < balloonMinimumMarginBytes {
		t.Errorf("the serving guest fell to %d MiB available, under the %d MiB margin", leastAvailable/testMiB,
			balloonMinimumMarginBytes/testMiB)
	}
}

// TestBalloonPolicyGivesBackOnAJumpAndBacksOff: a shrunk guest whose use
// jumps by a step gets the whole VM back in that report, and shrinking
// waits out a back-off that doubles when it happens again within the hour.
func TestBalloonPolicyGivesBackOnAJumpAndBacksOff(t *testing.T) {
	started := time.Unix(1767100000, 0)
	p := newBalloonPolicy(3872*testMiB, 256*testMiB, started)
	guest := &balloonGuest{usedBytes: idleGuestUsedBytes, lagReports: 1}
	now := started.Add(10 * time.Minute)
	runBalloon(p, guest, started, 10*time.Minute, nil)
	if p.targetBytes == p.configuredBytes {
		t.Fatal("the idle guest was not shrunk")
	}

	guest.usedBytes += 300 * testMiB
	target, changed, shrink := p.next(guest.report(), now)
	if !changed || shrink || target != 3872*testMiB {
		t.Fatalf("a 300 MiB jump gave target %d MiB (changed %t, shrink %t), want the whole 3872 MiB at once",
			target/testMiB, changed, shrink)
	}
	guest.advance(p.configuredBytes, target)
	guest.usedBytes -= 300 * testMiB
	now = now.Add(guestrun.MemoryReportInterval)
	if early, _ := runBalloon(p, guest, now, balloonGiveBackBackoff-time.Minute, nil); len(early) != 0 {
		t.Errorf("the balloon shrank %v inside the %s back-off", mibs(early), balloonGiveBackBackoff)
	}
	now = now.Add(balloonGiveBackBackoff - time.Minute)
	if later, _ := runBalloon(p, guest, now, 3*time.Minute, nil); len(later) == 0 {
		t.Error("the balloon did not shrink again after the back-off")
	}
	now = now.Add(3 * time.Minute)

	guest.usedBytes += 300 * testMiB
	p.next(guest.report(), now)
	if p.backoff != 2*balloonGiveBackBackoff {
		t.Errorf("a second give-back within the hour backs off %s, want %s", p.backoff, 2*balloonGiveBackBackoff)
	}
}

// TestBalloonPolicyGivesMemoryBackUnderLoad: a settled guest that suddenly
// needs memory gets the whole VM's back in the next report.
func TestBalloonPolicyGivesMemoryBackUnderLoad(t *testing.T) {
	started := time.Unix(1767100000, 0)
	p := newBalloonPolicy(3872*testMiB, 256*testMiB, started)
	guest := &balloonGuest{usedBytes: idleGuestUsedBytes, lagReports: 1}
	runBalloon(p, guest, started, 10*time.Minute, nil)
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
	for at := started; !at.After(started.Add(balloonIdleWindow)); at = at.Add(guestrun.MemoryReportInterval) {
		p.next(idle, at)
	}
	if p.targetBytes == p.configuredBytes {
		t.Fatal("an idle guest with 1743 MiB available was not shrunk")
	}
	if _, changed, _ := p.next(idle, started.Add(balloonIdleWindow+2*balloonShrinkInterval)); changed {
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
