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

func TestBalloonPolicyShrinksSlowlyAndGrowsAtOnce(t *testing.T) {
	const mib, gib = uint64(1 << 20), uint64(1 << 30)
	started := time.Unix(1767100000, 0)
	p := newBalloonPolicy(4*gib, 256*mib, started)
	// A guest using 512 MiB of 4 GiB keeps 512 MiB plus its 512 MiB margin.
	idle := func(total uint64) guestrun.GuestMemory {
		return guestrun.GuestMemory{TotalBytes: total, AvailableBytes: total - 512*mib}
	}
	if _, changed, _ := p.next(idle(4*gib), started.Add(5*time.Second)); changed {
		t.Fatal("the balloon shrank before the first interval")
	}
	now := started.Add(balloonShrinkInterval)
	target, changed, shrink := p.next(idle(4*gib), now)
	if !changed || !shrink || target != 4*gib-balloonShrinkStepBytes {
		t.Fatalf("first shrink = %d MiB (changed %t, shrink %t), want one %d MiB step", target/mib, changed, shrink,
			balloonShrinkStepBytes/mib)
	}
	if _, changed, _ := p.next(idle(target), now.Add(time.Second)); changed {
		t.Error("the balloon shrank twice inside one interval")
	}
	for range 20 {
		now = now.Add(balloonShrinkInterval)
		target, _, _ = p.next(idle(target), now)
	}
	if target != 1*gib {
		t.Errorf("settled target = %d MiB, want the 512 MiB used plus the 512 MiB margin", target/mib)
	}

	// The guest now uses 700 MiB of the 1 GiB it kept, still with 324 MiB
	// available: it gets the margin back twice over what it uses, at once.
	grown := guestrun.GuestMemory{TotalBytes: target, AvailableBytes: 324 * mib}
	target, changed, shrink = p.next(grown, now.Add(time.Second))
	if !changed || shrink || target != 700*mib+2*512*mib {
		t.Errorf("a growing guest's target = %d MiB (changed %t, shrink %t), want an immediate %d MiB",
			target/mib, changed, shrink, 700+1024)
	}
	pressed := guestrun.GuestMemory{TotalBytes: target, AvailableBytes: 100 * mib}
	if target, _, _ = p.next(pressed, now.Add(2*time.Second)); target != 4*gib {
		t.Errorf("a guest with 100 MiB available got a %d MiB target, want the VM's whole 4 GiB at once",
			target/mib)
	}
}

func TestBalloonPolicyKeepsVZFloorAndGranularity(t *testing.T) {
	const mib = uint64(1 << 20)
	p := newBalloonPolicy(2048*mib, 1024*mib, time.Unix(0, 0))
	if got := p.clamp(100*mib + 12345); got != 1024*mib {
		t.Errorf("clamp under the floor = %d, want VZ's minimum", got)
	}
	if got := p.clamp(1500*mib + 12345); got != 1500*mib {
		t.Errorf("clamp = %d, want it rounded down to whole MiB", got)
	}
	if got := p.clamp(9000 * mib); got != 2048*mib {
		t.Errorf("clamp over the ceiling = %d, want the VM's memory", got)
	}
}
