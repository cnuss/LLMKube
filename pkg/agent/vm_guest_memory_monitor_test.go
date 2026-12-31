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
	"os"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/types"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
	"github.com/defilantech/llmkube/internal/vz"
	"github.com/defilantech/llmkube/internal/vz/guestrun"
)

func TestVMGuestMemoryMonitor(t *testing.T) {
	a, _, events := refusalFixture(t, MetalAgentConfig{}, vmISVC(), refusalModel())
	a.vmStateDir = t.TempDir()
	a.processes["default/svc"] = &ManagedProcess{Name: "svc", Namespace: "default",
		Executor: inferencev1alpha1.ExecutorVZ}
	stateDir := vmServiceStateDir(a.vmStateDir, "default", "svc")
	if err := os.MkdirAll(stateDir, 0o700); err != nil {
		t.Fatal(err)
	}
	report := func(available uint64, at time.Time) {
		t.Helper()
		if err := vz.WriteGuestMemoryRecord(stateDir, vz.GuestMemoryRecord{GuestMemory: guestrun.GuestMemory{
			TotalBytes: 3800 << 20, AvailableBytes: available, ShmemBytes: 800 << 20, EngineRSSBytes: 400 << 20,
		}, ReportedAt: at}); err != nil {
			t.Fatal(err)
		}
	}
	condition := func() (string, string) {
		t.Helper()
		got := &inferencev1alpha1.InferenceService{}
		if err := a.config.K8sClient.Get(context.Background(),
			types.NamespacedName{Namespace: "default", Name: "svc"}, got); err != nil {
			t.Fatal(err)
		}
		c := meta.FindStatusCondition(got.Status.Conditions, ConditionVMGuestMemoryPressure)
		if c == nil {
			return "", ""
		}
		return string(c.Status) + "/" + c.Reason, c.Message
	}
	now := time.Now()

	report(2700<<20, now)
	a.sampleVMGuestMemory(context.Background(), now)
	if got, _ := condition(); got != "False/"+ReasonVMGuestMemoryNormal {
		t.Errorf("condition = %q, want False/%s", got, ReasonVMGuestMemoryNormal)
	}
	if got := testutil.ToFloat64(vmGuestMemoryAvailableBytes.WithLabelValues("svc", "default")); got != 2700<<20 {
		t.Errorf("available gauge = %v, want %d", got, 2700<<20)
	}
	if len(events.Events) != 0 {
		t.Errorf("a guest with room sent an event: %v", <-events.Events)
	}

	report(200<<20, now.Add(10*time.Second))
	a.sampleVMGuestMemory(context.Background(), now.Add(10*time.Second))
	got, message := condition()
	if got != "True/"+ReasonVMGuestMemoryLow || !strings.Contains(message, "spec.resources.memory") ||
		!strings.Contains(message, formatMemory(400<<20)) {
		t.Errorf("condition = %q %q, want True/%s naming the engine's RSS and what to raise", got, message,
			ReasonVMGuestMemoryLow)
	}
	select {
	case event := <-events.Events:
		if !strings.Contains(event, EventReasonVMGuestMemoryLow) {
			t.Errorf("event = %q, want %s", event, EventReasonVMGuestMemoryLow)
		}
	default:
		t.Fatal("a low guest sent no Warning event")
	}
	report(150<<20, now.Add(20*time.Second))
	a.sampleVMGuestMemory(context.Background(), now.Add(20*time.Second))
	if len(events.Events) != 0 {
		t.Errorf("a guest that stayed low warned again inside %s: %v", vmGuestMemoryWarningInterval, <-events.Events)
	}

	a.sampleVMGuestMemory(context.Background(), now.Add(20*time.Second+vmGuestMemoryStaleAfter+time.Second))
	if _, tracked := a.vmGuestMemory["default/svc"]; tracked {
		t.Error("a guest whose report went stale is still tracked")
	}
}

func TestVMGuestMemoryLowThreshold(t *testing.T) {
	for _, c := range []struct {
		total, available uint64
		want             bool
	}{
		{4096 << 20, 1024 << 20, false},
		{4096 << 20, 400 << 20, true},  // under 10%
		{1024 << 20, 200 << 20, true},  // under the 256 MiB floor
		{1024 << 20, 300 << 20, false}, // over both
	} {
		got := vmGuestMemoryLow(vz.GuestMemoryRecord{GuestMemory: guestrun.GuestMemory{
			TotalBytes: c.total, AvailableBytes: c.available}})
		if got != c.want {
			t.Errorf("low(%d of %d) = %t, want %t", c.available, c.total, got, c.want)
		}
	}
}
