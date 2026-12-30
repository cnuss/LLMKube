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
	"testing"

	"k8s.io/apimachinery/pkg/types"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// pinnedDigest is a SHA-256 in the form Model.spec.sha256 takes.
const (
	pinnedDigestA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	pinnedDigestB = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
)

// editModel applies edit to the fixture Model in the agent's client.
func editModel(t *testing.T, a *MetalAgent, edit func(*inferencev1alpha1.Model)) {
	t.Helper()
	model := &inferencev1alpha1.Model{}
	key := types.NamespacedName{Namespace: "default", Name: refusalModelName}
	if err := a.config.K8sClient.Get(context.Background(), key, model); err != nil {
		t.Fatal(err)
	}
	edit(model)
	if err := a.config.K8sClient.Update(context.Background(), model); err != nil {
		t.Fatal(err)
	}
}

// TestEnsureProcess_ModelEditRestartsTheEngine: an in-place edit to what
// pins a Model's weights restarts the engine serving it, so the new weights
// are loaded; the old engine would keep serving the old ones.
func TestEnsureProcess_ModelEditRestartsTheEngine(t *testing.T) {
	for _, tc := range []struct {
		name string
		edit func(*inferencev1alpha1.Model)
	}{
		{"source", func(m *inferencev1alpha1.Model) { m.Spec.Source = "https://example.invalid/m-v2.gguf" }},
		{"sha256", func(m *inferencev1alpha1.Model) { m.Spec.SHA256 = pinnedDigestB }},
		{"files", func(m *inferencev1alpha1.Model) {
			m.Spec.SHA256 = ""
			m.Spec.Files = []string{"model-Q8_0.gguf"}
		}},
		{"fileSha256", func(m *inferencev1alpha1.Model) {
			m.Spec.SHA256 = ""
			m.Spec.FileSHA256 = map[string]inferencev1alpha1.SHA256Digest{"m.gguf": pinnedDigestB}
		}},
		{"mmproj", func(m *inferencev1alpha1.Model) {
			m.Spec.SHA256 = ""
			m.Spec.Files = []string{"m.gguf"}
			m.Spec.Mmproj = "mmproj-F16.gguf"
		}},
		{"fileDestinations", func(m *inferencev1alpha1.Model) {
			m.Spec.FileDestinations = map[string]inferencev1alpha1.CacheDestPath{"m.gguf": "renamed.gguf"}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := refusalModel()
			model.Spec.SHA256 = pinnedDigestA
			isvc := refusalISVC("svc")
			a, ex, _ := refusalFixture(t, MetalAgentConfig{}, isvc, model)
			ctx := context.Background()
			if err := a.ensureProcess(ctx, isvc); err != nil || ex.starts != 1 {
				t.Fatalf("first start: err = %v starts = %d", err, ex.starts)
			}
			editModel(t, a, tc.edit)
			if err := a.ensureProcess(ctx, isvc); err != nil {
				t.Fatalf("reconcile after the Model edit: %v", err)
			}
			if ex.starts != 2 || len(ex.stopped) != 1 {
				t.Fatalf("starts = %d stopped = %v after the Model's %s changed, want the engine restarted",
					ex.starts, ex.stopped, tc.name)
			}
		})
	}
}

// TestEnsureProcess_ModelEditOutsideItsWeightsKeepsTheEngine: editing what
// does not pin the weights (here the quantization label) keeps the engine.
func TestEnsureProcess_ModelEditOutsideItsWeightsKeepsTheEngine(t *testing.T) {
	model := refusalModel()
	isvc := refusalISVC("svc")
	a, ex, _ := refusalFixture(t, MetalAgentConfig{}, isvc, model)
	ctx := context.Background()
	if err := a.ensureProcess(ctx, isvc); err != nil {
		t.Fatal(err)
	}
	editModel(t, a, func(m *inferencev1alpha1.Model) { m.Spec.Quantization = "Q4_K_M" })
	if err := a.ensureProcess(ctx, isvc); err != nil {
		t.Fatal(err)
	}
	if ex.starts != 1 || len(ex.stopped) != 0 {
		t.Fatalf("starts = %d stopped = %v, want the engine kept", ex.starts, ex.stopped)
	}
}

// TestEnsureProcess_EngineWithoutModelWeightsDigestIsNotRestarted: an engine
// adopted from an older agent's record carries no weights digest. The first
// reconcile after the upgrade takes the current Model's digest instead of
// restarting the engine, and a later edit restarts it.
func TestEnsureProcess_EngineWithoutModelWeightsDigestIsNotRestarted(t *testing.T) {
	model := refusalModel()
	isvc := refusalISVC("svc")
	a, ex, _ := refusalFixture(t, MetalAgentConfig{}, isvc, model)
	ctx := context.Background()
	a.processes["default/svc"] = &ManagedProcess{Name: "svc", Namespace: "default", PID: 4242, Port: 18080,
		Healthy: true, Runtime: runtimeLlamaServer, SpecHash: computeSpecHash(isvc)}
	if err := a.ensureProcess(ctx, isvc); err != nil {
		t.Fatal(err)
	}
	if ex.starts != 0 || len(ex.stopped) != 0 {
		t.Fatalf("starts = %d stopped = %v: the agent upgrade restarted an engine whose Model did not change",
			ex.starts, ex.stopped)
	}
	if got := a.processes["default/svc"].ModelWeightsDigest; got != modelWeightsDigest(model) {
		t.Fatalf("ModelWeightsDigest = %q, want the current Model's", got)
	}
	editModel(t, a, func(m *inferencev1alpha1.Model) { m.Spec.Source = "https://example.invalid/m-v2.gguf" })
	if err := a.ensureProcess(ctx, isvc); err != nil {
		t.Fatal(err)
	}
	if ex.starts != 1 {
		t.Fatalf("starts = %d after the Model edit, want a restart", ex.starts)
	}
}

// TestPoll_ModelEditedInPlaceDeliversTheService: an in-place Model edit keeps
// its UID, so it is no re-create, but the watcher still delivers the services
// that reference it, which then compare the Model's weights digest.
func TestPoll_ModelEditedInPlaceDeliversTheService(t *testing.T) {
	f := newModelLookupFixture(t)
	seen := map[string]string{}
	if events := f.pollOnce(t, seen); len(events) != 1 || events[0].Type != EventTypeCreated {
		t.Fatalf("poll 1 events = %v, want one CREATED", eventSummary(events))
	}
	if events := f.pollOnce(t, seen); len(events) != 0 {
		t.Fatalf("poll 2 events = %v, want none with nothing changed", eventSummary(events))
	}
	model := &inferencev1alpha1.Model{}
	key := types.NamespacedName{Namespace: "default", Name: lookupModelName}
	if err := f.base.Get(context.Background(), key, model); err != nil {
		t.Fatal(err)
	}
	model.Spec.SHA256 = pinnedDigestB
	if err := f.base.Update(context.Background(), model); err != nil {
		t.Fatal(err)
	}
	if events := f.pollOnce(t, seen); len(events) != 1 || events[0].Type != EventTypeUpdated {
		t.Fatalf("poll 3 (Model edited in place) events = %v, want one UPDATED", eventSummary(events))
	}
	if events := f.pollOnce(t, seen); len(events) != 0 {
		t.Fatalf("poll 4 events = %v, want none after the edit was delivered", eventSummary(events))
	}
}
