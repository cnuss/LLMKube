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

package controller

import (
	"encoding/json"
	"strings"
	"testing"
)

// With spec.serviceAccountName unset the serving pod template carries no
// serviceAccountName key, so no Pod rolls on upgrade.
func TestServiceAccountNameUnsetTemplateUnchanged(t *testing.T) {
	tmpl := cacheBackedServingTemplate(cachePrepTripwireISvcReconciler(), cachePrepTripwireIsvc(), cachePrepTripwireModel())
	raw, err := json.Marshal(tmpl)
	if err != nil {
		t.Fatalf("marshal pod template: %v", err)
	}
	if strings.Contains(string(raw), `"serviceAccountName"`) {
		t.Fatalf("the unset field serialises a serviceAccountName key into the pod template: %s", raw)
	}
}

func TestServiceAccountNameReachesPodTemplate(t *testing.T) {
	isvc := cachePrepTripwireIsvc()
	isvc.Spec.ServiceAccountName = "laya"
	tmpl := cacheBackedServingTemplate(cachePrepTripwireISvcReconciler(), isvc, cachePrepTripwireModel())
	if got := tmpl.Spec.ServiceAccountName; got != "laya" {
		t.Fatalf("pod template serviceAccountName = %q, want %q", got, "laya")
	}
}

func TestMultiNodeMemberPodsCarryServiceAccountName(t *testing.T) {
	isvc, model := multiNodeFixture()
	isvc.Spec.ServiceAccountName = "laya"
	r := &InferenceServiceReconciler{ModelCachePath: "/models", ModelCacheMode: ModelCacheModePerService}
	pods, _, err := r.memberPodsFor(isvc, model, resolveEffectiveModelCache(isvc, model), nil, "", "")
	if err != nil {
		t.Fatalf("constructMemberPods: %v", err)
	}
	for _, pod := range pods {
		if pod.Spec.ServiceAccountName != "laya" {
			t.Fatalf("member pod %s serviceAccountName = %q, want laya", pod.Name, pod.Spec.ServiceAccountName)
		}
	}
}
