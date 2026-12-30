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
	"context"
	"strings"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

func vmIsolationISvc(name, modelRef string) *inferencev1alpha1.InferenceService {
	isvc := placementISvc(name, modelRef, "llamacpp")
	isvc.Spec.Isolation = inferencev1alpha1.IsolationVM
	return isvc
}

// TestValidateIsolationPlacement: only the metal-agent runs an engine in a
// VM, so spec.isolation vm is valid only on a Model the agent picks up.
func TestValidateIsolationPlacement(t *testing.T) {
	tests := []struct {
		name        string
		isolation   string
		model       *inferencev1alpha1.Model
		wantErrPart string
	}{
		{name: "vm on metal", isolation: "vm", model: placementModel("m", "metal")},
		{name: "vm on cuda", isolation: "vm", model: placementModel("m", "cuda"), wantErrPart: `accelerator "cuda"`},
		{name: "vm with no hardware block", isolation: "vm", model: placementModel("m", ""), wantErrPart: "accelerator unset"},
		{name: "process on cuda", isolation: "process", model: placementModel("m", "cuda")},
		{name: "unset on cuda", isolation: "", model: placementModel("m", "cuda")},
		{name: "unknown model is undecidable", isolation: "vm", model: nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			isvc := placementISvc("svc", "m", "llamacpp")
			isvc.Spec.Isolation = tc.isolation
			err := validateIsolationPlacement(isvc, tc.model)
			if tc.wantErrPart == "" {
				if err != nil {
					t.Fatalf("validateIsolationPlacement() = %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErrPart) {
				t.Fatalf("validateIsolationPlacement() = %v, want error containing %q", err, tc.wantErrPart)
			}
		})
	}
}

func TestQuotaWebhookRejectsVMIsolationOffMetal(t *testing.T) {
	ctx := context.Background()
	scheme := builderTestScheme(t)
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: testBuilderNs}}

	t.Run("vm on a CUDA Model is denied", func(t *testing.T) {
		c := fake.NewClientBuilder().WithScheme(scheme).
			WithObjects(ns, placementModel("gpu-model", "cuda")).Build()
		v := &InferenceServiceQuotaValidator{Client: c}
		_, err := v.ValidateCreate(ctx, vmIsolationISvc("svc", "gpu-model"))
		if err == nil {
			t.Fatal("expected denial, got admission")
		}
		if !strings.Contains(err.Error(), "invalid isolation") || !strings.Contains(err.Error(), "metal") {
			t.Fatalf("denial must name the isolation and the Metal requirement, got: %v", err)
		}
	})

	t.Run("vm on a Metal Model is admitted", func(t *testing.T) {
		c := fake.NewClientBuilder().WithScheme(scheme).
			WithObjects(ns, placementModel("mac-model", "metal")).Build()
		v := &InferenceServiceQuotaValidator{Client: c}
		if _, err := v.ValidateCreate(ctx, vmIsolationISvc("svc", "mac-model")); err != nil {
			t.Fatalf("vm on a metal Model must be admitted, got: %v", err)
		}
	})
}

// TestReconcileDeploymentRefusesVMIsolationOffMetal is the backstop for
// installs without the validating webhook: off Metal the reconciler would
// otherwise build a Pod and drop the isolation the CR asked for.
func TestReconcileDeploymentRefusesVMIsolationOffMetal(t *testing.T) {
	ctx := context.Background()
	scheme := builderTestScheme(t)
	model := placementModel("gpu-model", "cuda")
	isvc := vmIsolationISvc("vm-on-gpu", "gpu-model")

	c := fake.NewClientBuilder().WithScheme(scheme).
		WithObjects(model, isvc).
		WithStatusSubresource(&inferencev1alpha1.InferenceService{}).
		Build()
	r := &InferenceServiceReconciler{Client: c, Scheme: scheme, InitContainerImage: "docker.io/curlimages/curl:8.18.0"}

	cache := resolveEffectiveModelCache(isvc, model)
	dep, _, _, result, err := r.reconcileDeployment(ctx, isvc, cache, model, nil, nil, 1, true, false, r.runtimeCachePlan(isvc, model, cache, resolveBackend(isvc)))
	if err != nil {
		t.Fatalf("reconcileDeployment() error = %v", err)
	}
	if dep != nil || result == nil {
		t.Fatalf("reconcileDeployment() must stop with a result and no Deployment, got dep=%v result=%v",
			dep != nil, result)
	}
	if err := c.Get(ctx, types.NamespacedName{Name: isvc.Name, Namespace: testBuilderNs}, &appsv1.Deployment{}); !apierrors.IsNotFound(err) {
		t.Fatalf("no Deployment may be created for spec.isolation vm off Metal, Get err = %v", err)
	}

	stored := &inferencev1alpha1.InferenceService{}
	if err := c.Get(ctx, types.NamespacedName{Name: isvc.Name, Namespace: testBuilderNs}, stored); err != nil {
		t.Fatalf("get InferenceService: %v", err)
	}
	if stored.Status.Phase != PhaseFailed {
		t.Errorf("status.phase = %q, want %q", stored.Status.Phase, PhaseFailed)
	}
	degraded := meta.FindStatusCondition(stored.Status.Conditions, ConditionDegraded)
	if degraded == nil || !strings.Contains(degraded.Message, "isolation") {
		t.Errorf("Degraded condition = %+v, want a message naming spec.isolation", degraded)
	}
}
