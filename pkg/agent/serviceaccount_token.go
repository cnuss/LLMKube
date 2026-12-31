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
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"strings"
	"time"

	"go.uber.org/zap"
	authenticationv1 "k8s.io/api/authentication/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/util/retry"
	"sigs.k8s.io/controller-runtime/pkg/client"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

const (
	// serviceAccountTokenDirName is the directory under the agent's state
	// directory holding <namespace>/<name>, the token directory of each
	// engine, which spec.serviceAccountToken.path is relative to.
	serviceAccountTokenDirName = "serviceaccount-tokens"
	// containerServiceAccountTokenDir is where a podman engine sees its
	// token directory, mounted read-only. The MetalRuntime CRD's
	// spec.volumes rule names the same path.
	containerServiceAccountTokenDir = "/run/llmkube/serviceaccount" //nolint:gosec // G101: a mount path, not a credential
)

// A projected serviceAccountToken volume source's default, minimum and
// maximum lifetime, and the kubelet's renewal rule: at 80% of the lifetime,
// or at 24 hours old. The CRD sets no default: the agent applies 3600 to an
// unset expirationSeconds.
const (
	defaultServiceAccountTokenExpirationSeconds int64 = 3600
	minimumServiceAccountTokenExpirationSeconds int64 = 600
	maximumServiceAccountTokenExpirationSeconds int64 = 1 << 32
	serviceAccountTokenRenewalPercentOfLifetime       = 80
	serviceAccountTokenMaxAge                         = 24 * time.Hour
)

// The backoff after a failed renewal doubles from
// serviceAccountTokenRetryInitial up to serviceAccountTokenRetryMax;
// serviceAccountTokenRequestTimeout bounds one TokenRequest.
const (
	serviceAccountTokenRetryInitial   = 10 * time.Second
	serviceAccountTokenRetryMax       = 5 * time.Minute
	serviceAccountTokenRequestTimeout = 30 * time.Second
)

// The InferenceService condition and Events that report the renewal of an
// engine's token.
const (
	ConditionServiceAccountTokenRenewed         = "ServiceAccountTokenRenewed"
	ReasonServiceAccountTokenRenewed            = "Renewed"
	ReasonServiceAccountTokenRenewalFailed      = "RenewalFailed"
	ReasonServiceAccountTokenExpired            = "Expired"
	EventReasonServiceAccountTokenRenewed       = "ServiceAccountTokenRenewed"
	EventReasonServiceAccountTokenRenewalFailed = "ServiceAccountTokenRenewalFailed"
	EventReasonServiceAccountTokenExpired       = "ServiceAccountTokenExpired"
)

// errEngineNotTracked is a renewed token for an engine the agent no longer
// tracks, which is not written.
var errEngineNotTracked = errors.New("the engine is no longer tracked")

// serviceAccountTokenProjection is the token an engine is given, as the
// kubelet's projected serviceAccountToken volume source describes one, and
// the host directory its path is relative to. The engine's record keeps it,
// so a restarted agent renews the token of an engine it adopts.
type serviceAccountTokenProjection struct {
	// ServiceAccountName is the InferenceService's spec.serviceAccountName,
	// in the InferenceService's namespace.
	ServiceAccountName string `json:"serviceAccountName"`
	Audience           string `json:"audience"`
	ExpirationSeconds  int64  `json:"expirationSeconds"`
	// Dir is the engine's token directory on the host, which a podman engine
	// has mounted read-only at containerServiceAccountTokenDir.
	Dir string `json:"dir"`
	// Path is the token's file relative to Dir: spec.serviceAccountToken.path.
	Path string `json:"path"`
}

// hostTokenPath is the token's file on the host.
func (p serviceAccountTokenProjection) hostTokenPath() string {
	return filepath.Join(p.Dir, p.Path)
}

// containerTokenPath is the token's file as a podman engine sees it.
func (p serviceAccountTokenProjection) containerTokenPath() string {
	return path.Join(containerServiceAccountTokenDir, filepath.ToSlash(p.Path))
}

// projectedServiceAccountToken is the first token of a projection, which the
// executor writes before the engine starts.
type projectedServiceAccountToken struct {
	Projection serviceAccountTokenProjection
	Token      string
}

// serviceAccountTokenEngineDir is the token directory of the engine of
// InferenceService namespace/name under root.
func serviceAccountTokenEngineDir(root, namespace, name string) string {
	return filepath.Join(root, namespace, name)
}

// validateServiceAccountTokenPath refuses a spec.serviceAccountToken.path the
// kubelet refuses for a projected volume: empty, absolute, holding a '..'
// segment, or starting with '..'.
func validateServiceAccountTokenPath(tokenPath string) error {
	switch {
	case tokenPath == "":
		return errors.New("must not be empty")
	case path.IsAbs(tokenPath):
		return fmt.Errorf("%q must be a relative path", tokenPath)
	case strings.HasPrefix(tokenPath, ".."):
		return fmt.Errorf("%q must not start with '..'", tokenPath)
	}
	for segment := range strings.SplitSeq(tokenPath, "/") {
		if segment == ".." {
			return fmt.Errorf("%q must not contain '..'", tokenPath)
		}
	}
	return nil
}

// requestServiceAccountToken asks the API server for a token of the
// ServiceAccount namespace/projection.ServiceAccountName with the
// projection's audience and lifetime. The token is bound to no object:
// TokenRequest binds one to a Pod, a Secret or a Node, and an engine outside
// the cluster is none of them, so its expiry is its only bound.
func requestServiceAccountToken(ctx context.Context, c client.Client, namespace string,
	projection serviceAccountTokenProjection) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, serviceAccountTokenRequestTimeout)
	defer cancel()
	seconds := projection.ExpirationSeconds
	sa := &corev1.ServiceAccount{ObjectMeta: metav1.ObjectMeta{Namespace: namespace, Name: projection.ServiceAccountName}}
	tr := &authenticationv1.TokenRequest{Spec: authenticationv1.TokenRequestSpec{
		Audiences: []string{projection.Audience}, ExpirationSeconds: &seconds,
	}}
	if err := c.SubResource("token").Create(ctx, sa, tr); err != nil {
		switch {
		case apierrors.IsForbidden(err):
			return "", fmt.Errorf("the agent may not create a token for ServiceAccount %s in namespace %s: "+
				"bind its identity to a Role in %s granting create on serviceaccounts/token with resourceNames [%s]: %w",
				projection.ServiceAccountName, namespace, namespace, projection.ServiceAccountName, err)
		case apierrors.IsNotFound(err):
			return "", fmt.Errorf("ServiceAccount %s does not exist in namespace %s: %w",
				projection.ServiceAccountName, namespace, err)
		}
		return "", fmt.Errorf("TokenRequest for ServiceAccount %s in namespace %s: %w",
			projection.ServiceAccountName, namespace, err)
	}
	minted, err := parseServiceAccountToken(tr.Status.Token)
	if err != nil {
		return "", fmt.Errorf("the API server returned a token that does not parse: %w", err)
	}
	if minted.namespace != namespace || minted.name != projection.ServiceAccountName {
		return "", fmt.Errorf("the API server returned a token for %s/%s, not %s/%s",
			minted.namespace, minted.name, namespace, projection.ServiceAccountName)
	}
	return tr.Status.Token, nil
}

// serviceAccountTokenRenewAt is when the kubelet renews a projected token
// issued at issued that expires at expires: once 80% of its lifetime has
// passed, or once it is 24 hours old, whichever comes first.
func serviceAccountTokenRenewAt(issued, expires time.Time) time.Time {
	lifetime := expires.Sub(issued)
	return issued.Add(min(lifetime*serviceAccountTokenRenewalPercentOfLifetime/100, serviceAccountTokenMaxAge))
}

// writeServiceAccountTokenFile replaces the token file at tokenPath with
// token, mode 0600, creating missing parent directories 0700, by a rename,
// so an engine re-reading it sees the old token or the new one and never
// part of one.
func writeServiceAccountTokenFile(tokenPath, token string) error {
	if err := os.MkdirAll(filepath.Dir(tokenPath), 0o700); err != nil {
		return err
	}
	return writeFileAtomic(tokenPath, []byte(token), 0o600)
}

// serviceAccountTokenRenewalState is what the last renewal of a token
// reported.
type serviceAccountTokenRenewalState int

const (
	serviceAccountTokenCurrent serviceAccountTokenRenewalState = iota
	serviceAccountTokenRenewalFailing
	serviceAccountTokenExpiredState
)

// serviceAccountTokenRenewer keeps one engine's token file current.
type serviceAccountTokenRenewer struct {
	client     client.Client
	namespace  string
	projection serviceAccountTokenProjection
	now        func() time.Time
	logger     *zap.SugaredLogger
	// writeToken replaces the token file; errEngineNotTracked once the
	// engine stopped.
	writeToken func(token string) error
	// report is called when renewal starts failing, when the token expires
	// while it fails, and when a renewal succeeds after either.
	report func(state serviceAccountTokenRenewalState, message string)

	retryWait time.Duration
	reported  serviceAccountTokenRenewalState
}

// renewIfDue renews the token when it is due, or when its file holds none,
// and returns how long to wait before looking again. engineGone is true once
// the engine stopped.
func (r *serviceAccountTokenRenewer) renewIfDue(ctx context.Context) (wait time.Duration, engineGone bool) {
	var expires time.Time
	raw, readErr := os.ReadFile(r.projection.hostTokenPath())
	if readErr == nil {
		current, err := parseServiceAccountToken(string(raw))
		if err == nil {
			expires = current.expires
			renewAt := serviceAccountTokenRenewAt(current.issued, current.expires)
			if now := r.now(); now.Before(renewAt) {
				r.retryWait = 0
				return min(renewAt.Sub(now), tokenRenewMaxWait), false
			}
		}
	}
	token, err := requestServiceAccountToken(ctx, r.client, r.namespace, r.projection)
	if err == nil {
		err = r.writeToken(token)
	}
	if errors.Is(err, errEngineNotTracked) {
		return 0, true
	}
	if err != nil {
		return r.renewalFailed(err, expires), false
	}
	r.retryWait = 0
	if r.reported != serviceAccountTokenCurrent {
		r.reported = serviceAccountTokenCurrent
		r.report(serviceAccountTokenCurrent, fmt.Sprintf("renewed the token of ServiceAccount %s for audience %q",
			r.projection.ServiceAccountName, r.projection.Audience))
	}
	next, err := parseServiceAccountToken(token)
	if err != nil {
		return serviceAccountTokenRetryInitial, false
	}
	r.logger.Infow("renewed the engine's ServiceAccount token", "serviceAccount", r.projection.ServiceAccountName,
		"audience", r.projection.Audience, "expires", next.expires)
	return min(max(serviceAccountTokenRenewAt(next.issued, next.expires).Sub(r.now()), serviceAccountTokenRetryInitial),
		tokenRenewMaxWait), false
}

// renewalFailed records a failed renewal of a token that expires at expires
// (zero when the file holds none) and returns the backoff before the next
// attempt. The file keeps the token it holds.
func (r *serviceAccountTokenRenewer) renewalFailed(err error, expires time.Time) time.Duration {
	r.retryWait = min(max(2*r.retryWait, serviceAccountTokenRetryInitial), serviceAccountTokenRetryMax)
	state, message := serviceAccountTokenRenewalFailing, fmt.Sprintf(
		"cannot renew the token of ServiceAccount %s for audience %q, which expires at %s; the engine keeps it "+
			"and the agent retries: %v", r.projection.ServiceAccountName, r.projection.Audience,
		expires.UTC().Format(time.RFC3339), err)
	if expires.IsZero() || !r.now().Before(expires) {
		state, message = serviceAccountTokenExpiredState, fmt.Sprintf(
			"the engine's token of ServiceAccount %s for audience %q has expired and cannot be renewed; "+
				"the agent retries: %v", r.projection.ServiceAccountName, r.projection.Audience, err)
	}
	r.logger.Warnw("ServiceAccount token renewal failed", "serviceAccount", r.projection.ServiceAccountName,
		"expires", expires, "retryIn", r.retryWait, "error", err)
	if state > r.reported {
		r.reported = state
		r.report(state, message)
	}
	return r.retryWait
}

// serviceAccountTokenForStart mints the first token of a service whose
// MetalRuntime sets spec.serviceAccountToken, or refuses the start with
// ServiceAccountTokenNotAvailable. It returns nil for a MetalRuntime that
// asks for no token.
func (a *MetalAgent) serviceAccountTokenForStart(ctx context.Context, isvc *inferencev1alpha1.InferenceService,
	rt *resolvedMetalRuntime) (*projectedServiceAccountToken, error) {
	spec := rt.Spec.ServiceAccountToken
	if spec == nil {
		return nil, nil
	}
	refuse := func(message string) (*projectedServiceAccountToken, error) {
		return nil, a.refuseStart(ctx, isvc, EventReasonServiceAccountTokenNotAvailable, message)
	}
	switch {
	case isvc.Spec.ServiceAccountName == "":
		return refuse(fmt.Sprintf("MetalRuntime %q gives its engine a ServiceAccount token for audience %q: set "+
			"spec.serviceAccountName to a ServiceAccount in namespace %s", rt.Name, spec.Audience, isvc.Namespace))
	case a.config.K8sClient == nil:
		return refuse("this agent has no Kubernetes client to request a ServiceAccount token with")
	case a.serviceAccountTokenDir == "":
		return refuse("this agent's state directory is not resolved, so it has nowhere to write the ServiceAccount token")
	}
	projection := serviceAccountTokenProjection{
		ServiceAccountName: isvc.Spec.ServiceAccountName,
		Audience:           spec.Audience,
		ExpirationSeconds:  defaultServiceAccountTokenExpirationSeconds,
		Dir:                serviceAccountTokenEngineDir(a.serviceAccountTokenDir, isvc.Namespace, isvc.Name),
		Path:               spec.Path,
	}
	if spec.ExpirationSeconds != nil {
		projection.ExpirationSeconds = *spec.ExpirationSeconds
	}
	token, err := requestServiceAccountToken(ctx, a.config.K8sClient, isvc.Namespace, projection)
	if err != nil {
		return refuse(err.Error())
	}
	return &projectedServiceAccountToken{Projection: projection, Token: token}, nil
}

// renewServiceAccountToken keeps proc's token current while proc is the
// process tracked under key.
func (a *MetalAgent) renewServiceAccountToken(ctx context.Context, key string, proc *ManagedProcess) {
	if proc.MetalRuntime == nil || proc.MetalRuntime.ServiceAccountToken == nil || a.config.K8sClient == nil {
		return
	}
	projection := *proc.MetalRuntime.ServiceAccountToken
	r := &serviceAccountTokenRenewer{
		client:     a.config.K8sClient,
		namespace:  proc.Namespace,
		projection: projection,
		now:        a.now,
		logger:     a.logger.With("subsystem", "serviceaccount-token", "key", key),
		writeToken: func(token string) error {
			a.serviceAccountTokenMu.Lock()
			defer a.serviceAccountTokenMu.Unlock()
			if !a.tracksProcess(key, proc) {
				return errEngineNotTracked
			}
			return writeServiceAccountTokenFile(projection.hostTokenPath(), token)
		},
		report: func(state serviceAccountTokenRenewalState, message string) {
			a.reportServiceAccountTokenRenewal(ctx, proc, state, message)
		},
	}
	for {
		wait, engineGone := r.renewIfDue(ctx)
		if engineGone || !sleepOrExit(ctx, wait, nil) || !a.tracksProcess(key, proc) {
			return
		}
	}
}

// renewAdoptedServiceAccountTokens renews the tokens of the engines adopted
// at startup.
func (a *MetalAgent) renewAdoptedServiceAccountTokens(ctx context.Context) {
	a.mu.RLock()
	defer a.mu.RUnlock()
	for key, proc := range a.processes {
		if proc.Adopted {
			go a.renewServiceAccountToken(ctx, key, proc)
		}
	}
}

// removeServiceAccountToken removes the token directory of the engine of
// InferenceService namespace/name, and the namespace's directory once it is
// empty.
func (a *MetalAgent) removeServiceAccountToken(namespace, name string) {
	if a.serviceAccountTokenDir == "" {
		return
	}
	a.serviceAccountTokenMu.Lock()
	defer a.serviceAccountTokenMu.Unlock()
	dir := serviceAccountTokenEngineDir(a.serviceAccountTokenDir, namespace, name)
	if err := os.RemoveAll(dir); err != nil {
		a.logger.Warnw("failed to remove the engine's ServiceAccount token", "dir", dir, "error", err)
		return
	}
	_ = os.Remove(filepath.Dir(dir))
}

// reportServiceAccountTokenRenewal emits an Event and sets the
// ServiceAccountTokenRenewed condition of proc's InferenceService.
func (a *MetalAgent) reportServiceAccountTokenRenewal(ctx context.Context, proc *ManagedProcess,
	state serviceAccountTokenRenewalState, message string) {
	eventType, eventReason := corev1.EventTypeWarning, EventReasonServiceAccountTokenRenewalFailed
	status, reason := metav1.ConditionFalse, ReasonServiceAccountTokenRenewalFailed
	switch state {
	case serviceAccountTokenCurrent:
		eventType, eventReason = corev1.EventTypeNormal, EventReasonServiceAccountTokenRenewed
		status, reason = metav1.ConditionTrue, ReasonServiceAccountTokenRenewed
	case serviceAccountTokenExpiredState:
		eventReason, reason = EventReasonServiceAccountTokenExpired, ReasonServiceAccountTokenExpired
	}
	a.emitInferenceEvent(ctx, proc, eventType, eventReason, "%s", message)
	if a.config.K8sClient == nil {
		return
	}
	key := types.NamespacedName{Namespace: proc.Namespace, Name: proc.Name}
	err := retry.RetryOnConflict(retry.DefaultRetry, func() error {
		isvc := &inferencev1alpha1.InferenceService{}
		if err := a.config.K8sClient.Get(ctx, key, isvc); err != nil {
			if apierrors.IsNotFound(err) {
				return nil
			}
			return err
		}
		meta.SetStatusCondition(&isvc.Status.Conditions, metav1.Condition{
			Type: ConditionServiceAccountTokenRenewed, Status: status, ObservedGeneration: isvc.Generation,
			Reason: reason, Message: message,
		})
		return a.config.K8sClient.Status().Update(ctx, isvc)
	})
	if err != nil {
		a.logger.Warnw("cannot set the ServiceAccountTokenRenewed condition", "key", key.String(), "error", err)
	}
}
