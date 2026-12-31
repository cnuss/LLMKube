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
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	authenticationv1 "k8s.io/api/authentication/v1"
	corev1 "k8s.io/api/core/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"

	inferencev1alpha1 "github.com/defilantech/llmkube/api/v1alpha1"
)

// serviceAccountJWT is an unsigned ServiceAccount token of namespace/name
// issued at issued for lifetime, as parseServiceAccountToken reads one.
func serviceAccountJWT(namespace, name string, issued time.Time, lifetime time.Duration) string {
	return jwtWithClaims(fmt.Sprintf(`{"iat":%d,"exp":%d,"sub":"system:serviceaccount:%s:%s"}`,
		issued.Unix(), issued.Add(lifetime).Unix(), namespace, name))
}

// tokenRequestRecorder answers create serviceaccounts/token with a token for
// the ServiceAccount asked for, issued at issuedAt(), and records each
// request; err, when set, fails the request instead.
type tokenRequestRecorder struct {
	mu       sync.Mutex
	requests []tokenRequestRecord
	issuedAt func() time.Time
	err      error
}

// tokenRequestRecord is one TokenRequest the recorder answered.
type tokenRequestRecord struct {
	namespace, serviceAccountName string
	spec                          authenticationv1.TokenRequestSpec
	token                         string
}

func (r *tokenRequestRecorder) funcs() interceptor.Funcs {
	return interceptor.Funcs{SubResourceCreate: func(ctx context.Context, c client.Client, subResourceName string,
		obj client.Object, subResource client.Object, opts ...client.SubResourceCreateOption) error {
		sa, isServiceAccount := obj.(*corev1.ServiceAccount)
		tr, isTokenRequest := subResource.(*authenticationv1.TokenRequest)
		if subResourceName != "token" || !isServiceAccount || !isTokenRequest {
			return c.SubResource(subResourceName).Create(ctx, obj, subResource, opts...)
		}
		r.mu.Lock()
		defer r.mu.Unlock()
		if r.err != nil {
			return r.err
		}
		lifetime := time.Duration(ptr.Deref(tr.Spec.ExpirationSeconds, 3600)) * time.Second
		tr.Status.Token = serviceAccountJWT(sa.Namespace, sa.Name, r.issuedAt(), lifetime)
		r.requests = append(r.requests, tokenRequestRecord{namespace: sa.Namespace, serviceAccountName: sa.Name,
			spec: *tr.Spec.DeepCopy(), token: tr.Status.Token})
		return nil
	}}
}

func (r *tokenRequestRecorder) recorded() []tokenRequestRecord {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.requests)
}

func (r *tokenRequestRecorder) fail(err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.err = err
}

// forbiddenTokenRequest is the API server's answer to a TokenRequest the
// caller's RBAC does not allow.
func forbiddenTokenRequest(name string) error {
	return apierrors.NewForbidden(schema.GroupResource{Resource: "serviceaccounts/token"}, name,
		errors.New(`User "system:serviceaccount:pi5:llmkube-metal-pi5" cannot create resource "serviceaccounts/token"`))
}

// tokenMetalRuntime is a binary MetalRuntime "laya" whose engine reads a
// token for audience code.nuss.io from {serviceAccountTokenPath}, at path
// token in its token directory.
func tokenMetalRuntime() *inferencev1alpha1.MetalRuntime {
	mr := testMetalRuntime("laya", "fake-engine", "--token-file", "{serviceAccountTokenPath}")
	mr.Spec.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{
		Audience: "code.nuss.io", ExpirationSeconds: ptr.To[int64](1800), Path: "token"}
	return mr
}

func TestRequestServiceAccountToken_AsksForTheServiceAccountAudienceAndExpiry(t *testing.T) {
	recorder := &tokenRequestRecorder{issuedAt: time.Now}
	c := fake.NewClientBuilder().WithScheme(newTestScheme()).WithInterceptorFuncs(recorder.funcs()).Build()
	token, err := requestServiceAccountToken(context.Background(), c, "pi5", serviceAccountTokenProjection{
		ServiceAccountName: "laya", Audience: "code.nuss.io", ExpirationSeconds: 1800})
	if err != nil {
		t.Fatalf("requestServiceAccountToken: %v", err)
	}
	requests := recorder.recorded()
	if len(requests) != 1 {
		t.Fatalf("TokenRequests = %d, want 1", len(requests))
	}
	got := requests[0]
	if got.namespace != "pi5" || got.serviceAccountName != "laya" ||
		!slices.Equal(got.spec.Audiences, []string{"code.nuss.io"}) || ptr.Deref(got.spec.ExpirationSeconds, 0) != 1800 ||
		got.spec.BoundObjectRef != nil {
		t.Errorf("TokenRequest = %+v, want pi5/laya for audience code.nuss.io, 1800s, bound to no object", got)
	}
	if token != got.token {
		t.Errorf("token = %q, want the API server's %q", token, got.token)
	}
}

func TestRequestServiceAccountToken_ForbiddenNamesTheServiceAccountAndRole(t *testing.T) {
	recorder := &tokenRequestRecorder{issuedAt: time.Now, err: forbiddenTokenRequest("laya")}
	c := fake.NewClientBuilder().WithScheme(newTestScheme()).WithInterceptorFuncs(recorder.funcs()).Build()
	_, err := requestServiceAccountToken(context.Background(), c, "pi5", serviceAccountTokenProjection{
		ServiceAccountName: "laya", Audience: "code.nuss.io", ExpirationSeconds: 3600})
	for _, want := range []string{"ServiceAccount laya in namespace pi5", "resourceNames [laya]",
		"serviceaccounts/token", "cannot create resource"} {
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("err = %v, want it to name %q", err, want)
		}
	}
}

// A token for another ServiceAccount than the one asked for is not handed to
// the engine.
func TestRequestServiceAccountToken_RefusesATokenOfAnotherServiceAccount(t *testing.T) {
	funcs := interceptor.Funcs{SubResourceCreate: func(_ context.Context, _ client.Client, _ string, _ client.Object,
		subResource client.Object, _ ...client.SubResourceCreateOption) error {
		subResource.(*authenticationv1.TokenRequest).Status.Token = serviceAccountJWT("pi5", "other", time.Now(), time.Hour)
		return nil
	}}
	c := fake.NewClientBuilder().WithScheme(newTestScheme()).WithInterceptorFuncs(funcs).Build()
	_, err := requestServiceAccountToken(context.Background(), c, "pi5", serviceAccountTokenProjection{
		ServiceAccountName: "laya", Audience: "code.nuss.io", ExpirationSeconds: 3600})
	if err == nil || !strings.Contains(err.Error(), "pi5/other, not pi5/laya") {
		t.Fatalf("err = %v, want a refusal of the other ServiceAccount's token", err)
	}
}

// The kubelet's rule: at 80% of the lifetime, or at 24 hours old.
func TestServiceAccountTokenRenewAt(t *testing.T) {
	issued := time.Date(2026, 12, 31, 12, 0, 0, 0, time.UTC)
	for _, tc := range []struct {
		lifetime, want time.Duration
	}{
		{10 * time.Minute, 8 * time.Minute},
		{time.Hour, 48 * time.Minute},
		{24 * time.Hour, 24 * time.Hour * 8 / 10},
		{48 * time.Hour, 24 * time.Hour},
	} {
		if got := serviceAccountTokenRenewAt(issued, issued.Add(tc.lifetime)).Sub(issued); got != tc.want {
			t.Errorf("lifetime %s: renew after %s, want %s", tc.lifetime, got, tc.want)
		}
	}
}

// testClock is a clock tests move by hand.
type testClock struct {
	mu  sync.Mutex
	now time.Time
}

func (c *testClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *testClock) Set(now time.Time) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = now
}

// renewerFixture is a renewer of pi5/laya's 1-hour token, whose file holds a
// token issued at the clock's start, and the reports it made.
type renewerFixture struct {
	renewer  *serviceAccountTokenRenewer
	clock    *testClock
	recorder *tokenRequestRecorder
	issued   time.Time
	first    string
	reports  []serviceAccountTokenRenewalState
}

func newRenewerFixture(t *testing.T) *renewerFixture {
	t.Helper()
	issued := time.Date(2026, 12, 31, 12, 0, 0, 0, time.UTC)
	f := &renewerFixture{clock: &testClock{now: issued}, issued: issued}
	f.recorder = &tokenRequestRecorder{issuedAt: f.clock.Now}
	dir := filepath.Join(t.TempDir(), "pi5", "laya")
	path := filepath.Join(dir, "token")
	f.first = serviceAccountJWT("pi5", "laya", issued, time.Hour)
	if err := writeServiceAccountTokenFile(path, f.first); err != nil {
		t.Fatal(err)
	}
	f.renewer = &serviceAccountTokenRenewer{
		client:    fake.NewClientBuilder().WithScheme(newTestScheme()).WithInterceptorFuncs(f.recorder.funcs()).Build(),
		namespace: "pi5",
		projection: serviceAccountTokenProjection{ServiceAccountName: "laya", Audience: "code.nuss.io",
			ExpirationSeconds: 3600, Dir: dir, Path: "token"},
		now:        f.clock.Now,
		logger:     newNopLogger(),
		writeToken: func(token string) error { return writeServiceAccountTokenFile(path, token) },
		report: func(state serviceAccountTokenRenewalState, _ string) {
			f.reports = append(f.reports, state)
		},
	}
	return f
}

func (f *renewerFixture) tokenFile(t *testing.T) string {
	t.Helper()
	raw, err := os.ReadFile(f.renewer.projection.hostTokenPath())
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

func TestServiceAccountTokenRenewer_RenewsAtEightyPercentOfTheLifetime(t *testing.T) {
	f := newRenewerFixture(t)
	ctx := context.Background()

	f.clock.Set(f.issued.Add(40 * time.Minute))
	wait, gone := f.renewer.renewIfDue(ctx)
	if gone || len(f.recorder.recorded()) != 0 || wait != 8*time.Minute || f.tokenFile(t) != f.first {
		t.Fatalf("at 40m: wait %s, %d requests, want no request and a wait of 8m until 48m",
			wait, len(f.recorder.recorded()))
	}

	f.clock.Set(f.issued.Add(48 * time.Minute))
	wait, gone = f.renewer.renewIfDue(ctx)
	requests := f.recorder.recorded()
	if gone || len(requests) != 1 {
		t.Fatalf("at 48m: %d requests, want one renewal", len(requests))
	}
	if got := f.tokenFile(t); got != requests[0].token {
		t.Errorf("token file holds %q, want the renewed token", got)
	}
	if wait != tokenRenewMaxWait {
		t.Errorf("wait after renewal = %s, want the %s cap (the new token is due 48m later)", wait, tokenRenewMaxWait)
	}
	if len(f.reports) != 0 {
		t.Errorf("reports = %v, want none for a renewal that never failed", f.reports)
	}
}

// A failed renewal keeps the old token, backs off, reports once per state,
// and a later success reports the recovery.
func TestServiceAccountTokenRenewer_FailureKeepsTheTokenAndBacksOff(t *testing.T) {
	f := newRenewerFixture(t)
	ctx := context.Background()
	f.recorder.fail(forbiddenTokenRequest("laya"))
	f.clock.Set(f.issued.Add(50 * time.Minute))

	waits := make([]time.Duration, 0, 3)
	for range 3 {
		wait, gone := f.renewer.renewIfDue(ctx)
		if gone {
			t.Fatal("engine reported gone")
		}
		waits = append(waits, wait)
	}
	if !slices.Equal(waits, []time.Duration{10 * time.Second, 20 * time.Second, 40 * time.Second}) {
		t.Errorf("backoff = %v, want 10s 20s 40s", waits)
	}
	if f.tokenFile(t) != f.first {
		t.Error("a failed renewal replaced the token file")
	}
	if !slices.Equal(f.reports, []serviceAccountTokenRenewalState{serviceAccountTokenRenewalFailing}) {
		t.Errorf("reports = %v, want one RenewalFailed", f.reports)
	}

	f.clock.Set(f.issued.Add(61 * time.Minute))
	f.renewer.renewIfDue(ctx)
	if !slices.Equal(f.reports, []serviceAccountTokenRenewalState{serviceAccountTokenRenewalFailing,
		serviceAccountTokenExpiredState}) {
		t.Errorf("reports = %v, want Expired once the token's exp passed", f.reports)
	}
	if f.tokenFile(t) != f.first {
		t.Error("an expired token was removed or replaced without a renewal")
	}

	f.recorder.fail(nil)
	f.renewer.renewIfDue(ctx)
	if f.reports[len(f.reports)-1] != serviceAccountTokenCurrent || f.tokenFile(t) == f.first {
		t.Errorf("reports = %v, want a recovery once the API server mints the token again", f.reports)
	}
	for _, wait := range waits[1:] {
		if wait > serviceAccountTokenRetryMax {
			t.Errorf("backoff %s over the cap %s", wait, serviceAccountTokenRetryMax)
		}
	}
}

// A renewal for an engine that stopped writes nothing.
func TestServiceAccountTokenRenewer_StopsForAStoppedEngine(t *testing.T) {
	f := newRenewerFixture(t)
	f.renewer.writeToken = func(string) error { return errEngineNotTracked }
	f.clock.Set(f.issued.Add(time.Hour))
	if _, gone := f.renewer.renewIfDue(context.Background()); !gone {
		t.Fatal("renewer keeps running for an engine the agent no longer tracks")
	}
}

// The file is replaced by a rename, 0600 in a 0700 directory: a reader that
// opened the old file keeps reading the old token whole.
func TestWriteServiceAccountTokenFile_AtomicAndPrivate(t *testing.T) {
	path := filepath.Join(t.TempDir(), "pi5", "laya", "token")
	if err := writeServiceAccountTokenFile(path, "first"); err != nil {
		t.Fatal(err)
	}
	old, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = old.Close() }()
	if err := writeServiceAccountTokenFile(path, "second"); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 16)
	n, _ := old.Read(buf)
	if string(buf[:n]) != "first" {
		t.Errorf("the open old file reads %q, want first: the file was rewritten in place", buf[:n])
	}
	raw, _ := os.ReadFile(path)
	if string(raw) != "second" {
		t.Errorf("file = %q, want second", raw)
	}
	for p, want := range map[string]os.FileMode{path: 0o600, filepath.Dir(path): 0o700,
		filepath.Dir(filepath.Dir(path)): 0o700} {
		info, err := os.Stat(p)
		if err != nil {
			t.Fatal(err)
		}
		if got := info.Mode().Perm(); got != want {
			t.Errorf("%s mode = %o, want %o", p, got, want)
		}
	}
	entries, _ := os.ReadDir(filepath.Dir(path))
	if len(entries) != 1 {
		t.Errorf("token directory holds %d entries, want only the token (no temp file left)", len(entries))
	}
}

func TestRenderTemplate_ServiceAccountTokenPath(t *testing.T) {
	got, err := renderTemplate([]string{"--token-file", "{serviceAccountTokenPath}", "--auth=@{serviceAccountTokenPath}"},
		templateValues{ServiceAccountTokenPath: "/state/serviceaccount-tokens/pi5/laya/token"})
	want := []string{"--token-file", "/state/serviceaccount-tokens/pi5/laya/token",
		"--auth=@/state/serviceaccount-tokens/pi5/laya/token"}
	if err != nil || !slices.Equal(got, want) {
		t.Errorf("renderTemplate = %q, %v; want %q", got, err, want)
	}
	if _, err := renderTemplate([]string{"{serviceAccountTokenPath}"}, templateValues{}); err == nil {
		t.Error("rendered {serviceAccountTokenPath} with no token")
	}
}

func TestMetalRuntimeEnvEntries_ServiceAccountTokenPath(t *testing.T) {
	spec := inferencev1alpha1.MetalRuntimeSpec{Env: []corev1.EnvVar{
		{Name: "TOKEN_FILE", Value: "{serviceAccountTokenPath}"}, {Name: "LITERAL", Value: "{modelPath}"}}}
	got := metalRuntimeEnvEntries(spec, "/run/llmkube/serviceaccount/token")
	want := []string{"TOKEN_FILE=/run/llmkube/serviceaccount/token", "LITERAL={modelPath}"}
	if !slices.Equal(got, want) {
		t.Errorf("env = %q, want %q", got, want)
	}
}

func TestValidateMetalRuntime_ServiceAccountToken(t *testing.T) {
	daemon := testDaemonMetalRuntime("magnitude", 10100, "/v1")
	daemon.Spec.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a", Path: "token"}
	short := tokenMetalRuntime()
	short.Spec.ServiceAccountToken.ExpirationSeconds = ptr.To[int64](599)
	long := tokenMetalRuntime()
	long.Spec.ServiceAccountToken.ExpirationSeconds = ptr.To[int64](1<<32 + 1)
	noAudience := tokenMetalRuntime()
	noAudience.Spec.ServiceAccountToken.Audience = ""
	user := tokenMetalRuntime()
	user.Spec.ServiceAccountToken.User = ptr.To[int64](1000)
	withPath := func(tokenPath string) *inferencev1alpha1.MetalRuntime {
		mr := tokenMetalRuntime()
		mr.Spec.ServiceAccountToken.Path = tokenPath
		return mr
	}
	volume := tokenMetalRuntime()
	volume.Spec.Volumes = []corev1.Volume{hostPathVolume("x", "/srv/x", corev1.HostPathUnset)}
	volume.Spec.VolumeMounts = []corev1.VolumeMount{{Name: "x", MountPath: "/run/llmkube/serviceaccount/x"}}
	argsWithout := testMetalRuntime("laya", "fake-engine", "--token-file", "{serviceAccountTokenPath}")
	envWithout := testMetalRuntime("laya", "fake-engine")
	envWithout.Spec.Env = []corev1.EnvVar{{Name: "TOKEN_FILE", Value: "{serviceAccountTokenPath}"}}
	for name, tc := range map[string]struct {
		mr   *inferencev1alpha1.MetalRuntime
		want string
	}{
		"daemon":                  {daemon, "the agent starts no daemon"},
		"expiration under 600":    {short, "expirationSeconds 599 is under the minimum of 600"},
		"expiration over 2^32":    {long, "expirationSeconds 4294967297 is over the maximum of 4294967296"},
		"no audience":             {noAudience, "spec.serviceAccountToken.audience is empty"},
		"user":                    {user, "spec.serviceAccountToken.user is not supported"},
		"empty path":              {withPath(""), "spec.serviceAccountToken.path: must not be empty"},
		"absolute path":           {withPath("/etc/token"), "must be a relative path"},
		"backstep path":           {withPath("../token"), "must not start with '..'"},
		"inner backstep path":     {withPath("a/../../token"), "must not contain '..'"},
		"trailing backstep path":  {withPath("a/.."), "must not contain '..'"},
		"reserved path":           {withPath("..data"), "must not start with '..'"},
		"volume at the token dir": {volume, "where the agent mounts the serviceAccountToken"},
		"args without token":      {argsWithout, "spec.serviceAccountToken is not set"},
		"env without token":       {envWithout, "spec.serviceAccountToken is not set"},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := newResolvedMetalRuntime(tc.mr.Name, tc.mr.Spec)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("err = %v, want %q", err, tc.want)
			}
		})
	}
	for _, tokenPath := range []string{"token", "auth/token", "a..b/token", "./token"} {
		if _, err := newResolvedMetalRuntime("laya", withPath(tokenPath).Spec); err != nil {
			t.Errorf("a serviceAccountToken at path %q is refused: %v", tokenPath, err)
		}
	}
}

// tokenAgent is metalRuntimeAgent over a client that answers TokenRequests,
// with the laya MetalRuntime and an InferenceService of it.
func tokenAgent(t *testing.T, isvc *inferencev1alpha1.InferenceService, recorder *tokenRequestRecorder,
) (*MetalAgent, *recordingExecutor) {
	t.Helper()
	funcs := recorder.funcs()
	a, _, _ := refusalFixtureWithInterceptor(t, MetalAgentConfig{}, &funcs, isvc, refusalModel(), tokenMetalRuntime())
	a.memoryProvider = &mockMemoryProvider{totalBytes: 128 << 30, availableBytes: 128 << 30}
	ex := &recordingExecutor{}
	a.metalRuntimeExecutor = ex
	rules, _ := fakeProgramRules(t, metalRuntimeHostPrograms...)
	a.binaryRules = rules
	a.serviceAccountTokenDir = filepath.Join(t.TempDir(), serviceAccountTokenDirName)
	if err := a.metalRuntimes.refresh(context.Background(), a.config.K8sClient, a.config.Namespace); err != nil {
		t.Fatal(err)
	}
	return a, ex
}

// The start mints a token for the InferenceService's ServiceAccount in its
// namespace with the MetalRuntime's audience and expiry, and hands the
// executor the token and its file.
func TestEnsureProcess_MintsTheServiceAccountToken(t *testing.T) {
	isvc := metalRuntimeISVC("svc", "laya")
	isvc.Spec.ServiceAccountName = "laya"
	recorder := &tokenRequestRecorder{issuedAt: time.Now}
	a, ex := tokenAgent(t, isvc, recorder)
	if err := a.ensureProcess(context.Background(), isvc); err != nil {
		t.Fatalf("ensureProcess: %v", err)
	}
	requests := recorder.recorded()
	if ex.starts != 1 || len(requests) != 1 {
		t.Fatalf("starts = %d TokenRequests = %d, want 1 and 1", ex.starts, len(requests))
	}
	if r := requests[0]; r.namespace != "default" || r.serviceAccountName != "laya" ||
		!slices.Equal(r.spec.Audiences, []string{"code.nuss.io"}) || ptr.Deref(r.spec.ExpirationSeconds, 0) != 1800 {
		t.Errorf("TokenRequest = %+v, want default/laya for code.nuss.io, 1800s", r)
	}
	token := ex.lastCfg.ServiceAccountToken
	wantDir := filepath.Join(a.serviceAccountTokenDir, "default", "svc")
	if token == nil || token.Token != requests[0].token || token.Projection.Dir != wantDir ||
		token.Projection.Path != "token" || token.Projection.ServiceAccountName != "laya" ||
		token.Projection.ExpirationSeconds != 1800 {
		t.Errorf("executor token = %+v, want the minted token at token in %s", token, wantDir)
	}
}

// The default expiry is the kubelet's, 3600 seconds.
func TestEnsureProcess_ServiceAccountTokenDefaultsToAnHour(t *testing.T) {
	isvc := metalRuntimeISVC("svc", "laya")
	isvc.Spec.ServiceAccountName = "laya"
	recorder := &tokenRequestRecorder{issuedAt: time.Now}
	a, _ := tokenAgent(t, isvc, recorder)
	mr := &inferencev1alpha1.MetalRuntime{}
	if err := a.config.K8sClient.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: "laya"},
		mr); err != nil {
		t.Fatal(err)
	}
	mr.Spec.ServiceAccountToken.ExpirationSeconds = nil
	if err := a.config.K8sClient.Update(context.Background(), mr); err != nil {
		t.Fatal(err)
	}
	if err := a.metalRuntimes.refresh(context.Background(), a.config.K8sClient, "default"); err != nil {
		t.Fatal(err)
	}
	if err := a.ensureProcess(context.Background(), isvc); err != nil {
		t.Fatalf("ensureProcess: %v", err)
	}
	if r := recorder.recorded(); len(r) != 1 || ptr.Deref(r[0].spec.ExpirationSeconds, 0) != 3600 {
		t.Fatalf("TokenRequests = %+v, want one for 3600s", r)
	}
}

func TestEnsureProcess_ServiceAccountTokenWithoutServiceAccountNameIsRefused(t *testing.T) {
	isvc := metalRuntimeISVC("svc", "laya")
	recorder := &tokenRequestRecorder{issuedAt: time.Now}
	a, ex := tokenAgent(t, isvc, recorder)
	err := a.ensureProcess(context.Background(), isvc)
	if err == nil || !strings.Contains(err.Error(), EventReasonServiceAccountTokenNotAvailable) ||
		!strings.Contains(err.Error(), "set spec.serviceAccountName") || ex.starts != 0 ||
		len(recorder.recorded()) != 0 {
		t.Fatalf("err = %v starts = %d, want ServiceAccountTokenNotAvailable asking for spec.serviceAccountName "+
			"and no TokenRequest", err, ex.starts)
	}
	requireSchedulingStatus(t, a, EventReasonServiceAccountTokenNotAvailable)
}

func TestEnsureProcess_ForbiddenServiceAccountTokenIsRefused(t *testing.T) {
	isvc := metalRuntimeISVC("svc", "laya")
	isvc.Spec.ServiceAccountName = "laya"
	recorder := &tokenRequestRecorder{issuedAt: time.Now, err: forbiddenTokenRequest("laya")}
	a, ex := tokenAgent(t, isvc, recorder)
	err := a.ensureProcess(context.Background(), isvc)
	if err == nil || !strings.Contains(err.Error(), EventReasonServiceAccountTokenNotAvailable) ||
		!strings.Contains(err.Error(), "may not create a token for ServiceAccount laya in namespace default") ||
		ex.starts != 0 {
		t.Fatalf("err = %v starts = %d, want a refusal naming the ServiceAccount and namespace", err, ex.starts)
	}
	requireSchedulingStatus(t, a, EventReasonServiceAccountTokenNotAvailable)
}

// requireSchedulingStatus fails unless default/svc's status carries reason.
func requireSchedulingStatus(t *testing.T, a *MetalAgent, reason string) {
	t.Helper()
	got := &inferencev1alpha1.InferenceService{}
	if err := a.config.K8sClient.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: "svc"},
		got); err != nil {
		t.Fatal(err)
	}
	if got.Status.SchedulingStatus != reason {
		t.Errorf("schedulingStatus = %q, want %q", got.Status.SchedulingStatus, reason)
	}
}

// A changed spec.serviceAccountName restarts the engine with a token of the
// new ServiceAccount.
func TestDesiredSpecHash_FollowsTheServiceAccountOfAToken(t *testing.T) {
	isvc := metalRuntimeISVC("svc", "laya")
	isvc.Spec.ServiceAccountName = "laya"
	a, _ := tokenAgent(t, isvc, &tokenRequestRecorder{issuedAt: time.Now})
	before := a.desiredSpecHash(isvc)
	isvc.Spec.ServiceAccountName = "laya-2"
	if a.desiredSpecHash(isvc) == before {
		t.Error("a new spec.serviceAccountName left the spec hash unchanged")
	}

	plain := metalRuntimeISVC("svc", "strata")
	b, _, _ := metalRuntimeAgent(t, plain, refusalModel(), realEngineMetalRuntimeObject(t, "strata"))
	before = b.desiredSpecHash(plain)
	plain.Spec.ServiceAccountName = "laya"
	if b.desiredSpecHash(plain) != before {
		t.Error("spec.serviceAccountName changed the hash of an engine that gets no token")
	}
}

func TestEnsureProcess_ExtraArgsTokenPathWithoutATokenIsRefused(t *testing.T) {
	isvc := metalRuntimeISVC("svc", "strata")
	isvc.Spec.ExtraArgs = []string{"--token-file", "{serviceAccountTokenPath}"}
	a, ex, _ := metalRuntimeAgent(t, isvc, refusalModel(), realEngineMetalRuntimeObject(t, "strata"))
	err := a.ensureProcess(context.Background(), isvc)
	if err == nil || !strings.Contains(err.Error(), EventReasonExtraArgsRejected) ||
		!strings.Contains(err.Error(), "sets no spec.serviceAccountToken") || ex.starts != 0 {
		t.Fatalf("err = %v starts = %d, want ExtraArgsRejected", err, ex.starts)
	}
}

// Deleting the service removes the engine's token directory, and a renewal
// that comes after writes nothing.
func TestDeleteProcess_RemovesTheServiceAccountToken(t *testing.T) {
	isvc := metalRuntimeISVC("svc", "laya")
	isvc.Spec.ServiceAccountName = "laya"
	a, ex := tokenAgent(t, isvc, &tokenRequestRecorder{issuedAt: time.Now})
	if err := a.ensureProcess(context.Background(), isvc); err != nil {
		t.Fatalf("ensureProcess: %v", err)
	}
	projection := ex.lastCfg.ServiceAccountToken.Projection
	path := projection.hostTokenPath()
	if err := writeServiceAccountTokenFile(path, ex.lastCfg.ServiceAccountToken.Token); err != nil {
		t.Fatal(err)
	}
	proc := a.processes["default/svc"]
	if err := a.deleteProcess(context.Background(), "default/svc"); err != nil {
		t.Fatalf("deleteProcess: %v", err)
	}
	if _, err := os.Stat(filepath.Dir(path)); !os.IsNotExist(err) {
		t.Errorf("token directory after the stop: %v, want it removed", err)
	}
	if _, err := os.Stat(filepath.Join(a.serviceAccountTokenDir, "default")); !os.IsNotExist(err) {
		t.Errorf("empty namespace directory after the stop: %v, want it removed", err)
	}
	proc.MetalRuntime = &metalRuntimeEngine{ServiceAccountToken: &projection}
	renewCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	a.renewServiceAccountToken(renewCtx, "default/svc", proc)
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Errorf("a renewal after the stop wrote the token: %v", err)
	}
}

// A restarted agent renews the token of an engine it adopts: the expired
// token its file holds is replaced.
func TestAdopt_RenewsTheServiceAccountTokenOfAnAdoptedEngine(t *testing.T) {
	in := adoptInspector{tokens: map[int]string{4242: "t1"}, exes: map[int]string{4242: "/bin/engine"}}
	a, _ := newAdoptAgent(t, in, true, map[int]bool{4242: true})
	recorder := &tokenRequestRecorder{issuedAt: time.Now}
	a.config.K8sClient = interceptor.NewClient(a.config.K8sClient.(client.WithWatch), recorder.funcs())
	a.serviceAccountTokenDir = filepath.Join(t.TempDir(), serviceAccountTokenDirName)
	if err := a.config.K8sClient.Create(context.Background(), tokenMetalRuntime()); err != nil {
		t.Fatal(err)
	}
	dir := serviceAccountTokenEngineDir(a.serviceAccountTokenDir, "default", "svc")
	path := filepath.Join(dir, "token")
	expired := serviceAccountJWT("default", "laya", time.Now().Add(-2*time.Hour), time.Hour)
	if err := writeServiceAccountTokenFile(path, expired); err != nil {
		t.Fatal(err)
	}
	engine := &metalRuntimeEngine{Name: "laya", Digest: "d", ServiceAccountToken: &serviceAccountTokenProjection{
		ServiceAccountName: "laya", Audience: "code.nuss.io", ExpirationSeconds: 1800, Dir: dir, Path: "token"}}
	if err := a.engineRecords.WriteProvisional("default", "svc", "laya", SpawnedProcess{
		PID: 4242, PGID: 4242, Port: 18080, Executable: "/bin/engine", BindHost: engineBindHost, MetalRuntime: engine,
	}); err != nil {
		t.Fatal(err)
	}
	writeRunning(t, a, &ManagedProcess{Name: "svc", Namespace: "default", PID: 4242, Port: 18080, Runtime: "laya",
		MetalRuntime: engine, SpecHash: "h"})
	if !a.adoptEngines(context.Background())["default/svc"] {
		t.Fatal("engine not adopted")
	}
	if got := a.processes["default/svc"].MetalRuntime.ServiceAccountToken; got == nil || got.Dir != dir ||
		got.Path != "token" {
		t.Fatalf("adopted projection = %+v, want path token in %s", got, dir)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	a.renewAdoptedServiceAccountTokens(ctx)
	deadline := time.Now().Add(5 * time.Second)
	for {
		raw, _ := os.ReadFile(path)
		if requests := recorder.recorded(); len(requests) == 1 && string(raw) == requests[0].token {
			if requests[0].serviceAccountName != "laya" || ptr.Deref(requests[0].spec.ExpirationSeconds, 0) != 1800 ||
				!slices.Equal(requests[0].spec.Audiences, []string{"code.nuss.io"}) {
				t.Errorf("TokenRequest = %+v, want the recorded projection's", requests[0])
			}
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("the adopted engine's expired token was not renewed (requests %d)", len(recorder.recorded()))
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// A nested path is written under parent directories the agent creates 0700.
func TestWriteServiceAccountTokenFile_NestedPath(t *testing.T) {
	projection := serviceAccountTokenProjection{Dir: filepath.Join(t.TempDir(), "pi5", "laya"), Path: "auth/token"}
	if err := writeServiceAccountTokenFile(projection.hostTokenPath(), "minted"); err != nil {
		t.Fatal(err)
	}
	if raw, err := os.ReadFile(filepath.Join(projection.Dir, "auth", "token")); err != nil || string(raw) != "minted" {
		t.Fatalf("token file = %q, %v; want minted at auth/token", raw, err)
	}
	if info, err := os.Stat(filepath.Join(projection.Dir, "auth")); err != nil || info.Mode().Perm() != 0o700 {
		t.Errorf("parent directory %v, want mode 0700", err)
	}
	if got := projection.containerTokenPath(); got != "/run/llmkube/serviceaccount/auth/token" {
		t.Errorf("container path = %q, want /run/llmkube/serviceaccount/auth/token", got)
	}
}

// A failing renewal sets the ServiceAccountTokenRenewed condition False and
// a recovery sets it True, each with an Event.
func TestReportServiceAccountTokenRenewal_SetsTheCondition(t *testing.T) {
	isvc := metalRuntimeISVC("svc", "laya")
	a, _, recorder := refusalFixture(t, MetalAgentConfig{}, isvc)
	proc := &ManagedProcess{Name: "svc", Namespace: "default"}
	condition := func() *inferencev1alpha1.InferenceService {
		got := &inferencev1alpha1.InferenceService{}
		if err := a.config.K8sClient.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: "svc"},
			got); err != nil {
			t.Fatal(err)
		}
		return got
	}
	a.reportServiceAccountTokenRenewal(context.Background(), proc, serviceAccountTokenRenewalFailing, "forbidden")
	c := meta.FindStatusCondition(condition().Status.Conditions, ConditionServiceAccountTokenRenewed)
	if c == nil || c.Status != "False" || c.Reason != ReasonServiceAccountTokenRenewalFailed || c.Message != "forbidden" {
		t.Fatalf("condition = %+v, want False RenewalFailed", c)
	}
	a.reportServiceAccountTokenRenewal(context.Background(), proc, serviceAccountTokenCurrent, "renewed")
	c = meta.FindStatusCondition(condition().Status.Conditions, ConditionServiceAccountTokenRenewed)
	if c == nil || c.Status != "True" || c.Reason != ReasonServiceAccountTokenRenewed {
		t.Fatalf("condition = %+v, want True Renewed", c)
	}
	var events []string
	for len(recorder.Events) > 0 {
		events = append(events, <-recorder.Events)
	}
	if len(events) != 2 || !strings.Contains(events[0], "Warning "+EventReasonServiceAccountTokenRenewalFailed) ||
		!strings.Contains(events[1], "Normal "+EventReasonServiceAccountTokenRenewed) {
		t.Errorf("events = %q, want a Warning then a Normal", events)
	}
}

// A host process gets the token's host path in its args and env, and the file
// is written 0600 before it starts.
func TestMetalRuntimeStartProcess_WritesTheTokenAndPassesItsPath(t *testing.T) {
	out := t.TempDir()
	argsFile := filepath.Join(out, "args")
	envFile := filepath.Join(out, "env")
	tokenSeen := filepath.Join(out, "token-seen")
	e, cfg, _ := metalRuntimeFixture(t,
		recordCmd(`for a in "$@"; do echo "$a"; done`, argsFile)+
			recordCmd(`echo "$TOKEN_FILE"`, envFile)+
			recordCmd(`cat "$TOKEN_FILE"`, tokenSeen)+
			"exec sleep 60\n")
	cfg.MetalRuntime.Spec.Args = []string{"--token-file", "{serviceAccountTokenPath}"}
	cfg.MetalRuntime.Spec.Env = []corev1.EnvVar{{Name: "TOKEN_FILE", Value: "{serviceAccountTokenPath}"}}
	cfg.MetalRuntime.Spec.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a",
		Path: "auth/token"}
	dir := filepath.Join(t.TempDir(), "ns", "isvc")
	path := filepath.Join(dir, "auth", "token")
	cfg.ServiceAccountToken = &projectedServiceAccountToken{Token: "minted",
		Projection: serviceAccountTokenProjection{ServiceAccountName: "laya", Audience: "a", ExpirationSeconds: 3600,
			Dir: dir, Path: "auth/token"}}
	port := readyPathPort(t)
	e.allocatePort = func() (int, error) { return port, nil }
	var spawned SpawnedProcess
	cfg.OnSpawned = func(sp SpawnedProcess) error { spawned = sp; return nil }

	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	t.Cleanup(func() { _ = e.StopProcess(proc.PID) })
	if got := readLines(t, argsFile); !slices.Equal(got, []string{"--token-file", path}) {
		t.Errorf("engine args = %q, want the token's host path", got)
	}
	if got := readLines(t, envFile); !slices.Equal(got, []string{path}) {
		t.Errorf("engine TOKEN_FILE = %q, want %s", got, path)
	}
	if got := readLines(t, tokenSeen); !slices.Equal(got, []string{"minted"}) {
		t.Errorf("the engine read %q from its token file, want the minted token", got)
	}
	if info, err := os.Stat(path); err != nil || info.Mode().Perm() != 0o600 {
		t.Errorf("token file %v, want mode 0600", err)
	}
	if spawned.MetalRuntime == nil || spawned.MetalRuntime.ServiceAccountToken == nil ||
		spawned.MetalRuntime.ServiceAccountToken.Dir != dir ||
		spawned.MetalRuntime.ServiceAccountToken.Path != "auth/token" {
		t.Errorf("spawned record engine = %+v, want the projection recorded for adoption", spawned.MetalRuntime)
	}
}

// A podman engine sees the token's directory read-only at
// /run/llmkube/serviceaccount, and its args and env name the path there.
func TestMetalRuntimeStartProcess_ContainerMountsTheTokenReadOnly(t *testing.T) {
	e, cfg, containers, _ := containerExecutorFixture(t)
	cfg.MetalRuntime.Spec.Args = []string{"--token-file", "{serviceAccountTokenPath}"}
	cfg.MetalRuntime.Spec.Env = []corev1.EnvVar{{Name: "TOKEN_FILE", Value: "{serviceAccountTokenPath}"}}
	cfg.MetalRuntime.Spec.ServiceAccountToken = &corev1.ServiceAccountTokenProjection{Audience: "a",
		Path: "auth/token"}
	dir := filepath.Join(t.TempDir(), "ns", "isvc")
	path := filepath.Join(dir, "auth", "token")
	cfg.ServiceAccountToken = &projectedServiceAccountToken{Token: "minted",
		Projection: serviceAccountTokenProjection{ServiceAccountName: "laya", Audience: "a", ExpirationSeconds: 3600,
			Dir: dir, Path: "auth/token"}}

	proc, err := e.StartProcess(context.Background(), cfg)
	if err != nil {
		t.Fatalf("StartProcess: %v", err)
	}
	args := containers.runArgs[0]
	wantMount := "type=bind,source=" + dir + ",destination=/run/llmkube/serviceaccount,ro=true"
	var mounts, envs []string
	for i, arg := range args {
		switch {
		case arg == "--mount" && i+1 < len(args):
			mounts = append(mounts, args[i+1])
		case arg == "--env" && i+1 < len(args):
			envs = append(envs, args[i+1])
		}
	}
	if !slices.Contains(mounts, wantMount) {
		t.Errorf("mounts = %q, want %q", mounts, wantMount)
	}
	if !slices.Contains(envs, "TOKEN_FILE=/run/llmkube/serviceaccount/auth/token") {
		t.Errorf("container env = %q, want TOKEN_FILE at the container path", envs)
	}
	if !slices.Equal(args[len(args)-2:], []string{"--token-file", "/run/llmkube/serviceaccount/auth/token"}) {
		t.Errorf("engine args end %q, want the container path", args[len(args)-2:])
	}
	if !slices.Contains(proc.MetalRuntime.Env, "TOKEN_FILE="+path) {
		t.Errorf("host-side env %q, want the host path for probes and handlers", proc.MetalRuntime.Env)
	}
	if raw, err := os.ReadFile(path); err != nil || string(raw) != "minted" {
		t.Errorf("token file = %q, %v; want the minted token", raw, err)
	}
}

// TestRequestServiceAccountToken_RoleByResourceNames runs the RBAC model
// against a real API server: a Role naming one ServiceAccount by
// resourceNames lets the agent mint that ServiceAccount's token, for the
// audience asked, and no other ServiceAccount's; the token does not
// authenticate to the API server, whose audience it lacks.
func TestRequestServiceAccountToken_RoleByResourceNames(t *testing.T) {
	e := newRenewalEnv(t)
	ctx := context.Background()
	for _, obj := range []client.Object{
		&corev1.ServiceAccount{ObjectMeta: metav1.ObjectMeta{Namespace: e.namespace, Name: "laya"}},
		&corev1.ServiceAccount{ObjectMeta: metav1.ObjectMeta{Namespace: e.namespace, Name: "other"}},
		&rbacv1.Role{
			ObjectMeta: metav1.ObjectMeta{Namespace: e.namespace, Name: e.sa + "-serviceaccount-tokens"},
			Rules: []rbacv1.PolicyRule{{APIGroups: []string{""}, Resources: []string{"serviceaccounts/token"},
				Verbs: []string{"create"}, ResourceNames: []string{"laya"}}},
		},
		&rbacv1.RoleBinding{
			ObjectMeta: metav1.ObjectMeta{Namespace: e.namespace, Name: e.sa + "-serviceaccount-tokens"},
			RoleRef:    rbacv1.RoleRef{APIGroup: rbacv1.GroupName, Kind: "Role", Name: e.sa + "-serviceaccount-tokens"},
			Subjects:   []rbacv1.Subject{{Kind: rbacv1.ServiceAccountKind, Namespace: e.namespace, Name: e.sa}},
		},
	} {
		if err := e.admin.Create(ctx, obj); err != nil {
			t.Fatalf("create %T: %v", obj, err)
		}
	}
	projection := serviceAccountTokenProjection{ServiceAccountName: "laya", Audience: "models.example.com",
		ExpirationSeconds: 600}
	token, err := requestServiceAccountToken(ctx, e.agent, e.namespace, projection)
	if err != nil {
		t.Fatalf("mint laya's token: %v", err)
	}
	claims, err := base64.RawURLEncoding.DecodeString(strings.Split(token, ".")[1])
	if err != nil {
		t.Fatal(err)
	}
	var parsed struct {
		Aud []string `json:"aud"`
		Sub string   `json:"sub"`
		Exp int64    `json:"exp"`
		Iat int64    `json:"iat"`
	}
	if err := json.Unmarshal(claims, &parsed); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(parsed.Aud, []string{"models.example.com"}) ||
		parsed.Sub != "system:serviceaccount:"+e.namespace+":laya" || parsed.Exp-parsed.Iat != 600 {
		t.Errorf("claims = %+v, want laya's token for models.example.com lasting 600s", parsed)
	}
	if _, err := e.whoAmI(t, token); err == nil {
		t.Error("a token for models.example.com authenticated to the API server")
	}

	projection.ServiceAccountName = "other"
	_, err = requestServiceAccountToken(ctx, e.agent, e.namespace, projection)
	if err == nil || !strings.Contains(err.Error(), "may not create a token for ServiceAccount other in namespace "+
		e.namespace) {
		t.Fatalf("mint other's token: %v, want a refusal naming other and %s", err, e.namespace)
	}
}
