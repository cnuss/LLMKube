package agent

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

type fakeInspector struct {
	tokens map[int]string
	exes   map[int]string
}

func (f fakeInspector) Executables(pid int) ([]string, error) { return []string{f.exes[pid]}, nil }

func (f fakeInspector) StartToken(pid int) (string, error) {
	if tok, ok := f.tokens[pid]; ok {
		return tok, nil
	}
	return "", fmt.Errorf("no process with PID %d", pid)
}

func readRecord(t *testing.T, dir, name string) map[string]any {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(dir, "default_"+name+".json"))
	if err != nil {
		t.Fatalf("read record: %v", err)
	}
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatalf("parse record: %v", err)
	}
	return m
}

func newTestRecordStore(t *testing.T) (*engineRecordStore, string) {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "engines")
	return newEngineRecordStore(dir, "v-test", fakeInspector{tokens: map[int]string{4242: "100.000001"}}, nil), dir
}

func TestEngineRecordStore_ProvisionalThenRunning(t *testing.T) {
	s, dir := newTestRecordStore(t)
	sp := SpawnedProcess{PID: 4242, Port: 53111, Executable: "/opt/homebrew/Cellar/llama.cpp/1/bin/llama-server",
		LaunchPath: "/opt/homebrew/bin/llama-server", ModelPath: "/m/x.gguf", LogPath: "/m/llama-server-default-a.log"}
	if err := s.WriteProvisional("default", "a", runtimeLlamaServer, sp); err != nil {
		t.Fatalf("WriteProvisional: %v", err)
	}
	rec := readRecord(t, dir, "a")
	if rec["state"] != "provisional" || rec["startToken"] != "100.000001" || rec["executable"] != sp.Executable ||
		rec["launchPath"] != sp.LaunchPath {
		t.Fatalf("provisional record = %v", rec)
	}
	if info, _ := os.Stat(filepath.Join(dir, "default_a.json")); info.Mode().Perm() != 0o600 {
		t.Errorf("record mode = %v, want 0600", info.Mode().Perm())
	}
	if info, _ := os.Stat(dir); info.Mode().Perm() != 0o700 {
		t.Errorf("dir mode = %v, want 0700", info.Mode().Perm())
	}

	p := &ManagedProcess{Name: "a", Namespace: "default", PID: 4242, Port: 53111, Runtime: runtimeLlamaServer,
		ModelPath: "/m/x.gguf", SpecHash: "abc", Priority: "high", StartedAt: time.Unix(1_700_000_000, 0)}
	if err := s.WriteRunning(p); err != nil {
		t.Fatalf("WriteRunning: %v", err)
	}
	rec = readRecord(t, dir, "a")
	if rec["state"] != "running" || rec["specHash"] != "abc" || rec["priority"] != "high" ||
		rec["executable"] != sp.Executable || rec["launchPath"] != sp.LaunchPath || rec["logPath"] != sp.LogPath ||
		rec["version"] != float64(2) {
		t.Fatalf("running record = %v, want spec fields plus the provisional executable paths and log path", rec)
	}
}

// TestEngineRecordStore_ModelWeightsDigest: the digest is written with the
// running record, set later on a record without one, and read back by an
// agent that adopts the engine. A record of another PID is left as it is.
func TestEngineRecordStore_ModelWeightsDigest(t *testing.T) {
	s, dir := newTestRecordStore(t)
	p := &ManagedProcess{Name: "a", Namespace: "default", PID: 4242, Port: 53111, Runtime: runtimeLlamaServer}
	if err := s.WriteRunning(p); err != nil {
		t.Fatalf("WriteRunning: %v", err)
	}
	if rec := readRecord(t, dir, "a"); rec["modelWeightsDigest"] != nil {
		t.Fatalf("record = %v, want no modelWeightsDigest while the process has none", rec)
	}
	if err := s.WriteModelWeightsDigest("default", "a", 4343, "other-pid"); err != nil {
		t.Fatalf("WriteModelWeightsDigest(other pid): %v", err)
	}
	if rec := readRecord(t, dir, "a"); rec["modelWeightsDigest"] != nil {
		t.Fatalf("record = %v after a write for another PID, want it unchanged", rec)
	}
	if err := s.WriteModelWeightsDigest("default", "a", 4242, "d1"); err != nil {
		t.Fatalf("WriteModelWeightsDigest: %v", err)
	}
	rec, ok := s.read("default", "a")
	if !ok || rec.ModelWeightsDigest != "d1" || rec.State != engineRecordRunning || rec.Port != 53111 {
		t.Fatalf("record = %+v, want the running record with modelWeightsDigest d1", rec)
	}
	p.ModelWeightsDigest = "d2"
	if err := s.WriteRunning(p); err != nil {
		t.Fatalf("WriteRunning: %v", err)
	}
	if rec := readRecord(t, dir, "a"); rec["modelWeightsDigest"] != "d2" {
		t.Fatalf("record = %v, want modelWeightsDigest d2", rec)
	}
}

func TestEngineRecordStore_WriteRunningPIDZero(t *testing.T) {
	s, dir := newTestRecordStore(t)
	p := &ManagedProcess{Name: "o", Namespace: "default", PID: 0, Port: 11434, Runtime: "ollama", ModelID: "llama3:8b"}
	if err := s.WriteRunning(p); err != nil {
		t.Fatalf("WriteRunning for a PID-0 shared daemon service: %v", err)
	}
	if rec := readRecord(t, dir, "o"); rec["startToken"] != nil || rec["modelID"] != "llama3:8b" {
		t.Fatalf("record = %v, want no start token and the model ID", rec)
	}
}

// A completed record hands its identity back to the process, so the process
// carries what a later agent will verify.
func TestEngineRecordStore_WriteRunningSetsProcessIdentity(t *testing.T) {
	s, dir := newTestRecordStore(t)
	sp := SpawnedProcess{PID: 4242, PGID: 4242, BindHost: legacyBindHost}
	if err := s.WriteProvisional("default", "a", runtimeLlamaServer, sp); err != nil {
		t.Fatal(err)
	}
	p := &ManagedProcess{Name: "a", Namespace: "default", PID: 4242, Runtime: runtimeLlamaServer}
	if err := s.WriteRunning(p); err != nil {
		t.Fatalf("WriteRunning: %v", err)
	}
	// The bind host the engine was spawned with survives the completion.
	if rec := readRecord(t, dir, "a"); rec["bindHost"] != legacyBindHost {
		t.Fatalf("record bindHost = %v, want %s", rec["bindHost"], legacyBindHost)
	}
	if p.StartToken != "100.000001" || p.PGID != 4242 {
		t.Fatalf("process StartToken=%q PGID=%d, want the recorded token and group 4242", p.StartToken, p.PGID)
	}
}

func TestEngineRecordStore_RemoveIsIdempotent(t *testing.T) {
	s, dir := newTestRecordStore(t)
	if err := s.WriteProvisional("default", "a", runtimeLlamaServer, SpawnedProcess{PID: 4242}); err != nil {
		t.Fatal(err)
	}
	if err := s.Remove("default", "a"); err != nil {
		t.Fatalf("Remove: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "default_a.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("record still present: %v", err)
	}
	if err := s.Remove("default", "a"); err != nil {
		t.Fatalf("second Remove: %v", err)
	}
}

func TestEngineRecordStore_DeadPIDFailsProvisional(t *testing.T) {
	s, _ := newTestRecordStore(t)
	if err := s.WriteProvisional("default", "a", runtimeLlamaServer, SpawnedProcess{PID: 999999}); err == nil {
		t.Fatal("provisional record written for a PID with no start token")
	}
}

func TestEngineRecordStore_DirErrorFailsWrites(t *testing.T) {
	s := newEngineRecordStore("", "v", fakeInspector{}, errors.New("home directory is unknown"))
	err := s.WriteRunning(&ManagedProcess{Name: "a", Namespace: "default"})
	if err == nil || !strings.Contains(err.Error(), "home directory is unknown") {
		t.Fatalf("err = %v, want the state directory error", err)
	}
}

func TestEngineRecordStore_FailedWriteLeavesNoTemp(t *testing.T) {
	s, dir := newTestRecordStore(t)
	// A directory where the record file should be makes the rename fail.
	if err := os.MkdirAll(filepath.Join(dir, "default_a.json"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := s.WriteRunning(&ManagedProcess{Name: "a", Namespace: "default", PID: 4242}); err == nil {
		t.Fatal("write over a directory succeeded")
	}
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".") {
			t.Errorf("temp file %q left behind", e.Name())
		}
	}
}

func TestEngineRecordStore_ConcurrentKeys(t *testing.T) {
	s, dir := newTestRecordStore(t)
	var wg sync.WaitGroup
	for i := range 20 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			p := &ManagedProcess{Name: fmt.Sprintf("svc-%d", i), Namespace: "default", PID: 0, Runtime: "ollama"}
			if err := s.WriteRunning(p); err != nil {
				t.Errorf("WriteRunning %d: %v", i, err)
			}
		}()
	}
	wg.Wait()
	for i := range 20 {
		if rec := readRecord(t, dir, fmt.Sprintf("svc-%d", i)); rec["name"] != fmt.Sprintf("svc-%d", i) {
			t.Errorf("record %d = %v", i, rec)
		}
	}
}

func TestEngineRecordStore_ReadIgnoresSymlink(t *testing.T) {
	s, dir := newTestRecordStore(t)
	sp := SpawnedProcess{PID: 4242, Port: 1, Executable: "/bin/x"}
	if err := s.WriteProvisional("default", "real", runtimeLlamaServer, sp); err != nil {
		t.Fatal(err)
	}
	if _, ok := s.read("default", "real"); !ok {
		t.Fatal("a regular record was not read")
	}
	if err := os.Symlink(filepath.Join(dir, "default_real.json"), filepath.Join(dir, "default_link.json")); err != nil {
		t.Fatal(err)
	}
	if _, ok := s.read("default", "link"); ok {
		t.Fatal("a symlinked record was read, want it treated as no record")
	}
}

// A version-1 record is listed, so its engine can be retired; any other
// version is skipped and reported.
func TestEngineRecordStore_ListSkipsOtherVersions(t *testing.T) {
	s, dir := newTestRecordStore(t)
	if err := s.WriteRunning(&ManagedProcess{Name: "a", Namespace: "default", PID: 0, Runtime: "ollama"}); err != nil {
		t.Fatal(err)
	}
	for name, raw := range map[string]string{
		"old":    `{"version":1,"namespace":"default","name":"old","pid":4242}`,
		"future": `{"version":3,"namespace":"default","name":"future","pid":4243}`,
	} {
		if err := os.WriteFile(filepath.Join(dir, "default_"+name+".json"), []byte(raw), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	recs, errs := s.List()
	got := map[string]int{}
	for _, r := range recs {
		got[r.Name] = r.Version
	}
	if len(recs) != 2 || got["a"] != engineRecordVersion || got["old"] != legacyEngineRecordVersion {
		t.Fatalf("records = %+v, want the version 2 record and the version 1 one", recs)
	}
	if len(errs) != 1 || !strings.Contains(errs[0].Error(), "version 3") {
		t.Fatalf("errs = %v, want one error naming the unread version 3", errs)
	}
}

func TestEngineRecordStore_ListMissingDirIsEmpty(t *testing.T) {
	s, _ := newTestRecordStore(t)
	if recs, errs := s.List(); len(recs) != 0 || len(errs) != 0 {
		t.Fatalf("List on a missing directory = %v, %v; want nothing", recs, errs)
	}
}

func TestEngineRecordStore_ProvisionalRecordsPGID(t *testing.T) {
	s, dir := newTestRecordStore(t)
	if err := s.WriteProvisional("default", "p", runtimeLlamaServer, SpawnedProcess{PID: 4242, PGID: 4242}); err != nil {
		t.Fatal(err)
	}
	if rec := readRecord(t, dir, "p"); rec["pgid"] != float64(4242) || rec["version"] != float64(2) {
		t.Fatalf("record = %v, want pgid 4242 at version 2", rec)
	}
}

func TestEngineRecordStore_RunningKeepsPGID(t *testing.T) {
	s, dir := newTestRecordStore(t)
	if err := s.WriteProvisional("default", "p", runtimeLlamaServer, SpawnedProcess{PID: 4242, PGID: 4242}); err != nil {
		t.Fatal(err)
	}
	running := &ManagedProcess{Name: "p", Namespace: "default", PID: 4242, Runtime: runtimeLlamaServer}
	if err := s.WriteRunning(running); err != nil {
		t.Fatal(err)
	}
	if rec := readRecord(t, dir, "p"); rec["pgid"] != float64(4242) {
		t.Fatalf("record = %v, want pgid kept across WriteRunning", rec)
	}
}
