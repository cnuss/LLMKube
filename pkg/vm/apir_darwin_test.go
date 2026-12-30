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
	"encoding/binary"
	"errors"
	"slices"
	"testing"
	"unsafe"
)

// fakeAPIRBackendLibrary records what the server asks of it.
type fakeAPIRBackendLibrary struct {
	initializeCode   uint32
	initialized      []uint32
	deinitialized    []uint32
	dispatchIndexes  []uint32
	requests         [][]byte
	replyContents    []byte
	replyBytes       int
	dispatchCode     uint32
	sharedMemorySeen unsafe.Pointer
	lookup           apirSharedMemoryLookup
	lookupResourceID uint32
}

func (f *fakeAPIRBackendLibrary) initialize(contextID uint32) uint32 {
	f.initialized = append(f.initialized, contextID)
	return f.initializeCode
}

func (f *fakeAPIRBackendLibrary) dispatch(contextID, dispatchIndex uint32, request, reply []byte) (uint32, int) {
	f.dispatchIndexes = append(f.dispatchIndexes, dispatchIndex)
	f.requests = append(f.requests, append([]byte{}, request...))
	if f.lookupResourceID != 0 {
		f.sharedMemorySeen = f.lookup(contextID, f.lookupResourceID)
	}
	copy(reply, f.replyContents)
	return f.dispatchCode, f.replyBytes
}

func (f *fakeAPIRBackendLibrary) deinitialize(contextID uint32) {
	f.deinitialized = append(f.deinitialized, contextID)
}

// apirTestRig is an APIR server over an executor holding only contexts and
// blobs, which is all the server touches.
type apirTestRig struct {
	t        *testing.T
	executor *metalExecutor
	server   *apirServer
	library  *fakeAPIRBackendLibrary
	opens    int
	openErr  error
	logs     []string
}

func newAPIRTestRig(t *testing.T) *apirTestRig {
	rig := &apirTestRig{
		t:        t,
		executor: &metalExecutor{resources: map[uint32]*blobResource{}, contexts: map[uint32]*gpuContext{}},
		library:  &fakeAPIRBackendLibrary{initializeCode: apirLoadLibraryInitBaseIndex},
	}
	rig.server = newAPIRServer(rig.executor, func(lookup apirSharedMemoryLookup) (apirBackendLibrary, error) {
		rig.opens++
		if rig.openErr != nil {
			return nil, rig.openErr
		}
		rig.library.lookup = lookup
		return rig.library, nil
	}, func(line string) { rig.logs = append(rig.logs, line) })
	return rig
}

func (rig *apirTestRig) context(id, capset uint32) *gpuContext {
	rig.executor.lastGen++
	ctx := &gpuContext{id: id, capset: capset, generation: rig.executor.lastGen}
	rig.executor.contexts[id] = ctx
	return ctx
}

func (rig *apirTestRig) blob(id uint32, owner *gpuContext, size int) *blobResource {
	r := &blobResource{id: id, memory: make([]byte, size), size: size, owner: owner.id,
		ownerGeneration: owner.generation}
	rig.executor.resources[id] = r
	return r
}

func apirCommand(commandType, flags, replyResourceID uint32, arguments ...uint32) []byte {
	var w guestWriter
	w.u32(commandType)
	w.u32(flags)
	w.u32(replyResourceID)
	for _, argument := range arguments {
		w.u32(argument)
	}
	return w.data
}

// notification is the reply blob's notification word: 0 when the server did
// not answer, else 1 + the command's code.
func notification(reply *blobResource) uint32 { return binary.LittleEndian.Uint32(reply.memory) }

func TestAPIRHandshakeRepliesWithTheHostProtocol(t *testing.T) {
	rig := newAPIRTestRig(t)
	ctx := rig.context(1, apirCapsetID)
	reply := rig.blob(10, ctx, 16384)
	rig.server.submit(ctx, apirCommand(apirCommandHandshake, 0, 10, apirProtocolMajor, apirProtocolMinor))
	if got := notification(reply); got != 1+apirHandshakeMagic {
		t.Fatalf("notification = %#x, want 1 + the handshake magic %#x", got, apirHandshakeMagic)
	}
	major := binary.LittleEndian.Uint32(reply.memory[4:])
	minor := binary.LittleEndian.Uint32(reply.memory[8:])
	if major != apirProtocolMajor || minor != apirProtocolMinor {
		t.Errorf("host protocol = %d.%d, want %d.%d", major, minor, apirProtocolMajor, apirProtocolMinor)
	}
	if len(rig.logs) != 0 {
		t.Errorf("a matching handshake logged %q", rig.logs)
	}
	rig.server.submit(ctx, apirCommand(apirCommandHandshake, 0, 10, 9, 9))
	if len(rig.logs) != 1 {
		t.Errorf("a protocol mismatch logged %q, want one line", rig.logs)
	}
}

func TestAPIRLoadLibraryCodes(t *testing.T) {
	rig := newAPIRTestRig(t)
	ctx := rig.context(1, apirCapsetID)
	reply := rig.blob(10, ctx, 16384)
	rig.server.submit(ctx, apirCommand(apirCommandLoadLibrary, 0, 10))
	if got := notification(reply); got != 1+apirLoadLibrarySuccess {
		t.Fatalf("first load = %d, want 1 + success", got)
	}
	if !slices.Equal(rig.library.initialized, []uint32{1}) {
		t.Errorf("initialized contexts = %v, want [1]", rig.library.initialized)
	}
	rig.server.submit(ctx, apirCommand(apirCommandLoadLibrary, 0, 10))
	if got := notification(reply); got != 1+apirLoadLibraryAlreadyLoaded || rig.opens != 1 {
		t.Errorf("second load = %d after %d opens, want 1 + already loaded and one open", got, rig.opens)
	}

	other := rig.context(2, apirCapsetID)
	otherReply := rig.blob(20, other, 16384)
	rig.server.submit(other, apirCommand(apirCommandLoadLibrary, 0, 20))
	if got := notification(otherReply); got != 1+apirLoadLibraryCannotOpen {
		t.Errorf("a second context's load = %d, want 1 + cannot open: one context per VM", got)
	}

	rig.server.contextDestroyed(1)
	if !slices.Equal(rig.library.deinitialized, []uint32{1}) {
		t.Errorf("deinitialized contexts = %v, want [1]", rig.library.deinitialized)
	}
	rig.server.contextDestroyed(2)
	if len(rig.library.deinitialized) != 1 {
		t.Errorf("a context that never loaded the library was deinitialized: %v", rig.library.deinitialized)
	}
	again := rig.context(1, apirCapsetID)
	againReply := rig.blob(30, again, 16384)
	rig.server.submit(again, apirCommand(apirCommandLoadLibrary, 0, 30))
	if got := notification(againReply); got != 1+apirLoadLibraryCannotOpen {
		t.Errorf("a load after the loading context is gone = %d, want 1 + cannot open", got)
	}
}

func TestAPIRLoadLibraryFailures(t *testing.T) {
	rig := newAPIRTestRig(t)
	rig.openErr = errors.New("no such file")
	ctx := rig.context(1, apirCapsetID)
	reply := rig.blob(10, ctx, 16384)
	rig.server.submit(ctx, apirCommand(apirCommandLoadLibrary, 0, 10))
	if got := notification(reply); got != 1+apirLoadLibraryCannotOpen {
		t.Errorf("an unopenable library = %d, want 1 + cannot open", got)
	}

	rig = newAPIRTestRig(t)
	const backendCodeNoDevice = 8
	rig.library.initializeCode = apirLoadLibraryInitBaseIndex + backendCodeNoDevice
	ctx = rig.context(1, apirCapsetID)
	reply = rig.blob(10, ctx, 16384)
	rig.server.submit(ctx, apirCommand(apirCommandLoadLibrary, 0, 10))
	want := 1 + apirLoadLibraryInitBaseIndex + apirLoadLibraryInitBaseIndex + backendCodeNoDevice
	if got := notification(reply); got != want {
		t.Errorf("a failed initialize = %d, want %d: virglrenderer adds the base index to the library's code", got, want)
	}
	rig.server.submit(ctx, apirCommand(apirCommandForward, 1, 10))
	if got := notification(reply); got != 1+apirForwardNoDispatchFunction {
		t.Errorf("a forward after a failed load = %d, want 1 + no dispatch function", got)
	}
}

func TestAPIRForward(t *testing.T) {
	rig := newAPIRTestRig(t)
	ctx := rig.context(1, apirCapsetID)
	reply := rig.blob(10, ctx, 16384)
	buffer := rig.blob(11, ctx, 4096)
	rig.server.submit(ctx, apirCommand(apirCommandForward, 1, 10))
	if got := notification(reply); got != 1+apirForwardNoDispatchFunction {
		t.Fatalf("a forward before the load = %d, want 1 + no dispatch function", got)
	}
	rig.server.submit(ctx, apirCommand(apirCommandLoadLibrary, 0, 10))

	rig.library.replyContents = []byte{7, 0, 0, 0}
	rig.library.replyBytes = 4
	rig.library.dispatchCode = 3
	rig.library.lookupResourceID = 11
	const deviceBufferFromPtr = 9
	rig.server.submit(ctx, apirCommand(apirCommandForward, deviceBufferFromPtr, 10, 11, 0xaabbccdd))
	if got := notification(reply); got != 1+apirForwardBaseIndex+3 {
		t.Errorf("forward = %d, want 1 + the forward base index + the library's code", got)
	}
	if !slices.Equal(rig.library.dispatchIndexes, []uint32{deviceBufferFromPtr}) {
		t.Errorf("dispatch indexes = %v, want the command flags", rig.library.dispatchIndexes)
	}
	var wantRequest guestWriter
	wantRequest.u32(11)
	wantRequest.u32(0xaabbccdd)
	if !slices.Equal(rig.library.requests[0], wantRequest.data) {
		t.Errorf("request = %x, want the payload after the 12-byte header", rig.library.requests[0])
	}
	if !slices.Equal(reply.memory[4:8], []byte{7, 0, 0, 0}) {
		t.Errorf("reply payload = %x, want the library's bytes after the notification word", reply.memory[4:8])
	}
	if rig.library.sharedMemorySeen != buffer.pointer() {
		t.Error("get_shmem_ptr did not return the context's own blob memory")
	}

	rig.library.replyBytes = len(reply.memory)
	rig.server.submit(ctx, apirCommand(apirCommandForward, 1, 10))
	if got := notification(reply); got != 1+apirForwardNoDispatchFunction {
		t.Errorf("a reply over the blob = %d, want 1 + no dispatch function", got)
	}
	if rig.server.forwards != 2 {
		t.Errorf("forwards = %d, want 2", rig.server.forwards)
	}
}

func TestAPIRUnansweredCommands(t *testing.T) {
	rig := newAPIRTestRig(t)
	ctx := rig.context(1, apirCapsetID)
	other := rig.context(2, apirCapsetID)
	reply := rig.blob(10, ctx, 16384)
	othersReply := rig.blob(20, other, 16384)
	rig.server.submit(ctx, apirCommand(apirCommandHandshake, 0, 20, 0, 2))
	if notification(othersReply) != 0 {
		t.Error("a command wrote another context's reply blob")
	}
	rig.server.submit(ctx, apirCommand(99, 0, 10))
	if notification(reply) != 0 {
		t.Error("an unknown command type was answered")
	}
	rig.server.submit(ctx, []byte{1, 0})
	if len(rig.logs) != 3 {
		t.Errorf("logs = %q, want one line per unanswered command", rig.logs)
	}
}

func TestAPIRSharedMemoryLookup(t *testing.T) {
	rig := newAPIRTestRig(t)
	ctx := rig.context(1, apirCapsetID)
	mtlv := rig.context(2, mtlvCapsetID)
	own := rig.blob(10, ctx, 4096)
	rig.blob(20, mtlv, 4096)
	if got := rig.server.sharedMemory(1, 10); got != own.pointer() {
		t.Error("lookup of the context's own blob failed")
	}
	if rig.server.sharedMemory(1, 20) != nil || rig.server.sharedMemory(2, 20) != nil ||
		rig.server.sharedMemory(3, 10) != nil {
		t.Error("lookup returned another context's blob, an mtlv context's blob or a missing context's")
	}
}

func TestCapsetNegotiation(t *testing.T) {
	var ids []uint32
	for index := uint32(0); ; index++ {
		body, ok := capsetInfoBody(index)
		if !ok {
			break
		}
		r := guestReader{data: body}
		id, _ := r.u32()
		maxVersion, _ := r.u32()
		maxBytes, _ := r.u32()
		ids = append(ids, id)
		if id == apirCapsetID && (maxVersion != apirCapsetVersion || maxBytes != apirCapsetBytes) {
			t.Errorf("APIR capset info = version %d, %d bytes", maxVersion, maxBytes)
		}
	}
	if !slices.Equal(ids, []uint32{mtlvCapsetID, apirCapsetID}) {
		t.Errorf("capsets = %v, want mtlv then APIR", ids)
	}
	data := apirCapsetData()
	if len(data) != apirCapsetBytes || binary.LittleEndian.Uint32(data) != apirCapsetVersion ||
		binary.LittleEndian.Uint32(data[4:]) != 1 {
		t.Errorf("APIR capset = %x, want version 1, blob resources supported, reserved zero", data)
	}
}

func TestSharedMemoryWindowIsAPowerOfTwoSpanningTheBlobBudget(t *testing.T) {
	const gib = 1 << 30
	for _, c := range []struct{ budget, want uint64 }{
		{0, 8 * gib},
		{5 * gib, 8 * gib},
		{8 * gib, 8 * gib},
		{8*gib + 1, 16 * gib},
		{12 * gib, 16 * gib},
		{16 * gib, 16 * gib},
		{48 * gib, 64 * gib},
	} {
		if got := sharedMemoryWindowBytes(c.budget); got != c.want {
			t.Errorf("window for a %d-byte budget = %d, want %d", c.budget, got, c.want)
		}
	}
}
