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
	"os"
	"strings"
	"testing"
)

// apirHostLibraryDirEnv names a directory holding the host API Remoting
// libraries (make build-llmkube-vm-apir-host), for the test that drives
// the real backend library on this Mac's Metal GPU; unset, a llmkube_vm_embed
// build uses its own.
const apirHostLibraryDirEnv = "LLMKUBE_VM_APIR_HOST_LIBRARY_DIR"

// llama.cpp's FORWARD dispatch indexes (backend/shared/apir_backend.gen.h).
const (
	apirDispatchDeviceGetCount      = 1
	apirDispatchDeviceGetName       = 2
	apirDispatchDeviceGetProps      = 8
	apirDispatchDeviceBufferFromPtr = 9
	apirDispatchBufferGetBase       = 16
	apirDispatchBufferClear         = 20
	apirDispatchBufferFreeBuffer    = 21
)

// TestAPIRBackendLibraryOnMetal runs the commands a ggml-virtgpu guest
// sends at start-up, through the server, against the real backend library
// and libggml-metal: the library maps the context's own blob as a Metal
// buffer, and a clear through it lands in that blob.
func TestAPIRBackendLibraryOnMetal(t *testing.T) {
	hostLibraryDir := os.Getenv(apirHostLibraryDirEnv)
	if hostLibraryDir == "" {
		payload, err := EmbeddedAPIRPayload()
		if err != nil {
			t.Skipf("set %s to a directory holding the host API Remoting libraries, or build with "+
				"llmkube_vm_embed: %v", apirHostLibraryDirEnv, err)
		}
		if hostLibraryDir, err = payload.EnsureHostLibraries(t.TempDir()); err != nil {
			t.Fatal(err)
		}
	}
	if err := loadFrameworks(); err != nil {
		t.Fatal(err)
	}
	deviceQueue := newDispatchQueue("llmkube.vm.gpu.test")
	executor, err := newMetalExecutor(deviceQueue, func(line string) { t.Log(line) })
	if err != nil {
		t.Skipf("no Metal device: %v", err)
	}
	server := newAPIRServer(executor, openPuregoAPIRBackendLibrary(hostLibraryDir), func(line string) { t.Log(line) })
	const contextID, replyID, bufferID = 1, 10, 11
	if err := executor.createContext(contextID, apirCapsetID, "llama-server"); err != nil {
		t.Fatal(err)
	}
	ctx := executor.context(contextID)
	page := executor.pageSize
	if err := executor.createResource(replyID, page, contextID); err != nil {
		t.Fatal(err)
	}
	const bufferBytes = 64 << 20
	allocated := func() uint64 { return sendUint(executor.device, sel("currentAllocatedSize")) }
	beforeBlob := allocated()
	if err := executor.createResource(bufferID, bufferBytes, contextID); err != nil {
		t.Fatal(err)
	}
	afterBlob := allocated()
	reply, buffer := executor.resource(replyID), executor.resource(bufferID)

	submit := func(commandType, flags uint32, arguments []byte) (uint32, *guestReader) {
		t.Helper()
		binary.LittleEndian.PutUint32(reply.memory, 0)
		var w guestWriter
		w.u32(commandType)
		w.u32(flags)
		w.u32(replyID)
		w.bytes(arguments)
		// On the device queue, as the device runs it: the library's callbacks
		// then re-enter Go from a dispatch queue thread.
		deviceQueue.sync(func() { server.submit(ctx, w.data) })
		notified := binary.LittleEndian.Uint32(reply.memory)
		if notified == 0 {
			t.Fatalf("command %d/%d got no reply", commandType, flags)
		}
		return notified - 1, &guestReader{data: reply.memory[apirReplyNotificationBytes:]}
	}
	forward := func(dispatchIndex uint32, arguments []byte) *guestReader {
		t.Helper()
		code, r := submit(apirCommandForward, dispatchIndex, arguments)
		if code != apirForwardBaseIndex {
			t.Fatalf("forward %d = code %d, want success (%d)", dispatchIndex, code, apirForwardBaseIndex)
		}
		return r
	}

	var version guestWriter
	version.u32(apirProtocolMajor)
	version.u32(apirProtocolMinor)
	if code, _ := submit(apirCommandHandshake, 0, version.data); code != apirHandshakeMagic {
		t.Fatalf("handshake = %#x", code)
	}
	if code, _ := submit(apirCommandLoadLibrary, 0, nil); code != apirLoadLibrarySuccess {
		t.Fatalf("load library = %d, want success", code)
	}
	defer deviceQueue.sync(func() { server.contextDestroyed(contextID) })

	if count, _ := forward(apirDispatchDeviceGetCount, nil).u32(); count < 1 {
		t.Fatalf("device count = %d", count)
	}
	r := forward(apirDispatchDeviceGetName, nil)
	nameBytes, _ := r.u64()
	name, _ := r.take(int(nameBytes)) //nolint:gosec // G115: a device name's length
	t.Logf("device %q", strings.TrimRight(string(name), "\x00"))

	props := forward(apirDispatchDeviceGetProps, nil)
	caps := make([]uint32, 0, 5)
	for range 5 {
		value, _ := props.u32()
		caps = append(caps, value&0xff)
	}
	if caps[2] != 1 {
		t.Errorf("buffer_from_host_ptr = %d: ggml-virtgpu then copies weights instead of mapping them", caps[2])
	}

	var fromPtr guestWriter
	fromPtr.u32(bufferID)
	fromPtr.u64(bufferBytes)
	fromPtr.u64(bufferBytes)
	handle, _ := forward(apirDispatchDeviceBufferFromPtr, fromPtr.data).u64()
	afterFromPtr := allocated()
	if afterBlob != beforeBlob || afterFromPtr-afterBlob < bufferBytes {
		t.Errorf("Metal's allocated size grew %d bytes for the blob and %d for buffer_from_ptr; want 0 and "+
			"the blob's %d: an APIR blob is one Metal buffer, the library's", afterBlob-beforeBlob,
			afterFromPtr-afterBlob, bufferBytes)
	}
	if handle == 0 {
		t.Fatal("buffer_from_ptr returned no buffer")
	}
	var handleArgument guestWriter
	handleArgument.u64(handle)
	base, _ := forward(apirDispatchBufferGetBase, handleArgument.data).u64()
	if uintptr(base) != uintptr(buffer.pointer()) {
		t.Errorf("buffer base = %#x, want the blob's memory %p", base, buffer.pointer())
	}
	var clear guestWriter
	clear.u64(handle)
	clear.u32(0xab)
	forward(apirDispatchBufferClear, clear.data)
	for _, i := range []int{0, bufferBytes / 2, bufferBytes - 1} {
		if buffer.memory[i] != 0xab {
			t.Fatalf("blob byte %d = %#x after a clear to 0xab: the Metal buffer is not the blob", i, buffer.memory[i])
		}
	}
	forward(apirDispatchBufferFreeBuffer, handleArgument.data)
}
