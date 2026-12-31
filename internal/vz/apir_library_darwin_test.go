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

package vz

import (
	"encoding/binary"
	"math"
	"os"
	"strings"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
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
	apirDispatchDeviceGetBufferType = 7
	apirDispatchDeviceGetProps      = 8
	apirDispatchDeviceBufferFromPtr = 9
	apirDispatchBufferTypeAllocSize = 15
	apirDispatchBufferGetBase       = 16
	apirDispatchBufferClear         = 20
	apirDispatchBufferFreeBuffer    = 21
	apirDispatchGraphCompute        = 22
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
	const contextID, replyID, bufferID, graphID = 1, 10, 11, 12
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
	if err := executor.createResource(graphID, page, contextID); err != nil {
		t.Fatal(err)
	}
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
	// Graph computes, as every decode step sends one: a SCALE of 64 floats
	// in the blob. The library decodes each graph into a ggml context of its
	// own, which on macOS is a vm_allocate region, so a context it keeps
	// shows as one more region per compute.
	const scaledFloats = 64
	inputOffset, outputOffset := 0, 4096
	for i := range scaledFloats {
		binary.LittleEndian.PutUint32(buffer.memory[inputOffset+4*i:], math.Float32bits(1.5))
	}
	graph := apirScaleGraph(handle, scaledFloats, uint64(inputOffset), uint64(outputOffset), 2)
	copy(executor.resource(graphID).memory, graph)
	var computeRequest guestWriter
	computeRequest.u32(graphID)
	computeRequest.u64(uint64(len(graph)))
	compute := func() {
		t.Helper()
		if status, _ := forward(apirDispatchGraphCompute, computeRequest.data).u32(); status != 0 {
			t.Fatalf("graph compute status = %d", status)
		}
	}
	compute()
	if got := math.Float32frombits(binary.LittleEndian.Uint32(buffer.memory[outputOffset:])); got != 3 {
		t.Fatalf("scaled value = %v, want 3: the graph did not run on the blob", got)
	}
	for range 50 {
		compute()
	}
	footprintBefore := taskPhysFootprint(t)
	const computes = 1000
	for range computes {
		compute()
	}
	grown := int64(taskPhysFootprint(t)) - int64(footprintBefore) //nolint:gosec // G115: footprints are far below 2^63
	t.Logf("%d graph computes grew the footprint by %d KiB", computes, grown>>10)
	// A kept decode context is at least a 16 KiB page per compute.
	if grown > computes*16<<10/4 {
		t.Errorf("%d graph computes grew the footprint by %d KiB: the library keeps what each decode allocates",
			computes, grown>>10)
	}
	forward(apirDispatchBufferFreeBuffer, handleArgument.data)

	// A flash-attention node as the guest's allocator sizes it, before it
	// has a buffer: Qwen3.5-9B's attention (head size 256, 16 query heads,
	// 4 KV heads) over 19 prompt tokens and 256 cached ones. ggml-metal
	// writes per-workgroup results past the node's ggml_nbytes when fewer
	// than 20 queries take its vec kernel, so the guest must reserve what the
	// host says, not ggml_nbytes (internal/vz/guest/apir).
	bufferType, _ := forward(apirDispatchDeviceGetBufferType, nil).u64()
	const queryTokens, cachedTokens, headSize, queryHeads, kvHeads = 19, 256, 256, 16, 4
	attention := ggmlTensorBytes(ggmlTypeF32, ggmlOpFlashAttnExt, [4]int64{headSize, queryHeads, queryTokens, 1})
	var sizeRequest guestWriter
	sizeRequest.u64(bufferType)
	sizeRequest.bytes(attention)
	sizeRequest.bytes(ggmlTensorBytes(ggmlTypeF32, 0, [4]int64{headSize, queryTokens, queryHeads, 1}))
	sizeRequest.bytes(ggmlTensorBytes(ggmlTypeF16, 0, [4]int64{headSize, cachedTokens, kvHeads, 1}))
	sizeRequest.bytes(ggmlTensorBytes(ggmlTypeF16, 0, [4]int64{headSize, cachedTokens, kvHeads, 1}))
	sizeRequest.bytes(ggmlTensorBytes(ggmlTypeF16, 0, [4]int64{cachedTokens, 32, 1, 1}))
	allocSize, _ := forward(apirDispatchBufferTypeAllocSize, sizeRequest.data).u64()
	const outputBytes = 4 * headSize * queryHeads * queryTokens
	const workgroupResultBytes = 4 * queryTokens * queryHeads * 32 * (headSize + 2)
	t.Logf("attention node: ggml_nbytes %d, Metal's alloc size %d", outputBytes, allocSize)
	if allocSize < outputBytes+workgroupResultBytes {
		t.Errorf("Metal's alloc size for the attention node = %d bytes, want at least its %d output bytes "+
			"plus %d of per-workgroup results", allocSize, outputBytes, workgroupResultBytes)
	}
}

// ggml values at enginecontainer.LlamaCppRevision (ggml/include/ggml.h).
const (
	ggmlTensorSize     = 336
	ggmlTypeF32        = 0
	ggmlTypeF16        = 1
	ggmlOpFlashAttnExt = 74
)

// ggmlTensorBytes is a struct ggml_tensor with type, op and ne, contiguous,
// as ggml-virtgpu encodes a tensor inline. A flash-attention node gets four
// non-NULL src pointers, which the host replaces with the tensors encoded
// after it.
func ggmlTensorBytes(tensorType, op uint32, ne [4]int64) []byte {
	b := make([]byte, ggmlTensorSize)
	binary.LittleEndian.PutUint32(b[0:], tensorType)
	elementBytes := uint64(4)
	if tensorType == ggmlTypeF16 {
		elementBytes = 2
	}
	stride := elementBytes
	for i, n := range ne {
		binary.LittleEndian.PutUint64(b[16+8*i:], uint64(n)) //nolint:gosec // G115: positive dims
		binary.LittleEndian.PutUint64(b[48+8*i:], stride)
		stride *= uint64(n) //nolint:gosec // G115: positive dims
	}
	binary.LittleEndian.PutUint32(b[80:], op)
	if op == ggmlOpFlashAttnExt {
		for i := range 4 {
			binary.LittleEndian.PutUint64(b[152+8*i:], uint64(i+1)) //nolint:gosec // G115: 1 to 4
		}
	}
	return b
}

// apir_rpc_tensor at enginecontainer.LlamaCppRevision
// (ggml/src/ggml-virtgpu/backend/shared/apir_cs_rpc.h).
const (
	apirRPCTensorSize     = 304
	ggmlOpScale           = 32
	ggmlTensorFlagCompute = 16
)

// apirScaleGraph is a serialized graph of one node, out = in * scale, over
// floats F32 values at inOffset and outOffset in the buffer whose host handle
// is buffer: n_nodes, the node ids, n_tensors, the tensors.
func apirScaleGraph(buffer uint64, floats int, inOffset, outOffset uint64, scale float32) []byte {
	tensor := func(id uint64, op uint32, offset uint64, src uint64) []byte {
		b := make([]byte, apirRPCTensorSize)
		binary.LittleEndian.PutUint64(b[0:], id)
		binary.LittleEndian.PutUint32(b[8:], ggmlTypeF32)
		binary.LittleEndian.PutUint64(b[16:], buffer)
		stride := uint32(4)
		for i, n := range [4]uint32{uint32(floats), 1, 1, 1} { //nolint:gosec // G115: a small count
			binary.LittleEndian.PutUint32(b[24+4*i:], n)
			binary.LittleEndian.PutUint32(b[40+4*i:], stride)
			stride *= n
		}
		binary.LittleEndian.PutUint32(b[56:], op)
		if op == ggmlOpScale {
			binary.LittleEndian.PutUint32(b[60:], math.Float32bits(scale))
			binary.LittleEndian.PutUint32(b[124:], ggmlTensorFlagCompute)
			binary.LittleEndian.PutUint64(b[128:], src)
		}
		binary.LittleEndian.PutUint64(b[224:], offset)
		return b
	}
	var w guestWriter
	w.u32(1)
	w.u64(2)
	w.u32(2)
	w.bytes(tensor(1, 0, inOffset, 0))
	w.bytes(tensor(2, ggmlOpScale, outOffset, 1))
	return w.data
}

// taskPhysFootprint is this process's physical footprint, as footprint(1)
// reports it (task_info TASK_VM_INFO's phys_footprint).
func taskPhysFootprint(t *testing.T) uint64 {
	t.Helper()
	libSystem, err := purego.Dlopen("/usr/lib/libSystem.B.dylib", purego.RTLD_NOW|purego.RTLD_GLOBAL)
	if err != nil {
		t.Fatal(err)
	}
	taskSelfAddress, err := purego.Dlsym(libSystem, "mach_task_self_")
	if err != nil {
		t.Fatal(err)
	}
	var taskInfo func(task uint32, flavor int32, info unsafe.Pointer, count *uint32) int32
	purego.RegisterLibFunc(&taskInfo, libSystem, "task_info")
	const taskVMInfo = 22
	const infoWords = 128
	info := make([]uint64, infoWords)
	count := uint32(infoWords * 2)                             // in natural_t words
	taskSelf := **(**uint32)(unsafe.Pointer(&taskSelfAddress)) //nolint:gosec // G103: libSystem's mach_task_self_
	//nolint:gosec // G103: task_info fills count words of info
	if code := taskInfo(taskSelf, taskVMInfo, unsafe.Pointer(&info[0]), &count); code != 0 {
		t.Fatalf("task_info: %d", code)
	}
	return info[18] // phys_footprint, at byte offset 144
}
