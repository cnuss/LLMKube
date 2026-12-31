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
	"fmt"
	"unsafe"
)

// llama.cpp's API Remoting (APIR) protocol, which its ggml-virtgpu backend
// speaks (ggml/src/ggml-virtgpu/backend/shared/api_remoting.h and
// include/apir_hw.h), and which virglrenderer's APIR component answers on
// other hypervisors.
const (
	apirCapsetID      uint32 = 10
	apirCapsetVersion uint32 = 1
	// apirCapsetBytes is virgl_renderer_capset_apir: apir_version,
	// supports_blob_resources and four reserved words.
	apirCapsetBytes = 24

	apirCommandHandshake   uint32 = 0
	apirCommandLoadLibrary uint32 = 1
	apirCommandForward     uint32 = 2

	apirProtocolMajor  uint32 = 0
	apirProtocolMinor  uint32 = 2
	apirHandshakeMagic uint32 = 0xab1e

	apirLoadLibrarySuccess       uint32 = 0
	apirLoadLibraryAlreadyLoaded uint32 = 2
	apirLoadLibraryCannotOpen    uint32 = 4
	// apirLoadLibraryInitBaseIndex is added to the backend library's own
	// initialization code.
	apirLoadLibraryInitBaseIndex uint32 = 6

	apirForwardNoDispatchFunction uint32 = 1
	// apirForwardBaseIndex is added to the backend library's dispatch code.
	apirForwardBaseIndex uint32 = 4

	// apirReplyNotificationBytes is the reply blob's first word, which the
	// guest polls: 0 while the host works, then 1 + the command's code. The
	// reply's payload follows it.
	apirReplyNotificationBytes = 4
)

// apirCapsetData is virgl_renderer_capset_apir for GET_CAPSET.
func apirCapsetData() []byte {
	var w guestWriter
	w.u32(apirCapsetVersion)
	w.u32(1) // supports_blob_resources
	w.zeros(apirCapsetBytes - 8)
	return w.data
}

// apirSharedMemoryLookup is a context's blob memory by resource id, or nil
// when the context does not own that blob: the backend library's
// get_shmem_ptr.
type apirSharedMemoryLookup func(contextID, resourceID uint32) unsafe.Pointer

// apirBackendLibrary is llama.cpp's API Remoting backend library
// (libggml-virtgpu-backend), the host side of ggml-virtgpu.
type apirBackendLibrary interface {
	// initialize loads the GGML backend for contextID and returns
	// apir_backend_initialize's code: apirLoadLibraryInitBaseIndex on
	// success.
	initialize(contextID uint32) uint32
	// dispatch runs one FORWARD: request is the guest's encoded arguments
	// and reply is where the library encodes its results. It returns the
	// library's code and how many reply bytes it wrote.
	dispatch(contextID, dispatchIndex uint32, request, reply []byte) (code uint32, replyBytes int)
	// deinitialize frees what the library holds for contextID.
	deinitialize(contextID uint32)
}

// apirBackendLibraryOpener loads the backend library, which looks up blob
// memory through lookup.
type apirBackendLibraryOpener func(lookup apirSharedMemoryLookup) (apirBackendLibrary, error)

// apirServer answers APIR contexts' commands on the device queue, as
// virglrenderer's APIR component does: each command runs to completion
// before its fence is answered, and its reply is published by the reply
// blob's notification word. One context per VM process may load the backend
// library: it keeps its GGML backend in process globals, which its deinit
// does not reset.
type apirServer struct {
	executor    *metalExecutor
	openLibrary apirBackendLibraryOpener
	library     apirBackendLibrary
	// libraryContext and libraryContextGeneration are the context that
	// loaded the library; libraryLoadAttempted stays set after it is gone.
	libraryContext           uint32
	libraryContextGeneration uint64
	libraryContextAlive      bool
	libraryLoadAttempted     bool
	commands                 int
	forwards                 int
	log                      func(string)
}

func newAPIRServer(executor *metalExecutor, openLibrary apirBackendLibraryOpener, log func(string)) *apirServer {
	return &apirServer{executor: executor, openLibrary: openLibrary, log: log}
}

// sharedMemory is the lookup the backend library's get_shmem_ptr calls.
func (s *apirServer) sharedMemory(contextID, resourceID uint32) unsafe.Pointer {
	ctx := s.executor.context(contextID)
	if ctx == nil || ctx.capset != apirCapsetID {
		return nil
	}
	resource := s.executor.ownedResource(resourceID, ctx)
	if resource == nil {
		s.log(fmt.Sprintf("gpu: apir ctx %d asked for blob %d, which is not its own", contextID, resourceID))
		return nil
	}
	return resource.pointer()
}

// submit runs one SUBMIT_3D payload of an APIR context. A command whose
// header or reply blob is unusable gets no reply, as virglrenderer gives
// none: the guest's wait for it times out or hangs.
func (s *apirServer) submit(ctx *gpuContext, payload []byte) {
	s.commands++
	r := &guestReader{data: payload}
	commandType, err := r.u32()
	var flags, replyResourceID uint32
	if err == nil {
		flags, err = r.u32()
	}
	if err == nil {
		replyResourceID, err = r.u32()
	}
	if err != nil {
		s.log(fmt.Sprintf("gpu: apir ctx %d: malformed command header: %v", ctx.id, err))
		return
	}
	reply := s.executor.ownedResource(replyResourceID, ctx)
	if reply == nil || len(reply.memory) <= apirReplyNotificationBytes {
		s.log(fmt.Sprintf("gpu: apir ctx %d: reply blob %d is not its own", ctx.id, replyResourceID))
		return
	}
	code, answered := s.serve(ctx, commandType, flags, r, reply.memory[apirReplyNotificationBytes:])
	if !answered {
		return
	}
	publishSeq(reply.memory, 0, 1+code)
}

// serve runs one command and returns its code; answered is false for a
// command that gets no reply.
func (s *apirServer) serve(ctx *gpuContext, commandType, flags uint32, r *guestReader,
	replyPayload []byte) (code uint32, answered bool) {
	switch commandType {
	case apirCommandHandshake:
		guestMajor, majorErr := r.u32()
		guestMinor, minorErr := r.u32()
		if majorErr != nil || minorErr != nil {
			s.log(fmt.Sprintf("gpu: apir ctx %d: handshake without a protocol version", ctx.id))
		} else if guestMajor != apirProtocolMajor || guestMinor != apirProtocolMinor {
			s.log(fmt.Sprintf("gpu: apir ctx %d: guest protocol %d.%d, host %d.%d", ctx.id,
				guestMajor, guestMinor, apirProtocolMajor, apirProtocolMinor))
		}
		var w guestWriter
		w.u32(apirProtocolMajor)
		w.u32(apirProtocolMinor)
		copy(replyPayload, w.data)
		return apirHandshakeMagic, true
	case apirCommandLoadLibrary:
		return s.loadLibrary(ctx), true
	case apirCommandForward:
		if s.library == nil || !s.ownsLibrary(ctx) {
			s.log(fmt.Sprintf("gpu: apir ctx %d: forward before its library is loaded", ctx.id))
			return apirForwardNoDispatchFunction, true
		}
		s.forwards++
		request := r.data[r.offset:]
		libraryCode, replyBytes := s.library.dispatch(ctx.id, flags, request, replyPayload)
		if replyBytes < 0 || replyBytes > len(replyPayload) {
			s.log(fmt.Sprintf("gpu: apir ctx %d: dispatch %d wrote %d reply bytes, over the %d available",
				ctx.id, flags, replyBytes, len(replyPayload)))
			return apirForwardNoDispatchFunction, true
		}
		return apirForwardBaseIndex + libraryCode, true
	default:
		s.log(fmt.Sprintf("gpu: apir ctx %d: unknown command type %d", ctx.id, commandType))
		return 0, false
	}
}

func (s *apirServer) ownsLibrary(ctx *gpuContext) bool {
	return s.libraryContextAlive && s.libraryContext == ctx.id && s.libraryContextGeneration == ctx.generation
}

// loadLibrary answers LOADLIBRARY with virglrenderer's codes.
func (s *apirServer) loadLibrary(ctx *gpuContext) uint32 {
	if s.ownsLibrary(ctx) {
		return apirLoadLibraryAlreadyLoaded
	}
	if s.libraryLoadAttempted {
		s.log(fmt.Sprintf("gpu: apir ctx %d: the API Remoting library serves one context per VM, "+
			"and context %d loaded it; restart the VM", ctx.id, s.libraryContext))
		return apirLoadLibraryCannotOpen
	}
	s.libraryLoadAttempted = true
	s.libraryContext, s.libraryContextGeneration = ctx.id, ctx.generation
	library, err := s.openLibrary(s.sharedMemory)
	if err != nil {
		s.log(fmt.Sprintf("gpu: apir ctx %d: open the API Remoting library: %v", ctx.id, err))
		return apirLoadLibraryCannotOpen
	}
	initCode := library.initialize(ctx.id)
	if initCode != 0 && initCode != apirLoadLibraryInitBaseIndex {
		s.log(fmt.Sprintf("gpu: apir ctx %d: the API Remoting library failed to initialize (code %d)",
			ctx.id, initCode))
		return apirLoadLibraryInitBaseIndex + initCode
	}
	s.library = library
	s.libraryContextAlive = true
	s.log(fmt.Sprintf("gpu: apir ctx %d: API Remoting library loaded", ctx.id))
	return apirLoadLibrarySuccess
}

// contextDestroyed frees what the library holds for a destroyed context.
func (s *apirServer) contextDestroyed(contextID uint32) {
	if !s.libraryContextAlive || s.libraryContext != contextID {
		return
	}
	s.libraryContextAlive = false
	if s.library != nil {
		s.library.deinitialize(contextID)
	}
}

// allContextsDestroyed is contextDestroyed for a device reset or stop.
func (s *apirServer) allContextsDestroyed() {
	if s.libraryContextAlive {
		s.contextDestroyed(s.libraryContext)
	}
}
