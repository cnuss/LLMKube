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
	"errors"
	"fmt"
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// The backend library asks get_config for these keys (ggml-virtgpu's
// backend/backend.cpp) and loads ggmlMetalLibraryFileName's registration
// function, so it drives llama.cpp's own Metal backend.
const (
	apirConfigGGMLLibraryPath         = "ggml.library.path"
	apirConfigGGMLLibraryRegistration = "ggml.library.reg"
	ggmlMetalRegistrationSymbol       = "ggml_backend_metal_reg"
)

// apirCallbacks is the backend library's struct virgl_apir_callbacks.
type apirCallbacks struct {
	getConfig   uintptr
	getShmemPtr uintptr
}

// puregoAPIRBackendLibrary is libggml-virtgpu-backend loaded with purego.
type puregoAPIRBackendLibrary struct {
	backendInitialize func(contextID uint32, callbacks *apirCallbacks) uint32
	backendDispatcher func(contextID uint32, callbacks *apirCallbacks, dispatchIndex uint32,
		requestStart, requestEnd, replyStart, replyEnd uintptr, replyEndAfter *uintptr) uint32
	backendDeinit func(contextID uint32)
	// configValues are get_config's answers, NUL-terminated, kept for the
	// process's life: the library may hold the pointers.
	configValues map[string][]byte
	lookup       apirSharedMemoryLookup
}

// The callbacks are C function pointers made once per process, which
// purego never frees; they reach the one library through
// activeAPIRBackendLibrary.
var (
	apirCallbacksOnce        sync.Once
	apirProcessCallbacks     *apirCallbacks
	activeAPIRBackendLibrary *puregoAPIRBackendLibrary
)

// openPuregoAPIRBackendLibrary loads the backend library from
// hostLibraryDir, where libggml-metal and libggml-base sit beside it.
func openPuregoAPIRBackendLibrary(hostLibraryDir string) apirBackendLibraryOpener {
	return func(lookup apirSharedMemoryLookup) (apirBackendLibrary, error) {
		if activeAPIRBackendLibrary != nil {
			return nil, errors.New("the API Remoting library is already loaded in this process")
		}
		handle, err := purego.Dlopen(filepath.Join(hostLibraryDir, apirBackendLibraryFileName),
			purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err != nil {
			return nil, err
		}
		library := &puregoAPIRBackendLibrary{
			configValues: map[string][]byte{
				apirConfigGGMLLibraryPath:         cString(filepath.Join(hostLibraryDir, ggmlMetalLibraryFileName)),
				apirConfigGGMLLibraryRegistration: cString(ggmlMetalRegistrationSymbol),
			},
			lookup: lookup,
		}
		for symbol, fn := range map[string]any{
			"apir_backend_initialize": &library.backendInitialize,
			"apir_backend_dispatcher": &library.backendDispatcher,
			"apir_backend_deinit":     &library.backendDeinit,
		} {
			address, err := purego.Dlsym(handle, symbol)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", symbol, err)
			}
			purego.RegisterFunc(fn, address)
		}
		apirCallbacksOnce.Do(func() {
			apirProcessCallbacks = &apirCallbacks{
				getConfig:   purego.NewCallback(apirGetConfig),
				getShmemPtr: purego.NewCallback(apirGetShmemPtr),
			}
		})
		activeAPIRBackendLibrary = library
		return library, nil
	}
}

func cString(s string) []byte { return append([]byte(s), 0) }

// apirGetConfig is get_config: const char *(uint32_t ctx_id, const char *key).
func apirGetConfig(_ uint32, key *byte) *byte {
	library := activeAPIRBackendLibrary
	if library == nil || key == nil {
		return nil
	}
	value, ok := library.configValues[goStringFromC(key)]
	if !ok {
		return nil
	}
	return &value[0]
}

// apirGetShmemPtr is get_shmem_ptr: void *(uint32_t ctx_id, uint32_t res_id).
func apirGetShmemPtr(contextID, resourceID uint32) unsafe.Pointer {
	library := activeAPIRBackendLibrary
	if library == nil {
		return nil
	}
	return library.lookup(contextID, resourceID)
}

// goStringFromC copies a NUL-terminated C string of at most 4096 bytes.
func goStringFromC(p *byte) string {
	const maxBytes = 4096
	n := 0
	//nolint:gosec // G103: p is a NUL-terminated C string, read up to its NUL
	for n < maxBytes && *(*byte)(unsafe.Add(unsafe.Pointer(p), n)) != 0 {
		n++
	}
	return string(unsafe.Slice(p, n)) //nolint:gosec // G103: the n bytes before p's NUL
}

func (l *puregoAPIRBackendLibrary) initialize(contextID uint32) uint32 {
	return l.backendInitialize(contextID, apirProcessCallbacks)
}

func (l *puregoAPIRBackendLibrary) dispatch(contextID, dispatchIndex uint32, request, reply []byte) (uint32, int) {
	if len(reply) == 0 {
		return 0, -1
	}
	// The library reads [requestStart, requestEnd), so an empty request
	// still needs a valid address.
	requestBuffer := request
	if len(requestBuffer) == 0 {
		requestBuffer = make([]byte, 1)
	}
	// The library reads and writes through these only during the call; the
	// KeepAlives below hold both slices until it returns.
	requestStart := uintptr(unsafe.Pointer(&requestBuffer[0])) //nolint:gosec // G103: see above
	replyStart := uintptr(unsafe.Pointer(&reply[0]))           //nolint:gosec // G103: see above
	replyEndAfter := replyStart
	code := l.backendDispatcher(contextID, apirProcessCallbacks, dispatchIndex,
		requestStart, requestStart+uintptr(len(request)), replyStart, replyStart+uintptr(len(reply)), &replyEndAfter)
	runtime.KeepAlive(requestBuffer)
	runtime.KeepAlive(reply)
	if replyEndAfter < replyStart || replyEndAfter > replyStart+uintptr(len(reply)) {
		return code, -1
	}
	return code, int(replyEndAfter - replyStart) //nolint:gosec // G115: bounded by len(reply) above
}

func (l *puregoAPIRBackendLibrary) deinitialize(contextID uint32) {
	l.backendDeinit(contextID)
}
