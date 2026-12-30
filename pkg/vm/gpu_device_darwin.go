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
	"fmt"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego/objc"
)

// minimumSharedMemoryWindowBytes is the smallest host-visible window.
const minimumSharedMemoryWindowBytes = 8 << 30

// sharedMemoryWindowBytes is the host-visible window guest-mappable blobs
// live in. llama.cpp's API Remoting maps every buffer into it, the weights
// included, so it spans the whole blob budget. The window is a PCI BAR,
// whose size is a power of two: VZ sizes the BAR to one, and Linux drops a
// window longer than its BAR (vp_get_shm_region: "bar shorter than cap
// offset+len"), so the window is the budget rounded up to a power of two,
// no less than minimumSharedMemoryWindowBytes. It is guest address space
// only: the blobs' memory is the budget's.
func sharedMemoryWindowBytes(maxBlobBytes uint64) uint64 {
	window := uint64(minimumSharedMemoryWindowBytes)
	for window < maxBlobBytes {
		window <<= 1
	}
	return window
}

// deviceCapset is one capset GET_CAPSET_INFO reports.
type deviceCapset struct {
	id, maxVersion, maxBytes uint32
}

// deviceCapsets are the device's capsets by GET_CAPSET_INFO index: the
// Metal context protocol for images that bring the mtlv library, and
// llama.cpp's API Remoting for upstream llama.cpp images. A guest picks one
// per context.
var deviceCapsets = []deviceCapset{
	{id: mtlvCapsetID, maxVersion: mtlvCapsetVersion, maxBytes: mtlvCapsBytes},
	{id: apirCapsetID, maxVersion: apirCapsetVersion, maxBytes: apirCapsetBytes},
}

// capsetInfoBody is GET_CAPSET_INFO's response body for index, or false for
// an index the device does not have.
func capsetInfoBody(index uint32) ([]byte, bool) {
	if int(index) >= len(deviceCapsets) {
		return nil, false
	}
	capset := deviceCapsets[index]
	var w guestWriter
	w.u32(capset.id)
	w.u32(capset.maxVersion)
	w.u32(capset.maxBytes)
	w.u32(0)
	return w.data, true
}

// metalGPUDevice is a render-only virtio-gpu device (0 scanouts) built on
// VZCustomVirtioDevice: the capsets in deviceCapsets, and shared memory
// region 1 for zero-copy HOST3D blobs. Everything runs on its device queue.
type metalGPUDevice struct {
	deviceQueue dispatchQueue
	executor    *metalExecutor
	apir        *apirServer
	// sharedMemoryBytes is the host-visible window's size.
	sharedMemoryBytes uint64
	log               func(string)
	// device is the VZCustomVirtioDevice, retained once created.
	device   objc.ID
	delegate objc.ID
	commands int
	// fenceRings holds fenced commands per context ring, completed in
	// submission order: the driver signals every earlier fence on a ring
	// when it sees a later one.
	fenceRings map[uint64][]*pendingFence
	// pinned resources stay alive for the life of the VM: still mapped into
	// the guest, or their unmap failed.
	pinned []*blobResource
}

// pendingFence is a fenced command waiting for its turn to be answered.
type pendingFence struct {
	element objc.ID
	header  controlHeader
	done    bool
}

// activeGPUDevice is this process's device: one VM per process, and the
// delegate class's methods find it here.
var (
	activeGPUDevice   *metalGPUDevice
	gpuDelegateClass  objc.Class
	gpuDelegateOnce   sync.Once
	gpuDelegateErr    error
	vzConfigProtocol  = "VZCustomVirtioDeviceConfigurationDelegate"
	vzDeviceProtocol  = "VZCustomVirtioDeviceDelegate"
	gpuDelegateCName  = "LLMKubeVMMetalGPUDevice"
	vzCustomDeviceCfg = "VZCustomVirtioDeviceConfiguration"
)

// metalGPUAvailable reports whether this macOS has VZCustomVirtioDevice.
func metalGPUAvailable() bool { return class(vzCustomDeviceCfg) != 0 }

func registerGPUDelegateClass() error {
	gpuDelegateOnce.Do(func() {
		var protocols []*objc.Protocol
		for _, name := range []string{vzConfigProtocol, vzDeviceProtocol} {
			if p := objc.GetProtocol(name); p != nil {
				protocols = append(protocols, p)
			}
		}
		withDevice := func(fn func(*metalGPUDevice)) {
			if activeGPUDevice != nil {
				withAutoreleasePool(func() { fn(activeGPUDevice) })
			}
		}
		gpuDelegateClass, gpuDelegateErr = objc.RegisterClass(gpuDelegateCName, objc.GetClass("NSObject"), protocols, nil,
			[]objc.MethodDef{
				{Cmd: sel("customVirtioConfiguration:didCreateDevice:"),
					Fn: func(_ objc.ID, _ objc.SEL, _ objc.ID, device objc.ID) {
						withDevice(func(d *metalGPUDevice) { d.didCreateDevice(device) })
					}},
				{Cmd: sel("customVirtioDeviceDidAcceptDriverOk:"), Fn: func(_ objc.ID, _ objc.SEL, device objc.ID) {
					withDevice(func(d *metalGPUDevice) { d.didAcceptDriverOk(device) })
				}},
				{Cmd: sel("customVirtioDeviceWillReset:"), Fn: func(_ objc.ID, _ objc.SEL, _ objc.ID) {
					withDevice(func(d *metalGPUDevice) { d.willReset() })
				}},
				{Cmd: sel("customVirtioDeviceWillStop:"), Fn: func(_ objc.ID, _ objc.SEL, _ objc.ID) {
					withDevice(func(d *metalGPUDevice) { d.willStop() })
				}},
				{Cmd: sel("customVirtioDevice:didReceiveNotificationForQueue:"),
					Fn: func(_ objc.ID, _ objc.SEL, _ objc.ID, queue objc.ID) {
						withDevice(func(d *metalGPUDevice) { d.didReceiveNotification(queue) })
					}},
			})
	})
	return gpuDelegateErr
}

// newMetalGPUDevice makes the device; hostLibraryDir holds the API
// Remoting host libraries, loaded when an APIR context asks.
func newMetalGPUDevice(log func(string), hostLibraryDir string) (*metalGPUDevice, error) {
	if err := registerGPUDelegateClass(); err != nil {
		return nil, fmt.Errorf("register the GPU device delegate: %w", err)
	}
	deviceQueue := newDispatchQueue("llmkube.vm.gpu")
	executor, err := newMetalExecutor(deviceQueue, log)
	if err != nil {
		return nil, err
	}
	d := &metalGPUDevice{
		deviceQueue:       deviceQueue,
		executor:          executor,
		apir:              newAPIRServer(executor, openPuregoAPIRBackendLibrary(hostLibraryDir), log),
		sharedMemoryBytes: sharedMemoryWindowBytes(executor.limits.MaxBlobBytes),
		log:               log,
		fenceRings:        map[uint64][]*pendingFence{},
	}
	d.delegate = sendID(objc.ID(gpuDelegateClass), sel("new"))
	activeGPUDevice = d
	return d, nil
}

// configuration is the VZCustomVirtioDeviceConfiguration that attaches this
// device to a VM (autoreleased).
func (d *metalGPUDevice) configuration() objc.ID {
	config := sendID(newObject(vzCustomDeviceCfg), sel("autorelease"))
	config.Send(sel("setDeviceID:"), virtioGPUDeviceID)
	config.Send(sel("setPCIClassID:"), virtioGPUPCIClassID)
	config.Send(sel("setPCISubclassID:"), virtioGPUPCISubclassID)
	config.Send(sel("setVirtioQueueCount:"), virtioGPUQueueCount)
	optional := sendID(config, sel("optionalFeatures"))
	optional.Send(sel("setSubset0:"), virtioGPUFeatureVirgl|virtioGPUFeatureResourceBlob|virtioGPUFeatureContextInit)

	var specific guestWriter
	specific.u32(0)                          // events_read
	specific.u32(0)                          // events_clear
	specific.u32(0)                          // num_scanouts: render-only
	specific.u32(uint32(len(deviceCapsets))) //nolint:gosec // G115: two capsets
	deviceSpecific := sendIDWithID(alloc("VZVirtioDeviceSpecificConfiguration"), sel("initWithConfigurationData:"),
		nsData(specific.data))
	sendVoidID(config, sel("setDeviceSpecificConfiguration:"), deviceSpecific)
	release(deviceSpecific)

	region := objc.Send[objc.ID](alloc("VZVirtioSharedMemoryRegionConfiguration"), sel("initWithRegionID:size:"),
		virtioGPUShmIDHostVisible, d.sharedMemoryBytes)
	sendVoidID(config, sel("setSharedMemoryRegions:"), nsArray(region))
	release(region)

	provider := objc.Send[objc.ID](alloc("VZCustomVirtioDeviceDelegateProvider"), sel("initWithDeviceQueue:delegate:"),
		uintptr(d.deviceQueue), d.delegate)
	sendVoidID(config, sel("setProvider:"), provider)
	release(provider)
	return config
}

func (d *metalGPUDevice) summary() string {
	s := d.executor.stats
	encodeMicros := 0.0
	if s.submits > 0 {
		encodeMicros = float64(s.hostEncodeNanos) / float64(s.submits) / 1000
	}
	return fmt.Sprintf("commands=%d cbs=%d queries=%d dispatches=%d submitBytes=%d blobs=%d blobBytes=%d "+
		"hostEncode/cb=%.1fus apirCommands=%d apirForwards=%d", d.commands, s.submits, s.queries, s.dispatches,
		s.commandBytes, s.resourcesCreated, s.bytesAllocated, encodeMicros, d.apir.commands, d.apir.forwards)
}

func (d *metalGPUDevice) didCreateDevice(device objc.ID) {
	d.device = retain(device)
	sendVoidID(device, sel("setDelegate:"), d.delegate)
	d.log(fmt.Sprintf("gpu: attached Metal virtio-gpu device (shm=%dGiB for a %dMiB blob budget, metal=%s)",
		d.sharedMemoryBytes>>30, d.executor.limits.MaxBlobBytes>>20, d.executor.deviceName))
}

func (d *metalGPUDevice) didAcceptDriverOk(device objc.ID) {
	features := sendID(device, sel("negotiatedFeatures"))
	if features == 0 {
		d.log("gpu: DRIVER_OK")
		return
	}
	d.log(fmt.Sprintf("gpu: DRIVER_OK lo=0x%08x hi=0x%08x",
		sendUint32(features, sel("subset0")), sendUint32(features, sel("subset1"))))
}

func (d *metalGPUDevice) willReset() {
	d.log("gpu: reset (" + d.summary() + ")")
	for _, fences := range d.fenceRings {
		for _, fence := range fences {
			fence.done = true
			release(fence.element)
		}
	}
	d.fenceRings = map[uint64][]*pendingFence{}
	d.apir.allContextsDestroyed()
	// Mappings survive a device reset: keep every still-mapped resource
	// alive until its mapping is gone.
	for _, r := range d.executor.takeAllResources() {
		if !r.mapped && !r.mapInFlight && !r.unmapInFlight {
			freeResource(r)
			continue
		}
		d.pin(r)
		resource := r
		d.unmap(resource, func(ok bool) {
			if ok {
				d.unpin(resource)
				freeResource(resource)
			}
		})
	}
	d.executor.reset()
}

func (d *metalGPUDevice) willStop() {
	d.log("gpu: stop (" + d.summary() + ")")
	d.apir.allContextsDestroyed()
	d.executor.reset()
}

func (d *metalGPUDevice) didReceiveNotification(queue objc.ID) {
	index := sendUint16(queue, sel("queueIndex"))
	for {
		element := sendID(queue, sel("nextElement"))
		if element == 0 {
			return
		}
		if index != 0 {
			// Cursor queue: nothing to do, no response payload.
			sendVoid(element, sel("returnToQueue"))
			continue
		}
		d.handleControl(retain(element))
	}
}

// sharedRegion is the device's host-visible shared memory region.
func (d *metalGPUDevice) sharedRegion() objc.ID {
	if d.device == 0 {
		return 0
	}
	for _, region := range nsArrayItems(sendID(d.device, sel("sharedMemoryRegions"))) {
		if sendUint8(region, sel("regionID")) == virtioGPUShmIDHostVisible {
			return region
		}
	}
	return 0
}

// readRequest copies the element's request exactly once; all parsing uses
// the copy.
func readRequest(element objc.ID, n int) ([]byte, error) {
	buf := make([]byte, n)
	if n == 0 {
		return buf, nil
	}
	var nsError objc.ID
	//nolint:gosec // G103: VZ copies into buf, a Go slice of n bytes, before returning
	if !objc.Send[bool](element, sel("readBytesIntoBuffer:exactLength:error:"),
		unsafe.Pointer(&buf[0]), uint64(n), unsafe.Pointer(&nsError)) {
		return nil, fmt.Errorf("read %d bytes: %s", n, nsErrorText(nsError))
	}
	return buf, nil
}

// respond writes the response and returns the element (which handleControl
// retained) to the guest.
func (d *metalGPUDevice) respond(element objc.ID, header controlHeader, responseType uint32, body []byte) {
	response := header.responseBytes(responseType, body)
	if capacity := sendUint(element, sel("writeBuffersAvailableByteCount")); uint64(len(response)) > capacity {
		response = response[:capacity]
	}
	if len(response) > 0 {
		var nsError objc.ID
		//nolint:gosec // G103: VZ copies from response, a Go slice, before returning
		if !objc.Send[bool](element, sel("writeBuffer:exactLength:error:"),
			unsafe.Pointer(&response[0]), uint64(len(response)), unsafe.Pointer(&nsError)) {
			d.log("gpu: write response failed: " + nsErrorText(nsError))
		}
	}
	sendVoid(element, sel("returnToQueue"))
	release(element)
}

func (d *metalGPUDevice) returnElement(element objc.ID) {
	sendVoid(element, sel("returnToQueue"))
	release(element)
}

func (d *metalGPUDevice) handleControl(element objc.ID) {
	d.commands++
	availableBytes := sendUint(element, sel("readBuffersAvailableByteCount"))
	if availableBytes > d.executor.limits.MaxRequestBytes {
		// Read only the header, to answer with an error; the rest is never copied.
		d.log(fmt.Sprintf("gpu: request of %d bytes over the %d MiB limit", availableBytes,
			d.executor.limits.MaxRequestBytes>>20))
		raw, err := readRequest(element, virtioGPUControlHeaderSize)
		if err == nil {
			if header, err := readControlHeader(&guestReader{data: raw}); err == nil {
				d.respond(element, header, virtioGPURespErrInvalidParameter, nil)
				return
			}
		}
		d.returnElement(element)
		return
	}
	request, err := readRequest(element, int(availableBytes)) //nolint:gosec // G115: at most MaxRequestBytes
	if err != nil {
		d.log("gpu: " + err.Error())
		d.returnElement(element)
		return
	}
	r := &guestReader{data: request}
	header, err := readControlHeader(r)
	if err != nil {
		d.log(fmt.Sprintf("gpu: bad header (%d bytes)", len(request)))
		d.returnElement(element)
		return
	}
	if err := d.serveControl(element, header, r); err != nil {
		d.log(fmt.Sprintf("gpu: malformed command 0x%04x: %v", header.commandType, err))
		d.respond(element, header, virtioGPURespErrInvalidParameter, nil)
	}
}

//nolint:gocyclo // Dispatch on the virtio-gpu control commands is inherently branchy.
func (d *metalGPUDevice) serveControl(element objc.ID, header controlHeader, r *guestReader) error {
	e := d.executor
	switch header.commandType {
	case virtioGPUCmdGetDisplayInfo:
		d.respond(element, header, virtioGPURespOkDisplayInfo, make([]byte, virtioGPUDisplayInfoBytes))
	case virtioGPUCmdGetCapsetInfo:
		index, err := r.u32()
		if err != nil {
			return err
		}
		body, ok := capsetInfoBody(index)
		if !ok {
			d.respond(element, header, virtioGPURespErrInvalidParameter, nil)
			return nil
		}
		d.respond(element, header, virtioGPURespOkCapsetInfo, body)
	case virtioGPUCmdGetCapset:
		id, err := r.u32()
		if err != nil {
			return err
		}
		if _, err := r.u32(); err != nil {
			return err
		}
		switch id {
		case mtlvCapsetID:
			d.respond(element, header, virtioGPURespOkCapset, e.capsData(d.sharedMemoryBytes))
		case apirCapsetID:
			d.respond(element, header, virtioGPURespOkCapset, apirCapsetData())
		default:
			d.respond(element, header, virtioGPURespErrInvalidParameter, nil)
		}
	case virtioGPUCmdCtxCreate:
		nameLength, err := r.u32()
		if err != nil {
			return err
		}
		contextInit, err := r.u32()
		if err != nil {
			return err
		}
		nameBytes, err := r.take(64)
		if err != nil {
			return err
		}
		name := string(nameBytes[:min(int(nameLength), 64)])
		capset := contextInit & 0xff
		d.apir.contextDestroyed(header.contextID)
		if err := e.createContext(header.contextID, capset, name); err != nil {
			d.log("gpu: ctx create failed: " + err.Error())
			d.respond(element, header, virtioGPURespErrInvalidParameter, nil)
			return nil
		}
		d.log(fmt.Sprintf("gpu: ctx %d created capset=%d name=%s", header.contextID, capset, name))
		d.respond(element, header, virtioGPURespOkNodata, nil)
	case virtioGPUCmdCtxDestroy:
		d.apir.contextDestroyed(header.contextID)
		e.destroyContext(header.contextID)
		d.dropFences(header.contextID)
		d.respond(element, header, virtioGPURespOkNodata, nil)
	case virtioGPUCmdCtxAttachResource, virtioGPUCmdCtxDetachResource:
		d.respond(element, header, virtioGPURespOkNodata, nil)
	case virtioGPUCmdResourceCreateBlob:
		return d.createBlob(element, header, r)
	case virtioGPUCmdResourceMapBlob:
		resourceID, err := r.u32()
		if err != nil {
			return err
		}
		if _, err := r.u32(); err != nil {
			return err
		}
		offset, err := r.u64()
		if err != nil {
			return err
		}
		d.mapBlob(element, header, resourceID, offset)
	case virtioGPUCmdResourceUnmapBlob:
		resourceID, err := r.u32()
		if err != nil {
			return err
		}
		resource := e.resource(resourceID)
		if resource == nil {
			d.respond(element, header, virtioGPURespErrInvalidResourceID, nil)
			return nil
		}
		d.unmap(resource, func(ok bool) {
			if ok {
				d.respond(element, header, virtioGPURespOkNodata, nil)
			} else {
				d.respond(element, header, virtioGPURespErrUnspec, nil)
			}
		})
	case virtioGPUCmdResourceUnref:
		resourceID, err := r.u32()
		if err != nil {
			return err
		}
		// Out of the table first, so no new command can reference it; in-flight
		// GPU work keeps its MTLBuffer. The pages go once no guest mapping
		// remains.
		resource := e.removeResource(resourceID)
		if resource == nil {
			d.respond(element, header, virtioGPURespErrInvalidResourceID, nil)
			return nil
		}
		d.unmap(resource, func(ok bool) {
			if ok {
				freeResource(resource)
			}
			d.respond(element, header, virtioGPURespOkNodata, nil)
		})
	case virtioGPUCmdSubmit3D:
		size, err := r.u32()
		if err != nil {
			return err
		}
		if _, err := r.u32(); err != nil {
			return err
		}
		payload, err := r.take(int(size))
		if err != nil {
			return err
		}
		ctx := e.context(header.contextID)
		if ctx == nil {
			d.respond(element, header, virtioGPURespErrInvalidContextID, nil)
			return nil
		}
		fence := d.enqueueFenced(element, header)
		if ctx.capset == apirCapsetID {
			d.apir.submit(ctx, payload)
			d.complete(fence)
			return nil
		}
		firstOp := uint32(0)
		if len(payload) >= 4 {
			firstOp = binary.LittleEndian.Uint32(payload)
		}
		if firstOp >= mtlvOpCommandBufferBegin {
			e.submitCommandBuffer(ctx, payload, func() { d.complete(fence) })
		} else {
			e.query(ctx, payload, func() { d.complete(fence) })
		}
	default:
		d.log(fmt.Sprintf("gpu: unsupported command 0x%04x", header.commandType))
		d.respond(element, header, virtioGPURespErrUnspec, nil)
	}
	return nil
}

func (d *metalGPUDevice) createBlob(element objc.ID, header controlHeader, r *guestReader) error {
	e := d.executor
	resourceID, err := r.u32()
	if err != nil {
		return err
	}
	blobMemory, err := r.u32()
	if err != nil {
		return err
	}
	blobFlags, err := r.u32()
	if err != nil {
		return err
	}
	entryCount, err := r.u32()
	if err != nil {
		return err
	}
	if _, err := r.u64(); err != nil {
		return err
	}
	size, err := r.u64()
	if err != nil {
		return err
	}
	if blobMemory != virtioGPUBlobMemHost3D || entryCount != 0 {
		d.log(fmt.Sprintf("gpu: unsupported blob mem=%d entries=%d", blobMemory, entryCount))
		d.respond(element, header, virtioGPURespErrInvalidParameter, nil)
		return nil
	}
	// Only guest-mappable blobs live in the shared window; GPU-only blobs are
	// bounded by host memory and the Metal buffer limit.
	mappable := blobFlags&virtioGPUBlobFlagMappable != 0
	limit := e.maxBufferLength()
	if mappable {
		limit = d.sharedMemoryBytes
	}
	if size > limit {
		d.log(fmt.Sprintf("gpu: blob %d size %d too large (mappable=%t)", resourceID, size, mappable))
		d.respond(element, header, virtioGPURespErrOutOfMemory, nil)
		return nil
	}
	//nolint:gosec // G115: size is at most the Metal buffer limit or the shared window, checked above
	if err := e.createResource(resourceID, int(size), header.contextID); err != nil {
		d.log(fmt.Sprintf("gpu: blob %d (flags=%d size=%d) failed: %v", resourceID, blobFlags, size, err))
		d.respond(element, header, virtioGPURespErrOutOfMemory, nil)
		return nil
	}
	d.respond(element, header, virtioGPURespOkNodata, nil)
	return nil
}

func (d *metalGPUDevice) mapBlob(element objc.ID, header controlHeader, resourceID uint32, offset uint64) {
	resource := d.executor.resource(resourceID)
	region := d.sharedRegion()
	if resource == nil || region == 0 {
		d.respond(element, header, virtioGPURespErrInvalidResourceID, nil)
		return
	}
	// One live mapping per resource: a second would leave the first
	// untracked, outliving the pages when the resource is freed.
	if resource.mapped || resource.mapInFlight || resource.unmapInFlight {
		d.log(fmt.Sprintf("gpu: map res %d rejected: already mapped or transitioning", resourceID))
		d.respond(element, header, virtioGPURespErrInvalidParameter, nil)
		return
	}
	page := uint64(d.executor.pageSize) //nolint:gosec // G115: a page size is positive
	resourceBytes := resource.sizeBytes()
	if offset%page != 0 || !rangeFits(offset, resourceBytes, sendUint(region, sel("size"))) {
		d.log(fmt.Sprintf("gpu: map res %d at 0x%x rejected (alignment %d / region)", resourceID, offset, page))
		d.respond(element, header, virtioGPURespErrInvalidParameter, nil)
		return
	}
	resource.mapInFlight = true
	completion := errorCompletion(func(errorText string, _ int64) {
		resource.mapInFlight = false
		if errorText != "" {
			d.log(fmt.Sprintf("gpu: mapMemory res %d off=0x%x size=%d failed: %s", resourceID, offset, resource.size, errorText))
			d.respond(element, header, virtioGPURespErrUnspec, nil)
		} else {
			resource.mapped, resource.mappedOffset = true, offset
			var w guestWriter
			w.u32(virtioGPUMapCacheCached)
			w.u32(0)
			d.respond(element, header, virtioGPURespOkMapInfo, w.data)
		}
		d.runTransitionWaiters(resource)
	})
	region.Send(sel("mapMemory:atOffset:size:completionHandler:"), resource.pointer(), offset, resourceBytes, completion)
	completion.Release()
}

func (d *metalGPUDevice) pin(r *blobResource) {
	for _, p := range d.pinned {
		if p == r {
			return
		}
	}
	d.pinned = append(d.pinned, r)
}

func (d *metalGPUDevice) unpin(r *blobResource) {
	for i, p := range d.pinned {
		if p == r {
			d.pinned = append(d.pinned[:i], d.pinned[i+1:]...)
			return
		}
	}
}

func (d *metalGPUDevice) runTransitionWaiters(r *blobResource) {
	waiters := r.transitionWaiters
	r.transitionWaiters = nil
	for _, waiter := range waiters {
		waiter()
	}
}

// unmap removes the resource's guest mapping, if any, after any in-flight
// map or unmap: VZ unmaps only an exact mapped range, and UNMAP_BLOB and
// UNREF arrive back to back. On failure the resource is pinned for the life
// of the VM.
func (d *metalGPUDevice) unmap(r *blobResource, then func(ok bool)) {
	if r.mapInFlight || r.unmapInFlight {
		r.transitionWaiters = append(r.transitionWaiters, func() { d.unmap(r, then) })
		return
	}
	if !r.mapped {
		then(true)
		return
	}
	region := d.sharedRegion()
	if region == 0 {
		d.pin(r)
		then(false)
		return
	}
	offset := r.mappedOffset
	resourceBytes := r.sizeBytes()
	r.unmapInFlight = true
	completion := errorCompletion(func(errorText string, errorCode int64) {
		r.unmapInFlight = false
		if errorText != "" {
			d.log(fmt.Sprintf("gpu: unmap res %d off=0x%x failed: %d - pinning", r.id, offset, errorCode))
			d.pin(r)
		} else {
			r.mapped = false
		}
		then(errorText == "")
		d.runTransitionWaiters(r)
	})
	region.Send(sel("unmapMemoryAtOffset:size:completionHandler:"), offset, resourceBytes, completion)
	completion.Release()
}

func (d *metalGPUDevice) enqueueFenced(element objc.ID, header controlHeader) *pendingFence {
	fence := &pendingFence{element: element, header: header}
	key := header.fenceRingKey()
	d.fenceRings[key] = append(d.fenceRings[key], fence)
	return fence
}

func (d *metalGPUDevice) complete(fence *pendingFence) {
	fence.done = true
	key := fence.header.fenceRingKey()
	for len(d.fenceRings[key]) > 0 && d.fenceRings[key][0].done {
		first := d.fenceRings[key][0]
		d.fenceRings[key] = d.fenceRings[key][1:]
		d.respond(first.element, first.header, virtioGPURespOkNodata, nil)
	}
	if len(d.fenceRings[key]) == 0 {
		delete(d.fenceRings, key)
	}
}

// dropFences answers a destroyed context's fences now, so a later context
// with the same id does not queue behind them.
func (d *metalGPUDevice) dropFences(contextID uint32) {
	for key, fences := range d.fenceRings {
		if key>>8 != uint64(contextID) {
			continue
		}
		for _, fence := range fences {
			fence.done = true
			d.respond(fence.element, fence.header, virtioGPURespOkNodata, nil)
		}
		delete(d.fenceRings, key)
	}
}
