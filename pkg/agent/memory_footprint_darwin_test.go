//go:build darwin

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
	"bufio"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/ebitengine/purego/objc"
	"golang.org/x/sys/unix"
)

// metalBufferHolderEnv switches the test binary into
// TestMetalBufferHolderProcess when metalBufferHolder spawns it.
const metalBufferHolderEnv = "LLMKUBE_METAL_BUFFER_HOLDER"

// metalBufferHolderBytes is the Metal buffer the holder process fills.
const metalBufferHolderBytes = 512 << 20

// mtlResourceStorageModePrivate is MTLResourceStorageModePrivate: GPU-only
// memory, never mapped into the process's address space.
const mtlResourceStorageModePrivate = 2 << 4

// metalBufferRange is NSRange.
type metalBufferRange struct{ location, length uint }

// TestMetalBufferHolderProcess is not a test. It is the body of a process
// that holds metalBufferHolderBytes of GPU memory, as a Metal engine's
// weights and KV cache are: a private Metal buffer the GPU has filled. It
// prints "ready" once the buffer is filled, or "no metal device", and then
// waits for stdin to close.
func TestMetalBufferHolderProcess(t *testing.T) {
	if os.Getenv(metalBufferHolderEnv) != "1" {
		t.Skip("helper process for TestDarwinMemoryProvider_FootprintCountsMetalBuffers")
	}
	metal, err := purego.Dlopen("/System/Library/Frameworks/Metal.framework/Metal", purego.RTLD_NOW|purego.RTLD_GLOBAL)
	if err != nil {
		fmt.Println("no metal device")
		os.Exit(0)
	}
	var mtlCreateSystemDefaultDevice func() objc.ID
	purego.RegisterLibFunc(&mtlCreateSystemDefaultDevice, metal, "MTLCreateSystemDefaultDevice")
	device := mtlCreateSystemDefaultDevice()
	if device == 0 {
		fmt.Println("no metal device")
		os.Exit(0)
	}
	buffer := objc.Send[objc.ID](device, objc.RegisterName("newBufferWithLength:options:"),
		uint(metalBufferHolderBytes), uint(mtlResourceStorageModePrivate))
	queue := objc.Send[objc.ID](device, objc.RegisterName("newCommandQueue"))
	commandBuffer := objc.Send[objc.ID](queue, objc.RegisterName("commandBuffer"))
	blit := objc.Send[objc.ID](commandBuffer, objc.RegisterName("blitCommandEncoder"))
	blit.Send(objc.RegisterName("fillBuffer:range:value:"), buffer,
		metalBufferRange{location: 0, length: metalBufferHolderBytes}, uint8(1))
	blit.Send(objc.RegisterName("endEncoding"))
	commandBuffer.Send(objc.RegisterName("commit"))
	commandBuffer.Send(objc.RegisterName("waitUntilCompleted"))
	fmt.Println("ready")
	_, _ = bufio.NewReader(os.Stdin).ReadString('\n')
	os.Exit(0)
}

// metalBufferHolder starts TestMetalBufferHolderProcess and returns its pid
// once its buffer is filled. It skips the test on a Mac with no Metal
// device. The process exits at cleanup.
func metalBufferHolder(t *testing.T) int {
	t.Helper()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	holder := exec.Command(self, "-test.run=^TestMetalBufferHolderProcess$")
	holder.Env = append(os.Environ(), metalBufferHolderEnv+"=1")
	stdin, err := holder.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	stdout, err := holder.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := holder.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = stdin.Close()
		_ = holder.Wait()
	})
	line, err := bufio.NewReader(stdout).ReadString('\n')
	switch {
	case err != nil:
		t.Fatalf("holder process: %v", err)
	case line == "no metal device\n":
		t.Skip("no Metal device")
	case line != "ready\n":
		t.Fatalf("holder process printed %q, want \"ready\"", line)
	}
	return holder.Process.Pid
}

// A Metal engine's GPU memory is in its phys_footprint and not in its RSS:
// a laya server holding 1.0 GB showed 52 MB of RSS.
func TestDarwinMemoryProvider_FootprintCountsMetalBuffers(t *testing.T) {
	pid := metalBufferHolder(t)

	footprint, err := (&DarwinMemoryProvider{}).ProcessFootprint(pid)

	if err != nil {
		t.Fatalf("footprint of the holder process: %v", err)
	}
	if footprint < metalBufferHolderBytes || footprint > 4*metalBufferHolderBytes {
		t.Errorf("footprint = %d MiB, want between %d and %d MiB: the holder's %d MiB Metal buffer counted",
			footprint>>20, metalBufferHolderBytes>>20, 4*metalBufferHolderBytes>>20, metalBufferHolderBytes>>20)
	}
}

func TestRusageInfoV4Layout(t *testing.T) {
	if size := unsafe.Sizeof(rusageInfoV4{}); size != 296 {
		t.Errorf("sizeof(rusage_info_v4) = %d, want 296", size)
	}
	if offset := unsafe.Offsetof(rusageInfoV4{}.physFootprint); offset != 72 {
		t.Errorf("offsetof(ri_phys_footprint) = %d, want 72", offset)
	}
}

func TestDarwinMemoryProvider_ProcessFootprint(t *testing.T) {
	provider := &DarwinMemoryProvider{processRusage: func(pid int) (rusageInfoV4, error) {
		switch pid {
		case 10:
			return rusageInfoV4{physFootprint: 3 << 30}, nil
		case 20:
			return rusageInfoV4{}, unix.EPERM
		default:
			return rusageInfoV4{}, unix.ESRCH
		}
	}}

	if footprint, err := provider.ProcessFootprint(10); err != nil || footprint != 3<<30 {
		t.Errorf("footprint of pid 10 = %d, %v; want 3 GiB, nil", footprint, err)
	}
	if _, err := provider.ProcessFootprint(20); !errors.Is(err, errFootprintNotPermitted) || !errors.Is(err, unix.EPERM) {
		t.Errorf("footprint of another user's pid: error %v, want errFootprintNotPermitted wrapping EPERM", err)
	}
	if _, err := provider.ProcessFootprint(30); err == nil || errors.Is(err, errFootprintNotPermitted) {
		t.Errorf("footprint of a missing pid: error %v, want one that is not errFootprintNotPermitted", err)
	}
}

func TestKernelProcessRusage_Errno(t *testing.T) {
	if _, err := kernelProcessRusage(os.Getpid()); err != nil {
		t.Errorf("rusage of this process: %v", err)
	}
	if os.Geteuid() != 0 {
		if _, err := kernelProcessRusage(1); !errors.Is(err, unix.EPERM) {
			t.Errorf("rusage of launchd without root: error %v, want EPERM", err)
		}
	}
	if _, err := kernelProcessRusage(1 << 30); !errors.Is(err, unix.ESRCH) {
		t.Errorf("rusage of a missing pid: error %v, want ESRCH", err)
	}
}
