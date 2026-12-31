//go:build linux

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

package main

import (
	"testing"
	"time"
)

// TestReadKernelLogReturns: the init reads the kernel log before it starts
// the engine, so the read has to end at the end of the buffer.
func TestReadKernelLogReturns(t *testing.T) {
	done := make(chan string, 1)
	go func() { done <- readKernelLog() }()
	select {
	case log := <-done:
		t.Logf("read %d bytes of kernel log", len(log))
	case <-time.After(5 * time.Second):
		t.Fatal("readKernelLog did not return at the end of the kernel log")
	}
}
