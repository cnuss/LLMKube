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
	"testing"
	"time"

	"github.com/defilantech/llmkube/internal/vz/guestrun"
)

func TestGuestMemoryRecordRoundTrip(t *testing.T) {
	dir := t.TempDir()
	if _, ok := ReadGuestMemoryRecord(dir); ok {
		t.Fatal("an empty state directory has a record")
	}
	want := GuestMemoryRecord{GuestMemory: guestrun.GuestMemory{TotalBytes: 4 << 30, AvailableBytes: 3 << 30},
		ReportedAt: time.Unix(1767100000, 0).UTC()}
	if err := WriteGuestMemoryRecord(dir, want); err != nil {
		t.Fatal(err)
	}
	if got, ok := ReadGuestMemoryRecord(dir); !ok || got != want {
		t.Errorf("record = %+v, %t; want %+v", got, ok, want)
	}
}
