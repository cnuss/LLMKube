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
	"encoding/json"
	"os"
	"path/filepath"
	"time"

	"github.com/defilantech/llmkube/internal/vz/guestrun"
)

// GuestMemoryFileName is the file in the VM's state directory that holds the
// guest's latest memory report, which the agent reads.
const GuestMemoryFileName = "guest-memory.json"

// GuestMemoryRecord is the guest's latest memory report.
type GuestMemoryRecord struct {
	guestrun.GuestMemory
	// ReportedAt is when the VM process received the report.
	ReportedAt time.Time `json:"reportedAt"`
}

// WriteGuestMemoryRecord replaces the record in stateDir, so a reader never
// sees a partial one.
func WriteGuestMemoryRecord(stateDir string, record GuestMemoryRecord) error {
	raw, err := json.Marshal(record)
	if err != nil {
		return err
	}
	path := filepath.Join(stateDir, GuestMemoryFileName)
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// ReadGuestMemoryRecord is the record in stateDir, or false when there is
// none.
func ReadGuestMemoryRecord(stateDir string) (GuestMemoryRecord, bool) {
	raw, err := os.ReadFile(filepath.Join(stateDir, GuestMemoryFileName))
	if err != nil {
		return GuestMemoryRecord{}, false
	}
	var record GuestMemoryRecord
	if err := json.Unmarshal(raw, &record); err != nil {
		return GuestMemoryRecord{}, false
	}
	return record, true
}
