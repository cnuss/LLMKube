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

package gguf

import (
	"math"
	"testing"
)

func TestTensorDataBytes(t *testing.T) {
	f := &GGUFFile{TensorInfo: []TensorInfo{
		// A 248320-token vocabulary of width 4096 at Q6_K.
		{Name: TokenEmbeddingTensorName, Dimensions: []uint64{4096, 248320}, Type: GGMLTypeQ6K},
		{Name: "output_norm.weight", Dimensions: []uint64{4096}, Type: GGMLTypeF32},
		{Name: "blk.0.ffn_up.weight", Dimensions: []uint64{4096, 12288}, Type: GGMLTypeQ4K},
		{Name: "blk.0.attn_q.weight", Dimensions: []uint64{100}, Type: GGMLTypeQ8_0},
		{Name: "unknown.weight", Dimensions: []uint64{10, 10}, Type: GGMLType(41)},
		{Name: "overflow.weight", Dimensions: []uint64{math.MaxUint64, 2}, Type: GGMLTypeF32},
	}}
	for name, want := range map[string]uint64{
		TokenEmbeddingTensorName: 4096 * 248320 / 256 * 210,
		"output_norm.weight":     4096 * 4,
		"blk.0.ffn_up.weight":    4096 * 12288 / 256 * 144,
		"blk.0.attn_q.weight":    4 * 34,
		"unknown.weight":         100 * unknownTypeBytesPerElement,
	} {
		if got, ok := f.TensorDataBytes(name); !ok || got != want {
			t.Errorf("TensorDataBytes(%q) = %d, %v, want %d, true", name, got, ok, want)
		}
	}
	for _, name := range []string{"missing.weight", "overflow.weight"} {
		if got, ok := f.TensorDataBytes(name); ok {
			t.Errorf("TensorDataBytes(%q) = %d, true, want false", name, got)
		}
	}
}
