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

import "math/bits"

// TokenEmbeddingTensorName is the tensor llama.cpp loads as the model's
// input token embeddings.
const TokenEmbeddingTensorName = "token_embd.weight" //nolint:gosec // G101: a tensor name, not a credential

// ggmlBlock is a GGML type's block: blockElements elements stored in
// blockBytes bytes.
type ggmlBlock struct {
	blockElements, blockBytes uint64
}

// ggmlBlocks mirrors ggml's type_traits (ggml/src/ggml.c, ggml-org/llama.cpp
// b11854): blck_size and type_size for each type a GGUF stores.
var ggmlBlocks = map[GGMLType]ggmlBlock{
	GGMLTypeF32: {1, 4}, GGMLTypeF16: {1, 2}, GGMLTypeBF16: {1, 2}, GGMLTypeF64: {1, 8},
	GGMLTypeI8: {1, 1}, GGMLTypeI16: {1, 2}, GGMLTypeI32: {1, 4}, GGMLTypeI64: {1, 8},
	GGMLTypeQ4_0: {32, 18}, GGMLTypeQ4_1: {32, 20}, GGMLTypeQ5_0: {32, 22}, GGMLTypeQ5_1: {32, 24},
	GGMLTypeQ8_0: {32, 34}, GGMLTypeQ8_1: {32, 36}, GGMLTypeIQ4NL: {32, 18},
	GGMLTypeQ2K: {256, 84}, GGMLTypeQ3K: {256, 110}, GGMLTypeQ4K: {256, 144}, GGMLTypeQ5K: {256, 176},
	GGMLTypeQ6K: {256, 210}, GGMLTypeQ8K: {256, 292},
	GGMLTypeIQ2XXS: {256, 66}, GGMLTypeIQ2XS: {256, 74}, GGMLTypeIQ3XXS: {256, 98}, GGMLTypeIQ1S: {256, 50},
	GGMLTypeIQ3S: {256, 110}, GGMLTypeIQ2S: {256, 82}, GGMLTypeIQ4XS: {256, 136}, GGMLTypeIQ1M: {256, 56},
	ggmlTypeTQ1_0: {256, 54}, ggmlTypeTQ2_0: {256, 66}, ggmlTypeMXFP4: {32, 17},
}

// GGML types the parser has no exported name for.
const (
	ggmlTypeTQ1_0 GGMLType = 34
	ggmlTypeTQ2_0 GGMLType = 35
	ggmlTypeMXFP4 GGMLType = 39
)

// unknownTypeBytesPerElement charges a type missing from ggmlBlocks as f32,
// more than any quantized type takes.
const unknownTypeBytesPerElement = 4

// TensorDataBytes is the size of the named tensor's data, from its
// dimensions and GGML type, and false when the file has no such tensor or
// its size overflows. A type the table does not know is charged as f32.
func (f *GGUFFile) TensorDataBytes(name string) (uint64, bool) {
	for _, tensor := range f.TensorInfo {
		if tensor.Name != name {
			continue
		}
		elements := uint64(1)
		for _, dimension := range tensor.Dimensions {
			hi, lo := bits.Mul64(elements, dimension)
			if hi != 0 {
				return 0, false
			}
			elements = lo
		}
		block, known := ggmlBlocks[tensor.Type]
		if !known {
			block = ggmlBlock{1, unknownTypeBytesPerElement}
		}
		blocks := (elements + block.blockElements - 1) / block.blockElements
		hi, size := bits.Mul64(blocks, block.blockBytes)
		if hi != 0 {
			return 0, false
		}
		return size, true
	}
	return 0, false
}
