/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "common/tensor.h"
#include "kernels/speculative/batchEvictKernels.h" // KVLayerInfo

namespace trt_edgellm
{
namespace kernel
{

//! \brief Increment the lengthTensor by a scalar increment for each entry
//!
//! This overload increments all elements by a constant value.
//!
//! \param[in,out] lengthTensor The tensor to be incremented
//! \param[in] increment The scalar increment value
//! \param[in] stream The CUDA stream to be used
//! \note LengthTensor shall reside on GPU and have data type of int32_t.
//! \throws std::runtime_error if tensor has wrong location or data type
void incrementLengthTensor(rt::Tensor& lengthTensor, int32_t increment, cudaStream_t stream);

//! \brief Increment the lengthTensor by element-wise values from another tensor
//!
//! This overload increments each element by the corresponding value in newIncrementTensor.
//!
//! \param[in,out] lengthTensor The tensor to be incremented
//! \param[in] newIncrementTensor The tensor containing per-element increment values
//! \param[in] stream The CUDA stream to be used
//! \note LengthTensor and newIncrementTensor shall reside on GPU, have equal length, and have data type of int32_t.
//! \throws std::runtime_error if tensor has wrong location, shape or data type
void incrementLengthTensor(rt::Tensor& lengthTensor, rt::Tensor const& newIncrementTensor, cudaStream_t stream);

//! \brief Exchange two entries of a length tensor on the device, in stream order.
//!
//! \param[in,out] lengthTensor INT32 GPU tensor whose entries are exchanged
//! \param[in] entryA, entryB Entries to exchange; equal entries are a no-op
//! \param[in] stream The CUDA stream to be used
//! \throws std::runtime_error if the tensor has the wrong location or data type, or an entry is out of range
void swapLengthTensorEntries(rt::Tensor& lengthTensor, int32_t entryA, int32_t entryB, cudaStream_t stream);

/// @brief Batched save: copy multiple layers' KV cache into per-layer tensors in a single launch.
/// All layers must share the same headDim. srcLayerInfos[i].data points to the canonical
/// [2, numPages, kTOKENS_PER_PAGE, numKVHeads_i, headDim] page pool; active-slot rows have
/// capPadded tokens. dstLayerInfos[i].data points to a [2, seqLen, numKVHeads_i, headDim]
/// saved tensor (K plane then V plane).
/// @param srcLayerInfos  [numLayers] GPU array — source cache pools
/// @param dstLayerInfos  [numLayers] GPU array — destination saved tensors
/// @param numLayers      Number of layers in this batch
/// @param headDim        Head dimension (same for all layers)
/// @param kvPoolPages    Physical K-page count of the source cache (V-half offset = kvPoolPages*128*H*D)
/// @param batchIdx       Batch index to save from
/// @param sequenceLength Number of tokens to copy
/// @param stream         CUDA stream
void saveKVCacheBatched(KVLayerInfo const* srcLayerInfos, KVLayerInfo const* dstLayerInfos, int32_t numLayers,
    int32_t headDim, int32_t kvPoolPages, int32_t batchIdx, int32_t sequenceLength, cudaStream_t stream);

/// @brief Batched restore: load multiple layers' KV cache from per-layer tensors in a single launch.
/// All layers must share the same headDim. srcLayerInfos[i].data points to a [2, seqLen, numKVHeads_i,
/// headDim] saved tensor (K plane then V plane); dstLayerInfos[i].data points to the canonical
/// [2, numPages, kTOKENS_PER_PAGE, numKVHeads_i, headDim] page pool.
/// @param dstLayerInfos  [numLayers] GPU array — destination cache pools
/// @param srcLayerInfos  [numLayers] GPU array — source saved tensors
/// @param numLayers      Number of layers in this batch
/// @param headDim        Head dimension (same for all layers)
/// @param kvPoolPages    Physical K-page count of the destination cache (V-half offset = kvPoolPages*128*H*D)
/// @param batchIdx       Batch index to restore into
/// @param sequenceLength Number of tokens to copy
/// @param stream         CUDA stream
void instantiateKVCacheBatched(KVLayerInfo const* dstLayerInfos, KVLayerInfo const* srcLayerInfos, int32_t numLayers,
    int32_t headDim, int32_t kvPoolPages, int32_t batchIdx, int32_t sequenceLength, cudaStream_t stream);

//! Storage of a paged KV pool as seen by the split-K/V gather.
enum class KVPoolQuant
{
    kNONE, //!< FP16 pool: bytes are copied
    kFP8,  //!< FP8 e4m3 pool: dequantized to FP16
    kINT8, //!< INT8 pool: dequantized to FP16
    kINT8PackedV, //!< INT8 pool whose V rows are packed K8V4 rows (head_dim 256, see kvInt4Quant.h); K as kINT8
};

//! \brief Gathers logical pages 0..ceil(seqLen/128) of every slot from a paged K/V page pool into dense
//! split K/V workspaces, for FMHA-v2 FP8, padding, and vision-block consumers that require a contiguous
//! [B, seqLen, H, D] FP16 view. The destination is ALWAYS FP16 (half): an FP8 pool is dequantized with the
//! K/V scales, so downstream `dataPointer<half>()` consumers never reinterpret FP8 bytes as half.
//!
//! `pool` is a single flat page array representing the canonical [2, numPages, 128, H, D] pool;
//! per KVPageTable's convention, V page ids are always K page id + numPages,
//! so both halves index directly into the same `pool` base -- there is no separate V-half pointer.
//!
//! Bad-page semantics: any page-table entry of -1 (unmapped) zero-fills its destination span, whether
//! it lies beyond the slot's live range (the legal padding tail) or inside it (an upstream table bug --
//! the runtime guarantees mapped coverage for live positions, so an in-range -1 cannot occur by
//! construction; if it ever does, the gather fails soft with zeros instead of reading a wild address).
//!
//! \param[in]  pool           Page pool, logically [2*numPages, 128, numKVHeads, headDim] (K pages
//!                            first, V pages at page id +numPages per KVPageTable's kernel view).
//! \param[out] kDst           Destination K tensor (FP16), [batchSize, seqLen, numKVHeads, headDim].
//! \param[out] vDst           Destination V tensor (FP16), [batchSize, seqLen, numKVHeads, headDim].
//! \param[in]  pageTable      Device page table, [batchSize, 2, maxPagesPerSeq]; row 0 = K page ids,
//!                            row 1 = V page ids. A negative id means "unallocated".
//! \param[in]  kvSeqLens      Device [batchSize] per-slot live KV length; distinguishes an in-range
//!                            unmapped page (violation) from the legal padding tail (zero-fill).
//! \param[in]  maxPagesPerSeq Number of logical pages per slot in pageTable's row stride.
//! \param[in]  batchSize      Number of slots.
//! \param[in]  seqLen         Destination token extent per slot (padded capacity spanned by the dst).
//! \param[in]  numKVHeads     Number of KV heads.
//! \param[in]  headDim        Head dimension.
//! \param[in]  elemSize       Size in bytes of one POOL element (2 for FP16, 1 for FP8) -- ignored when
//!                            dequantFp8 is true (pool is FP8, dst is FP16).
//! \param[in]  poolQuant      Storage of the pool: kNONE copies bytes, kFP8 / kINT8 dequantize to FP16
//!                            with kScale/vScale.
//! \param[in]  kScale         K dequant scale (dequant value = stored * kScale). Unused for kNONE.
//! \param[in]  vScale         V dequant scale. Unused for kNONE.
//! \param[in]  stream         CUDA stream to launch the kernel on.
//! \param[in]  zeroFillTailTokens -1: every destination token at or beyond the live length is zero-filled.
//!                            >= 0: the consumer reads at most this many tokens past each slot's live length;
//!                            pages starting beyond that are left untouched, so the gather costs O(live length)
//!                            instead of O(seqLen) (seqLen is the full capacity for chunked/reuse prefill).
//! \param[in]  keepTrailingTokens -1: gather from the first token. >= 0: the consumer (sliding-window attention)
//!                            reads no key older than this many tokens before each slot's live end; whole pages
//!                            before that (one page of margin) are left untouched.
//! \param[in]  rawInt8K       INT8 pools only: copy K's bytes unchanged into an int8 kDst (for the INT8 Q·Kᵀ FMHA,
//!                            which dequantises with kScale itself); V is still dequantised to FP16.
//! \param[in]  numPagesPerPlane Packed-V pools only: pages in the K plane. The V plane follows it with
//!                            160-byte rows, so a V page id p reads at plane offset (p - numPagesPerPlane) pages.
//! \throws std::runtime_error if ceil(seqLen/128) exceeds maxPagesPerSeq.
void gatherPagedKVToSplit(void const* pool, void* kDst, void* vDst, int32_t const* pageTable, int32_t const* kvSeqLens,
    int32_t maxPagesPerSeq, int32_t batchSize, int32_t seqLen, int32_t numKVHeads, int32_t headDim, size_t elemSize,
    KVPoolQuant poolQuant, float kScale, float vScale, cudaStream_t stream, int32_t zeroFillTailTokens = -1,
    int32_t keepTrailingTokens = -1, bool rawInt8K = false, int32_t numPagesPerPlane = 0);

//! Upstream signature: \p isFp8 selects an FP8 e4m3 pool (dequantised with kScale/vScale), else an FP16 pool.
inline void gatherPagedKVToSplit(void const* pool, void* kDst, void* vDst, int32_t const* pageTable,
    int32_t const* kvSeqLens, int32_t maxPagesPerSeq, int32_t batchSize, int32_t seqLen, int32_t numKVHeads,
    int32_t headDim, size_t elemSize, bool isFp8, float kScale, float vScale, cudaStream_t stream)
{
    gatherPagedKVToSplit(pool, kDst, vDst, pageTable, kvSeqLens, maxPagesPerSeq, batchSize, seqLen, numKVHeads,
        headDim, elemSize, isFp8 ? KVPoolQuant::kFP8 : KVPoolQuant::kNONE, kScale, vScale, stream);
}

//! Gather a paged NHD K/V pool into the head-major [B,H,S,D] layout consumed by action engines.
//! Tokens at or beyond each slot's live length are zero-filled, including the tail of a partial page.
//! Element bytes are copied without conversion, preserving FP16 and one-byte FP8 storage semantics.
void gatherPagedKVToHeadMajor(void const* pool, void* kDst, void* vDst, int32_t const* pageTable,
    int32_t const* kvSeqLens, int32_t maxPagesPerSeq, int32_t batchSize, int32_t seqLen, int32_t numKVHeads,
    int32_t headDim, size_t elemSize, cudaStream_t stream);

//! Merge all-gathered FP16 TP shards from [rank, K/V, B, liveS, Hlocal, D] into
//! full-head [B, Hglobal, capacityS, D] tensors, zero-filling the unused tail.
void mergeGatheredSplitKVToHeadMajor(void const* gathered, void* kDst, void* vDst, int32_t tensorParallelSize,
    int32_t batchSize, int32_t gatheredSeqLen, int32_t dstSeqLen, int32_t localKVHeads, int32_t headDim,
    cudaStream_t stream);

} // namespace kernel
} // namespace trt_edgellm
