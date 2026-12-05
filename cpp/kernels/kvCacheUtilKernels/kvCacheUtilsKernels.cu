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

#include "common/checkMacros.h"
#include "common/pagedKvTypes.h"
#include "common/stringUtils.h"
#include "kernels/common/vectorizedTypes.cuh"
#include "kernels/posEncoding/kvInt4Quant.h"
#include "kvCacheUtilsKernels.h"
#include <cuda_fp16.h>
#include <stdexcept>

namespace trt_edgellm
{
namespace kernel
{

namespace
{
constexpr int32_t kKV_COMPONENTS{2};
}

__global__ void incrementLengthTensorKernel(
    int32_t* lengthTensor, int32_t const* incrementLength, int32_t increment, int32_t activeBatchSize)
{
    int32_t tIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t gridSize = blockDim.x * gridDim.x;
    for (int32_t i = tIdx; i < activeBatchSize; i += gridSize)
    {
        if (incrementLength == nullptr)
        {
            lengthTensor[i] += increment;
        }
        else
        {
            lengthTensor[i] += incrementLength[i];
        }
    }
}
void incrementLengthTensor(rt::Tensor& lengthTensor, int32_t increment, cudaStream_t stream)
{
    check::check(lengthTensor.getDeviceType() == rt::DeviceType::kGPU, "The lengthTensor shall reside on GPU.");
    check::check(lengthTensor.getDataType() == trt_edgellm::DataType::kINT32,
        "The lengthTensor shall have data type of int32_t.");

    constexpr int32_t kBLOCK_SIZE = 32;
    constexpr int32_t kGRID_SIZE = 1;
    int32_t const activeBatchSize = lengthTensor.getShape()[0];

    incrementLengthTensorKernel<<<kGRID_SIZE, kBLOCK_SIZE, 0, stream>>>(
        lengthTensor.dataPointer<int32_t>(), nullptr, increment, activeBatchSize);
}

void incrementLengthTensor(rt::Tensor& lengthTensor, rt::Tensor const& newIncrementTensor, cudaStream_t stream)
{
    check::check(lengthTensor.getShape()[0] == newIncrementTensor.getShape()[0],
        "The lengthTensor and newIncrementTensor shall have the same batch size.");
    check::check(lengthTensor.getDeviceType() == rt::DeviceType::kGPU
            && newIncrementTensor.getDeviceType() == rt::DeviceType::kGPU,
        "Both input tensors shall reside on GPU.");
    check::check(lengthTensor.getDataType() == trt_edgellm::DataType::kINT32
            && newIncrementTensor.getDataType() == trt_edgellm::DataType::kINT32,
        "Both input tensors shall have data type of int32_t.");

    constexpr int32_t kBLOCK_SIZE = 32;
    constexpr int32_t kGRID_SIZE = 1;
    int32_t const activeBatchSize = lengthTensor.getShape()[0];
    incrementLengthTensorKernel<<<kGRID_SIZE, kBLOCK_SIZE, 0, stream>>>(
        lengthTensor.dataPointer<int32_t>(), newIncrementTensor.dataPointer<int32_t>(), 0, activeBatchSize);
}

__global__ void swapLengthTensorEntriesKernel(int32_t* lengthTensor, int32_t entryA, int32_t entryB)
{
    int32_t const valueA = lengthTensor[entryA];
    lengthTensor[entryA] = lengthTensor[entryB];
    lengthTensor[entryB] = valueA;
}

void swapLengthTensorEntries(rt::Tensor& lengthTensor, int32_t entryA, int32_t entryB, cudaStream_t stream)
{
    check::check(lengthTensor.getDeviceType() == rt::DeviceType::kGPU, "The lengthTensor shall reside on GPU.");
    check::check(lengthTensor.getDataType() == trt_edgellm::DataType::kINT32,
        "The lengthTensor shall have data type of int32_t.");
    int64_t const entries = lengthTensor.getShape().volume();
    check::check(entryA >= 0 && entryA < entries && entryB >= 0 && entryB < entries,
        "Swapped length entries are outside the length tensor.");
    if (entryA == entryB)
    {
        return;
    }
    swapLengthTensorEntriesKernel<<<1, 1, 0, stream>>>(lengthTensor.dataPointer<int32_t>(), entryA, entryB);
    CUDA_CHECK(cudaGetLastError());
}

//=============================================================================
// Batched KV Cache Copy Kernel (save / restore across layers)
//=============================================================================

/// TENSOR_TO_CACHE == true  => copy from tensor (saved) to cache buffer (restore)
/// TENSOR_TO_CACHE == false => copy from cache buffer to tensor (save)
///
/// The cache is a canonical [2, numPages, kTOKENS_PER_PAGE, H, D] pool. Its active-slot K/V views
/// each have [maxBatch, capPadded, H, D] shape. Within an active half, batch row `b`'s first
/// `sequenceLength` tokens form one contiguous span of
/// sequenceLength*H*D elements starting at b*capPadded*H*D — token-major, then head, then dim.
///
/// Saved tensor layout (per layer): [2, sequenceLength, H, D] (K plane then V plane), each plane a
/// contiguous sequenceLength*H*D span. So the whole copy is two contiguous block copies per layer
/// (one for K, one for V) — no per-head striding needed.
///
/// Scheme:
///   - Grid: (2, numLayers). blockIdx.x selects the K-half (0) or V-half (1).
///   - Each CTA copies sequenceLength*H*D contiguous elements between cache row `batchIdx` of the
///     selected half and the matching plane of the saved tensor; threads iterate in VEC_SIZE chunks.
///   - cacheInfo.maxSeqLen carries the cache row's token capacity (capPadded).
template <typename T, int32_t HEAD_DIM, bool TENSOR_TO_CACHE>
__global__ void batchedKVCacheCopyKernel(KVLayerInfo const* __restrict__ cacheLayerInfos,
    KVLayerInfo const* __restrict__ tensorLayerInfos, int64_t kvPoolPages, int64_t batchIdx, int64_t sequenceLength)
{
    static_assert(HEAD_DIM == 64 || HEAD_DIM == 128 || HEAD_DIM == 256 || HEAD_DIM == 512,
        "Only HEAD_DIM = 64, 128, 256, or 512 is supported.");
    using Vec = DVec<T>;
    constexpr int32_t VEC_SIZE = Vec::vec_size;
    static_assert(HEAD_DIM % VEC_SIZE == 0, "HEAD_DIM must be a multiple of vector size.");

    int32_t const layerIdx = blockIdx.y;
    int32_t const kvIdx = blockIdx.x; // 0 = K-half, 1 = V-half

    KVLayerInfo const cacheInfo = cacheLayerInfos[layerIdx];
    KVLayerInfo const tensorInfo = tensorLayerInfos[layerIdx];
    int32_t const numKVHeads = cacheInfo.numKVHeads;
    int32_t const capPadded = cacheInfo.maxSeqLen; // per-row token capacity of the active-slot view

    T* cacheBuffer = static_cast<T*>(cacheInfo.data);
    T* tensorBuffer = static_cast<T*>(tensorInfo.data);

    // Element count of one contiguous (token-major) block for `sequenceLength` tokens, all heads.
    int64_t const blockElems = sequenceLength * static_cast<int64_t>(numKVHeads) * HEAD_DIM;

    // Cache half base: K-half starts at element 0, V-half one full half-pool later.
    int64_t const halfStride = kvPoolPages * static_cast<int64_t>(rt::kTOKENS_PER_PAGE) * numKVHeads * HEAD_DIM;
    int64_t const cacheOffset
        = static_cast<int64_t>(kvIdx) * halfStride + batchIdx * static_cast<int64_t>(capPadded) * numKVHeads * HEAD_DIM;

    // Saved tensor plane base: K plane then V plane, each blockElems long.
    int64_t const tensorOffset = static_cast<int64_t>(kvIdx) * blockElems;

    int32_t const numVecs = static_cast<int32_t>(blockElems / VEC_SIZE);
    int32_t const tid = threadIdx.y * blockDim.x + threadIdx.x;
    int32_t const threadsPerBlock = blockDim.x * blockDim.y;

    T* tensorPtr = tensorBuffer + tensorOffset;
    T* cachePtr = cacheBuffer + cacheOffset;

    Vec vec;
    for (int32_t vecIdx = tid; vecIdx < numVecs; vecIdx += threadsPerBlock)
    {
        int64_t const elemOff = static_cast<int64_t>(vecIdx) * VEC_SIZE;
        if constexpr (TENSOR_TO_CACHE)
        {
            vec.load(tensorPtr + elemOff);
            vec.store(cachePtr + elemOff);
        }
        else
        {
            vec.load(cachePtr + elemOff);
            vec.store(tensorPtr + elemOff);
        }
    }
}

void saveKVCacheBatched(KVLayerInfo const* srcLayerInfos, KVLayerInfo const* dstLayerInfos, int32_t numLayers,
    int32_t headDim, int32_t kvPoolPages, int32_t batchIdx, int32_t sequenceLength, cudaStream_t stream)
{
    if (numLayers == 0 || sequenceLength == 0)
    {
        return;
    }

    // Each layer uses two contiguous active-slot copies (K half, V half). Grid.x selects the half.
    dim3 grid(2, numLayers);
    dim3 block(32, 4);

    switch (headDim)
    {
    case 64:
        batchedKVCacheCopyKernel<half, 64, false>
            <<<grid, block, 0, stream>>>(srcLayerInfos, dstLayerInfos, kvPoolPages, batchIdx, sequenceLength);
        break;
    case 128:
        batchedKVCacheCopyKernel<half, 128, false>
            <<<grid, block, 0, stream>>>(srcLayerInfos, dstLayerInfos, kvPoolPages, batchIdx, sequenceLength);
        break;
    case 256:
        batchedKVCacheCopyKernel<half, 256, false>
            <<<grid, block, 0, stream>>>(srcLayerInfos, dstLayerInfos, kvPoolPages, batchIdx, sequenceLength);
        break;
    case 512:
        batchedKVCacheCopyKernel<half, 512, false>
            <<<grid, block, 0, stream>>>(srcLayerInfos, dstLayerInfos, kvPoolPages, batchIdx, sequenceLength);
        break;
    default:
        throw std::invalid_argument(
            format::fmtstr("saveKVCacheBatched: Unsupported headDim=%d. Only 64, 128, 256, or 512.", headDim));
    }
    CUDA_CHECK(cudaGetLastError());
}

void instantiateKVCacheBatched(KVLayerInfo const* dstLayerInfos, KVLayerInfo const* srcLayerInfos, int32_t numLayers,
    int32_t headDim, int32_t kvPoolPages, int32_t batchIdx, int32_t sequenceLength, cudaStream_t stream)
{
    if (numLayers == 0 || sequenceLength == 0)
    {
        return;
    }

    // Each layer uses two contiguous active-slot copies (K half, V half). Grid.x selects the half.
    dim3 grid(2, numLayers);
    dim3 block(32, 4);

    switch (headDim)
    {
    case 64:
        batchedKVCacheCopyKernel<half, 64, true>
            <<<grid, block, 0, stream>>>(dstLayerInfos, srcLayerInfos, kvPoolPages, batchIdx, sequenceLength);
        break;
    case 128:
        batchedKVCacheCopyKernel<half, 128, true>
            <<<grid, block, 0, stream>>>(dstLayerInfos, srcLayerInfos, kvPoolPages, batchIdx, sequenceLength);
        break;
    case 256:
        batchedKVCacheCopyKernel<half, 256, true>
            <<<grid, block, 0, stream>>>(dstLayerInfos, srcLayerInfos, kvPoolPages, batchIdx, sequenceLength);
        break;
    case 512:
        batchedKVCacheCopyKernel<half, 512, true>
            <<<grid, block, 0, stream>>>(dstLayerInfos, srcLayerInfos, kvPoolPages, batchIdx, sequenceLength);
        break;
    default:
        throw std::invalid_argument(
            format::fmtstr("instantiateKVCacheBatched: Unsupported headDim=%d. Only 64, 128, 256, or 512.", headDim));
    }
    CUDA_CHECK(cudaGetLastError());
}

//=============================================================================
// Paged KV gather: page pools -> dense split K/V (for FMHA-v2 FP8, padding, and vision-block consumers)
//=============================================================================

//! Resolves the K/V page ids for slot `batch`'s logical page and classifies it against the slot's live
//! range. Returns false (skip) when the logical page is entirely beyond `seqLen`. Sets @p beyondLive
//! when the page lies past the slot's live length (kvSeqLens[batch]) -- a legal padding tail that must
//! be zero-filled, never flagged. Otherwise the page is IN-RANGE and its page ids must be valid.
__device__ __forceinline__ bool resolveLivePage(int32_t const* __restrict__ pageTable,
    int32_t const* __restrict__ kvSeqLens, int32_t batch, int32_t logicalPage, int32_t maxPagesPerSeq, int32_t seqLen,
    int32_t& kPage, int32_t& vPage, int32_t& tokenStart, int32_t& tokensInPage, bool& beyondLive,
    int32_t zeroFillTailTokens = -1, int32_t keepTrailingTokens = -1)
{
    tokenStart = logicalPage * rt::kTOKENS_PER_PAGE;
    tokensInPage = min(rt::kTOKENS_PER_PAGE, seqLen - tokenStart);
    if (tokensInPage <= 0)
    {
        return false;
    }
    int32_t const liveLen = kvSeqLens[batch];
    beyondLive = tokenStart >= liveLen;
    // Live-bounded mode (zeroFillTailTokens >= 0): consumers read at most zeroFillTailTokens past the
    // live length, so pages starting beyond that bound are left untouched and the gather scales with
    // the live context instead of seqLen (the capacity, for chunked/reuse prefill).
    // Sliding-window consumers (keepTrailingTokens >= 0) read no key older than keepTrailingTokens before
    // the live end; whole pages before that, with one page of margin, are left untouched as well.
    if (keepTrailingTokens >= 0 && tokenStart + 2 * rt::kTOKENS_PER_PAGE <= liveLen - keepTrailingTokens)
    {
        return false;
    }
    if (zeroFillTailTokens >= 0 && beyondLive && tokenStart >= liveLen + zeroFillTailTokens)
    {
        return false;
    }
    kPage = pageTable[(static_cast<size_t>(batch) * 2 + 0) * maxPagesPerSeq + logicalPage];
    vPage = pageTable[(static_cast<size_t>(batch) * 2 + 1) * maxPagesPerSeq + logicalPage];
    return true;
}

//! Byte-copy gather (FP16/uint8 pools). Grid: (batchSize, numLogicalPages). Each block gathers one
//! slot's one logical page of K and V. Both halves index the SAME flat `pool` base (KVPageTable encodes
//! V page ids as K page id + numPages). An unmapped page zero-fills its destination span; a beyond-live page is
//! zero-filled.
__global__ void gatherPagedKVToSplitKernel(uint8_t const* __restrict__ pool, uint8_t* __restrict__ kDst,
    uint8_t* __restrict__ vDst, int32_t const* __restrict__ pageTable, int32_t const* __restrict__ kvSeqLens,
    int32_t maxPagesPerSeq, int32_t seqLen, size_t pageBytes, size_t tokenBytes, int32_t zeroFillTailTokens, int32_t keepTrailingTokens)
{
    int32_t const batch = blockIdx.x;
    int32_t kPage, vPage, tokenStart, tokensInPage;
    bool beyondLive;
    if (!resolveLivePage(pageTable, kvSeqLens, batch, blockIdx.y, maxPagesPerSeq, seqLen, kPage, vPage, tokenStart,
            tokensInPage, beyondLive, zeroFillTailTokens, keepTrailingTokens))
    {
        return;
    }
    size_t const bytesToCopy = static_cast<size_t>(tokensInPage) * tokenBytes;
    size_t const dstOffset = (static_cast<size_t>(batch) * seqLen + tokenStart) * tokenBytes;

    if (beyondLive)
    {
        for (size_t i = threadIdx.x; i < bytesToCopy; i += blockDim.x)
        {
            kDst[dstOffset + i] = 0;
            vDst[dstOffset + i] = 0;
        }
        return;
    }
    if (kPage < 0 || vPage < 0)
    {
        // Unmapped page: zero-fill the destination span (same as the padding tail) so downstream
        // consumers never read uninitialized workspace. The runtime guarantees mapped coverage for
        // live positions, so this only fires on an upstream table bug -- and fails soft.
        for (size_t i = threadIdx.x; i < bytesToCopy; i += blockDim.x)
        {
            kDst[dstOffset + i] = 0;
            vDst[dstOffset + i] = 0;
        }
        return;
    }
    uint8_t const* kSrc = pool + static_cast<size_t>(kPage) * pageBytes;
    uint8_t const* vSrc = pool + static_cast<size_t>(vPage) * pageBytes;
    for (size_t i = threadIdx.x; i < bytesToCopy; i += blockDim.x)
    {
        kDst[dstOffset + i] = kSrc[i];
        vDst[dstOffset + i] = vSrc[i];
    }
}

//! One-byte pool -> FP16 dequant gather (FP8 e4m3 or INT8). Same page addressing as the byte-copy kernel,
//! but each element is dequantized (value * scale) into the FP16 destination, so the downstream
//! `dataPointer<half>()` consumers see real FP16 rather than reinterpreted one-byte values.
//! kPackedV (INT8 pool only, head_dim 256): the V rows are packed K8V4 rows (see kvInt4Quant.h) and are decoded to FP16 as
//! code * scale + zero; vScale is not used for V.
template <typename TCache, bool kRawK = false, bool kPackedV = false>
__global__ void gatherDequantPagedKVToSplitKernel(TCache const* __restrict__ pool, void* __restrict__ kDstRaw,
    half* __restrict__ vDst, int32_t const* __restrict__ pageTable, int32_t const* __restrict__ kvSeqLens,
    int32_t maxPagesPerSeq, int32_t seqLen, int32_t tokenElems, float kScale, float vScale, int32_t zeroFillTailTokens, int32_t keepTrailingTokens, int32_t numPagesPerPlane)
{
    int32_t const batch = blockIdx.x;
    int32_t kPage, vPage, tokenStart, tokensInPage;
    bool beyondLive;
    if (!resolveLivePage(pageTable, kvSeqLens, batch, blockIdx.y, maxPagesPerSeq, seqLen, kPage, vPage, tokenStart,
            tokensInPage, beyondLive, zeroFillTailTokens, keepTrailingTokens))
    {
        return;
    }
    size_t const elemsToCopy = static_cast<size_t>(tokensInPage) * tokenElems;
    size_t const dstOffset = (static_cast<size_t>(batch) * seqLen + tokenStart) * static_cast<size_t>(tokenElems);
    size_t const pageElems = static_cast<size_t>(rt::kTOKENS_PER_PAGE) * tokenElems;
    // kRawK: K keeps its one-byte values (int8 destination); otherwise K is dequantised like V.
    half* const kDst = static_cast<half*>(kDstRaw);
    TCache* const kDstBytes = static_cast<TCache*>(kDstRaw);
    auto storeK = [&](size_t i, TCache value) {
        if constexpr (kRawK)
        {
            kDstBytes[i] = value;
        }
        else
        {
            kDst[i] = __float2half(static_cast<float>(value) * kScale);
        }
    };

    if (beyondLive)
    {
        for (size_t i = threadIdx.x; i < elemsToCopy; i += blockDim.x)
        {
            storeK(dstOffset + i, TCache{});
            vDst[dstOffset + i] = __float2half(0.f);
        }
        return;
    }
    if (kPage < 0 || vPage < 0)
    {
        // Unmapped page: zero-fill (see the byte-copy kernel above).
        for (size_t i = threadIdx.x; i < elemsToCopy; i += blockDim.x)
        {
            storeK(dstOffset + i, TCache{});
            vDst[dstOffset + i] = __float2half(0.f);
        }
        return;
    }
    TCache const* kSrc = pool + static_cast<size_t>(kPage) * pageElems;
    TCache const* vSrc = pool + static_cast<size_t>(vPage) * pageElems;
    constexpr size_t kVEC = 8;
    bool const vectorizable = (elemsToCopy % kVEC == 0) && (dstOffset % kVEC == 0) && (pageElems % kVEC == 0);
    if constexpr (kPackedV)
    {
        static_assert(sizeof(TCache) == 1, "packed V needs a one-byte pool");
        for (size_t i = threadIdx.x; i < elemsToCopy; i += blockDim.x)
        {
            storeK(dstOffset + i, kSrc[i]);
        }
        size_t const chunks = elemsToCopy / kVEC; // head_dim 256: a whole number of rows
        if (vPage < numPagesPerPlane || vPage >= 2 * numPagesPerPlane)
        {
            for (size_t i = threadIdx.x; i < elemsToCopy; i += blockDim.x)
            {
                storeK(dstOffset + i, kSrc[i]);
                vDst[dstOffset + i] = __float2half(0.f);
            }
            return;
        }
        // V rows are 160 bytes in a plane that follows the full-size K plane; page ids >= numPagesPerPlane are V pages.
        size_t const vPageBytes
            = static_cast<size_t>(rt::kTOKENS_PER_PAGE) * (static_cast<size_t>(tokenElems) / 256) * kVInt4PackedUsedBytes;
        uint8_t const* const vPackedPage = reinterpret_cast<uint8_t const*>(pool)
            + static_cast<size_t>(numPagesPerPlane) * pageElems
            + (static_cast<size_t>(vPage) - static_cast<size_t>(numPagesPerPlane)) * vPageBytes;
        int32_t const liveLen = kvSeqLens[batch];
        size_t const rowsPerToken = static_cast<size_t>(tokenElems) / 256;
        for (size_t v = threadIdx.x; v < chunks; v += blockDim.x)
        {
            size_t const row = v / 32;
            uint32_t const lane = static_cast<uint32_t>(v % 32);
            __align__(16) half vOut[kVEC];
            // Rows past the live length may never have been written, and their metadata can decode to NaN or Inf, which
            // would poison the attention through 0 * NaN.
            if (tokenStart + static_cast<int32_t>(row / rowsPerToken) >= liveLen)
            {
#pragma unroll
                for (uint32_t j = 0; j < kVEC; ++j)
                {
                    vOut[j] = __float2half(0.F);
                }
            }
            else
            {
                uint8_t const* const rowBytes = vPackedPage + row * kVInt4PackedUsedBytes;
                uint32_t const word = *reinterpret_cast<uint32_t const*>(rowBytes + 4 * lane);
                uint32_t const pair = *reinterpret_cast<uint32_t const*>(
                    rowBytes + vInt4PackedScaleByte(static_cast<int32_t>(lane >> 2)));
                __half const scale = __ushort_as_half(static_cast<unsigned short>(pair & 0xFFFFu));
                __half const zero = __ushort_as_half(static_cast<unsigned short>(pair >> 16));
#pragma unroll
                for (uint32_t j = 0; j < kVEC; ++j)
                {
                    vOut[j] = __hfma(__int2half_rn(static_cast<int32_t>((word >> (4 * j)) & 0xFu)), scale, zero);
                }
            }
            reinterpret_cast<uint4*>(vDst + dstOffset)[v] = *reinterpret_cast<uint4 const*>(vOut);
        }
        return;
    }
    if (vectorizable)
    {
        // 8 one-byte elements in, 8 halves (16 B) out per thread and iteration.
        for (size_t v = threadIdx.x; v < elemsToCopy / kVEC; v += blockDim.x)
        {
            uint2 const kIn = reinterpret_cast<uint2 const*>(kSrc)[v];
            uint2 const vIn = reinterpret_cast<uint2 const*>(vSrc)[v];
            TCache const* kBytes = reinterpret_cast<TCache const*>(&kIn);
            TCache const* vBytes = reinterpret_cast<TCache const*>(&vIn);
            __align__(16) half kOut[kVEC];
            __align__(16) half vOut[kVEC];
#pragma unroll
            for (size_t j = 0; j < kVEC; ++j)
            {
                if constexpr (!kRawK)
                {
                    kOut[j] = __float2half(static_cast<float>(kBytes[j]) * kScale);
                }
                vOut[j] = __float2half(static_cast<float>(vBytes[j]) * vScale);
            }
            if constexpr (kRawK)
            {
                reinterpret_cast<uint2*>(kDstBytes + dstOffset)[v] = kIn;
            }
            else
            {
                reinterpret_cast<uint4*>(kDst + dstOffset)[v] = *reinterpret_cast<uint4 const*>(kOut);
            }
            reinterpret_cast<uint4*>(vDst + dstOffset)[v] = *reinterpret_cast<uint4 const*>(vOut);
        }
        return;
    }
    for (size_t i = threadIdx.x; i < elemsToCopy; i += blockDim.x)
    {
        storeK(dstOffset + i, kSrc[i]);
        vDst[dstOffset + i] = __float2half(static_cast<float>(vSrc[i]) * vScale);
    }
}

void gatherPagedKVToSplit(void const* pool, void* kDst, void* vDst, int32_t const* pageTable, int32_t const* kvSeqLens,
    int32_t maxPagesPerSeq, int32_t batchSize, int32_t seqLen, int32_t numKVHeads, int32_t headDim, size_t elemSize,
    KVPoolQuant poolQuant, float kScale, float vScale, cudaStream_t stream, int32_t zeroFillTailTokens, int32_t keepTrailingTokens,
    bool rawInt8K, int32_t numPagesPerPlane)
{
    check::check(!rawInt8K || poolQuant == KVPoolQuant::kINT8 || poolQuant == KVPoolQuant::kINT8PackedV,
        "gatherPagedKVToSplit: rawInt8K needs an INT8 pool.");
    check::check(batchSize > 0 && seqLen > 0 && numKVHeads > 0 && headDim > 0 && elemSize > 0,
        "gatherPagedKVToSplit: batchSize, seqLen, numKVHeads, headDim, and elemSize must all be positive.");
    check::check(
        kvSeqLens != nullptr, "gatherPagedKVToSplit: kvSeqLens is required (drives the live-range zero-fill).");

    int32_t const numLogicalPages = (seqLen + rt::kTOKENS_PER_PAGE - 1) / rt::kTOKENS_PER_PAGE;
    check::check(numLogicalPages <= maxPagesPerSeq,
        "gatherPagedKVToSplit: seqLen requires more logical pages than the page table provides.");

    int32_t const tokenElems = numKVHeads * headDim;
    size_t const tokenBytes = static_cast<size_t>(tokenElems) * elemSize;
    size_t const pageBytes = tokenBytes * rt::kTOKENS_PER_PAGE;

    constexpr int32_t kTHREADS_PER_BLOCK = 256;
    dim3 grid(static_cast<uint32_t>(batchSize), static_cast<uint32_t>(numLogicalPages));
    if (poolQuant == KVPoolQuant::kFP8)
    {
#if SUPPORTS_FP8
        gatherDequantPagedKVToSplitKernel<__nv_fp8_e4m3><<<grid, kTHREADS_PER_BLOCK, 0, stream>>>(
            static_cast<__nv_fp8_e4m3 const*>(pool), kDst, static_cast<half*>(vDst), pageTable,
            kvSeqLens, maxPagesPerSeq, seqLen, tokenElems, kScale, vScale, zeroFillTailTokens, keepTrailingTokens, numPagesPerPlane);
#else
        throw std::runtime_error("FP8 KV cache requested but CUDA_VERSION < 11080 (cuda_fp8.h unavailable).");
#endif
    }
    else if (poolQuant == KVPoolQuant::kINT8PackedV)
    {
        check::check(headDim == kVInt4PackedChannels && elemSize == 1,
            "gatherPagedKVToSplit: a packed-V pool needs head_dim 256 and one-byte elements.");
        check::check(numPagesPerPlane > 0, "gatherPagedKVToSplit: a packed-V pool needs numPagesPerPlane.");
        if (rawInt8K)
        {
            gatherDequantPagedKVToSplitKernel<int8_t, true, true><<<grid, kTHREADS_PER_BLOCK, 0, stream>>>(
                static_cast<int8_t const*>(pool), kDst, static_cast<half*>(vDst), pageTable, kvSeqLens, maxPagesPerSeq,
                seqLen, tokenElems, kScale, vScale, zeroFillTailTokens, keepTrailingTokens, numPagesPerPlane);
        }
        else
        {
            gatherDequantPagedKVToSplitKernel<int8_t, false, true><<<grid, kTHREADS_PER_BLOCK, 0, stream>>>(
                static_cast<int8_t const*>(pool), kDst, static_cast<half*>(vDst), pageTable, kvSeqLens, maxPagesPerSeq,
                seqLen, tokenElems, kScale, vScale, zeroFillTailTokens, keepTrailingTokens, numPagesPerPlane);
        }
    }
    else if (poolQuant == KVPoolQuant::kINT8 && rawInt8K)
    {
        gatherDequantPagedKVToSplitKernel<int8_t, true><<<grid, kTHREADS_PER_BLOCK, 0, stream>>>(
            static_cast<int8_t const*>(pool), kDst, static_cast<half*>(vDst), pageTable, kvSeqLens, maxPagesPerSeq,
            seqLen, tokenElems, kScale, vScale, zeroFillTailTokens, keepTrailingTokens, numPagesPerPlane);
    }
    else if (poolQuant == KVPoolQuant::kINT8)
    {
        gatherDequantPagedKVToSplitKernel<int8_t><<<grid, kTHREADS_PER_BLOCK, 0, stream>>>(
            static_cast<int8_t const*>(pool), kDst, static_cast<half*>(vDst), pageTable,
            kvSeqLens, maxPagesPerSeq, seqLen, tokenElems, kScale, vScale, zeroFillTailTokens, keepTrailingTokens, numPagesPerPlane);
    }
    else
    {
        gatherPagedKVToSplitKernel<<<grid, kTHREADS_PER_BLOCK, 0, stream>>>(static_cast<uint8_t const*>(pool),
            static_cast<uint8_t*>(kDst), static_cast<uint8_t*>(vDst), pageTable, kvSeqLens, maxPagesPerSeq, seqLen,
            pageBytes, tokenBytes, zeroFillTailTokens, keepTrailingTokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

__global__ void gatherPagedKVToHeadMajorKernel(uint8_t const* __restrict__ pool, uint8_t* __restrict__ kDst,
    uint8_t* __restrict__ vDst, int32_t const* __restrict__ pageTable, int32_t const* __restrict__ kvSeqLens,
    int32_t maxPagesPerSeq, int32_t seqLen, int32_t numKVHeads, int32_t headDim, size_t elemSize)
{
    int32_t const batch = blockIdx.x;
    int32_t const logicalPage = blockIdx.y;
    int32_t const head = blockIdx.z;
    int32_t const tokenStart = logicalPage * rt::kTOKENS_PER_PAGE;
    int32_t const tokensInPage = min(rt::kTOKENS_PER_PAGE, seqLen - tokenStart);
    int32_t const kPage = pageTable[(static_cast<size_t>(batch) * 2 + 0) * maxPagesPerSeq + logicalPage];
    int32_t const vPage = pageTable[(static_cast<size_t>(batch) * 2 + 1) * maxPagesPerSeq + logicalPage];
    size_t const tokenBytes = static_cast<size_t>(numKVHeads) * headDim * elemSize;
    size_t const headBytes = static_cast<size_t>(headDim) * elemSize;
    size_t const pageBytes = static_cast<size_t>(rt::kTOKENS_PER_PAGE) * tokenBytes;

    for (int32_t scalar = threadIdx.x; scalar < tokensInPage * headDim; scalar += blockDim.x)
    {
        int32_t const token = scalar / headDim;
        int32_t const dim = scalar % headDim;
        size_t const dstOffset
            = ((static_cast<size_t>(batch) * numKVHeads + head) * seqLen + tokenStart + token) * headBytes
            + static_cast<size_t>(dim) * elemSize;
        bool const live = tokenStart + token < kvSeqLens[batch] && kPage >= 0 && vPage >= 0;
        if (!live)
        {
            for (size_t byte = 0; byte < elemSize; ++byte)
            {
                kDst[dstOffset + byte] = 0;
                vDst[dstOffset + byte] = 0;
            }
            continue;
        }

        size_t const srcElement = (static_cast<size_t>(token) * numKVHeads + head) * headDim + dim;
        size_t const kOffset = static_cast<size_t>(kPage) * pageBytes + srcElement * elemSize;
        size_t const vOffset = static_cast<size_t>(vPage) * pageBytes + srcElement * elemSize;
        for (size_t byte = 0; byte < elemSize; ++byte)
        {
            kDst[dstOffset + byte] = pool[kOffset + byte];
            vDst[dstOffset + byte] = pool[vOffset + byte];
        }
    }
}

void gatherPagedKVToHeadMajor(void const* pool, void* kDst, void* vDst, int32_t const* pageTable,
    int32_t const* kvSeqLens, int32_t maxPagesPerSeq, int32_t batchSize, int32_t seqLen, int32_t numKVHeads,
    int32_t headDim, size_t elemSize, cudaStream_t stream)
{
    check::check(batchSize > 0 && seqLen > 0 && numKVHeads > 0 && headDim > 0 && elemSize > 0,
        "gatherPagedKVToHeadMajor: dimensions and element size must be positive.");
    check::check(pageTable != nullptr && kvSeqLens != nullptr,
        "gatherPagedKVToHeadMajor: page table and sequence lengths are required.");
    int32_t const numLogicalPages = (seqLen + rt::kTOKENS_PER_PAGE - 1) / rt::kTOKENS_PER_PAGE;
    check::check(
        numLogicalPages <= maxPagesPerSeq, "gatherPagedKVToHeadMajor: sequence length exceeds the page-table row.");

    constexpr int32_t kTHREADS_PER_BLOCK{256};
    dim3 const grid(
        static_cast<uint32_t>(batchSize), static_cast<uint32_t>(numLogicalPages), static_cast<uint32_t>(numKVHeads));
    gatherPagedKVToHeadMajorKernel<<<grid, kTHREADS_PER_BLOCK, 0, stream>>>(static_cast<uint8_t const*>(pool),
        static_cast<uint8_t*>(kDst), static_cast<uint8_t*>(vDst), pageTable, kvSeqLens, maxPagesPerSeq, seqLen,
        numKVHeads, headDim, elemSize);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void mergeGatheredSplitKVToHeadMajorKernel(half const* __restrict__ gathered, half* __restrict__ kDst,
    half* __restrict__ vDst, int32_t tensorParallelSize, int32_t batchSize, int32_t gatheredSeqLen, int32_t dstSeqLen,
    int32_t localKVHeads, int32_t headDim)
{
    size_t const totalElements
        = static_cast<size_t>(tensorParallelSize) * kKV_COMPONENTS * batchSize * dstSeqLen * localKVHeads * headDim;
    size_t const globalKVHeads = static_cast<size_t>(tensorParallelSize) * localKVHeads;
    size_t const threadIndex = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t const gridStride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index = threadIndex; index < totalElements; index += gridStride)
    {
        size_t coordinate = index;
        int32_t const dim = static_cast<int32_t>(coordinate % headDim);
        coordinate /= headDim;
        int32_t const localHead = static_cast<int32_t>(coordinate % localKVHeads);
        coordinate /= localKVHeads;
        int32_t const token = static_cast<int32_t>(coordinate % dstSeqLen);
        coordinate /= dstSeqLen;
        int32_t const batch = static_cast<int32_t>(coordinate % batchSize);
        coordinate /= batchSize;
        int32_t const kv = static_cast<int32_t>(coordinate % kKV_COMPONENTS);
        int32_t const rank = static_cast<int32_t>(coordinate / kKV_COMPONENTS);

        size_t const globalHead = static_cast<size_t>(rank) * localKVHeads + localHead;
        size_t const dstIndex
            = (((static_cast<size_t>(batch) * globalKVHeads + globalHead) * dstSeqLen + token) * headDim) + dim;
        if (token < gatheredSeqLen)
        {
            size_t const srcIndex
                = (((((static_cast<size_t>(rank) * kKV_COMPONENTS + kv) * batchSize + batch) * gatheredSeqLen + token)
                           * localKVHeads
                       + localHead)
                      * headDim)
                + dim;
            (kv == 0 ? kDst : vDst)[dstIndex] = gathered[srcIndex];
        }
        else
        {
            (kv == 0 ? kDst : vDst)[dstIndex] = __float2half(0.0F);
        }
    }
}

void mergeGatheredSplitKVToHeadMajor(void const* gathered, void* kDst, void* vDst, int32_t tensorParallelSize,
    int32_t batchSize, int32_t gatheredSeqLen, int32_t dstSeqLen, int32_t localKVHeads, int32_t headDim,
    cudaStream_t stream)
{
    check::check(gathered != nullptr && kDst != nullptr && vDst != nullptr,
        "mergeGatheredSplitKVToHeadMajor: input and output pointers are required.");
    check::check(tensorParallelSize > 0 && batchSize > 0 && gatheredSeqLen > 0 && gatheredSeqLen <= dstSeqLen
            && localKVHeads > 0 && headDim > 0,
        "mergeGatheredSplitKVToHeadMajor: dimensions must be positive.");
    constexpr int32_t kTHREADS_PER_BLOCK{256};
    constexpr int32_t kBLOCKS{256};
    mergeGatheredSplitKVToHeadMajorKernel<<<kBLOCKS, kTHREADS_PER_BLOCK, 0, stream>>>(
        static_cast<half const*>(gathered), static_cast<half*>(kDst), static_cast<half*>(vDst), tensorParallelSize,
        batchSize, gatheredSeqLen, dstSeqLen, localKVHeads, headDim);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace kernel
} // namespace trt_edgellm
