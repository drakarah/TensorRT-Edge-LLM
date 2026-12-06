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

#include "common/cudaUtils.h"
#include "moeAlignSumKernels.h"
#include <algorithm>
#include <cmath>
#include <cub/cub.cuh>

namespace trt_edgellm
{
namespace kernel
{

namespace
{
template <bool AccumulateFp32>
__global__ void sumRoutedPartials(
    __half const* partials, __half* output, int64_t elements, int32_t hiddenSize, int32_t topK)
{
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < elements;
        idx += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        int64_t const token = idx / hiddenSize;
        int64_t const channel = idx % hiddenSize;
        float sumFp32 = 0.0f;
        __half sumFp16 = __float2half(0.0f);
        for (int32_t slot = 0; slot < topK; ++slot)
        {
            __half const value = partials[(token * topK + slot) * hiddenSize + channel];
            if constexpr (AccumulateFp32)
            {
                sumFp32 = __fadd_rn(sumFp32, __half2float(value));
            }
            else
            {
                sumFp16 = __hadd(sumFp16, value);
            }
        }
        if constexpr (AccumulateFp32)
        {
            output[idx] = __float2half_rn(sumFp32);
        }
        else
        {
            output[idx] = sumFp16;
        }
    }
}
template <int32_t FixedTopK>
__global__ void sumRoutedPartialsFp16Packed(
    __half2 const* partials, __half2* output, int32_t numTokens, int32_t hiddenPairs, int32_t topK)
{
    int32_t const channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= hiddenPairs)
    {
        return;
    }
    for (int64_t token = blockIdx.y; token < numTokens; token += gridDim.y)
    {
        __half2 sum = __float2half2_rn(0.0f);
        int64_t offset = token * topK * hiddenPairs + channel;
#pragma unroll
        for (int32_t slot = 0; slot < (FixedTopK > 0 ? FixedTopK : topK); ++slot)
        {
            sum = __hadd2(sum, partials[offset]);
            offset += hiddenPairs;
        }
        output[token * hiddenPairs + channel] = sum;
    }
}
} // namespace

template <bool AccumulateFp32>
void launchSumRoutedPartials(
    __half const* partials, __half* output, int32_t numTokens, int32_t hiddenSize, int32_t topK, cudaStream_t stream)
{
    int64_t const elements = static_cast<int64_t>(numTokens) * hiddenSize;
    // An empty tensor would produce an invalid zero-block CUDA launch.
    if (elements == 0)
    {
        return;
    }
    constexpr int32_t kThreads = 256;
    int32_t const blocks = static_cast<int32_t>(std::min<int64_t>((elements + kThreads - 1) / kThreads, 65535));
    if constexpr (AccumulateFp32)
    {
        // Accumulate in FP32 and round to FP16 only when storing the final sum.
        sumRoutedPartials<true><<<blocks, kThreads, 0, stream>>>(partials, output, elements, hiddenSize, topK);
    }
    else if (hiddenSize % 2 == 0 && reinterpret_cast<uintptr_t>(partials) % alignof(__half2) == 0
        && reinterpret_cast<uintptr_t>(output) % alignof(__half2) == 0)
    {
        // half2 requires complete channel pairs and aligned row starts in both buffers.
        // Each lane retains the scalar FP16 slot order and rounding.
        int32_t const hiddenPairs = hiddenSize / 2;
        dim3 const grid((hiddenPairs + kThreads - 1) / kThreads, std::min(numTokens, 65535));
        auto const* packedPartials = reinterpret_cast<__half2 const*>(partials);
        auto* packedOutput = reinterpret_cast<__half2*>(output);
        if (topK == 8)
        {
            // Eight routes are common (including Gemma4); a fixed bound enables full loop unrolling.
            sumRoutedPartialsFp16Packed<8>
                <<<grid, kThreads, 0, stream>>>(packedPartials, packedOutput, numTokens, hiddenPairs, topK);
        }
        else
        {
            // A zero template argument selects the runtime topK loop for other route counts.
            sumRoutedPartialsFp16Packed<0>
                <<<grid, kThreads, 0, stream>>>(packedPartials, packedOutput, numTokens, hiddenPairs, topK);
        }
    }
    else
    {
        // Odd widths or misaligned buffers cannot safely use half2; preserve scalar FP16 rounding.
        sumRoutedPartials<false><<<blocks, kThreads, 0, stream>>>(partials, output, elements, hiddenSize, topK);
    }
    CUDA_CHECK(cudaGetLastError());
}

template void launchSumRoutedPartials<false>(__half const*, __half*, int32_t, int32_t, int32_t, cudaStream_t);
template void launchSumRoutedPartials<true>(__half const*, __half*, int32_t, int32_t, int32_t, cudaStream_t);

constexpr int32_t WARP_SIZE = 32;

// Count slots per expert using shared memory to reduce global atomic contention.
// Uses warp-level work distribution for better load balancing.
__global__ void countSlotsPerExpertKernel(int32_t const* topkIndices, int32_t* slotsPerExpertWorkspace,
    int32_t numTokens, int32_t topK, int32_t numExperts, int32_t paddedNumExperts, int32_t expertsPerWarp)
{
    extern __shared__ int32_t sharedCounts[];

    int32_t totalSlots = numTokens * topK;

    // Initialize shared memory counts (each warp handles a group of experts)
    int32_t warpId = threadIdx.x / WARP_SIZE;
    int32_t expertStart = warpId * expertsPerWarp;

    for (int32_t i = 0; i < expertsPerWarp; ++i)
    {
        if (expertStart + i < paddedNumExperts)
        {
            sharedCounts[warpId * expertsPerWarp + i] = 0;
        }
    }

    __syncthreads();

    // Count slots per expert in shared memory
    int32_t tid = threadIdx.x;
    int32_t stride = blockDim.x;

    for (int32_t slot = tid; slot < totalSlots; slot += stride)
    {
        int32_t expertId = topkIndices[slot];
        if (expertId < 0 || expertId >= numExperts)
        {
            continue;
        }
        int32_t warpIdx = expertId / expertsPerWarp;
        int32_t expertOffset = expertId % expertsPerWarp;
        atomicAdd(&sharedCounts[warpIdx * expertsPerWarp + expertOffset], 1);
    }

    __syncthreads();

    // Write shared counts to global memory
    if (tid < numExperts)
    {
        int32_t warpIdx = tid / expertsPerWarp;
        int32_t expertOffset = tid % expertsPerWarp;
        slotsPerExpertWorkspace[tid] = sharedCounts[warpIdx * expertsPerWarp + expertOffset];
    }
}

// Compute padded offsets using CUB BlockScan for parallel prefix sum.
// Requires exactly 1024 threads for BlockScan template.
__global__ void computePaddedOffsetsKernel(int32_t const* counts, int32_t* paddedCounts, int32_t* paddedOffsets,
    int32_t* numTokensPostPadded, int32_t numExperts, int32_t moeBlockSize)
{
    using BlockScan = cub::BlockScan<int32_t, 1024>;
    __shared__ typename BlockScan::TempStorage tempStorage;

    int32_t expertId = threadIdx.x;
    int32_t count = 0;
    int32_t paddedCount = 0;

    if (expertId < numExperts)
    {
        count = counts[expertId];
        paddedCount = (count > 0) ? static_cast<int32_t>(divUp(count, moeBlockSize)) * moeBlockSize : 0;
        paddedCounts[expertId] = paddedCount;
    }

    // Parallel prefix sum using CUB
    int32_t offset = 0;
    BlockScan(tempStorage).ExclusiveSum(paddedCount, offset);

    if (expertId < numExperts)
    {
        paddedOffsets[expertId] = offset;
    }

    // Last thread writes total
    if (expertId == numExperts - 1)
    {
        numTokensPostPadded[0] = offset + paddedCount;
    }
}

__global__ void buildSlotListsKernel(int32_t const* topkIndices, int32_t* slotsByExpertWorkspace,
    int32_t* slotsPerExpertWorkspace, int32_t numTokens, int32_t topK, int32_t numExperts)
{
    int32_t totalSlots = numTokens * topK;
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t stride = blockDim.x * gridDim.x;

    for (int32_t slot = idx; slot < totalSlots; slot += stride)
    {
        int32_t expertId = topkIndices[slot];
        if (expertId < 0 || expertId >= numExperts)
        {
            continue;
        }
        int32_t offset = atomicAdd(&slotsPerExpertWorkspace[expertId], 1);
        slotsByExpertWorkspace[expertId * totalSlots + offset] = slot;
    }
}

constexpr int32_t kSlotListThreads = 256;
constexpr int32_t kGroupedSlotListExperts = 8;
constexpr int32_t kGroupedSlotListThreads = kGroupedSlotListExperts * WARP_SIZE;

template <int32_t kItems>
__global__ void buildStableSlotListsKernel(int32_t const* topkIndices, int32_t* slotsByExpertWorkspace,
    int32_t* slotsPerExpertWorkspace, int32_t numTokens, int32_t topK)
{
    using BlockLoad = cub::BlockLoad<int32_t, kSlotListThreads, kItems,
        kItems == 1 ? cub::BLOCK_LOAD_DIRECT : cub::BLOCK_LOAD_WARP_TRANSPOSE>;
    using BlockScan = cub::BlockScan<int32_t, kSlotListThreads>;
    __shared__ union
    {
        typename BlockLoad::TempStorage load;
        typename BlockScan::TempStorage scan;
    } storage;
    int32_t const expertId = blockIdx.x;
    int32_t const totalSlots = numTokens * topK;
    int32_t count = 0;
    // Stable expert rows prevent atomic arrival order from changing Marlin reduction partitions.
    for (int64_t start = 0; start < totalSlots; start += kSlotListThreads * kItems)
    {
        int32_t ids[kItems];
        int32_t const validSlots
            = static_cast<int32_t>(min(static_cast<int64_t>(kSlotListThreads * kItems), totalSlots - start));
        BlockLoad(storage.load).Load(topkIndices + start, ids, validSlots, -1);
        if constexpr (kItems > 1)
        {
            __syncthreads();
        }
        // A bit per consecutive slot keeps the local scan in registers.
        uint32_t mask = 0;
#pragma unroll
        for (int32_t item = 0; item < kItems; ++item)
        {
            mask |= static_cast<uint32_t>(ids[item] == expertId) << item;
        }
        int32_t offset;
        int32_t tileCount;
        BlockScan(storage.scan).ExclusiveSum(__popc(mask), offset, tileCount);
        while (mask)
        {
            int32_t const item = __ffs(mask) - 1;
            slotsByExpertWorkspace[static_cast<int64_t>(expertId) * totalSlots + count + offset++]
                = static_cast<int32_t>(start + threadIdx.x * kItems + item);
            mask &= mask - 1;
        }
        count += tileCount;
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        slotsPerExpertWorkspace[expertId] = count;
    }
}

__global__ void buildStableSlotListsGroupedKernel(int32_t const* topkIndices, int32_t* slotsByExpertWorkspace,
    int32_t* slotsPerExpertWorkspace, int32_t numTokens, int32_t topK, int32_t numExperts)
{
    __shared__ int32_t expertIds[kGroupedSlotListThreads];
    int32_t const laneId = threadIdx.x % WARP_SIZE;
    int32_t const warpId = threadIdx.x / WARP_SIZE;
    int32_t const expertId = blockIdx.x * kGroupedSlotListExperts + warpId;
    int32_t const totalSlots = numTokens * topK;
    int32_t count = 0;

    for (int32_t start = 0; start < totalSlots; start += kGroupedSlotListThreads)
    {
        int32_t const validSlots = min(kGroupedSlotListThreads, totalSlots - start);
        expertIds[threadIdx.x] = threadIdx.x < validSlots ? topkIndices[start + threadIdx.x] : -1;
        __syncthreads();

        if (expertId < numExperts)
        {
#pragma unroll
            for (int32_t warpStart = 0; warpStart < kGroupedSlotListThreads; warpStart += WARP_SIZE)
            {
                int32_t const localSlot = warpStart + laneId;
                bool const selected = localSlot < validSlots && expertIds[localSlot] == expertId;
                uint32_t const selectedMask = __ballot_sync(0xffffffffU, selected);
                if (selected)
                {
                    int32_t const rank = __popc(selectedMask & ((1U << laneId) - 1));
                    slotsByExpertWorkspace[static_cast<int64_t>(expertId) * totalSlots + count + rank]
                        = start + localSlot;
                }
                count += __popc(selectedMask);
            }
        }
        __syncthreads();
    }

    if (expertId < numExperts && laneId == 0)
    {
        slotsPerExpertWorkspace[expertId] = count;
    }
}

void launchCountSlotsPerExpertKernel(int32_t const* topkIndices, int32_t* slotsPerExpertWorkspace, int32_t numTokens,
    int32_t topK, int32_t numExperts, cudaStream_t stream)
{
    int32_t const expertsPerWarp = WARP_SIZE;
    int32_t const paddedNumExperts = static_cast<int32_t>(trt_edgellm::divUp(numExperts, WARP_SIZE)) * WARP_SIZE;
    int32_t threads = 1024;
    threads = static_cast<int32_t>(trt_edgellm::divUp(threads, WARP_SIZE)) * WARP_SIZE;
    size_t sharedMemSize = trt_edgellm::divUp(paddedNumExperts, expertsPerWarp) * expertsPerWarp * sizeof(int32_t);
    countSlotsPerExpertKernel<<<1, threads, sharedMemSize, stream>>>(
        topkIndices, slotsPerExpertWorkspace, numTokens, topK, numExperts, paddedNumExperts, expertsPerWarp);
}

void launchComputePaddedOffsetsKernel(int32_t const* counts, int32_t* paddedCounts, int32_t* paddedOffsets,
    int32_t* numTokensPostPadded, int32_t numExperts, int32_t moeBlockSize, cudaStream_t stream)
{
    computePaddedOffsetsKernel<<<1, 1024, 0, stream>>>(
        counts, paddedCounts, paddedOffsets, numTokensPostPadded, numExperts, moeBlockSize);
}

bool shouldUseGroupedStableSlotLists(int32_t smVersion, int32_t numExperts)
{
    return smVersion == 110 && numExperts >= 128;
}

void launchBuildStableSlotListsKernel(int32_t const* topkIndices, int32_t* slotsByExpertWorkspace,
    int32_t* slotsPerExpertWorkspace, int32_t numTokens, int32_t topK, int32_t numExperts, cudaStream_t stream)
{
    // SM110 benefits from sharing each input tile across expert warps; SM100 favors the per-expert grid.
    if (shouldUseGroupedStableSlotLists(getSMVersion(), numExperts))
    {
        int32_t const blocks = static_cast<int32_t>(divUp(numExperts, kGroupedSlotListExperts));
        buildStableSlotListsGroupedKernel<<<blocks, kGroupedSlotListThreads, 0, stream>>>(
            topkIndices, slotsByExpertWorkspace, slotsPerExpertWorkspace, numTokens, topK, numExperts);
    }
    else if (static_cast<int64_t>(numTokens) * topK <= kSlotListThreads)
    {
        buildStableSlotListsKernel<1><<<numExperts, kSlotListThreads, 0, stream>>>(
            topkIndices, slotsByExpertWorkspace, slotsPerExpertWorkspace, numTokens, topK);
    }
    else
    {
        buildStableSlotListsKernel<32><<<numExperts, kSlotListThreads, 0, stream>>>(
            topkIndices, slotsByExpertWorkspace, slotsPerExpertWorkspace, numTokens, topK);
    }
}

void launchBuildSlotListsKernel(int32_t const* topkIndices, int32_t* slotsByExpertWorkspace,
    int32_t* slotsPerExpertWorkspace, int32_t numTokens, int32_t topK, int32_t numExperts, cudaStream_t stream)
{
    int32_t dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    int32_t numSMs = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    int32_t totalSlots = numTokens * topK;
    int32_t threads = 256;
    int32_t blocks = static_cast<int32_t>(trt_edgellm::divUp(totalSlots, threads));
    blocks = std::min(blocks, numSMs * 4);
    buildSlotListsKernel<<<blocks, threads, 0, stream>>>(
        topkIndices, slotsByExpertWorkspace, slotsPerExpertWorkspace, numTokens, topK, numExperts);
}


// ---- Fork: fused small-batch Marlin routing (decode / speculative verify) ----
namespace
{
constexpr int32_t kFusedRoutingThreads = 1024;

// One block. Replaces memset + countSlotsPerExpert + computePaddedOffsets + memset + buildSlotLists +
// buildMarlinIndices + memset/memcpy of the padded routing weights. Slot order within an expert is ascending
// (deterministic; the atomic-based chain gives an arbitrary order, every slot row is computed independently).
template <int32_t kPer>
__global__ void __launch_bounds__(kFusedRoutingThreads) fusedSmallRoutingKernel(float const* __restrict__ routerLogits,
    int32_t numTokens, int32_t topK, int32_t* __restrict__ topkIndices, float* __restrict__ topkWeights, int32_t totalSlots,
    int32_t numExperts, int32_t moeBlockSize, int32_t tilePadded, int32_t* __restrict__ slotsPerExpert,
    int32_t* __restrict__ paddedCounts, int32_t* __restrict__ paddedOffsets, int32_t* __restrict__ numTokensPostPadded,
    int32_t* __restrict__ sortedTokenIds, float* __restrict__ topkWeightsFlat, int32_t* __restrict__ expertIds,
    float* __restrict__ topkWeightsPadded)
{
    using BlockScan = cub::BlockScan<int32_t, kFusedRoutingThreads>;
    __shared__ typename BlockScan::TempStorage scanStorage;
    __shared__ int32_t sIdx[kFusedSmallRoutingMaxSlots];
    __shared__ float sW[kFusedSmallRoutingMaxSlots];

    int32_t const tid = threadIdx.x;
    if (routerLogits != nullptr)
    {
        // Top-k softmax with renormalisation, the math of topkGatingSoftmaxKernel in its order: softmax over the row
        // (max, expf(x - max), times 1 / sum), k rounds of argmax over the probabilities (lower expert index wins ties),
        // weights divided by the sum of the selected probabilities. One warp per token, shuffles only.
        // kPer experts per lane: 8 (numExperts <= 256) keeps the row in registers under the 64-register budget of a
        // 1024-thread block; 32 covers up to 1024 experts.
        int32_t const t = tid / 32;
        int32_t const lane = tid % 32;
        if (t < numTokens)
        {
            float const* row = routerLogits + static_cast<int64_t>(t) * numExperts;
            int32_t const per = (numExperts + 31) / 32;
            float p[kPer];
            float mx = -INFINITY;
#pragma unroll
            for (int32_t j = 0; j < kPer; ++j)
            {
                int32_t const ex = lane + 32 * j;
                p[j] = j < per && ex < numExperts ? row[ex] : -INFINITY;
                mx = fmaxf(mx, p[j]);
            }
            for (int32_t o = 16; o > 0; o >>= 1)
            {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, o));
            }
            float sum = 0.F;
#pragma unroll
            for (int32_t j = 0; j < kPer; ++j)
            {
                int32_t const ex = lane + 32 * j;
                p[j] = j < per && ex < numExperts ? expf(p[j] - mx) : -1.F;
                sum += p[j] > 0.F ? p[j] : 0.F;
            }
            for (int32_t o = 16; o > 0; o >>= 1)
            {
                sum += __shfl_xor_sync(0xffffffffU, sum, o);
            }
            float const inv = 1.F / sum;
#pragma unroll
            for (int32_t j = 0; j < kPer; ++j)
            {
                if (p[j] >= 0.F)
                {
                    p[j] *= inv;
                }
            }
            float renorm = 0.F;
            for (int32_t k = 0; k < topK; ++k)
            {
                float bv = -2.F;
                int32_t bi = 0x7fffffff;
#pragma unroll
                for (int32_t j = 0; j < kPer; ++j)
                {
                    int32_t const ex = lane + 32 * j;
                    if (p[j] > bv || (p[j] == bv && ex < bi))
                    {
                        bv = p[j];
                        bi = ex;
                    }
                }
                for (int32_t o = 16; o > 0; o >>= 1)
                {
                    float const ov = __shfl_xor_sync(0xffffffffU, bv, o);
                    int32_t const oi = __shfl_xor_sync(0xffffffffU, bi, o);
                    if (ov > bv || (ov == bv && oi < bi))
                    {
                        bv = ov;
                        bi = oi;
                    }
                }
                renorm += bv;
                if (lane == 0)
                {
                    sIdx[t * topK + k] = bi;
                    sW[t * topK + k] = bv;
                }
                if ((bi % 32) == lane)
                {
#pragma unroll
                    for (int32_t j = 0; j < kPer; ++j)
                    {
                        if (j == bi / 32)
                        {
                            p[j] = -1.F;
                        }
                    }
                }
            }
            __syncwarp();
            float const rinv = 1.F / renorm;
            for (int32_t k = lane; k < topK; k += 32)
            {
                float const wgt = sW[t * topK + k] * rinv;
                sW[t * topK + k] = wgt;
                topkIndices[t * topK + k] = sIdx[t * topK + k];
                topkWeights[t * topK + k] = wgt;
            }
        }
    }
    else if (tid < totalSlots)
    {
        sIdx[tid] = topkIndices[tid];
        sW[tid] = topkWeights[tid];
    }
    __syncthreads();

    int32_t const e = tid;
    int32_t count = 0;
    if (e < numExperts)
    {
        for (int32_t s = 0; s < totalSlots; ++s)
        {
            count += sIdx[s] == e ? 1 : 0;
        }
    }
    int32_t const padded = count > 0 ? ((count + moeBlockSize - 1) / moeBlockSize) * moeBlockSize : 0;
    int32_t offset = 0;
    BlockScan(scanStorage).ExclusiveSum(padded, offset);

    if (e < numExperts)
    {
        slotsPerExpert[e] = count;
        paddedCounts[e] = padded;
        paddedOffsets[e] = offset;
        if (count > 0)
        {
            int32_t j = 0;
            for (int32_t s = 0; s < totalSlots; ++s)
            {
                if (sIdx[s] == e)
                {
                    sortedTokenIds[offset + j] = s;
                    topkWeightsFlat[offset + j] = sW[s];
                    ++j;
                }
            }
            for (; j < padded; ++j)
            {
                sortedTokenIds[offset + j] = totalSlots;
                topkWeightsFlat[offset + j] = 0.0F;
            }
            for (int32_t b = 0; b < padded / moeBlockSize; ++b)
            {
                expertIds[offset / moeBlockSize + b] = e;
            }
        }
    }
    if (e == numExperts - 1)
    {
        numTokensPostPadded[0] = offset + padded;
    }
    for (int32_t i = tid; i < tilePadded; i += kFusedRoutingThreads)
    {
        topkWeightsPadded[i] = i < totalSlots ? sW[i] : 0.0F;
    }
}
} // namespace

bool fusedSmallRoutingSupported(int32_t totalSlots, int32_t numExperts) noexcept
{
    return totalSlots >= 1 && totalSlots <= kFusedSmallRoutingMaxSlots && numExperts >= 1
        && numExperts <= kFusedRoutingThreads;
}

bool fusedSmallTopkSupported(int32_t numTokens, int32_t topK, int32_t numExperts) noexcept
{
    return numTokens >= 1 && numTokens <= kFusedTopkMaxTokens && topK >= 1 && numExperts >= topK
        && fusedSmallRoutingSupported(numTokens * topK, numExperts);
}

void launchFusedSmallRouting(int32_t const* topkIndices, float const* topkWeights, int32_t totalSlots, int32_t numExperts,
    int32_t moeBlockSize, int32_t tilePadded, int32_t* slotsPerExpert, int32_t* paddedCounts, int32_t* paddedOffsets,
    int32_t* numTokensPostPadded, int32_t* sortedTokenIds, float* topkWeightsFlat, int32_t* expertIds,
    float* topkWeightsPadded, cudaStream_t stream)
{
    fusedSmallRoutingKernel<8><<<1, kFusedRoutingThreads, 0, stream>>>(nullptr, 0, 0, const_cast<int32_t*>(topkIndices),
        const_cast<float*>(topkWeights), totalSlots, numExperts, moeBlockSize, tilePadded, slotsPerExpert, paddedCounts,
        paddedOffsets, numTokensPostPadded, sortedTokenIds, topkWeightsFlat, expertIds, topkWeightsPadded);
}

void launchFusedSmallTopkRouting(float const* routerLogits, int32_t numTokens, int32_t topK, int32_t numExperts,
    int32_t moeBlockSize, int32_t tilePadded, int32_t* topkIndices, float* topkWeights, int32_t* slotsPerExpert,
    int32_t* paddedCounts, int32_t* paddedOffsets, int32_t* numTokensPostPadded, int32_t* sortedTokenIds,
    float* topkWeightsFlat, int32_t* expertIds, float* topkWeightsPadded, cudaStream_t stream)
{
    auto kernel = numExperts <= 256 ? fusedSmallRoutingKernel<8> : fusedSmallRoutingKernel<32>;
    kernel<<<1, kFusedRoutingThreads, 0, stream>>>(routerLogits, numTokens, topK, topkIndices, topkWeights,
        numTokens * topK, numExperts, moeBlockSize, tilePadded, slotsPerExpert, paddedCounts, paddedOffsets,
        numTokensPostPadded, sortedTokenIds, topkWeightsFlat, expertIds, topkWeightsPadded);
}

} // namespace kernel
} // namespace trt_edgellm
