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

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace trt_edgellm
{
namespace kernel
{

//! Sum FP16 [T, topK, H] partials in ascending slot order into FP16 [T, H].
template <bool AccumulateFp32>
void launchSumRoutedPartials(
    __half const* partials, __half* output, int32_t numTokens, int32_t hiddenSize, int32_t topK, cudaStream_t stream);

/** Host launcher: count slots per expert (shared-memory reduction). Padded num experts and experts-per-warp are derived
 * internally. */
void launchCountSlotsPerExpertKernel(int32_t const* topkIndices, int32_t* slotsPerExpertWorkspace, int32_t numTokens,
    int32_t topK, int32_t numExperts, cudaStream_t stream);

/** Host launcher: compute padded offsets (CUB BlockScan prefix sum). */
void launchComputePaddedOffsetsKernel(int32_t const* counts, int32_t* paddedCounts, int32_t* paddedOffsets,
    int32_t* numTokensPostPadded, int32_t numExperts, int32_t moeBlockSize, cudaStream_t stream);

/** Host launcher: build per-expert slot lists. */
void launchBuildSlotListsKernel(int32_t const* topkIndices, int32_t* slotsByExpertWorkspace,
    int32_t* slotsPerExpertWorkspace, int32_t numTokens, int32_t topK, int32_t numExperts, cudaStream_t stream);

/** Host launcher: build ascending routed-slot lists per expert in the existing workspace. */
void launchBuildStableSlotListsKernel(int32_t const* topkIndices, int32_t* slotsByExpertWorkspace,
    int32_t* slotsPerExpertWorkspace, int32_t numTokens, int32_t topK, int32_t numExperts, cudaStream_t stream);

//! Fork: largest routed-slot count (tokens x top-k) of the fused small-batch routing kernel.
constexpr int32_t kFusedSmallRoutingMaxSlots = 64;

//! Fork: whether launchFusedSmallRouting covers this shape (1..64 slots, at most 1024 experts).
bool fusedSmallRoutingSupported(int32_t totalSlots, int32_t numExperts) noexcept;

/** Fork: one-block fused Marlin routing for decode / speculative verify. Replaces memset + countSlotsPerExpert +
 *  computePaddedOffsets + memset + buildSlotLists + buildMarlinIndices and the padded routing-weight memset + copy:
 *  writes slotsPerExpert, paddedCounts, paddedOffsets, numTokensPostPadded, sortedTokenIds / topkWeightsFlat /
 *  expertIds (slots ascending within an expert, as the stable slot lists) and topkWeightsPadded[0, tilePadded)
 *  (routing weight by slot, 0 past totalSlots). Invalid expert ids (< 0 or >= numExperts) are skipped. */
void launchFusedSmallRouting(int32_t const* topkIndices, float const* topkWeights, int32_t totalSlots, int32_t numExperts,
    int32_t moeBlockSize, int32_t tilePadded, int32_t* slotsPerExpert, int32_t* paddedCounts, int32_t* paddedOffsets,
    int32_t* numTokensPostPadded, int32_t* sortedTokenIds, float* topkWeightsFlat, int32_t* expertIds,
    float* topkWeightsPadded, cudaStream_t stream);

//! Fork: largest token count of the fused top-k + routing kernel (one 128-thread group per token).
constexpr int32_t kFusedTopkMaxTokens = 8;

//! Fork: whether launchFusedSmallTopkRouting covers this shape.
bool fusedSmallTopkSupported(int32_t numTokens, int32_t topK, int32_t numExperts) noexcept;

/** Fork: launchFusedSmallRouting with the top-k softmax folded in: from FP32 router logits [numTokens, numExperts]
 *  computes softmax, top-k (lower index wins ties) and renormalised weights exactly as topkGatingSoftmaxKernel
 *  (renormalize, no softcapping, no correction bias), writes them to topkIndices / topkWeights and builds the routing
 *  arrays from them. */
void launchFusedSmallTopkRouting(float const* routerLogits, int32_t numTokens, int32_t topK, int32_t numExperts,
    int32_t moeBlockSize, int32_t tilePadded, int32_t* topkIndices, float* topkWeights, int32_t* slotsPerExpert,
    int32_t* paddedCounts, int32_t* paddedOffsets, int32_t* numTokensPostPadded, int32_t* sortedTokenIds,
    float* topkWeightsFlat, int32_t* expertIds, float* topkWeightsPadded, cudaStream_t stream);

/** Return whether the measured grouped stable-list kernel applies to this architecture and expert count. */
bool shouldUseGroupedStableSlotLists(int32_t smVersion, int32_t numExperts);

} // namespace kernel
} // namespace trt_edgellm
