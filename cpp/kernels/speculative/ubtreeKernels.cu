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

#include "kernels/speculative/ubtreeKernels.h"

#include "common/checkMacros.h"
#include "common/cudaUtils.h"

#include <cfloat>
#include <climits>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <string>

namespace trt_edgellm
{
namespace kernel
{
namespace
{

constexpr int32_t kEdgeBlockSize{256};
constexpr int32_t kBuildBlockSize{64};
constexpr int32_t kMaskBitsPerWord{32};
constexpr int32_t kRootParent{-1};
constexpr int32_t kPaddingParent{-1};

__device__ __forceinline__ bool validToken(int32_t token, int32_t vocab)
{
    return token >= 0 && token < vocab;
}

__global__ void ubtreeEdgeScoresKernel(int32_t const* __restrict__ candidateIds, float const* __restrict__ unaryLogits,
    half const* __restrict__ projectedHidden, int32_t const* __restrict__ anchorTokenIds,
    half const* __restrict__ predecessorCodebook, half const* __restrict__ successorCodebook,
    float const* __restrict__ depthAlpha, float const* __restrict__ depthLambda, float* __restrict__ edgeLogProbs,
    int32_t depths, int32_t candidates, int32_t rank, int32_t vocabSize)
{
    // One block per (batch, depth, predecessor candidate) row of the lattice.
    int32_t const row = static_cast<int32_t>(blockIdx.x);
    int32_t const p = row % candidates;
    int32_t const batchDepth = row / candidates;
    int32_t const t = batchDepth % depths;
    int32_t const b = batchDepth / depths;
    int32_t const warp = static_cast<int32_t>(threadIdx.x / 32);
    int32_t const lane = static_cast<int32_t>(threadIdx.x % 32);
    int32_t const numWarps = static_cast<int32_t>(blockDim.x / 32);

    __shared__ float predecessorScaled[kUBTreeMaxRank];
    __shared__ float logits[kUBTreeMaxCandidates];

    int32_t const predecessor
        = t == 0 ? anchorTokenIds[b] : candidateIds[(static_cast<int64_t>(b) * depths + t - 1) * candidates + p];
    bool const predecessorValid = validToken(predecessor, vocabSize);
    for (int32_t r = static_cast<int32_t>(threadIdx.x); r < rank; r += static_cast<int32_t>(blockDim.x))
    {
        predecessorScaled[r] = predecessorValid
            ? static_cast<float>(predecessorCodebook[static_cast<int64_t>(predecessor) * rank + r])
                * static_cast<float>(projectedHidden[static_cast<int64_t>(batchDepth) * rank + r])
            : 0.0F;
    }
    __syncthreads();

    float const alpha = depthAlpha[t];
    float const lambda = depthLambda[t];
    for (int32_t k = warp; k < candidates; k += numWarps)
    {
        int32_t const candidate = candidateIds[static_cast<int64_t>(batchDepth) * candidates + k];
        float dot = 0.0F;
        if (validToken(candidate, vocabSize))
        {
            for (int32_t r = lane; r < rank; r += 32)
            {
                dot = fmaf(predecessorScaled[r],
                    static_cast<float>(successorCodebook[static_cast<int64_t>(candidate) * rank + r]), dot);
            }
        }
        for (int32_t offset = 16; offset > 0; offset >>= 1)
        {
            dot += __shfl_down_sync(0xFFFFFFFFU, dot, offset);
        }
        if (lane == 0)
        {
            logits[k] = alpha * unaryLogits[static_cast<int64_t>(batchDepth) * candidates + k] + lambda * dot;
        }
    }
    __syncthreads();

    if (warp == 0)
    {
        float maxValue = -FLT_MAX;
        for (int32_t k = lane; k < candidates; k += 32)
        {
            maxValue = fmaxf(maxValue, logits[k]);
        }
        for (int32_t offset = 16; offset > 0; offset >>= 1)
        {
            maxValue = fmaxf(maxValue, __shfl_xor_sync(0xFFFFFFFFU, maxValue, offset));
        }
        float sum = 0.0F;
        for (int32_t k = lane; k < candidates; k += 32)
        {
            sum += expf(logits[k] - maxValue);
        }
        for (int32_t offset = 16; offset > 0; offset >>= 1)
        {
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset);
        }
        float const logSumExp = maxValue + logf(sum);
        for (int32_t k = lane; k < candidates; k += 32)
        {
            edgeLogProbs[static_cast<int64_t>(row) * candidates + k] = logits[k] - logSumExp;
        }
    }
}

//! Larger value wins; equal values: the lower index wins.
__device__ __forceinline__ bool betterEntry(float value, int32_t index, float bestValue, int32_t bestIndex)
{
    return value > bestValue || (value == bestValue && index < bestIndex);
}

//! Block-wide arg-max for a 64-thread block (two warps); every thread receives the result.
__device__ void blockArgMax64(float value, int32_t index, float* sharedValues, int32_t* sharedIndices, float& bestValue,
    int32_t& bestIndex)
{
    for (int32_t offset = 16; offset > 0; offset >>= 1)
    {
        float const otherValue = __shfl_down_sync(0xFFFFFFFFU, value, offset);
        int32_t const otherIndex = __shfl_down_sync(0xFFFFFFFFU, index, offset);
        if (betterEntry(otherValue, otherIndex, value, index))
        {
            value = otherValue;
            index = otherIndex;
        }
    }
    int32_t const warp = static_cast<int32_t>(threadIdx.x / 32);
    if (threadIdx.x % 32 == 0)
    {
        sharedValues[warp] = value;
        sharedIndices[warp] = index;
    }
    __syncthreads();
    bestValue = sharedValues[0];
    bestIndex = sharedIndices[0];
    if (betterEntry(sharedValues[1], sharedIndices[1], bestValue, bestIndex))
    {
        bestValue = sharedValues[1];
        bestIndex = sharedIndices[1];
    }
    __syncthreads();
}

struct BuildState
{
    int32_t token[kUBTreeMaxVerifySize];
    int32_t parent[kUBTreeMaxVerifySize];
    int32_t depth[kUBTreeMaxVerifySize];
    int32_t candidate[kUBTreeMaxVerifySize];
    float score[kUBTreeMaxVerifySize];
    float rowPriority[kUBTreeMaxVerifySize];
    int32_t rowCandidate[kUBTreeMaxVerifySize];
    unsigned long long used[kUBTreeMaxVerifySize];
    float reduceValues[2];
    int32_t reduceIndices[2];
    int32_t count;
    int32_t selectedParent;
};

//! Best remaining child of @p node: highest score + edge among the candidates not yet used under it.
__device__ void computeRow(BuildState& state, int32_t node, float const* __restrict__ edgeBatch, int32_t depths,
    int32_t candidates)
{
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    float value = -INFINITY;
    int32_t index = INT_MAX;
    int32_t const depth = state.depth[node];
    if (depth < depths && tid < candidates)
    {
        index = tid;
        if (((state.used[node] >> tid) & 1ULL) == 0ULL)
        {
            value = state.score[node]
                + edgeBatch[(static_cast<int64_t>(depth) * candidates + state.candidate[node]) * candidates + tid];
        }
    }
    float bestValue;
    int32_t bestIndex;
    blockArgMax64(value, index, state.reduceValues, state.reduceIndices, bestValue, bestIndex);
    if (tid == 0)
    {
        state.rowPriority[node] = bestValue;
        state.rowCandidate[node] = bestIndex;
    }
    __syncthreads();
}

__global__ void ubtreeBuildKernel(int32_t const* __restrict__ candidateIds, float const* __restrict__ edgeLogProbs,
    int32_t const* __restrict__ rootTokenIds, int32_t const* __restrict__ baseLengths,
    int32_t* __restrict__ nodeTokenIds, int32_t* __restrict__ nodeDepths, int32_t* __restrict__ parentIds,
    float* __restrict__ nodeScores, int32_t* __restrict__ validCounts, int32_t* __restrict__ verifyTokenIds,
    int32_t* __restrict__ verifyPositionIds, int32_t* __restrict__ packedAncestorMask,
    int8_t* __restrict__ ancestorMask, int32_t* __restrict__ contextLengths, int64_t* __restrict__ selectTokenIndices,
    int32_t depths, int32_t candidates, int32_t verifySize)
{
    int32_t const batchIdx = static_cast<int32_t>(blockIdx.x);
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const packedMaskLen = (verifySize + kMaskBitsPerWord - 1) / kMaskBitsPerWord;
    int32_t const treeOffset = batchIdx * verifySize;
    int32_t const packedMaskOffset = batchIdx * verifySize * packedMaskLen;
    int32_t const ancestorMaskOffset = batchIdx * verifySize * verifySize;
    float const* const edgeBatch = edgeLogProbs + static_cast<int64_t>(batchIdx) * depths * candidates * candidates;
    int32_t const* const candidateBatch = candidateIds + static_cast<int64_t>(batchIdx) * depths * candidates;

    __shared__ BuildState state;
    for (int32_t i = tid; i < kUBTreeMaxVerifySize; i += kBuildBlockSize)
    {
        state.token[i] = 0;
        state.parent[i] = kPaddingParent;
        state.depth[i] = 0;
        state.candidate[i] = 0;
        state.score[i] = -INFINITY;
        state.rowPriority[i] = -INFINITY;
        state.rowCandidate[i] = 0;
        state.used[i] = 0ULL;
    }
    __syncthreads();
    if (tid == 0)
    {
        state.token[0] = rootTokenIds[batchIdx];
        state.parent[0] = kRootParent;
        state.score[0] = 0.0F;
        state.count = 1;
    }
    __syncthreads();
    computeRow(state, 0, edgeBatch, depths, candidates);

    for (int32_t node = 1; node < verifySize; ++node)
    {
        float value = -INFINITY;
        int32_t index = INT_MAX;
        if (tid < state.count)
        {
            value = state.rowPriority[tid];
            index = tid;
        }
        float bestValue;
        int32_t bestIndex;
        blockArgMax64(value, index, state.reduceValues, state.reduceIndices, bestValue, bestIndex);
        if (!(bestValue > -INFINITY))
        {
            break;
        }
        if (tid == 0)
        {
            int32_t const parent = bestIndex;
            int32_t const candidate = state.rowCandidate[parent];
            int32_t const parentDepth = state.depth[parent];
            float const edge = edgeBatch[(static_cast<int64_t>(parentDepth) * candidates + state.candidate[parent])
                    * candidates
                + candidate];
            state.token[node] = candidateBatch[static_cast<int64_t>(parentDepth) * candidates + candidate];
            state.parent[node] = parent;
            state.depth[node] = parentDepth + 1;
            state.score[node] = state.score[parent] + edge;
            state.candidate[node] = candidate;
            state.used[parent] |= (1ULL << candidate);
            state.count = node + 1;
            state.selectedParent = parent;
        }
        __syncthreads();
        computeRow(state, state.selectedParent, edgeBatch, depths, candidates);
        computeRow(state, node, edgeBatch, depths, candidates);
    }
    __syncthreads();

    int32_t const validCount = state.count;
    int32_t const baseLength = baseLengths[batchIdx];
    for (int32_t nodeIdx = tid; nodeIdx < verifySize; nodeIdx += kBuildBlockSize)
    {
        bool const valid = nodeIdx < validCount;
        nodeTokenIds[treeOffset + nodeIdx] = valid ? state.token[nodeIdx] : 0;
        nodeDepths[treeOffset + nodeIdx] = valid ? state.depth[nodeIdx] : 0;
        parentIds[treeOffset + nodeIdx] = valid ? state.parent[nodeIdx] : kPaddingParent;
        nodeScores[treeOffset + nodeIdx] = valid ? state.score[nodeIdx] : -INFINITY;
        verifyTokenIds[treeOffset + nodeIdx] = valid ? state.token[nodeIdx] : 0;
        verifyPositionIds[treeOffset + nodeIdx] = valid ? baseLength + state.depth[nodeIdx] : 0;
        selectTokenIndices[treeOffset + nodeIdx] = treeOffset + nodeIdx;
    }
    for (int32_t maskIdx = tid; maskIdx < verifySize * packedMaskLen; maskIdx += kBuildBlockSize)
    {
        packedAncestorMask[packedMaskOffset + maskIdx] = 0;
    }
    for (int32_t maskIdx = tid; maskIdx < verifySize * verifySize; maskIdx += kBuildBlockSize)
    {
        ancestorMask[ancestorMaskOffset + maskIdx] = 0;
    }
    if (tid == 0)
    {
        validCounts[batchIdx] = validCount;
        contextLengths[batchIdx] = baseLength + verifySize;
    }
    __syncthreads();
    for (int32_t nodeIdx = tid; nodeIdx < validCount; nodeIdx += kBuildBlockSize)
    {
        int32_t ancestorIdx = nodeIdx;
        while (ancestorIdx >= 0)
        {
            int32_t const wordIdx = ancestorIdx / kMaskBitsPerWord;
            int32_t const bitIdx = ancestorIdx % kMaskBitsPerWord;
            packedAncestorMask[packedMaskOffset + nodeIdx * packedMaskLen + wordIdx]
                |= static_cast<int32_t>(1U << bitIdx);
            ancestorMask[ancestorMaskOffset + nodeIdx * verifySize + ancestorIdx] = 1;
            ancestorIdx = state.parent[ancestorIdx];
        }
    }
}

void validateTensor(rt::Tensor const& tensor, char const* name, trt_edgellm::DataType type)
{
    check::check(tensor.getDeviceType() == rt::DeviceType::kGPU && tensor.rawPointer() != nullptr,
        std::string(name) + " must be a GPU tensor.");
    check::check(tensor.getDataType() == type, std::string(name) + " has the wrong data type.");
}

} // namespace

void launchUBTreeEdgeScores(rt::Tensor const& candidateIds, rt::Tensor const& unaryLogits,
    rt::Tensor const& projectedHidden, rt::Tensor const& anchorTokenIds, rt::Tensor const& predecessorCodebook,
    rt::Tensor const& successorCodebook, rt::Tensor const& depthAlpha, rt::Tensor const& depthLambda,
    rt::Tensor& edgeLogProbs, cudaStream_t stream)
{
    validateTensor(candidateIds, "candidateIds", trt_edgellm::DataType::kINT32);
    validateTensor(unaryLogits, "unaryLogits", trt_edgellm::DataType::kFLOAT);
    validateTensor(projectedHidden, "projectedHidden", trt_edgellm::DataType::kHALF);
    validateTensor(anchorTokenIds, "anchorTokenIds", trt_edgellm::DataType::kINT32);
    validateTensor(predecessorCodebook, "predecessorCodebook", trt_edgellm::DataType::kHALF);
    validateTensor(successorCodebook, "successorCodebook", trt_edgellm::DataType::kHALF);
    validateTensor(depthAlpha, "depthAlpha", trt_edgellm::DataType::kFLOAT);
    validateTensor(depthLambda, "depthLambda", trt_edgellm::DataType::kFLOAT);
    validateTensor(edgeLogProbs, "edgeLogProbs", trt_edgellm::DataType::kFLOAT);

    rt::Coords const candidateShape = candidateIds.getShape();
    check::check(candidateShape.getNumDims() == 3, "UBTree candidateIds must be [batch, depths, K].");
    int64_t const batchSize = candidateShape[0];
    int64_t const depths = candidateShape[1];
    int64_t const candidates = candidateShape[2];
    rt::Coords const projectedShape = projectedHidden.getShape();
    rt::Coords const codebookShape = predecessorCodebook.getShape();
    check::check(projectedShape.getNumDims() == 3 && codebookShape.getNumDims() == 2,
        "UBTree projectedHidden must be [batch, depths, rank] and the codebooks [vocab, rank].");
    int64_t const rank = projectedShape[2];
    int64_t const vocabSize = codebookShape[0];
    check::check(batchSize > 0 && depths > 0 && candidates >= 2 && candidates <= kUBTreeMaxCandidates && rank > 0
            && rank <= kUBTreeMaxRank && rank % 32 == 0,
        "UBTree edge scores: K must be in [2, 64], rank a multiple of 32 up to 256.");
    check::check(unaryLogits.getShape() == candidateShape && projectedShape[0] == batchSize
            && projectedShape[1] == depths && anchorTokenIds.getShape() == rt::Coords{batchSize}
            && codebookShape[1] == rank && successorCodebook.getShape() == codebookShape
            && depthAlpha.getShape() == rt::Coords{depths} && depthLambda.getShape() == rt::Coords{depths}
            && edgeLogProbs.getShape() == rt::Coords{batchSize, depths, candidates, candidates},
        "UBTree edge scores: tensor shapes do not match.");

    int64_t const rows = batchSize * depths * candidates;
    check::check(rows <= INT_MAX, "UBTree edge scores: too many rows.");
    ubtreeEdgeScoresKernel<<<static_cast<unsigned int>(rows), kEdgeBlockSize, 0, stream>>>(
        candidateIds.dataPointer<int32_t>(), unaryLogits.dataPointer<float>(), projectedHidden.dataPointer<half>(),
        anchorTokenIds.dataPointer<int32_t>(), predecessorCodebook.dataPointer<half>(),
        successorCodebook.dataPointer<half>(), depthAlpha.dataPointer<float>(), depthLambda.dataPointer<float>(),
        edgeLogProbs.dataPointer<float>(), static_cast<int32_t>(depths), static_cast<int32_t>(candidates),
        static_cast<int32_t>(rank), static_cast<int32_t>(vocabSize));
    CUDA_CHECK(cudaGetLastError());
}

void ubtreeBuild(rt::Tensor const& candidateIds, rt::Tensor const& edgeLogProbs, rt::Tensor const& rootTokenIds,
    rt::Tensor const& baseLengths, DDTreeBuildOutputs const& outputs, cudaStream_t stream)
{
    validateTensor(candidateIds, "candidateIds", trt_edgellm::DataType::kINT32);
    validateTensor(edgeLogProbs, "edgeLogProbs", trt_edgellm::DataType::kFLOAT);
    validateTensor(rootTokenIds, "rootTokenIds", trt_edgellm::DataType::kINT32);
    validateTensor(baseLengths, "baseLengths", trt_edgellm::DataType::kINT32);
    validateTensor(outputs.nodeTokenIds, "nodeTokenIds", trt_edgellm::DataType::kINT32);
    validateTensor(outputs.nodeDepths, "nodeDepths", trt_edgellm::DataType::kINT32);
    validateTensor(outputs.parentIds, "parentIds", trt_edgellm::DataType::kINT32);
    validateTensor(outputs.nodeScores, "nodeScores", trt_edgellm::DataType::kFLOAT);
    validateTensor(outputs.validCounts, "validCounts", trt_edgellm::DataType::kINT32);
    validateTensor(outputs.verifyTokenIds, "verifyTokenIds", trt_edgellm::DataType::kINT32);
    validateTensor(outputs.verifyPositionIds, "verifyPositionIds", trt_edgellm::DataType::kINT32);
    validateTensor(outputs.packedAncestorMask, "packedAncestorMask", trt_edgellm::DataType::kINT32);
    validateTensor(outputs.ancestorMask, "ancestorMask", trt_edgellm::DataType::kINT8);
    validateTensor(outputs.contextLengths, "contextLengths", trt_edgellm::DataType::kINT32);
    validateTensor(outputs.selectTokenIndices, "selectTokenIndices", trt_edgellm::DataType::kINT64);

    rt::Coords const candidateShape = candidateIds.getShape();
    check::check(candidateShape.getNumDims() == 3, "UBTree candidateIds must be [batch, depths, K].");
    int64_t const batchSize = candidateShape[0];
    int64_t const depths = candidateShape[1];
    int64_t const candidates = candidateShape[2];
    rt::Coords const nodeShape = outputs.nodeTokenIds.getShape();
    check::check(nodeShape.getNumDims() == 2 && nodeShape[0] == batchSize, "UBTree nodeTokenIds must be [batch, V].");
    int64_t const verifySize = nodeShape[1];
    check::check(candidates >= 2 && candidates <= kUBTreeMaxCandidates && depths >= 1 && verifySize >= 2
            && verifySize <= kUBTreeMaxVerifySize,
        "UBTree build: K must be in [2, 64], verify size in [2, 64].");
    check::check(edgeLogProbs.getShape() == rt::Coords{batchSize, depths, candidates, candidates}
            && rootTokenIds.getShape() == rt::Coords{batchSize} && baseLengths.getShape() == rt::Coords{batchSize},
        "UBTree build: tensor shapes do not match.");

    ubtreeBuildKernel<<<static_cast<unsigned int>(batchSize), kBuildBlockSize, 0, stream>>>(
        candidateIds.dataPointer<int32_t>(), edgeLogProbs.dataPointer<float>(), rootTokenIds.dataPointer<int32_t>(),
        baseLengths.dataPointer<int32_t>(), outputs.nodeTokenIds.dataPointer<int32_t>(),
        outputs.nodeDepths.dataPointer<int32_t>(), outputs.parentIds.dataPointer<int32_t>(),
        outputs.nodeScores.dataPointer<float>(), outputs.validCounts.dataPointer<int32_t>(),
        outputs.verifyTokenIds.dataPointer<int32_t>(), outputs.verifyPositionIds.dataPointer<int32_t>(),
        outputs.packedAncestorMask.dataPointer<int32_t>(), outputs.ancestorMask.dataPointer<int8_t>(),
        outputs.contextLengths.dataPointer<int32_t>(), outputs.selectTokenIndices.dataPointer<int64_t>(),
        static_cast<int32_t>(depths), static_cast<int32_t>(candidates), static_cast<int32_t>(verifySize));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace kernel
} // namespace trt_edgellm
