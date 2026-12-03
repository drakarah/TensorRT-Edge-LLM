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
#include "kernels/speculative/ubtreeKernels.h"
#include "testUtils.h"

#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using namespace trt_edgellm;
using namespace trt_edgellm::kernel;
using namespace nvinfer1;

namespace
{

std::vector<half> toHalf(std::vector<float> const& values)
{
    std::vector<half> result(values.size());
    for (size_t i = 0; i < values.size(); ++i)
    {
        result[i] = __float2half(values[i]);
    }
    return result;
}

std::vector<float> fromHalf(std::vector<half> const& values)
{
    std::vector<float> result(values.size());
    for (size_t i = 0; i < values.size(); ++i)
    {
        result[i] = __half2float(values[i]);
    }
    return result;
}

struct RefTree
{
    std::vector<int32_t> token;
    std::vector<int32_t> parent;
    std::vector<int32_t> depth;
    std::vector<float> score;
};

//! Host best-first tree over the lattice of one batch element (reference implementation of the UBTree builder).
RefTree referenceTree(int32_t root, std::vector<int32_t> const& candidates, std::vector<float> const& edge,
    int32_t verifySize, int32_t depths, int32_t k)
{
    RefTree tree;
    tree.token = {root};
    tree.parent = {-1};
    tree.depth = {0};
    tree.score = {0.0F};
    std::vector<int32_t> candidateOf{0};
    std::vector<uint64_t> used{0};
    for (int32_t node = 1; node < verifySize; ++node)
    {
        float best = -INFINITY;
        int32_t bestParent = -1;
        int32_t bestCandidate = -1;
        for (int32_t n = 0; n < static_cast<int32_t>(tree.token.size()); ++n)
        {
            int32_t const d = tree.depth[n];
            if (d >= depths)
            {
                continue;
            }
            for (int32_t c = 0; c < k; ++c)
            {
                if ((used[n] >> c) & 1ULL)
                {
                    continue;
                }
                float const priority = tree.score[n] + edge[(static_cast<size_t>(d) * k + candidateOf[n]) * k + c];
                if (priority > best)
                {
                    best = priority;
                    bestParent = n;
                    bestCandidate = c;
                }
            }
        }
        if (bestParent < 0)
        {
            break;
        }
        int32_t const d = tree.depth[bestParent];
        float const e = edge[(static_cast<size_t>(d) * k + candidateOf[bestParent]) * k + bestCandidate];
        tree.token.push_back(candidates[static_cast<size_t>(d) * k + bestCandidate]);
        tree.parent.push_back(bestParent);
        tree.depth.push_back(d + 1);
        tree.score.push_back(tree.score[bestParent] + e);
        candidateOf.push_back(bestCandidate);
        used[bestParent] |= (1ULL << bestCandidate);
        used.push_back(0);
    }
    return tree;
}

std::vector<float> randomLogSoftmaxEdges(int32_t batch, int32_t depths, int32_t k, uint32_t seed, float scale)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, scale);
    std::vector<float> edges(static_cast<size_t>(batch) * depths * k * k);
    for (size_t row = 0; row < edges.size() / k; ++row)
    {
        std::vector<double> logits(k);
        double maxValue = -1e30;
        for (int32_t i = 0; i < k; ++i)
        {
            logits[i] = normal(rng);
            maxValue = std::max(maxValue, logits[i]);
        }
        double sum = 0.0;
        for (int32_t i = 0; i < k; ++i)
        {
            sum += std::exp(logits[i] - maxValue);
        }
        for (int32_t i = 0; i < k; ++i)
        {
            edges[row * k + i] = static_cast<float>(logits[i] - maxValue - std::log(sum));
        }
    }
    return edges;
}

struct BuildOutputs
{
    rt::Tensor tokens;
    rt::Tensor depths;
    rt::Tensor parents;
    rt::Tensor scores;
    rt::Tensor validCounts;
    rt::Tensor verifyTokens;
    rt::Tensor verifyPositions;
    rt::Tensor packedMask;
    rt::Tensor mask;
    rt::Tensor contextLengths;
    rt::Tensor selectIndices;

    BuildOutputs(int32_t batch, int32_t verifySize)
        : tokens({batch, verifySize}, rt::DeviceType::kGPU, DataType::kINT32)
        , depths({batch, verifySize}, rt::DeviceType::kGPU, DataType::kINT32)
        , parents({batch, verifySize}, rt::DeviceType::kGPU, DataType::kINT32)
        , scores({batch, verifySize}, rt::DeviceType::kGPU, DataType::kFLOAT)
        , validCounts({batch}, rt::DeviceType::kGPU, DataType::kINT32)
        , verifyTokens({batch, verifySize}, rt::DeviceType::kGPU, DataType::kINT32)
        , verifyPositions({batch, verifySize}, rt::DeviceType::kGPU, DataType::kINT32)
        , packedMask({batch, verifySize, (verifySize + 31) / 32}, rt::DeviceType::kGPU, DataType::kINT32)
        , mask({batch, verifySize, verifySize}, rt::DeviceType::kGPU, DataType::kINT8)
        , contextLengths({batch}, rt::DeviceType::kGPU, DataType::kINT32)
        , selectIndices({batch, verifySize}, rt::DeviceType::kGPU, DataType::kINT64)
    {
    }

    DDTreeBuildOutputs refs()
    {
        return {tokens, depths, parents, scores, validCounts, verifyTokens, verifyPositions, packedMask, mask,
            contextLengths, selectIndices};
    }
};

void runBuildAgainstReference(int32_t batch, int32_t depths, int32_t k, int32_t verifySize, uint32_t seed, float scale)
{
    std::mt19937 rng(seed + 7);
    std::vector<int32_t> candidates(static_cast<size_t>(batch) * depths * k);
    for (auto& value : candidates)
    {
        value = static_cast<int32_t>(rng() % 1000);
    }
    std::vector<float> const edges = randomLogSoftmaxEdges(batch, depths, k, seed, scale);
    std::vector<int32_t> roots(batch);
    std::vector<int32_t> bases(batch);
    for (int32_t b = 0; b < batch; ++b)
    {
        roots[b] = 5000 + b;
        bases[b] = 100 * (b + 1);
    }
    rt::Tensor candidateIds({batch, depths, k}, rt::DeviceType::kGPU, DataType::kINT32);
    rt::Tensor edgeTensor({batch, depths, k, k}, rt::DeviceType::kGPU, DataType::kFLOAT);
    rt::Tensor rootTensor({batch}, rt::DeviceType::kGPU, DataType::kINT32);
    rt::Tensor baseTensor({batch}, rt::DeviceType::kGPU, DataType::kINT32);
    copyHostToDevice<int32_t>(candidateIds, candidates);
    copyHostToDevice<float>(edgeTensor, edges);
    copyHostToDevice<int32_t>(rootTensor, roots);
    copyHostToDevice<int32_t>(baseTensor, bases);
    BuildOutputs out(batch, verifySize);
    auto refs = out.refs();
    ubtreeBuild(candidateIds, edgeTensor, rootTensor, baseTensor, refs, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto const tokens = copyDeviceToHost<int32_t>(out.tokens);
    auto const parents = copyDeviceToHost<int32_t>(out.parents);
    auto const nodeDepths = copyDeviceToHost<int32_t>(out.depths);
    auto const scores = copyDeviceToHost<float>(out.scores);
    auto const valid = copyDeviceToHost<int32_t>(out.validCounts);
    auto const positions = copyDeviceToHost<int32_t>(out.verifyPositions);
    auto const mask = copyDeviceToHost<int8_t>(out.mask);
    auto const packed = copyDeviceToHost<int32_t>(out.packedMask);
    auto const context = copyDeviceToHost<int32_t>(out.contextLengths);
    int32_t const words = (verifySize + 31) / 32;
    for (int32_t b = 0; b < batch; ++b)
    {
        std::vector<int32_t> candidateBatch(candidates.begin() + static_cast<size_t>(b) * depths * k,
            candidates.begin() + static_cast<size_t>(b + 1) * depths * k);
        std::vector<float> edgeBatch(edges.begin() + static_cast<size_t>(b) * depths * k * k,
            edges.begin() + static_cast<size_t>(b + 1) * depths * k * k);
        RefTree const ref = referenceTree(roots[b], candidateBatch, edgeBatch, verifySize, depths, k);
        ASSERT_EQ(valid[b], static_cast<int32_t>(ref.token.size()));
        EXPECT_EQ(context[b], bases[b] + verifySize);
        for (int32_t n = 0; n < verifySize; ++n)
        {
            size_t const idx = static_cast<size_t>(b) * verifySize + n;
            if (n < valid[b])
            {
                EXPECT_EQ(tokens[idx], ref.token[n]) << "batch " << b << " node " << n;
                EXPECT_EQ(parents[idx], ref.parent[n]) << "batch " << b << " node " << n;
                EXPECT_EQ(nodeDepths[idx], ref.depth[n]);
                EXPECT_FLOAT_EQ(scores[idx], ref.score[n]);
                EXPECT_EQ(positions[idx], bases[b] + ref.depth[n]);
                if (n > 0)
                {
                    // Prefix closed and parents are emitted before their children.
                    EXPECT_LT(ref.parent[n], n);
                }
                // The ancestor mask holds exactly the root path.
                std::vector<bool> ancestors(verifySize, false);
                for (int32_t a = n; a >= 0; a = ref.parent[a])
                {
                    ancestors[a] = true;
                }
                for (int32_t a = 0; a < verifySize; ++a)
                {
                    EXPECT_EQ(mask[(static_cast<size_t>(b) * verifySize + n) * verifySize + a] != 0, ancestors[a]);
                    bool const bit = (packed[(static_cast<size_t>(b) * verifySize + n) * words + a / 32] >> (a % 32)) & 1;
                    EXPECT_EQ(bit, ancestors[a]);
                }
            }
            else
            {
                EXPECT_EQ(parents[idx], -1);
            }
        }
    }
}

} // namespace

TEST(UBTreeKernels, EdgeScoresMatchHostReference)
{
    constexpr int32_t batch{2};
    constexpr int32_t depths{5};
    constexpr int32_t k{16};
    constexpr int32_t rank{64};
    constexpr int32_t vocab{97};
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<int32_t> ids(batch * depths * k);
    for (auto& v : ids)
    {
        v = static_cast<int32_t>(rng() % vocab);
    }
    std::vector<float> unary(ids.size());
    for (auto& v : unary)
    {
        v = 8.0F + 2.0F * normal(rng);
    }
    std::vector<float> projected(batch * depths * rank);
    for (auto& v : projected)
    {
        v = 0.5F * normal(rng);
    }
    std::vector<float> pred(vocab * rank);
    std::vector<float> succ(vocab * rank);
    for (auto& v : pred)
    {
        v = 0.3F * normal(rng);
    }
    for (auto& v : succ)
    {
        v = 0.3F * normal(rng);
    }
    std::vector<int32_t> anchors{3, 41};
    std::vector<float> alpha(depths);
    std::vector<float> lambda(depths);
    for (int32_t t = 0; t < depths; ++t)
    {
        alpha[t] = 0.9F - 0.03F * t;
        lambda[t] = 1.2F + 0.05F * t;
    }
    rt::Tensor idTensor({batch, depths, k}, rt::DeviceType::kGPU, DataType::kINT32);
    rt::Tensor unaryTensor({batch, depths, k}, rt::DeviceType::kGPU, DataType::kFLOAT);
    rt::Tensor projectedTensor({batch, depths, rank}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor anchorTensor({batch}, rt::DeviceType::kGPU, DataType::kINT32);
    rt::Tensor predTensor({vocab, rank}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor succTensor({vocab, rank}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor alphaTensor({depths}, rt::DeviceType::kGPU, DataType::kFLOAT);
    rt::Tensor lambdaTensor({depths}, rt::DeviceType::kGPU, DataType::kFLOAT);
    rt::Tensor edgeTensor({batch, depths, k, k}, rt::DeviceType::kGPU, DataType::kFLOAT);
    copyHostToDevice<int32_t>(idTensor, ids);
    copyHostToDevice<float>(unaryTensor, unary);
    auto const projectedHalf = toHalf(projected);
    auto const predHalf = toHalf(pred);
    auto const succHalf = toHalf(succ);
    copyHostToDevice<half>(projectedTensor, projectedHalf);
    copyHostToDevice<int32_t>(anchorTensor, anchors);
    copyHostToDevice<half>(predTensor, predHalf);
    copyHostToDevice<half>(succTensor, succHalf);
    copyHostToDevice<float>(alphaTensor, alpha);
    copyHostToDevice<float>(lambdaTensor, lambda);
    launchUBTreeEdgeScores(idTensor, unaryTensor, projectedTensor, anchorTensor, predTensor, succTensor, alphaTensor,
        lambdaTensor, edgeTensor, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto const edges = copyDeviceToHost<float>(edgeTensor);

    auto const projectedF = fromHalf(projectedHalf);
    auto const predF = fromHalf(predHalf);
    auto const succF = fromHalf(succHalf);
    for (int32_t b = 0; b < batch; ++b)
    {
        for (int32_t t = 0; t < depths; ++t)
        {
            for (int32_t p = 0; p < k; ++p)
            {
                int32_t const predecessor = t == 0 ? anchors[b] : ids[(b * depths + t - 1) * k + p];
                std::vector<double> logits(k);
                double maxValue = -1e30;
                for (int32_t j = 0; j < k; ++j)
                {
                    int32_t const candidate = ids[(b * depths + t) * k + j];
                    double dot = 0.0;
                    for (int32_t r = 0; r < rank; ++r)
                    {
                        dot += static_cast<double>(predF[predecessor * rank + r])
                            * projectedF[(b * depths + t) * rank + r] * succF[candidate * rank + r];
                    }
                    logits[j] = alpha[t] * unary[(b * depths + t) * k + j] + lambda[t] * dot;
                    maxValue = std::max(maxValue, logits[j]);
                }
                double sum = 0.0;
                for (int32_t j = 0; j < k; ++j)
                {
                    sum += std::exp(logits[j] - maxValue);
                }
                double rowSum = 0.0;
                for (int32_t j = 0; j < k; ++j)
                {
                    double const expected = logits[j] - maxValue - std::log(sum);
                    float const actual = edges[((static_cast<size_t>(b) * depths + t) * k + p) * k + j];
                    EXPECT_NEAR(actual, expected, 2e-4) << b << " " << t << " " << p << " " << j;
                    rowSum += std::exp(static_cast<double>(actual));
                }
                EXPECT_NEAR(rowSum, 1.0, 1e-4);
            }
        }
    }
}

TEST(UBTreeKernels, BuildMatchesHostBestFirstSmall)
{
    runBuildAgainstReference(/*batch=*/3, /*depths=*/5, /*k=*/8, /*verifySize=*/16, /*seed=*/1, /*scale=*/1.5F);
}

TEST(UBTreeKernels, BuildMatchesHostBestFirstProductionShape)
{
    // The Qwen3.8 UBTree checkpoint: 15 proposal rows, 64 candidates, a 32-node verify tree.
    runBuildAgainstReference(/*batch=*/2, /*depths=*/15, /*k=*/64, /*verifySize=*/32, /*seed=*/2, /*scale=*/3.0F);
}

TEST(UBTreeKernels, BuildHandlesTiesAndTinyDepth)
{
    // Uniform edges: every candidate ties, so the lower parent then the lower candidate index must win; with only two
    // depths the tree runs out of expandable nodes and the unused slots stay padded.
    constexpr int32_t depths{2};
    constexpr int32_t k{4};
    constexpr int32_t verifySize{16};
    std::vector<float> edges(depths * k * k, std::log(0.25F));
    std::vector<int32_t> candidates(depths * k);
    for (size_t i = 0; i < candidates.size(); ++i)
    {
        candidates[i] = static_cast<int32_t>(10 + i);
    }
    rt::Tensor candidateIds({1, depths, k}, rt::DeviceType::kGPU, DataType::kINT32);
    rt::Tensor edgeTensor({1, depths, k, k}, rt::DeviceType::kGPU, DataType::kFLOAT);
    rt::Tensor rootTensor({1}, rt::DeviceType::kGPU, DataType::kINT32);
    rt::Tensor baseTensor({1}, rt::DeviceType::kGPU, DataType::kINT32);
    copyHostToDevice<int32_t>(candidateIds, candidates);
    copyHostToDevice<float>(edgeTensor, edges);
    copyHostToDevice<int32_t>(rootTensor, {7});
    copyHostToDevice<int32_t>(baseTensor, {0});
    BuildOutputs out(1, verifySize);
    auto refs = out.refs();
    ubtreeBuild(candidateIds, edgeTensor, rootTensor, baseTensor, refs, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    RefTree const ref = referenceTree(7, candidates, edges, verifySize, depths, k);
    auto const valid = copyDeviceToHost<int32_t>(out.validCounts);
    auto const tokens = copyDeviceToHost<int32_t>(out.tokens);
    auto const parents = copyDeviceToHost<int32_t>(out.parents);
    ASSERT_EQ(valid[0], static_cast<int32_t>(ref.token.size()));
    // 1 root + 4 depth-1 children + 16 depth-2 grandchildren fit only up to the 16-node budget.
    EXPECT_EQ(valid[0], 16);
    for (int32_t n = 0; n < valid[0]; ++n)
    {
        EXPECT_EQ(tokens[n], ref.token[n]);
        EXPECT_EQ(parents[n], ref.parent[n]);
    }
}
