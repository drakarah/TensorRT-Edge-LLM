/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// Fork: the fused small-batch Marlin routing kernel against the kernel chain it replaces (count, padded offsets,
// stable slot lists, Marlin indices, padded routing weights), inside a captured graph replayed twice.

#include "common/cudaUtils.h"
#include "kernels/moe/moeAlignSumKernels.h"
#include "common/tensor.h"
#include "kernels/moe/moeMarlinIndicesKernels.h"
#include "kernels/moe/moeTopkSoftmaxKernels.h"
#include <cmath>
#include <random>
#include <gtest/gtest.h>
#include <tuple>
#include <vector>

using namespace trt_edgellm;

namespace
{
template <typename T>
std::vector<T> download(T const* d, size_t n, cudaStream_t s)
{
    std::vector<T> h(n);
    CUDA_CHECK(cudaMemcpyAsync(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return h;
}

template <typename T>
T* alloc(size_t n, int fill)
{
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, fill, n * sizeof(T)));
    return p;
}
} // namespace

class MoeFusedRoutingTest : public ::testing::TestWithParam<std::tuple<int32_t, int32_t, int32_t>>
{
};

TEST(MoeFusedRoutingSupportTest, CoversDecodeAndVerifyShapesOnly)
{
    EXPECT_TRUE(kernel::fusedSmallRoutingSupported(8, 256));
    EXPECT_TRUE(kernel::fusedSmallRoutingSupported(64, 1024));
    EXPECT_FALSE(kernel::fusedSmallRoutingSupported(65, 256));
    EXPECT_FALSE(kernel::fusedSmallRoutingSupported(8, 1025));
    EXPECT_FALSE(kernel::fusedSmallRoutingSupported(0, 256));
}

TEST_P(MoeFusedRoutingTest, MatchesTheKernelChain)
{
    auto const [numTokens, topK, numExperts] = GetParam();
    int32_t constexpr blockSize = 8;
    int32_t const totalSlots = numTokens * topK;
    int32_t const maxPadded = totalSlots + numExperts * blockSize;
    int32_t const maxBlocks = (maxPadded + blockSize - 1) / blockSize;
    ASSERT_TRUE(kernel::fusedSmallRoutingSupported(totalSlots, numExperts));

    std::vector<int32_t> ids(totalSlots);
    std::vector<float> w(totalSlots);
    for (int32_t s = 0; s < totalSlots; ++s)
    {
        // repeated experts across tokens, one invalid id (-1) and one out of range
        ids[s] = s == 5 ? -1 : s == 11 ? numExperts : (s / topK * 3 + (s % topK) * 37) % numExperts;
        w[s] = 0.01F * static_cast<float>(s + 1);
    }
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto* dIds = alloc<int32_t>(totalSlots, 0);
    auto* dW = alloc<float>(totalSlots, 0);
    CUDA_CHECK(cudaMemcpy(dIds, ids.data(), totalSlots * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dW, w.data(), totalSlots * sizeof(float), cudaMemcpyHostToDevice));

    // reference chain
    auto* rCounts = alloc<int32_t>(numExperts, 0);
    auto* rPadded = alloc<int32_t>(numExperts, 0);
    auto* rOffsets = alloc<int32_t>(numExperts, 0);
    auto* rPost = alloc<int32_t>(1, 0);
    auto* rLists = alloc<int32_t>(static_cast<size_t>(numExperts) * totalSlots, 0);
    auto* rSorted = alloc<int32_t>(maxPadded, 0xff);
    auto* rFlat = alloc<float>(maxPadded, 0xff);
    auto* rExpert = alloc<int32_t>(maxBlocks, 0xff);
    kernel::launchCountSlotsPerExpertKernel(dIds, rCounts, numTokens, topK, numExperts, stream);
    kernel::launchComputePaddedOffsetsKernel(rCounts, rPadded, rOffsets, rPost, numExperts, blockSize, stream);
    CUDA_CHECK(cudaMemsetAsync(rCounts, 0, numExperts * sizeof(int32_t), stream));
    kernel::launchBuildStableSlotListsKernel(dIds, rLists, rCounts, numTokens, topK, numExperts, stream);
    kernel::launchBuildMarlinIndicesKernel(rLists, rCounts, rPadded, rOffsets, dW, rSorted, rFlat, rExpert, numTokens,
        topK, numExperts, blockSize, stream);
    CUDA_CHECK(cudaGetLastError());
    auto const post = download(rPost, 1, stream)[0];
    auto const refCounts = download(rCounts, numExperts, stream);
    auto const refPadded = download(rPadded, numExperts, stream);
    auto const refOffsets = download(rOffsets, numExperts, stream);
    auto const refSorted = download(rSorted, post, stream);
    auto const refFlat = download(rFlat, post, stream);
    auto const refExpert = download(rExpert, post / blockSize, stream);

    // fused, captured and replayed
    auto* fCounts = alloc<int32_t>(numExperts, 0xff);
    auto* fPadded = alloc<int32_t>(numExperts, 0xff);
    auto* fOffsets = alloc<int32_t>(numExperts, 0xff);
    auto* fPost = alloc<int32_t>(1, 0xff);
    auto* fSorted = alloc<int32_t>(maxPadded, 0xff);
    auto* fFlat = alloc<float>(maxPadded, 0xff);
    auto* fExpert = alloc<int32_t>(maxBlocks, 0xff);
    auto* fWPadded = alloc<float>(maxPadded, 0xff);
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    kernel::launchFusedSmallRouting(dIds, dW, totalSlots, numExperts, blockSize, maxPadded, fCounts, fPadded, fOffsets,
        fPost, fSorted, fFlat, fExpert, fWPadded, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    for (int32_t replay = 0; replay < 2; ++replay)
    {
        CUDA_CHECK(cudaMemsetAsync(fSorted, 0xff, maxPadded * sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(fWPadded, 0xff, maxPadded * sizeof(float), stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        EXPECT_EQ(download(fPost, 1, stream)[0], post);
        EXPECT_EQ(download(fCounts, numExperts, stream), refCounts);
        EXPECT_EQ(download(fPadded, numExperts, stream), refPadded);
        EXPECT_EQ(download(fOffsets, numExperts, stream), refOffsets);
        EXPECT_EQ(download(fSorted, post, stream), refSorted);
        EXPECT_EQ(download(fFlat, post, stream), refFlat);
        EXPECT_EQ(download(fExpert, post / blockSize, stream), refExpert);
        auto const padded = download(fWPadded, maxPadded, stream);
        for (int32_t i = 0; i < maxPadded; ++i)
        {
            ASSERT_EQ(padded[i], i < totalSlots ? w[i] : 0.0F) << "padded routing weight " << i;
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    for (void* p : {static_cast<void*>(dIds), static_cast<void*>(dW), static_cast<void*>(rCounts),
             static_cast<void*>(rPadded), static_cast<void*>(rOffsets), static_cast<void*>(rPost),
             static_cast<void*>(rLists), static_cast<void*>(rSorted), static_cast<void*>(rFlat),
             static_cast<void*>(rExpert), static_cast<void*>(fCounts), static_cast<void*>(fPadded),
             static_cast<void*>(fOffsets), static_cast<void*>(fPost), static_cast<void*>(fSorted),
             static_cast<void*>(fFlat), static_cast<void*>(fExpert), static_cast<void*>(fWPadded)})
    {
        CUDA_CHECK(cudaFree(p));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

INSTANTIATE_TEST_SUITE_P(DecodeAndVerify, MoeFusedRoutingTest,
    ::testing::Values(std::tuple{1, 8, 256}, std::tuple{2, 8, 256}, std::tuple{4, 8, 256}, std::tuple{8, 8, 256},
        std::tuple{3, 6, 130}, std::tuple{8, 8, 1024}, std::tuple{16, 4, 64}));

class MoeFusedTopkRoutingTest : public ::testing::TestWithParam<std::tuple<int32_t, int32_t, int32_t>>
{
};

TEST_P(MoeFusedTopkRoutingTest, MatchesTopkSoftmaxThenFusedRouting)
{
    // Given random FP32 router logits (plus exact ties in token 0 and a dominant expert),
    // when the top-k softmax runs inside the fused routing kernel,
    // then indices equal moeTopkSoftmax's (lower index wins ties), weights agree to float rounding, and the routing
    // arrays equal those the unfused kernel builds from moeTopkSoftmax's output.
    auto const [numTokens, topK, numExperts] = GetParam();
    int32_t constexpr blockSize = 8;
    int32_t const totalSlots = numTokens * topK;
    int32_t const maxPadded = totalSlots + numExperts * blockSize;
    int32_t const maxBlocks = (maxPadded + blockSize - 1) / blockSize;
    ASSERT_TRUE(kernel::fusedSmallTopkSupported(numTokens, topK, numExperts));
    std::mt19937 rng(numTokens * 131 + topK * 7 + numExperts);
    std::normal_distribution<float> nd(0.F, 2.F);
    std::vector<float> logits(static_cast<size_t>(numTokens) * numExperts);
    for (auto& v : logits) v = nd(rng);
    logits[3] = logits[5] = logits[9] = 7.5F; // ties at the top of token 0
    if (numTokens > 1) logits[numExperts + 1] = 40.F;
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    rt::Tensor dLogits({numTokens, numExperts}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT);
    CUDA_CHECK(cudaMemcpy(dLogits.rawPointer(), logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    rt::Tensor rW({numTokens, topK}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT);
    rt::Tensor rI({numTokens, topK}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
    size_t const wsBytes = kernel::getMoeTopkSoftmaxWorkspaceSize(numTokens, numExperts);
    void* ws = nullptr;
    if (wsBytes > 0) CUDA_CHECK(cudaMalloc(&ws, wsBytes));
    kernel::moeTopkSoftmax(dLogits, rW, rI, topK, ws, wsBytes, stream, true, 0.0F);
    auto const refW = download(static_cast<float const*>(rW.rawPointer()), totalSlots, stream);
    auto const refI = download(static_cast<int32_t const*>(rI.rawPointer()), totalSlots, stream);
    // reference routing arrays: the unfused routing kernel on the reference top-k
    auto* a1 = alloc<int32_t>(numExperts, 0); auto* a2 = alloc<int32_t>(numExperts, 0); auto* a3 = alloc<int32_t>(numExperts, 0);
    auto* a4 = alloc<int32_t>(1, 0); auto* a5 = alloc<int32_t>(maxPadded, 0xff); auto* a6 = alloc<float>(maxPadded, 0xff);
    auto* a7 = alloc<int32_t>(maxBlocks, 0xff); auto* a8 = alloc<float>(maxPadded, 0xff);
    kernel::launchFusedSmallRouting(static_cast<int32_t const*>(rI.rawPointer()), static_cast<float const*>(rW.rawPointer()),
        totalSlots, numExperts, blockSize, maxPadded, a1, a2, a3, a4, a5, a6, a7, a8, stream);
    // fused top-k + routing
    auto* fI = alloc<int32_t>(totalSlots, 0xff); auto* fW = alloc<float>(totalSlots, 0xff);
    auto* b1 = alloc<int32_t>(numExperts, 0xff); auto* b2 = alloc<int32_t>(numExperts, 0xff); auto* b3 = alloc<int32_t>(numExperts, 0xff);
    auto* b4 = alloc<int32_t>(1, 0xff); auto* b5 = alloc<int32_t>(maxPadded, 0xff); auto* b6 = alloc<float>(maxPadded, 0xff);
    auto* b7 = alloc<int32_t>(maxBlocks, 0xff); auto* b8 = alloc<float>(maxPadded, 0xff);
    kernel::launchFusedSmallTopkRouting(static_cast<float const*>(dLogits.rawPointer()), numTokens, topK, numExperts, blockSize,
        maxPadded, fI, fW, b1, b2, b3, b4, b5, b6, b7, b8, stream);
    CUDA_CHECK(cudaGetLastError());
    EXPECT_EQ(download(fI, totalSlots, stream), refI);
    auto const gotW = download(fW, totalSlots, stream);
    for (int32_t i = 0; i < totalSlots; ++i)
    {
        EXPECT_NEAR(gotW[i], refW[i], 2e-6F * std::max(1.F, std::fabs(refW[i]))) << "slot " << i;
    }
    auto const post = download(a4, 1, stream)[0];
    EXPECT_EQ(download(b4, 1, stream)[0], post);
    EXPECT_EQ(download(b1, numExperts, stream), download(a1, numExperts, stream));
    EXPECT_EQ(download(b3, numExperts, stream), download(a3, numExperts, stream));
    EXPECT_EQ(download(b5, post, stream), download(a5, post, stream));
    EXPECT_EQ(download(b7, post / blockSize, stream), download(a7, post / blockSize, stream));
    auto const fl = download(b6, post, stream), rl = download(a6, post, stream);
    for (int32_t i = 0; i < post; ++i) EXPECT_NEAR(fl[i], rl[i], 2e-6F) << "flat weight " << i;
    for (void* p : {static_cast<void*>(a1), static_cast<void*>(a2), static_cast<void*>(a3), static_cast<void*>(a4),
             static_cast<void*>(a5), static_cast<void*>(a6), static_cast<void*>(a7), static_cast<void*>(a8),
             static_cast<void*>(fI), static_cast<void*>(fW), static_cast<void*>(b1), static_cast<void*>(b2),
             static_cast<void*>(b3), static_cast<void*>(b4), static_cast<void*>(b5), static_cast<void*>(b6),
             static_cast<void*>(b7), static_cast<void*>(b8), ws})
    {
        if (p != nullptr) CUDA_CHECK(cudaFree(p));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

INSTANTIATE_TEST_SUITE_P(DecodeAndVerify, MoeFusedTopkRoutingTest,
    ::testing::Values(std::tuple{1, 8, 256}, std::tuple{2, 8, 256}, std::tuple{4, 8, 256}, std::tuple{8, 8, 256},
        std::tuple{3, 4, 128}, std::tuple{8, 8, 1024}, std::tuple{5, 2, 64}));
