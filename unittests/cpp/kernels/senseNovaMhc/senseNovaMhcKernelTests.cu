/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// SenseNova-Loop two-stream mHC (router + norm, merge) against a float64 CPU reference: one to 33 tokens, hidden 4096 and 2304, single-stream input (first layer
// of a pass), two-stream input, stream-mean output (last layer of a pass). The Sinkhorn normalisation runs the checkpoint's 20 iterations.
#include "common/cudaUtils.h"
#include "kernels/senseNovaMhc/senseNovaMhcKernels.h"
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <gtest/gtest.h>
#include <random>
#include <vector>

using namespace trt_edgellm::kernel;

namespace
{
template <typename T>
T* upload(std::vector<T> const& v)
{
    T* d = nullptr;
    EXPECT_EQ(cudaMalloc(&d, v.size() * sizeof(T)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
    return d;
}

template <typename T>
std::vector<T> download(T const* d, size_t n)
{
    std::vector<T> v(n);
    EXPECT_EQ(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    return v;
}

void sinkhorn(double m[4], int iterations)
{
    for (int it = 0; it < iterations; ++it)
    {
        for (int r = 0; r < 2; ++r)
        {
            double const lse = std::log(std::exp(m[2 * r]) + std::exp(m[2 * r + 1]));
            m[2 * r] -= lse;
            m[2 * r + 1] -= lse;
        }
        for (int c = 0; c < 2; ++c)
        {
            double const lse = std::log(std::exp(m[c]) + std::exp(m[2 + c]));
            m[c] -= lse;
            m[2 + c] -= lse;
        }
    }
    for (int k = 0; k < 4; ++k)
    {
        m[k] = std::exp(m[k]);
    }
}

void runCase(int64_t tokens, int32_t hidden, bool single, bool leave, uint32_t seed)
{
    std::mt19937 g(seed);
    std::normal_distribution<float> n(0.F, 1.F);
    int const streams = 2;
    std::vector<float> res(tokens * streams * hidden);
    std::vector<__half> res16(tokens * hidden);
    for (int64_t t = 0; t < tokens; ++t)
    {
        for (int c = 0; c < hidden; ++c)
        {
            float const v = __half2float(__float2half(n(g) * 3.F));
            res16[t * hidden + c] = __float2half(v);
            res[(t * 2) * hidden + c] = v;
            res[(t * 2 + 1) * hidden + c] = single ? v : n(g) * 3.F;
        }
    }
    std::vector<float> rw(8 * 2 * hidden), rb(8), nw(hidden);
    for (auto& v : rw)
    {
        v = n(g) * 0.02F;
    }
    for (auto& v : rb)
    {
        v = n(g) * 0.5F;
    }
    for (auto& v : nw)
    {
        v = 1.F + n(g) * 0.1F;
    }
    std::vector<__half> branch(tokens * hidden);
    for (auto& v : branch)
    {
        v = __float2half(n(g));
    }
    float const preScale = 1.F, eps = 1e-6F;
    int const iterations = 20;

    void* dres = single ? static_cast<void*>(upload(res16)) : static_cast<void*>(upload(res));
    float* drw = upload(rw);
    float* drb = upload(rb);
    float* dnw = upload(nw);
    __half* dnormed = nullptr;
    float *dpost = nullptr, *dmix = nullptr;
    ASSERT_EQ(cudaMalloc(&dnormed, tokens * hidden * sizeof(__half)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dpost, tokens * 2 * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dmix, tokens * 4 * 4), cudaSuccess);
    launchSenseNovaMhcRoute(dres, single, drw, drb, dnw, dnormed, dpost, dmix, tokens, hidden, iterations, preScale, eps, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto normed = download(dnormed, tokens * hidden);
    auto post = download(dpost, tokens * 2);
    auto mix = download(dmix, tokens * 4);

    __half* dbranch = upload(branch);
    void* dout = nullptr;
    size_t const outBytes = leave ? tokens * hidden * sizeof(__half) : tokens * 2 * hidden * sizeof(float);
    ASSERT_EQ(cudaMalloc(&dout, outBytes), cudaSuccess);
    launchSenseNovaMhcMerge(dres, single, dbranch, dpost, dmix, dout, leave, tokens, hidden, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    double worstNormed = 0, worstPost = 0, worstMix = 0, worstOut = 0, scaleOut = 1e-9;
    for (int64_t t = 0; t < tokens; ++t)
    {
        double sumsq = 0;
        for (int s = 0; s < 2; ++s)
        {
            for (int c = 0; c < hidden; ++c)
            {
                double const x = res[(t * 2 + s) * hidden + c];
                sumsq += x * x;
            }
        }
        double const rinv = 1.0 / std::sqrt(sumsq / (2.0 * hidden) + 1e-6);
        double logits[8];
        for (int j = 0; j < 8; ++j)
        {
            double a = 0;
            for (int s = 0; s < 2; ++s)
            {
                for (int c = 0; c < hidden; ++c)
                {
                    a += static_cast<double>(rw[static_cast<int64_t>(j) * 2 * hidden + s * hidden + c]) * res[(t * 2 + s) * hidden + c];
                }
            }
            logits[j] = a * rinv + rb[j];
        }
        double pre[2] = {1.0 / (1.0 + std::exp(-logits[0])), 1.0 / (1.0 + std::exp(-logits[1]))};
        double pst[2] = {2.0 / (1.0 + std::exp(-logits[2])), 2.0 / (1.0 + std::exp(-logits[3]))};
        double mx[4] = {logits[4], logits[5], logits[6], logits[7]};
        sinkhorn(mx, iterations);
        std::vector<double> br(hidden);
        double bsq = 0;
        for (int c = 0; c < hidden; ++c)
        {
            br[c] = pre[0] * res[(t * 2) * hidden + c] + pre[1] * res[(t * 2 + 1) * hidden + c];
            bsq += br[c] * br[c];
        }
        double const binv = 1.0 / std::sqrt(bsq / hidden + 1e-6);
        for (int c = 0; c < hidden; ++c)
        {
            double const ref = br[c] * binv * nw[c];
            worstNormed = std::max(worstNormed, std::abs(ref - __half2float(normed[t * hidden + c])) / (std::abs(ref) + 0.05));
        }
        for (int k = 0; k < 2; ++k)
        {
            worstPost = std::max(worstPost, std::abs(pst[k] - post[t * 2 + k]));
        }
        for (int k = 0; k < 4; ++k)
        {
            worstMix = std::max(worstMix, std::abs(mx[k] - mix[t * 4 + k]));
        }
        // merge against the device's own post/mix (the router is checked above)
        for (int c = 0; c < hidden; ++c)
        {
            double const r0 = res[(t * 2) * hidden + c], r1 = res[(t * 2 + 1) * hidden + c], b = __half2float(branch[t * hidden + c]);
            double const o0 = mix[t * 4] * r0 + mix[t * 4 + 1] * r1 + post[t * 2] * b;
            double const o1 = mix[t * 4 + 2] * r0 + mix[t * 4 + 3] * r1 + post[t * 2 + 1] * b;
            if (leave)
            {
                auto const out = download(static_cast<__half const*>(dout), tokens * hidden);
                double const ref = 0.5 * (o0 + o1);
                worstOut = std::max(worstOut, std::abs(ref - __half2float(out[t * hidden + c])));
                scaleOut = std::max(scaleOut, std::abs(ref));
            }
            else
            {
                static std::vector<float> out;
                if (c == 0 && t == 0)
                {
                    out = download(static_cast<float const*>(dout), tokens * 2 * hidden);
                }
                worstOut = std::max({worstOut, std::abs(o0 - out[(t * 2) * hidden + c]), std::abs(o1 - out[(t * 2 + 1) * hidden + c])});
                scaleOut = std::max(scaleOut, std::abs(o0));
            }
        }
    }
    EXPECT_LT(worstNormed, 2e-3) << tokens << " tokens, hidden " << hidden << " single " << single << " leave " << leave;
    EXPECT_LT(worstPost, 1e-5);
    EXPECT_LT(worstMix, 1e-5);
    EXPECT_LT(worstOut / scaleOut, leave ? 2e-3 : 1e-6);
    for (void* p : {dres, static_cast<void*>(drw), static_cast<void*>(drb), static_cast<void*>(dnw), static_cast<void*>(dnormed), static_cast<void*>(dpost),
             static_cast<void*>(dmix), static_cast<void*>(dbranch), dout})
    {
        cudaFree(p);
    }
}
} // namespace

TEST(SenseNovaMhc, RouteAndMergeMatchCpuReference)
{
    for (int64_t tokens : {1, 2, 5, 8, 33})
    {
        for (int32_t hidden : {4096, 2304})
        {
            runCase(tokens, hidden, false, false, 1 + tokens);
            runCase(tokens, hidden, true, false, 100 + tokens);
            runCase(tokens, hidden, false, true, 200 + tokens);
        }
    }
}
