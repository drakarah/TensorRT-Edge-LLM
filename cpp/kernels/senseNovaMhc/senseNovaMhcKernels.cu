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
#include "senseNovaMhcKernels.h"

#include <cmath>

namespace trt_edgellm
{
namespace kernel
{
namespace
{
constexpr int32_t kThreads = 512;
constexpr int32_t kRouterOutputs = 8; // 2 pre, 2 post, 4 mix

__device__ inline float blockSum(float v, float* shared)
{
    for (int32_t o = 16; o > 0; o >>= 1)
    {
        v += __shfl_xor_sync(0xffffffffU, v, o);
    }
    int32_t const warp = threadIdx.x >> 5;
    int32_t const lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0)
    {
        shared[warp] = v;
    }
    __syncthreads();
    float t = lane < (kThreads >> 5) ? shared[lane] : 0.F;
    for (int32_t o = 16; o > 0; o >>= 1)
    {
        t += __shfl_xor_sync(0xffffffffU, t, o);
    }
    return t;
}

__device__ inline float streamValue(void const* residual, bool single, int64_t token, int32_t stream, int32_t hidden, int32_t c)
{
    if (single)
    {
        return __half2float(static_cast<__half const*>(residual)[token * hidden + c]);
    }
    return static_cast<float const*>(residual)[(token * 2 + stream) * hidden + c];
}

//! One block per token. Each thread owns up to hidden / 512 * 2 stream elements (kept in registers).
__global__ void routeKernel(void const* residual, bool single, float const* routerWeight, float const* routerBias, float const* normWeight, __half* normed,
    float* post, float* mix, int32_t hidden, int32_t iterations, float preScale, float eps)
{
    __shared__ float shared[kThreads >> 5];
    __shared__ float logitsShared[kRouterOutputs];
    __shared__ float preShared[2];
    int64_t const token = blockIdx.x;
    int32_t const perThread = (hidden + kThreads - 1) / kThreads;
    float x0[kSenseNovaMhcMaxHidden / kThreads];
    float x1[kSenseNovaMhcMaxHidden / kThreads];
    float sumsq = 0.F;
    for (int32_t i = 0; i < perThread; ++i)
    {
        int32_t const c = threadIdx.x + i * kThreads;
        float a = 0.F, b = 0.F;
        if (c < hidden)
        {
            a = streamValue(residual, single, token, 0, hidden, c);
            b = single ? a : streamValue(residual, single, token, 1, hidden, c);
        }
        x0[i] = a;
        x1[i] = b;
        sumsq += a * a + b * b;
    }
    float const rinv = rsqrtf(blockSum(sumsq, shared) / static_cast<float>(2 * hidden) + 1e-6F);
    float logits[kRouterOutputs];
    for (int32_t j = 0; j < kRouterOutputs; ++j)
    {
        float const* w = routerWeight + static_cast<int64_t>(j) * 2 * hidden;
        float acc = 0.F;
        for (int32_t i = 0; i < perThread; ++i)
        {
            int32_t const c = threadIdx.x + i * kThreads;
            if (c < hidden)
            {
                acc += w[c] * x0[i] + w[hidden + c] * x1[i];
            }
        }
        logits[j] = blockSum(acc, shared);
    }
    if (threadIdx.x == 0)
    {
        for (int32_t j = 0; j < kRouterOutputs; ++j)
        {
            logitsShared[j] = logits[j] * rinv + routerBias[j];
        }
        preShared[0] = 1.F / (1.F + expf(-logitsShared[0]));
        preShared[1] = 1.F / (1.F + expf(-logitsShared[1]));
        post[token * 2 + 0] = 2.F / (1.F + expf(-logitsShared[2]));
        post[token * 2 + 1] = 2.F / (1.F + expf(-logitsShared[3]));
        float m[4] = {logitsShared[4], logitsShared[5], logitsShared[6], logitsShared[7]};
        for (int32_t it = 0; it < iterations; ++it)
        {
            for (int32_t r = 0; r < 2; ++r) // rows: subtract logsumexp over the row
            {
                float const a = m[2 * r], b = m[2 * r + 1];
                float const mx = fmaxf(a, b);
                float const lse = mx + logf(expf(a - mx) + expf(b - mx));
                m[2 * r] = a - lse;
                m[2 * r + 1] = b - lse;
            }
            for (int32_t c = 0; c < 2; ++c) // columns
            {
                float const a = m[c], b = m[2 + c];
                float const mx = fmaxf(a, b);
                float const lse = mx + logf(expf(a - mx) + expf(b - mx));
                m[c] = a - lse;
                m[2 + c] = b - lse;
            }
        }
        for (int32_t k = 0; k < 4; ++k)
        {
            mix[token * 4 + k] = expf(m[k]);
        }
    }
    __syncthreads();
    float const p0 = preShared[0] * preScale, p1 = preShared[1] * preScale;
    float branchV[kSenseNovaMhcMaxHidden / kThreads];
    float bsq = 0.F;
    for (int32_t i = 0; i < perThread; ++i)
    {
        float const v = p0 * x0[i] + p1 * x1[i];
        branchV[i] = v;
        bsq += v * v;
    }
    float const binv = rsqrtf(blockSum(bsq, shared) / static_cast<float>(hidden) + eps);
    for (int32_t i = 0; i < perThread; ++i)
    {
        int32_t const c = threadIdx.x + i * kThreads;
        if (c < hidden)
        {
            normed[token * hidden + c] = __float2half(branchV[i] * binv * normWeight[c]);
        }
    }
}

__global__ void mergeKernel(void const* residual, bool single, __half const* branch, float const* post, float const* mix, void* out, bool leave,
    int64_t total, int32_t hidden)
{
    int64_t const idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total)
    {
        return;
    }
    int64_t const token = idx / hidden;
    int32_t const c = static_cast<int32_t>(idx - token * hidden);
    float const r0 = streamValue(residual, single, token, 0, hidden, c);
    float const r1 = single ? r0 : streamValue(residual, single, token, 1, hidden, c);
    float const br = __half2float(branch[idx]);
    float const* mx = mix + token * 4;
    float const o0 = mx[0] * r0 + mx[1] * r1 + post[token * 2] * br;
    float const o1 = mx[2] * r0 + mx[3] * r1 + post[token * 2 + 1] * br;
    if (leave)
    {
        static_cast<__half*>(out)[idx] = __float2half(0.5F * (o0 + o1));
    }
    else
    {
        float* o = static_cast<float*>(out);
        o[(token * 2) * hidden + c] = o0;
        o[(token * 2 + 1) * hidden + c] = o1;
    }
}
} // namespace

void launchSenseNovaMhcRoute(void const* residual, bool singleStream, float const* routerWeight, float const* routerBias, float const* normWeight,
    __half* normed, float* post, float* mix, int64_t numTokens, int32_t hidden, int32_t iterations, float preScale, float eps, cudaStream_t stream)
{
    if (numTokens <= 0)
    {
        return;
    }
    routeKernel<<<static_cast<unsigned>(numTokens), kThreads, 0, stream>>>(
        residual, singleStream, routerWeight, routerBias, normWeight, normed, post, mix, hidden, iterations, preScale, eps);
}

void launchSenseNovaMhcMerge(void const* residual, bool singleStream, __half const* branch, float const* post, float const* mix, void* out, bool leave,
    int64_t numTokens, int32_t hidden, cudaStream_t stream)
{
    int64_t const total = numTokens * hidden;
    if (total <= 0)
    {
        return;
    }
    mergeKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(residual, singleStream, branch, post, mix, out, leave, total, hidden);
}

} // namespace kernel
} // namespace trt_edgellm
