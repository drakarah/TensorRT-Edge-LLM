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

#include "hcMixerKernels.h"

#include <cuda_fp16.h>

namespace trt_edgellm
{
namespace kernel
{
namespace
{
// The small-batch kernels are specialised for the Qwen4 shape: 4 streams x 2048 = 8192 columns, rank 256.
constexpr int32_t kWidth = 8192;
constexpr int32_t kHidden = 2048;
constexpr int32_t kHc = 4;
constexpr int32_t kRank = 256;
constexpr int32_t kThreads = 256;
constexpr int32_t kVecPerThread = kWidth / 8 / kThreads; // 4 uint4 (8 halves each) per thread per row

__device__ __forceinline__ void unpack8(uint4 v, float* f)
{
    half2 const* h = reinterpret_cast<half2 const*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        float2 const p = __half22float2(h[j]);
        f[2 * j] = p.x;
        f[2 * j + 1] = p.y;
    }
}

// 8 consecutive weights at uint4-of-halves index v (FP16) or 8-byte index v (INT8, per-row scale applied by the caller).
__device__ __forceinline__ void loadW8(half const* __restrict__ w, int64_t v, float* f)
{
    unpack8(__ldg(reinterpret_cast<uint4 const*>(w) + v), f);
}

__device__ __forceinline__ void loadW8(int8_t const* __restrict__ w, int64_t v, float* f)
{
    uint2 const q = __ldg(reinterpret_cast<uint2 const*>(w) + v);
    int8_t const* b = reinterpret_cast<int8_t const*>(&q);
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        f[j] = static_cast<float>(b[j]);
    }
}

__device__ __forceinline__ float warpSum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        v += __shfl_xor_sync(0xffffffffU, v, o);
    }
    return v;
}

__device__ __forceinline__ float sigmoidf(float v)
{
    return 1.0F / (1.0F + __expf(-v));
}

// One block per (token, stream): rs = rsqrt(mean(x^2) + eps) over `hidden` values.
__global__ void rmsFactorsKernel(half const* __restrict__ x, float* __restrict__ rs, int32_t hc, int32_t hidden, float eps)
{
    int32_t const t = blockIdx.x / hc;
    int32_t const s = blockIdx.x % hc;
    half const* row = x + (static_cast<int64_t>(t) * hc + s) * hidden;
    float acc = 0.F;
    for (int32_t i = threadIdx.x * 8; i < hidden; i += blockDim.x * 8)
    {
        float f[8];
        unpack8(*reinterpret_cast<uint4 const*>(row + i), f);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            acc += f[j] * f[j];
        }
    }
    acc = warpSum(acc);
    __shared__ float part[32];
    if (threadIdx.x % 32 == 0)
    {
        part[threadIdx.x / 32] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        float total = 0.F;
        for (int32_t w = 0; w < static_cast<int32_t>(blockDim.x / 32); ++w)
        {
            total += part[w];
        }
        rs[blockIdx.x] = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
}

// Small batch, down + inject rows: one block per weight row; the row (16 KB) is loaded once into registers and reused for
// every token. normed is formed on the fly from x, rs and the norm weight.
template <typename W, int32_t T>
__global__ void __launch_bounds__(kThreads) smallDownKernel(half const* __restrict__ x, half const* __restrict__ normWeight,
    float const* __restrict__ rs, W const* __restrict__ downInj, half const* __restrict__ rowScale, float* __restrict__ d,
    int32_t rows)
{
    int32_t const r = blockIdx.x;
    W const* wr = downInj + static_cast<int64_t>(r) * kWidth;
    uint4 const* n4 = reinterpret_cast<uint4 const*>(normWeight);
    float wv[kVecPerThread][8];
#pragma unroll
    for (int i = 0; i < kVecPerThread; ++i)
    {
        loadW8(wr, threadIdx.x + i * kThreads, wv[i]);
    }
    float wn[kVecPerThread][8]; // weight * normWeight, per column
#pragma unroll
    for (int i = 0; i < kVecPerThread; ++i)
    {
        float n[8];
        float const* w = wv[i];
        unpack8(__ldg(n4 + threadIdx.x + i * kThreads), n);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            wn[i][j] = w[j] * n[j];
        }
    }
    __shared__ float part[T][kThreads / 32];
#pragma unroll
    for (int32_t t = 0; t < T; ++t)
    {
        uint4 const* x4 = reinterpret_cast<uint4 const*>(x + static_cast<int64_t>(t) * kWidth);
        float acc = 0.F;
#pragma unroll
        for (int i = 0; i < kVecPerThread; ++i)
        {
            int32_t const v = threadIdx.x + i * kThreads; // uint4 index; column = 8 * v
            float const scale = rs[t * kHc + (8 * v) / kHidden];
            float xf[8];
            unpack8(__ldg(x4 + v), xf);
            float dot = 0.F;
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                dot += wn[i][j] * xf[j];
            }
            acc += dot * scale;
        }
        acc = warpSum(acc);
        if (threadIdx.x % 32 == 0)
        {
            part[t][threadIdx.x / 32] = acc;
        }
    }
    __syncthreads();
    if (threadIdx.x < T)
    {
        float total = 0.F;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w)
        {
            total += part[threadIdx.x][w];
        }
        d[static_cast<int64_t>(threadIdx.x) * rows + r] = rowScale != nullptr ? total * __half2float(rowScale[r]) : total;
    }
}

// Small batch, up + gate + stream mean. upT is [rank, width]. Block: 8 column groups (64 h) x 4 streams x 8 k-slices of 32.
// Grid: hidden / 64 = 32 blocks. Each thread reads one uint4 of upT per k (coalesced across column groups) and keeps
// T x 8 accumulators; partial sums are reduced through shared memory, one token at a time.
template <typename W, int32_t T>
__global__ void __launch_bounds__(kThreads) smallUpKernel(half const* __restrict__ x, half const* __restrict__ normWeight,
    float const* __restrict__ rs, float const* __restrict__ d, W const* __restrict__ upT, half const* __restrict__ colScale,
    half* __restrict__ mixed, half* __restrict__ inject, int32_t rows, int32_t hasInject)
{
    constexpr int32_t kGroups = 8;  // 8-column groups per block
    constexpr int32_t kSlices = 8;  // k slices
    constexpr int32_t kPerSlice = kRank / kSlices;
    __shared__ float w1[T][kRank];
    __shared__ float part[kSlices][kHc][kGroups][8];
    __shared__ float gated[kHc][kGroups][8];

    for (int32_t i = threadIdx.x; i < T * kRank; i += kThreads)
    {
        int32_t const t = i / kRank, k = i % kRank;
        float const v = d[static_cast<int64_t>(t) * rows + k] * (1.0F / kHc);
        w1[t][k] = v * sigmoidf(v); // silu
    }
    if (hasInject && blockIdx.x == 0 && threadIdx.x < T * kHc)
    {
        int32_t const t = threadIdx.x / kHc, s = threadIdx.x % kHc;
        float const v = d[static_cast<int64_t>(t) * rows + kRank + s] * (1.0F / kHc);
        inject[t * kHc + s] = __float2half(2.0F * sigmoidf(v));
    }
    __syncthreads();

    int32_t const g = threadIdx.x % kGroups;
    int32_t const s = (threadIdx.x / kGroups) % kHc;
    int32_t const slice = threadIdx.x / (kGroups * kHc);
    int32_t const h0 = (blockIdx.x * kGroups + g) * 8;
    int32_t const col = s * kHidden + h0;

    float acc[T][8];
#pragma unroll
    for (int32_t t = 0; t < T; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[t][j] = 0.F;
#pragma unroll 8
    for (int32_t kk = 0; kk < kPerSlice; ++kk)
    {
        int32_t const k = slice * kPerSlice + kk;
        float w[8];
        loadW8(upT, (static_cast<int64_t>(k) * kWidth + col) / 8, w);
#pragma unroll
        for (int32_t t = 0; t < T; ++t)
        {
            float const a = w1[t][k];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                acc[t][j] += a * w[j];
            }
        }
    }

    float n[8];
    unpack8(__ldg(reinterpret_cast<uint4 const*>(normWeight + col)), n);
    float cs[8];
    if (colScale != nullptr)
    {
        unpack8(__ldg(reinterpret_cast<uint4 const*>(colScale + col)), cs);
    }
    else
    {
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            cs[j] = 1.F;
        }
    }
#pragma unroll
    for (int32_t t = 0; t < T; ++t)
    {
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            part[slice][s][g][j] = acc[t][j];
        }
        __syncthreads();
        if (slice == 0)
        {
            float xf[8];
            unpack8(__ldg(reinterpret_cast<uint4 const*>(x + static_cast<int64_t>(t) * kWidth + col)), xf);
            float const scale = rs[t * kHc + s];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                float up = 0.F;
#pragma unroll
                for (int q = 0; q < kSlices; ++q)
                {
                    up += part[q][s][g][j];
                }
                gated[s][g][j] = sigmoidf(up * cs[j]) * (xf[j] * scale * n[j]);
            }
        }
        __syncthreads();
        if (slice == 0 && s == 0)
        {
            __align__(16) half out[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                out[j] = __float2half(0.25F * (gated[0][g][j] + gated[1][g][j] + gated[2][g][j] + gated[3][g][j]));
            }
            *reinterpret_cast<uint4*>(mixed + static_cast<int64_t>(t) * kHidden + h0) = *reinterpret_cast<uint4*>(out);
        }
        __syncthreads();
    }
}

__global__ void normedKernel(half const* __restrict__ x, half const* __restrict__ normWeight, float const* __restrict__ rs,
    half* __restrict__ normed, int64_t tokens, int32_t hc, int32_t hidden)
{
    int64_t const width = static_cast<int64_t>(hc) * hidden;
    int64_t const total8 = tokens * width / 8;
    for (int64_t v = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; v < total8;
         v += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        int64_t const t = (v * 8) / width;
        int64_t const c = (v * 8) % width;
        float const scale = rs[t * hc + c / hidden];
        float xf[8], n[8];
        unpack8(reinterpret_cast<uint4 const*>(x)[v], xf);
        unpack8(*reinterpret_cast<uint4 const*>(normWeight + c), n);
        __align__(16) half out[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            out[j] = __float2half(xf[j] * scale * n[j]);
        }
        reinterpret_cast<uint4*>(normed)[v] = *reinterpret_cast<uint4*>(out);
    }
}

__global__ void activateKernel(float const* __restrict__ d, half* __restrict__ w1, half* __restrict__ inject, int64_t tokens,
    int32_t rank, int32_t hc, int32_t rows, int32_t hasInject)
{
    int64_t const total = tokens * rows;
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        int64_t const t = i / rows;
        int32_t const r = static_cast<int32_t>(i % rows);
        float const v = d[i] / static_cast<float>(hc);
        if (r < rank)
        {
            w1[t * rank + r] = __float2half(v * sigmoidf(v));
        }
        else if (hasInject)
        {
            inject[t * hc + (r - rank)] = __float2half(2.0F * sigmoidf(v));
        }
    }
}

__global__ void gateMeanKernel(float const* __restrict__ up, half const* __restrict__ normed, half* __restrict__ mixed,
    int64_t tokens, int32_t hc, int32_t hidden)
{
    int64_t const total = tokens * hidden;
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        int64_t const t = i / hidden;
        int64_t const h = i % hidden;
        float acc = 0.F;
        for (int32_t s = 0; s < hc; ++s)
        {
            int64_t const c = t * hc * hidden + static_cast<int64_t>(s) * hidden + h;
            acc += sigmoidf(up[c]) * __half2float(normed[c]);
        }
        mixed[i] = __float2half(acc / static_cast<float>(hc));
    }
}

// INT8 [rows, cols] with a per-row (perRow = 1) or per-column (perRow = 0) FP16 scale -> FP16.
__global__ void dequantKernel(int8_t const* __restrict__ q, half const* __restrict__ scale, half* __restrict__ out,
    int64_t rows, int64_t cols, int32_t perRow)
{
    int64_t const total = rows * cols;
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        float const s = __half2float(scale[perRow ? i / cols : i % cols]);
        out[i] = __float2half(static_cast<float>(q[i]) * s);
    }
}

int32_t gridFor(int64_t work, int32_t threads)
{
    int64_t const blocks = (work + threads - 1) / threads;
    return static_cast<int32_t>(blocks < 4096 ? (blocks > 0 ? blocks : 1) : 4096);
}
} // namespace

void hcMixerRmsFactors(half const* x, float* rs, HcMixerShape const& shape, cudaStream_t stream)
{
    rmsFactorsKernel<<<shape.tokens * shape.hc, 256, 0, stream>>>(x, rs, shape.hc, shape.hidden, shape.eps);
}

namespace
{
template <typename W>
void launchSmallDown(half const* x, half const* normWeight, float const* rs, W const* downInj, half const* rowScale,
    float* d, HcMixerShape const& shape, cudaStream_t stream)
{
    int32_t const rows = shape.downRows();
    switch (shape.tokens)
    {
#define HC_DOWN_CASE(N)                                                                                                    \
    case N: smallDownKernel<W, N><<<rows, kThreads, 0, stream>>>(x, normWeight, rs, downInj, rowScale, d, rows); break;
        HC_DOWN_CASE(1)
        HC_DOWN_CASE(2)
        HC_DOWN_CASE(3)
        HC_DOWN_CASE(4)
        HC_DOWN_CASE(5)
        HC_DOWN_CASE(6)
        HC_DOWN_CASE(7)
        HC_DOWN_CASE(8)
#undef HC_DOWN_CASE
    default: break;
    }
}

template <typename W>
void launchSmallUp(half const* x, half const* normWeight, float const* rs, float const* d, W const* upT,
    half const* colScale, half* mixed, half* inject, HcMixerShape const& shape, cudaStream_t stream)
{
    int32_t const rows = shape.downRows();
    int32_t const blocks = kHidden / 64;
    int32_t const hasInject = shape.inject ? 1 : 0;
    switch (shape.tokens)
    {
#define HC_UP_CASE(N)                                                                                                      \
    case N:                                                                                                                \
        smallUpKernel<W, N><<<blocks, kThreads, 0, stream>>>(                                                              \
            x, normWeight, rs, d, upT, colScale, mixed, inject, rows, hasInject);                                          \
        break;
        HC_UP_CASE(1)
        HC_UP_CASE(2)
        HC_UP_CASE(3)
        HC_UP_CASE(4)
        HC_UP_CASE(5)
        HC_UP_CASE(6)
        HC_UP_CASE(7)
        HC_UP_CASE(8)
#undef HC_UP_CASE
    default: break;
    }
}
} // namespace

void hcMixerSmallDown(half const* x, half const* normWeight, float const* rs, half const* downInj, float* d,
    HcMixerShape const& shape, cudaStream_t stream)
{
    launchSmallDown<half>(x, normWeight, rs, downInj, nullptr, d, shape, stream);
}

void hcMixerSmallUp(half const* x, half const* normWeight, float const* rs, float const* d, half const* upT,
    half* mixed, half* inject, HcMixerShape const& shape, cudaStream_t stream)
{
    launchSmallUp<half>(x, normWeight, rs, d, upT, nullptr, mixed, inject, shape, stream);
}

void hcMixerSmallDownInt8(half const* x, half const* normWeight, float const* rs, int8_t const* downInj,
    half const* downScale, float* d, HcMixerShape const& shape, cudaStream_t stream)
{
    launchSmallDown<int8_t>(x, normWeight, rs, downInj, downScale, d, shape, stream);
}

void hcMixerSmallUpInt8(half const* x, half const* normWeight, float const* rs, float const* d, int8_t const* upT,
    half const* upScale, half* mixed, half* inject, HcMixerShape const& shape, cudaStream_t stream)
{
    launchSmallUp<int8_t>(x, normWeight, rs, d, upT, upScale, mixed, inject, shape, stream);
}

void hcMixerDequantInt8(int8_t const* q, half const* scale, half* out, int64_t rows, int64_t cols, bool perRow,
    cudaStream_t stream)
{
    dequantKernel<<<gridFor(rows * cols, 256), 256, 0, stream>>>(q, scale, out, rows, cols, perRow ? 1 : 0);
}

void hcMixerNormed(half const* x, half const* normWeight, float const* rs, half* normed, HcMixerShape const& shape,
    cudaStream_t stream)
{
    int64_t const work = static_cast<int64_t>(shape.tokens) * shape.width() / 8;
    normedKernel<<<gridFor(work, 256), 256, 0, stream>>>(x, normWeight, rs, normed, shape.tokens, shape.hc, shape.hidden);
}

void hcMixerActivate(float const* d, half* w1, half* inject, HcMixerShape const& shape, cudaStream_t stream)
{
    int64_t const work = static_cast<int64_t>(shape.tokens) * shape.downRows();
    activateKernel<<<gridFor(work, 256), 256, 0, stream>>>(
        d, w1, inject, shape.tokens, shape.rank, shape.hc, shape.downRows(), shape.inject ? 1 : 0);
}

void hcMixerGateMean(float const* up, half const* normed, half* mixed, HcMixerShape const& shape, cudaStream_t stream)
{
    int64_t const work = static_cast<int64_t>(shape.tokens) * shape.hidden;
    gateMeanKernel<<<gridFor(work, 256), 256, 0, stream>>>(up, normed, mixed, shape.tokens, shape.hc, shape.hidden);
}

} // namespace kernel
} // namespace trt_edgellm
