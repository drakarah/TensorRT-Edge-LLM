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

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace trt_edgellm
{
namespace kernel
{

//! Qwen4 hyper-connection mixer (``Qwen4MoeTextGatedResidual``) for 4 streams of width 2048 and rank 256.
//!
//!   normed[t, s*H + h] = x[t, s*H + h] * rsqrt(mean_h x[t, s*H + :]^2 + eps) * normWeight[s*H + h]   (normWeight = 1 + w)
//!   d[t, r]            = sum_c downInj[r, c] * normed[t, c]          r < rank: down rows, rank..rank+3: inject rows
//!   w1[t, k]           = silu(d[t, k] / hc)
//!   up[t, c]           = sum_k upT[k, c] * w1[t, k]                  (upT is the up weight transposed, [rank, hc*H])
//!   mixed[t, h]        = mean_s sigmoid(up[t, s*H + h]) * normed[t, s*H + h]
//!   inject[t, s]       = 2 * sigmoid(d[t, rank + s] / hc)            (only with inject rows)
//! All intermediate arithmetic is FP32; inputs and outputs are FP16. A zero stream gives normed = 0 (eps keeps it finite).
struct HcMixerShape
{
    int32_t tokens{0};
    int32_t hc{4};
    int32_t hidden{2048};
    int32_t rank{256};
    bool inject{true};
    float eps{1e-6F};

    int32_t width() const noexcept
    {
        return hc * hidden;
    }
    int32_t downRows() const noexcept
    {
        return rank + (inject ? hc : 0);
    }
};

//! Largest token count of the fused small-batch path (weights read once for all tokens).
constexpr int32_t kHcMixerSmallMaxTokens = 8;

//! Per-(token, stream) RMS factors rsqrt(mean(x^2) + eps) -> rs [tokens * hc] (FP32).
void hcMixerRmsFactors(half const* x, float* rs, HcMixerShape const& shape, cudaStream_t stream);

//! Small-batch path (tokens <= kHcMixerSmallMaxTokens): d [tokens, downRows] FP32 scratch.
void hcMixerSmallDown(half const* x, half const* normWeight, float const* rs, half const* downInj, float* d,
    HcMixerShape const& shape, cudaStream_t stream);
void hcMixerSmallUp(half const* x, half const* normWeight, float const* rs, float const* d, half const* upT,
    half* mixed, half* inject, HcMixerShape const& shape, cudaStream_t stream);

//! INT8 weights (per-row symmetric, w = q * scale): downInj [downRows, width] with downScale [downRows] (one per row),
//! upT [rank, width] with upScale [width] (one per row of the original up weight, i.e. per column of upT).
void hcMixerSmallDownInt8(half const* x, half const* normWeight, float const* rs, int8_t const* downInj,
    half const* downScale, float* d, HcMixerShape const& shape, cudaStream_t stream);
void hcMixerSmallUpInt8(half const* x, half const* normWeight, float const* rs, float const* d, int8_t const* upT,
    half const* upScale, half* mixed, half* inject, HcMixerShape const& shape, cudaStream_t stream);
//! INT8 [rows, cols] -> FP16 with a per-row (perRow) or per-column scale; the large path dequantises into workspace.
void hcMixerDequantInt8(int8_t const* q, half const* scale, half* out, int64_t rows, int64_t cols, bool perRow,
    cudaStream_t stream);

//! Large-batch path helpers (the two GEMMs run on cuBLAS in the plugin):
//! normed [tokens, width] FP16.
void hcMixerNormed(half const* x, half const* normWeight, float const* rs, half* normed, HcMixerShape const& shape,
    cudaStream_t stream);
//! d [tokens, downRows] FP32 -> w1 [tokens, rank] FP16 and inject [tokens, hc].
void hcMixerActivate(float const* d, half* w1, half* inject, HcMixerShape const& shape, cudaStream_t stream);
//! up [tokens, width] FP32, normed FP16 -> mixed [tokens, hidden].
void hcMixerGateMean(float const* up, half const* normed, half* mixed, HcMixerShape const& shape, cudaStream_t stream);

} // namespace kernel
} // namespace trt_edgellm
