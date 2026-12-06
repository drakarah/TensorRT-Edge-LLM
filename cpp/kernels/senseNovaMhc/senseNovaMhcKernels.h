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

constexpr int32_t kSenseNovaMhcStreams = 2;
constexpr int32_t kSenseNovaMhcMaxHidden = 8192;

//! SenseNova-Loop two-stream mHC, router half. For one token with residual streams R [2, H]:
//!   x = flatten(R); logits = W (x * rsqrt(mean(x^2) + 1e-6)) + b          (W [8, 2H], b [8], FP32)
//!   pre = sigmoid(logits[0:2]); post = 2 * sigmoid(logits[2:4]); mix = sinkhorn(logits[4:8] as 2x2, iterations)
//!   branch = sum_s pre[s] * R[s] * preScale;  normed = branch * rsqrt(mean(branch^2) + eps) * normWeight   (FP16 out)
//! With singleStream the input is one FP16 hidden row [H] standing for both streams (the first mHC layer of a pass).
//! Outputs: normed [T, H] FP16, post [T, 2] FP32, mix [T, 2, 2] FP32.
void launchSenseNovaMhcRoute(void const* residual, bool singleStream, float const* routerWeight, float const* routerBias, float const* normWeight,
    __half* normed, float* post, float* mix, int64_t numTokens, int32_t hidden, int32_t iterations, float preScale, float eps, cudaStream_t stream);

//! Merge half: out[i] = sum_j mix[i][j] * R[j] + post[i] * branch, written as two FP32 streams [T, 2H] or, with leave, as the stream mean in FP16 [T, H].
//! singleStream reads the input as one FP16 hidden row standing for both streams. branch is FP16 [T, H].
void launchSenseNovaMhcMerge(void const* residual, bool singleStream, __half const* branch, float const* post, float const* mix, void* out, bool leave,
    int64_t numTokens, int32_t hidden, cudaStream_t stream);

} // namespace kernel
} // namespace trt_edgellm
