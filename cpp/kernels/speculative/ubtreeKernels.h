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

#include "common/tensor.h"
#include "kernels/speculative/ddtreeKernels.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace trt_edgellm
{
namespace kernel
{

//! UBTree (inclusionAI/ubtree, arXiv 2609.39972) tree drafting: a DFlash block draft proposes up to
//! kUBTreeMaxCandidates unary candidates per proposal row; a trained bigram selector scores every (previous candidate,
//! next candidate) pair, and the verify tree is grown best-first over that lattice.
constexpr int32_t kUBTreeMaxCandidates{64};
constexpr int32_t kUBTreeMaxRank{256};
constexpr int32_t kUBTreeMaxVerifySize{64};

//! Normalised edge log-probabilities of the selector lattice.
//!
//! For depth t (0-based proposal row), predecessor candidate p and successor candidate k:
//!   logit[t][p][k] = alpha[t] * unary[t][k] + lambda[t] * sum_r predecessorCodebook[pred(t, p)][r] * projected[t][r]
//!                                                                 * successorCodebook[candidate[t][k]][r]
//! with pred(0, p) = the anchor token (the last accepted token) and pred(t, p) = candidate[t - 1][p] for t >= 1;
//! edge[t][p][.] = log_softmax over k of logit[t][p][.].
//!
//! candidateIds [batch, depths, K] INT32, unaryLogits [batch, depths, K] FP32 (raw target-head logits of the
//! candidates), projectedHidden [batch, depths, rank] FP16, anchorTokenIds [batch] INT32, predecessorCodebook and
//! successorCodebook [vocab, rank] FP16, depthAlpha and depthLambda [depths] FP32, edgeLogProbs [batch, depths, K, K]
//! FP32.
void launchUBTreeEdgeScores(rt::Tensor const& candidateIds, rt::Tensor const& unaryLogits,
    rt::Tensor const& projectedHidden, rt::Tensor const& anchorTokenIds, rt::Tensor const& predecessorCodebook,
    rt::Tensor const& successorCodebook, rt::Tensor const& depthAlpha, rt::Tensor const& depthLambda,
    rt::Tensor& edgeLogProbs, cudaStream_t stream);

//! Best-first prefix-closed tree of verifySize nodes (node 0 = the committed root token) over the edge lattice.
//!
//! Repeatedly appends the highest-scoring (parent node, successor candidate) pair whose parent is already in the tree;
//! the score of a node is the sum of the edge log-probabilities along its root path (the root's children use
//! edge[0][0][.]). Ties are resolved by the lower parent node index, then the lower candidate index. A node of depth
//! `depths` has no children. Fills the same outputs as ddtreeBuild().
void ubtreeBuild(rt::Tensor const& candidateIds, rt::Tensor const& edgeLogProbs, rt::Tensor const& rootTokenIds,
    rt::Tensor const& baseLengths, DDTreeBuildOutputs const& outputs, cudaStream_t stream);

} // namespace kernel
} // namespace trt_edgellm
