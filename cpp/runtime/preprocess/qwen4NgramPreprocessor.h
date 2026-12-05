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

#include "common/tensor.h"
#include "runtime/exec/raggedBatchBuilder.h"
#include "runtime/exec/scheduledStep.h"
#include "runtime/exec/tensorMap.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cuda_runtime.h>
#include <filesystem>
#include <string>
#include <vector>

namespace trt_edgellm
{
namespace rt
{

//! Runtime preprocessor for the Qwen4 hashed n-gram embedding (the "PLE" of layer index 1).
//!
//! Per executed token the bigram and trigram ids of (t-2, t-1, t) are hashed into 16 rows (8 heads per n-gram size)
//! of a 160 M x 128 FP8 table that stays in the checkpoint's safetensors files on disk (20.5 GB): the rows are read
//! with pread (page cache or NVMe), dequantised (fp8 x scalar scale) to fp16 and uploaded as the engine input
//! ``ngram_embeds`` [physical_tokens, 16 * 128]. The executed tokens come from the batch's host token ids; the two
//! tokens before each sequence's first executed token are passed in by the caller (from the full prompt and the
//! generated tokens), so prefix reuse, chunked prefill and decode need no extra state. Hash and EOS window rules follow
//! transformers ``Qwen4MoeTextNGramEmbedding``: mixed = t*m0 ^ t1*m1 [^ t2*m2] in wrapping int64,
//! row = mixed mod V_h (non-negative) + offset_h; a position at or before an earlier EOS (not the token's own EOS)
//! or before the sequence start reads as the EOS id.
class Qwen4NgramPreprocessor
{
public:
    static constexpr char const* kInputName = "ngram_embeds";
    static constexpr char const* kDescriptorFileName = "qwen4_ngram.json";

    //! @param descriptorPath qwen4_ngram.json written by the checkpoint assembler.
    Qwen4NgramPreprocessor(std::filesystem::path const& descriptorPath, int64_t maxPhysicalTokens, TensorMap& tensorMap);
    ~Qwen4NgramPreprocessor();
    Qwen4NgramPreprocessor(Qwen4NgramPreprocessor const&) = delete;
    Qwen4NgramPreprocessor& operator=(Qwen4NgramPreprocessor const&) = delete;

    //! Gather and upload the rows of every executed token of `batch` (physical layout). `previous[k]` holds the two
    //! tokens before sequence k's first executed token, oldest first; -1 means "before the sequence start".
    void embed(RaggedExecutionBatch const& batch, std::vector<std::array<int32_t, 2>> const& previous,
        cudaStream_t stream);

    //! As embed() for explicit runs: run k is hostTokens[starts[k] .. starts[k] + lengths[k]) in a buffer of
    //! physicalTokens rows (speculative verify: the accepted token followed by the chain of drafts per sequence).
    void embedRuns(int32_t const* hostTokens, std::vector<int32_t> const& starts, std::vector<int32_t> const& lengths,
        std::vector<std::array<int32_t, 2>> const& previous, int64_t physicalTokens, cudaStream_t stream);

    //! The two tokens before each sequence's first executed token (absolute position batch.pastLengths[k]): positions
    //! inside the prompt come from `prompts[k]` (the full original prompt, reused prefix included), later positions from
    //! `live[k]`, whose last entry is the sequence's last executed token in this step. -1 before position 0.
    static std::vector<std::array<int32_t, 2>> previousTokens(std::vector<std::vector<int32_t>> const& prompts,
        std::vector<std::vector<int32_t>> const& live, RaggedExecutionBatch const& batch);

    //! Rows (heads x 1) of every token of `tokens` (length n) given the two tokens before it; rows of length n * heads.
    void computeRowsForRun(
        int32_t const* tokens, int32_t n, std::array<int32_t, 2> const& previous, int64_t* rows) const;

    //! Dequantised fp16 values of one gathered token (heads x headDim) for unit tests.
    void gatherToken(int64_t const* rows, uint16_t* outHalfBits) const;

    //! Re-shape the bound GPU view to [physicalTokens, dim] (graph capture shapes).
    void reshapeOutputsTokenMajor(int64_t physicalTokens);

    //! Number of NaN/Inf table values replaced by zero since construction (a corrupt table must not poison the model).
    int64_t nonFiniteValues() const noexcept
    {
        return mNonFinite.load();
    }

    int32_t embedDim() const noexcept
    {
        return mHeads * mHeadDim;
    }

private:
    struct Shard
    {
        int fd{-1};
        int64_t offset{0};
        int64_t rows{0};
    };

    int32_t mNgramSize{3};
    int32_t mHeadsPerNgram{8};
    int32_t mHeads{16};
    int32_t mHeadDim{128};
    int32_t mEosTokenId{0};
    float mScale{1.0F};
    std::vector<int64_t> mMultipliers;
    std::vector<int64_t> mHeadVocab;
    std::vector<int64_t> mHeadOffset;
    std::vector<Shard> mShards;
    std::vector<int> mOwnedFds;
    int64_t mRowsPerShard{0};
    std::array<float, 256> mFp8ToFloat{};

    int64_t mMaxPhysicalTokens{0};
    Tensor mHostBuffer;   //!< pinned fp16 [maxPhysicalTokens, dim]
    Tensor mDeviceBuffer; //!< fp16 [maxPhysicalTokens, dim]
    Tensor mDeviceView;   //!< bound view [physicalTokens, dim]
    cudaEvent_t mUploadDone{nullptr};
    bool mUploadPending{false};
    std::vector<int64_t> mRowScratch;

    void readRow(int64_t row, uint8_t* dst) const;
    void dequantRow(uint8_t const* raw, uint16_t* out) const;
    mutable std::atomic<int64_t> mNonFinite{0};
    std::vector<int32_t> mRunScratch;
};

} // namespace rt
} // namespace trt_edgellm
