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

#include "runtime/preprocess/qwen4NgramPreprocessor.h"

#include "common/checkMacros.h"
#include "common/logger.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <thread>
#include <unistd.h>

namespace trt_edgellm
{
namespace rt
{

namespace
{
float fp8e4m3ToFloat(uint8_t v)
{
    int const sign = (v >> 7) & 1;
    int const exp = (v >> 3) & 0xF;
    int const man = v & 0x7;
    float out;
    if (exp == 0xF && man == 0x7)
    {
        out = std::nanf("");
    }
    else if (exp == 0)
    {
        out = std::ldexp(static_cast<float>(man) / 8.0F, -6);
    }
    else
    {
        out = std::ldexp(1.0F + static_cast<float>(man) / 8.0F, exp - 7);
    }
    return sign ? -out : out;
}

//! Python-style non-negative remainder of a wrapping int64 by a positive modulus.
int64_t floorMod(int64_t value, int64_t mod)
{
    int64_t r = value % mod;
    return r < 0 ? r + mod : r;
}

int64_t wrapMul(int64_t a, int64_t b)
{
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}
} // namespace

Qwen4NgramPreprocessor::Qwen4NgramPreprocessor(
    std::filesystem::path const& descriptorPath, int64_t maxPhysicalTokens, TensorMap& tensorMap)
    : mMaxPhysicalTokens(maxPhysicalTokens)
{
    std::ifstream in(descriptorPath);
    ELLM_CHECK(in.good(), "Qwen4 n-gram descriptor not found: " + descriptorPath.string());
    nlohmann::json const d = nlohmann::json::parse(in);
    mNgramSize = d.at("ngram_size").get<int32_t>();
    mHeadsPerNgram = d.at("heads_per_ngram").get<int32_t>();
    mHeads = (mNgramSize - 1) * mHeadsPerNgram;
    mHeadDim = d.at("head_dim").get<int32_t>();
    mEosTokenId = d.at("eos_token_id").get<int32_t>();
    mScale = d.at("scale").get<float>();
    mMultipliers = d.at("multipliers").get<std::vector<int64_t>>();
    mHeadVocab = d.at("head_vocab_sizes").get<std::vector<int64_t>>();
    mHeadOffset = d.at("head_offsets").get<std::vector<int64_t>>();
    ELLM_CHECK(static_cast<int32_t>(mMultipliers.size()) == mNgramSize, "n-gram multipliers must match ngram_size");
    ELLM_CHECK(static_cast<int32_t>(mHeadVocab.size()) == mHeads && static_cast<int32_t>(mHeadOffset.size()) == mHeads,
        "n-gram head tables must have (ngram_size - 1) * heads_per_ngram entries");

    std::map<std::string, int> fdByFile;
    for (auto const& s : d.at("shards"))
    {
        std::string const file = s.at("file").get<std::string>();
        auto it = fdByFile.find(file);
        if (it == fdByFile.end())
        {
            int const fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
            ELLM_CHECK(fd >= 0, "cannot open n-gram table file " + file);
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
            it = fdByFile.emplace(file, fd).first;
            mOwnedFds.push_back(fd);
        }
        ELLM_CHECK(s.at("dim").get<int32_t>() == mHeadDim, "n-gram shard row width must equal head_dim");
        mShards.push_back(Shard{it->second, s.at("offset").get<int64_t>(), s.at("rows").get<int64_t>()});
    }
    ELLM_CHECK(!mShards.empty(), "n-gram descriptor lists no shards");
    mRowsPerShard = mShards.front().rows;
    for (size_t i = 0; i + 1 < mShards.size(); ++i)
    {
        ELLM_CHECK(mShards[i].rows == mRowsPerShard, "n-gram shards must have equal row counts (except the last)");
    }
    for (int i = 0; i < 256; ++i)
    {
        mFp8ToFloat[i] = fp8e4m3ToFloat(static_cast<uint8_t>(i)) * mScale;
    }

    int32_t const dim = embedDim();
    mHostBuffer = Tensor({mMaxPhysicalTokens, dim}, DeviceType::kCPU, nvinfer1::DataType::kHALF, "Qwen4Ngram::host");
    mDeviceBuffer
        = Tensor({mMaxPhysicalTokens, dim}, DeviceType::kGPU, nvinfer1::DataType::kHALF, "Qwen4Ngram::device");
    CUDA_CHECK(cudaEventCreateWithFlags(&mUploadDone, cudaEventDisableTiming));
    mDeviceView = Tensor(mDeviceBuffer.rawPointer(), Coords{mMaxPhysicalTokens, dim}, DeviceType::kGPU,
        nvinfer1::DataType::kHALF, kInputName);
    tensorMap.set(kInputName, mDeviceView);
    LOG_INFO("Initialized Qwen4 n-gram preprocessor: %zu shards in %zu files, %d heads x %d, scale %g, buffer %lld tokens",
        mShards.size(), mOwnedFds.size(), mHeads, mHeadDim, static_cast<double>(mScale),
        static_cast<long long>(mMaxPhysicalTokens));
}

Qwen4NgramPreprocessor::~Qwen4NgramPreprocessor()
{
    if (mUploadDone != nullptr)
    {
        cudaEventSynchronize(mUploadDone);
        cudaEventDestroy(mUploadDone);
    }
    for (int fd : mOwnedFds)
    {
        ::close(fd);
    }
}

void Qwen4NgramPreprocessor::computeRowsForRun(
    int32_t const* tokens, int32_t n, std::array<int32_t, 2> const& previous, int64_t* rows) const
{
    // History h[0..n+1]: h[0], h[1] = the two previous tokens (-1 = before the start), h[2 + j] = tokens[j].
    auto hist = [&](int32_t i) -> int32_t { return i >= 2 ? tokens[i - 2] : previous[static_cast<size_t>(i)]; };
    for (int32_t j = 0; j < n; ++j)
    {
        int32_t const at = j + 2;
        // shifted[s] = token s positions back, or EOS if before the start or at/after an earlier EOS on the way back
        // (transformers _shift_right_ignore_eos: the window may not cross an EOS that precedes the token).
        int64_t shifted[8];
        shifted[0] = tokens[j];
        bool valid = true;
        for (int32_t s = 1; s < mNgramSize; ++s)
        {
            int32_t const t = (at - s >= 0) ? hist(at - s) : -1;
            if (t < 0 || t == mEosTokenId)
            {
                valid = false;
            }
            shifted[s] = valid ? t : mEosTokenId;
        }
        int64_t* out = rows + static_cast<int64_t>(j) * mHeads;
        int32_t head = 0;
        for (int32_t ng = 2; ng <= mNgramSize; ++ng)
        {
            int64_t mixed = wrapMul(shifted[0], mMultipliers[0]);
            for (int32_t p = 1; p < ng; ++p)
            {
                mixed ^= wrapMul(shifted[p], mMultipliers[p]);
            }
            for (int32_t h = 0; h < mHeadsPerNgram; ++h, ++head)
            {
                out[head] = floorMod(mixed, mHeadVocab[head]) + mHeadOffset[head];
            }
        }
    }
}

std::vector<std::array<int32_t, 2>> Qwen4NgramPreprocessor::previousTokens(
    std::vector<std::vector<int32_t>> const& prompts, std::vector<std::vector<int32_t>> const& live,
    RaggedExecutionBatch const& batch)
{
    size_t const n = batch.queryLengths.size();
    ELLM_CHECK(prompts.size() >= n && live.size() >= n, "Qwen4 n-gram: token history missing for a sequence");
    std::vector<std::array<int32_t, 2>> out(n);
    for (size_t k = 0; k < n; ++k)
    {
        int64_t const pos = batch.pastLengths[k];
        int64_t const lastPos = pos + batch.queryLengths[k] - 1;
        std::vector<int32_t> const& prompt = prompts[k];
        std::vector<int32_t> const& tokens = live[k];
        for (int32_t d = 1; d <= 2; ++d)
        {
            int64_t const q = pos - d;
            int32_t value = -1;
            if (q >= 0 && q < static_cast<int64_t>(prompt.size()))
            {
                value = prompt[static_cast<size_t>(q)];
            }
            else if (q >= 0)
            {
                int64_t const idx = static_cast<int64_t>(tokens.size()) - 1 - (lastPos - q);
                ELLM_CHECK(idx >= 0 && idx < static_cast<int64_t>(tokens.size()),
                    "Qwen4 n-gram: generated-token history does not reach position " + std::to_string(q));
                value = tokens[static_cast<size_t>(idx)];
            }
            out[k][static_cast<size_t>(2 - d)] = value;
        }
    }
    return out;
}

void Qwen4NgramPreprocessor::readRow(int64_t row, uint8_t* dst) const
{
    int64_t const shardIdx = row / mRowsPerShard;
    ELLM_CHECK(row >= 0 && shardIdx < static_cast<int64_t>(mShards.size()) && row - shardIdx * mRowsPerShard < mShards[shardIdx].rows,
        "n-gram row out of range");
    Shard const& s = mShards[shardIdx];
    int64_t const off = s.offset + (row - shardIdx * mRowsPerShard) * mHeadDim;
    ssize_t got = 0;
    while (got < mHeadDim)
    {
        ssize_t const r = ::pread(s.fd, dst + got, mHeadDim - got, off + got);
        ELLM_CHECK(r > 0, "n-gram table read failed");
        got += r;
    }
}

void Qwen4NgramPreprocessor::dequantRow(uint8_t const* raw, uint16_t* out) const
{
    for (int32_t c = 0; c < mHeadDim; ++c)
    {
        float v = mFp8ToFloat[raw[c]];
        if (!std::isfinite(v))
        {
            v = 0.0F;
            mNonFinite.fetch_add(1, std::memory_order_relaxed);
        }
        __half const h = __float2half(v);
        std::memcpy(&out[c], &h, sizeof(uint16_t));
    }
}

void Qwen4NgramPreprocessor::gatherToken(int64_t const* rows, uint16_t* outHalfBits) const
{
    uint8_t raw[512];
    for (int32_t h = 0; h < mHeads; ++h)
    {
        readRow(rows[h], raw);
        dequantRow(raw, outHalfBits + static_cast<int64_t>(h) * mHeadDim);
    }
}

void Qwen4NgramPreprocessor::embed(
    RaggedExecutionBatch const& batch, std::vector<std::array<int32_t, 2>> const& previous, cudaStream_t stream)
{
    std::vector<int32_t> starts(batch.queryStartOffsets.begin(), batch.queryStartOffsets.begin() + batch.queryLengths.size());
    std::vector<int32_t> lengths(batch.queryLengths.begin(), batch.queryLengths.end());
    embedRuns(batch.hostTokenIds.dataPointer<int32_t>(), starts, lengths, previous, batch.shape.physicalTokens, stream);
}

void Qwen4NgramPreprocessor::embedRuns(int32_t const* hostTokens, std::vector<int32_t> const& starts,
    std::vector<int32_t> const& lengths, std::vector<std::array<int32_t, 2>> const& previous, int64_t physicalTokens,
    cudaStream_t stream)
{
    size_t const numSequences = lengths.size();
    ELLM_CHECK(starts.size() == numSequences, "Qwen4 n-gram: one start offset per run is required");
    ELLM_CHECK(physicalTokens > 0 && physicalTokens <= mMaxPhysicalTokens, "Qwen4 n-gram buffer too small for this step");
    ELLM_CHECK(previous.size() == numSequences, "Qwen4 n-gram: one previous-token pair per sequence is required");
    int32_t const dim = embedDim();

    // Rows of every executed token; padding slots keep -1 and become zero rows.
    mRowScratch.assign(static_cast<size_t>(physicalTokens) * mHeads, -1);
    for (size_t k = 0; k < numSequences; ++k)
    {
        int32_t const start = starts[k];
        int32_t const count = lengths[k];
        ELLM_CHECK(start >= 0 && count >= 0 && start + count <= physicalTokens, "Qwen4 n-gram: bad ragged layout");
        computeRowsForRun(hostTokens + start, count, previous[k], mRowScratch.data() + static_cast<size_t>(start) * mHeads);
    }

    // The pinned buffer may still feed the previous upload.
    if (mUploadPending)
    {
        CUDA_CHECK(cudaEventSynchronize(mUploadDone));
        mUploadPending = false;
    }
    uint16_t* host = static_cast<uint16_t*>(mHostBuffer.rawPointer());
    auto work = [&](int64_t begin, int64_t end) {
        for (int64_t t = begin; t < end; ++t)
        {
            uint16_t* out = host + t * dim;
            int64_t const* rows = mRowScratch.data() + t * mHeads;
            if (rows[0] < 0)
            {
                std::memset(out, 0, sizeof(uint16_t) * dim);
                continue;
            }
            gatherToken(rows, out);
        }
    };
    int64_t constexpr kTokensPerThread = 32;
    int64_t const threads = std::min<int64_t>(32, (physicalTokens + kTokensPerThread - 1) / kTokensPerThread);
    if (threads <= 1)
    {
        work(0, physicalTokens);
    }
    else
    {
        // A failed read must surface as an exception on the calling thread, never std::terminate in a worker.
        std::vector<std::thread> pool;
        std::vector<std::exception_ptr> errors(static_cast<size_t>(threads));
        int64_t const chunk = (physicalTokens + threads - 1) / threads;
        for (int64_t i = 0; i < threads; ++i)
        {
            int64_t const b = i * chunk;
            int64_t const e = std::min(physicalTokens, b + chunk);
            if (b < e)
            {
                pool.emplace_back([&work, &errors, i, b, e]() {
                    try
                    {
                        work(b, e);
                    }
                    catch (...)
                    {
                        errors[static_cast<size_t>(i)] = std::current_exception();
                    }
                });
            }
        }
        for (auto& th : pool)
        {
            th.join();
        }
        for (auto const& err : errors)
        {
            if (err)
            {
                std::rethrow_exception(err);
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(mDeviceBuffer.rawPointer(), host,
        static_cast<size_t>(physicalTokens) * dim * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(mUploadDone, stream));
    mUploadPending = true;
    reshapeOutputsTokenMajor(physicalTokens);
}

void Qwen4NgramPreprocessor::reshapeOutputsTokenMajor(int64_t physicalTokens)
{
    ELLM_CHECK(physicalTokens > 0 && physicalTokens <= mMaxPhysicalTokens, "Qwen4 n-gram reshape out of range");
    // A non-owning view cannot grow by reshape; rebuild it in place (TensorMap keeps a pointer to this object).
    mDeviceView = Tensor(mDeviceBuffer.rawPointer(), Coords{physicalTokens, embedDim()}, DeviceType::kGPU,
        nvinfer1::DataType::kHALF, kInputName);
}

} // namespace rt
} // namespace trt_edgellm
