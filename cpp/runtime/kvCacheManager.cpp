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

#include "runtime/kvCacheManager.h"
#include "common/checkMacros.h"
#include "common/logger.h"
#include "common/pagedKvTypes.h"
#include "kernels/posEncoding/kvInt4Quant.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>

namespace trt_edgellm
{
namespace rt
{

namespace
{

size_t planeBytes(int32_t numPages, KVLayerConfig const& layerConfig, size_t rowBytes)
{
    size_t volume = 1;
    for (size_t const factor : {static_cast<size_t>(numPages), static_cast<size_t>(kTOKENS_PER_PAGE),
             static_cast<size_t>(layerConfig.numKVHeads), rowBytes})
    {
        check::check(factor > 0 && volume <= std::numeric_limits<size_t>::max() / factor,
            "KVCacheManager: layer allocation size overflow.");
        volume *= factor;
    }
    return volume;
}

size_t kPlaneBytes(int32_t numPages, KVLayerConfig const& layerConfig, size_t elemSize)
{
    return planeBytes(numPages, layerConfig, static_cast<size_t>(layerConfig.headDim) * elemSize);
}

size_t vPlaneBytes(int32_t numPages, KVLayerConfig const& layerConfig, size_t elemSize, bool packedV)
{
    return packedV ? planeBytes(numPages, layerConfig, static_cast<size_t>(kernel::kVInt4PackedUsedBytes))
                   : kPlaneBytes(numPages, layerConfig, elemSize);
}

size_t computeLayerBytes(int32_t numPages, KVLayerConfig const& layerConfig, size_t elemSize, bool packedV = false)
{
    size_t const k = kPlaneBytes(numPages, layerConfig, elemSize);
    size_t const v = vPlaneBytes(numPages, layerConfig, elemSize, packedV);
    check::check(k <= std::numeric_limits<size_t>::max() - v, "KVCacheManager: layer allocation size overflow.");
    return k + v;
}

} // namespace

KVCacheManager::KVCacheManager(Config const& config, cudaStream_t stream)
    : mConfig(config)
{
    (void) stream;
    check::check(mConfig.kvCacheType == trt_edgellm::DataType::kHALF || mConfig.kvCacheType == trt_edgellm::DataType::kFP8
            || mConfig.kvCacheType == trt_edgellm::DataType::kINT8,
        "Unsupported KV cache dtype.");
    check::check(!mConfig.packedV || mConfig.kvCacheType == trt_edgellm::DataType::kINT8,
        "KVCacheManager: packed V rows need an INT8 KV cache.");
    check::check(mConfig.numAttentionLayers >= 0, "numAttentionLayers must be non-negative.");
    check::check(mConfig.maxBatchSize > 0, "maxBatchSize must be positive.");
    check::check(mConfig.maxSequenceLength > 0, "maxSequenceLength must be positive.");
    check::check(mConfig.maxSequenceLength <= kMAX_KV_CACHE_CAPACITY,
        "maxSequenceLength exceeds the largest value that remains int32 after page alignment.");
    check::check(static_cast<int32_t>(mConfig.layerConfigs.size()) == mConfig.numAttentionLayers,
        "layerConfigs size must equal numAttentionLayers.");

    // The no-argument APIs retain the full-engine geometry for compatibility. Active bounded layers
    // get separate physical geometry below and never masquerade as this full logical capacity.
    mCapPadded = computeMaxPagesPerSeq(mConfig.maxSequenceLength) * kTOKENS_PER_PAGE;

    // numPages defaults to the active-slot pages. A larger override retains pages across requests.
    int64_t const minimumActivePages = computeMinimumKvPoolPages(mConfig.maxBatchSize, mConfig.maxSequenceLength);
    check::check(minimumActivePages <= kMAX_KV_POOL_PAGES,
        "KVCacheManager: minimum active pages exceed the largest int32-addressable paged-KV pool.");
    if (mConfig.ringPages > 0)
    {
        check::check(mConfig.maxBatchSize == 1, "KVCacheManager: a ring pool needs a single-slot engine.");
        check::check(mConfig.initialMappedTokens == 0 && !mConfig.packedV && mConfig.kvSharingDonors.empty()
                && !mConfig.useBoundedSwaKVCache,
            "KVCacheManager: a ring pool cannot be combined with on-demand mapping, packed V, KV sharing or bounded SWA.");
        check::check(static_cast<int64_t>(mConfig.ringPages) < minimumActivePages,
            "KVCacheManager: a ring pool must be smaller than the full-capacity pool.");
        mNumPages = mConfig.ringPages;
    }
    else
    {
        check::check(mConfig.numPages == 0 || static_cast<int64_t>(mConfig.numPages) >= minimumActivePages,
            "KVCacheManager: Config::numPages (" + std::to_string(mConfig.numPages)
                + ") must be >= the minimum active pages (" + std::to_string(minimumActivePages) + ") when non-zero.");
        check::check(mConfig.numPages <= kMAX_KV_POOL_PAGES,
            "KVCacheManager: Config::numPages exceeds the largest supported paged-KV pool.");
        mNumPages = (mConfig.numPages == 0) ? static_cast<int32_t>(minimumActivePages) : mConfig.numPages;
    }

    std::optional<int32_t> boundedCapability;
    std::optional<int32_t> boundedCapPadded;
    for (int32_t i = 0; i < mConfig.numAttentionLayers; ++i)
    {
        KVLayerConfig const& lc = mConfig.layerConfigs[i];
        check::check(lc.numKVHeads > 0, "numKVHeads must be positive for layer " + std::to_string(i) + ".");
        check::check(lc.headDim > 0, "headDim must be positive for layer " + std::to_string(i) + ".");
        check::check(lc.kvCacheCapacity >= 0 && lc.kvCacheCapacity <= mConfig.maxSequenceLength,
            "kvCacheCapacity must be in [0, maxSequenceLength] for layer " + std::to_string(i) + ".");

        int32_t const resolvedCapacity = resolveKvCacheCapacity(lc.kvCacheCapacity, mConfig.maxSequenceLength);
        if (resolvedCapacity < mConfig.maxSequenceLength)
        {
            check::check(!boundedCapability.has_value() || *boundedCapability == resolvedCapacity,
                "KVCacheManager: all SWA-capable layers must use one common kv_cache_capacity.");
            boundedCapability = resolvedCapacity;
        }
    }
    if (boundedCapability.has_value())
    {
        int64_t const minimumSwaPages = computeMinimumSwaPoolPages(
            mConfig.maxBatchSize, *boundedCapability, mConfig.maxAppendTokens, mConfig.publicationLag);
        check::check(minimumSwaPages <= std::numeric_limits<int32_t>::max() && mConfig.numSwaPages >= minimumSwaPages,
            "KVCacheManager: numSwaPages must cover every active slot's private SWA pages.");
        int64_t const privatePages = computeSwaPrivatePagesPerSlot(*boundedCapability, kTOKENS_PER_PAGE,
            (static_cast<int64_t>(mConfig.maxAppendTokens) + kTOKENS_PER_PAGE - 1) / kTOKENS_PER_PAGE,
            mConfig.publicationLag);
        check::check(privatePages <= std::numeric_limits<int32_t>::max() / kTOKENS_PER_PAGE,
            "KVCacheManager: per-slot SWA capacity exceeds int32 range.");
        boundedCapPadded = static_cast<int32_t>(privatePages * kTOKENS_PER_PAGE);
        if (mConfig.useBoundedSwaKVCache)
        {
            mReducedKVCacheCapacity = boundedCapability;
        }
    }

    if (mConfig.packedV)
    {
        check::check(!boundedCapability.has_value() && mConfig.kvSharingDonors.empty(),
            "KVCacheManager: packed V rows do not support bounded SWA or KV sharing.");
        for (KVLayerConfig const& lc : mConfig.layerConfigs)
        {
            check::check(lc.headDim == kernel::kVInt4PackedChannels,
                "KVCacheManager: packed V rows need head_dim " + std::to_string(kernel::kVInt4PackedChannels) + ".");
        }
    }

    // Pure-Mamba / pure-recurrent models legitimately have zero attention layers.
    // Leave mLayerCaches empty and skip uniformity detection.
    if (mConfig.numAttentionLayers == 0)
    {
        mIsUniform = true;
        return;
    }

    size_t const elemSize = rt::utils::getTypeSize(mConfig.kvCacheType);
    char const* kvCacheTypeStr = (mConfig.kvCacheType == trt_edgellm::DataType::kHALF) ? "kHALF"
        : (mConfig.kvCacheType == trt_edgellm::DataType::kINT8)                         ? "kINT8"
                                                                                      : "kFP8";

    // Determine uniformity: check if all layers share the same numKVHeads and headDim.
    mIsUniform = true;
    for (int32_t i = 1; i < mConfig.numAttentionLayers; ++i)
    {
        if (mConfig.layerConfigs[i].numKVHeads != mConfig.layerConfigs[0].numKVHeads
            || mConfig.layerConfigs[i].headDim != mConfig.layerConfigs[0].headDim)
        {
            mIsUniform = false;
            break;
        }
    }

    bool growable = mConfig.initialMappedTokens > 0;
    if (growable && mConfig.maxBatchSize != 1)
    {
        LOG_WARNING("KVCacheManager: on-demand mapping needs a single-slot engine; allocating the full pool.");
        growable = false;
    }
    // Pages beyond the active slot's range are handed out for cross-request reuse and would be unmapped.
    if (growable && static_cast<int64_t>(mNumPages) != minimumActivePages)
    {
        LOG_WARNING("KVCacheManager: on-demand mapping cannot back retained pages (numPages %d, active %lld); "
                    "allocating the full pool.",
            mNumPages, static_cast<long long>(minimumActivePages));
        growable = false;
    }
    int device = 0;
    if (growable)
    {
        try
        {
            check::check(cudaGetDevice(&device) == cudaSuccess, "KVCacheManager: cudaGetDevice failed.");
            size_t const granule = VmmRegion::granularity(device);
            for (int32_t i = 0; i < mConfig.numAttentionLayers && growable; ++i)
            {
                KVLayerConfig const& lc = mConfig.layerConfigs[i];
                bool const reduced = mConfig.useBoundedSwaKVCache
                    && isReducedKvCacheCapacity(lc.kvCacheCapacity, mConfig.maxSequenceLength);
                if (!isKVSharingRecipient(i) && !reduced
                    && kPlaneBytes(mNumPages, lc, elemSize) % granule != 0)
                {
                    LOG_WARNING("KVCacheManager: layer %d pool half is not a multiple of the %zu-byte mapping granule; "
                                "allocating the full pool.",
                        i, granule);
                    growable = false;
                }
            }
        }
        catch (std::exception const& e)
        {
            LOG_WARNING("KVCacheManager: on-demand mapping unavailable (%s); allocating the full pool.", e.what());
            growable = false;
        }
    }
    int64_t const initialPages
        = std::min<int64_t>(mNumPages, (static_cast<int64_t>(mConfig.initialMappedTokens) + kTOKENS_PER_PAGE - 1) / kTOKENS_PER_PAGE);
    if (growable)
    {
        mRegions.resize(mConfig.numAttentionLayers);
        mMappedPages = static_cast<int32_t>(initialPages);
        mInitialPages = mMappedPages;
    }

    // Every layer owns a pool-shaped buffer [2, numPages_i, kTOKENS_PER_PAGE, H, D].
    size_t totalBytes = 0;
    mLayerCaches.reserve(mConfig.numAttentionLayers);
    mLayerCapPadded.reserve(mConfig.numAttentionLayers);
    mLayerNumPages.reserve(mConfig.numAttentionLayers);
    check::check(mConfig.kvSharingDonors.empty()
            || static_cast<int32_t>(mConfig.kvSharingDonors.size()) == mConfig.numAttentionLayers,
        "KVCacheManager: kvSharingDonors must be empty or have one entry per attention layer.");
    size_t sharedBytesSkipped = 0;
    for (int32_t i = 0; i < mConfig.numAttentionLayers; ++i)
    {
        KVLayerConfig const& lc = mConfig.layerConfigs[i];
        if (isKVSharingRecipient(i))
        {
            // The recipient reads its donor's pool (pipelineIO binds the donor's tensor), so a
            // pool of its own would never be read or written. Keep the donor's geometry for the
            // per-layer accessors and store an empty placeholder.
            int32_t const donor = mConfig.kvSharingDonors[i];
            check::check(donor >= 0 && donor < i && !isKVSharingRecipient(donor),
                "KVCacheManager: a KV-sharing donor must be an earlier layer that owns its pool.");
            KVLayerConfig const& dc = mConfig.layerConfigs[donor];
            check::check(dc.numKVHeads == lc.numKVHeads && dc.headDim == lc.headDim,
                "KVCacheManager: KV-sharing recipient and donor head shapes must match.");
            mLayerNumPages.push_back(mLayerNumPages[donor]);
            mLayerCapPadded.push_back(mLayerCapPadded[donor]);
            sharedBytesSkipped += computeLayerBytes(mLayerNumPages[donor], lc, elemSize, mConfig.packedV);
            mLayerCaches.emplace_back();
            continue;
        }
        bool const isReduced
            = mConfig.useBoundedSwaKVCache && isReducedKvCacheCapacity(lc.kvCacheCapacity, mConfig.maxSequenceLength);
        int32_t const layerNumPages = isReduced ? mConfig.numSwaPages : mNumPages;
        int32_t const layerCapPadded = isReduced ? *boundedCapPadded : mCapPadded;
        mLayerNumPages.push_back(layerNumPages);
        mLayerCapPadded.push_back(layerCapPadded);

        size_t const layerBytes = computeLayerBytes(layerNumPages, lc, elemSize, mConfig.packedV);
        check::check(totalBytes <= std::numeric_limits<size_t>::max() - layerBytes,
            "KVCacheManager: total allocation size overflow.");
        totalBytes += (growable && !isReduced) ? layerBytes / layerNumPages * mMappedPages : layerBytes;

        if (growable && !isReduced)
        {
            size_t const kPage = kPageBytes(i);
            size_t const vPage = vPageBytes(i);
            mRegions[i] = std::make_unique<VmmRegion>(
                kPage * static_cast<size_t>(layerNumPages), vPage * static_cast<size_t>(layerNumPages), device);
            check::check(mRegions[i]->growTo(
                             kPage * static_cast<size_t>(mMappedPages), vPage * static_cast<size_t>(mMappedPages)),
                "KVCacheManager: not enough device memory for the initial KV mapping.");
            mLayerCaches.emplace_back(rt::Tensor(mRegions[i]->base(),
                {2, layerNumPages, kTOKENS_PER_PAGE, lc.numKVHeads, lc.headDim}, DeviceType::kGPU,
                mConfig.kvCacheType, "KVCacheManager::layer_" + std::to_string(i)));
            continue;
        }
        if (mConfig.packedV)
        {
            mPackedStorage.emplace_back(rt::Tensor({static_cast<int64_t>(layerBytes)}, DeviceType::kGPU,
                trt_edgellm::DataType::kINT8, "KVCacheManager::packed_layer_" + std::to_string(i)));
            mLayerCaches.emplace_back(rt::Tensor(mPackedStorage.back().rawPointer(),
                {2, layerNumPages, kTOKENS_PER_PAGE, lc.numKVHeads, lc.headDim}, DeviceType::kGPU,
                mConfig.kvCacheType, "KVCacheManager::layer_" + std::to_string(i)));
            continue;
        }
        mLayerCaches.emplace_back(rt::Tensor({2, layerNumPages, kTOKENS_PER_PAGE, lc.numKVHeads, lc.headDim},
            DeviceType::kGPU, mConfig.kvCacheType, "KVCacheManager::layer_" + std::to_string(i)));
    }

    LOG_INFO("KVCacheManager(dtype=%s, layers=%d, uniform=%s) KV cache pool allocation: %zu bytes (%.2f MiB)",
        kvCacheTypeStr, mConfig.numAttentionLayers, mIsUniform ? "true" : "false", totalBytes,
        static_cast<float>(totalBytes) / (1024.0f * 1024.0f));
    if (sharedBytesSkipped > 0)
    {
        LOG_INFO("KVCacheManager: %zu bytes (%.2f MiB) not allocated for KV-sharing recipient layers.",
            sharedBytesSkipped, static_cast<float>(sharedBytesSkipped) / (1024.0f * 1024.0f));
    }
}

KVCacheManager::~KVCacheManager() noexcept {}

KVCacheManager::KVCacheManager(KVCacheManager&& other) noexcept
{
    mConfig = std::move(other.mConfig);
    mLayerCaches = std::move(other.mLayerCaches);
    mPackedStorage = std::move(other.mPackedStorage);
    mLayerCapPadded = std::move(other.mLayerCapPadded);
    mLayerNumPages = std::move(other.mLayerNumPages);
    mReducedKVCacheCapacity = other.mReducedKVCacheCapacity;
    mIsUniform = other.mIsUniform;
    mCapPadded = other.mCapPadded;
    mNumPages = other.mNumPages;
    mRegions = std::move(other.mRegions);
    mMappedPages = other.mMappedPages;
    mInitialPages = other.mInitialPages;

    other.mConfig = Config{};
    other.mMappedPages = 0;
    other.mInitialPages = 0;
    other.mIsUniform = true;
    other.mCapPadded = 0;
    other.mNumPages = 0;
    other.mReducedKVCacheCapacity.reset();
}

KVCacheManager& KVCacheManager::operator=(KVCacheManager&& other) noexcept
{
    if (this != &other)
    {
        mConfig = std::move(other.mConfig);
        mLayerCaches = std::move(other.mLayerCaches);
        mPackedStorage = std::move(other.mPackedStorage);
        mLayerCapPadded = std::move(other.mLayerCapPadded);
        mLayerNumPages = std::move(other.mLayerNumPages);
        mReducedKVCacheCapacity = other.mReducedKVCacheCapacity;
        mIsUniform = other.mIsUniform;
        mCapPadded = other.mCapPadded;
        mNumPages = other.mNumPages;
        mRegions = std::move(other.mRegions);
        mMappedPages = other.mMappedPages;
        mInitialPages = other.mInitialPages;

        other.mConfig = Config{};
        other.mMappedPages = 0;
        other.mInitialPages = 0;
        other.mIsUniform = true;
        other.mCapPadded = 0;
        other.mNumPages = 0;
        other.mReducedKVCacheCapacity.reset();
    }
    return *this;
}

bool KVCacheManager::isGrowable() const noexcept
{
    return !mRegions.empty();
}

int32_t KVCacheManager::mappedTokens() const noexcept
{
    return isGrowable() ? std::min(mMappedPages * kTOKENS_PER_PAGE, mConfig.maxSequenceLength) : mConfig.maxSequenceLength;
}

namespace
{

//! Host memory the kernel still counts as available (MemAvailable of /proc/meminfo), or -1 when it cannot be read.
int64_t hostMemAvailableBytes()
{
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    int64_t kb = 0;
    std::string unit;
    while (meminfo >> key >> kb >> unit)
    {
        if (key == "MemAvailable:")
        {
            return kb * 1024;
        }
    }
    return -1;
}

//! On an integrated (unified-memory) GPU the KV pages are system RAM, and a mapping succeeds until the machine is starved
//! (page cache thrashing, the OOM killer too late or never) instead of failing cleanly. Refuse a growth that would leave
//! less than EDGELLM_KV_MEM_RESERVE_MB (default 2048, 0 = off) of MemAvailable so the request fails with a clear error.
//! Discrete GPUs map device memory, which does not touch host RAM: always allowed.
bool hostMemoryAllowsKvGrowth(size_t extraBytes)
{
    static int const integrated = []() {
        int device = 0;
        int value = 0;
        if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&value, cudaDevAttrIntegrated, device) != cudaSuccess)
        {
            return 0;
        }
        return value;
    }();
    if (integrated == 0)
    {
        return true;
    }
    char const* value = std::getenv("EDGELLM_KV_MEM_RESERVE_MB");
    int64_t const reserveBytes = (value != nullptr ? std::atoll(value) : 2048) * 1024 * 1024;
    if (reserveBytes <= 0)
    {
        return true;
    }
    int64_t const available = hostMemAvailableBytes();
    if (available < 0)
    {
        return true;
    }
    if (available - static_cast<int64_t>(extraBytes) < reserveBytes)
    {
        LOG_WARNING("KVCacheManager: not mapping %.1f MiB more KV: %.1f MiB of host memory are available and %.1f MiB must stay free (EDGELLM_KV_MEM_RESERVE_MB).",
            extraBytes / 1048576.0, available / 1048576.0, reserveBytes / 1048576.0);
        return false;
    }
    return true;
}

} // namespace

bool KVCacheManager::ensureTokens(int32_t tokens) noexcept
{
    if (!isGrowable() || tokens <= mappedTokens())
    {
        return true;
    }
    int32_t const wantPages = std::min(mNumPages, (std::min(tokens, mConfig.maxSequenceLength) + kTOKENS_PER_PAGE - 1) / kTOKENS_PER_PAGE);
    if (!hostMemoryAllowsKvGrowth(bytesToMap(tokens)))
    {
        return false;
    }
    size_t const before = mRegions.size();
    std::vector<std::pair<size_t, size_t>> previous(before, {0, 0});
    for (size_t i = 0; i < before; ++i)
    {
        if (mRegions[i] == nullptr)
        {
            continue;
        }
        previous[i] = {mRegions[i]->mappedBytes(0), mRegions[i]->mappedBytes(1)};
        if (!mRegions[i]->growTo(kPageBytes(static_cast<int32_t>(i)) * static_cast<size_t>(wantPages),
                vPageBytes(static_cast<int32_t>(i)) * static_cast<size_t>(wantPages)))
        {
            for (size_t k = 0; k < i; ++k)
            {
                if (mRegions[k] != nullptr)
                {
                    mRegions[k]->shrinkTo(previous[k].first, previous[k].second);
                }
            }
            return false;
        }
    }
    mMappedPages = wantPages;
    return true;
}

size_t KVCacheManager::shrinkTokens(int32_t tokens) noexcept
{
    if (!isGrowable() || tokens >= mappedTokens())
    {
        return 0;
    }
    int32_t const keepPages = std::max(mInitialPages, (std::max(tokens, 0) + kTOKENS_PER_PAGE - 1) / kTOKENS_PER_PAGE);
    if (keepPages >= mMappedPages)
    {
        return 0;
    }
    size_t released = 0;
    for (size_t i = 0; i < mRegions.size(); ++i)
    {
        if (mRegions[i] == nullptr)
        {
            continue;
        }
        size_t const before = mRegions[i]->mappedTotal();
        mRegions[i]->shrinkTo(kPageBytes(static_cast<int32_t>(i)) * static_cast<size_t>(keepPages),
            vPageBytes(static_cast<int32_t>(i)) * static_cast<size_t>(keepPages));
        released += before - mRegions[i]->mappedTotal();
    }
    mMappedPages = keepPages;
    return released;
}

size_t KVCacheManager::bytesToMap(int32_t tokens) const noexcept
{
    if (!isGrowable() || tokens <= mappedTokens())
    {
        return 0;
    }
    int32_t const wantPages = std::min(mNumPages, (std::min(tokens, mConfig.maxSequenceLength) + kTOKENS_PER_PAGE - 1) / kTOKENS_PER_PAGE);
    size_t bytes = 0;
    for (size_t i = 0; i < mRegions.size(); ++i)
    {
        if (mRegions[i] == nullptr)
        {
            continue;
        }
        size_t const granule = mRegions[i]->granuleBytes();
        size_t const pageBytesOf[2] = {kPageBytes(static_cast<int32_t>(i)), vPageBytes(static_cast<int32_t>(i))};
        for (int half = 0; half < 2; ++half)
        {
            size_t const target
                = std::min((pageBytesOf[half] * static_cast<size_t>(wantPages) + granule - 1) / granule * granule,
                    half == 0 ? mRegions[i]->halfBytes() : mRegions[i]->secondHalfBytes());
            bytes += target - std::min(target, mRegions[i]->mappedBytes(half));
        }
    }
    return bytes;
}

size_t KVCacheManager::mappedBytes() const noexcept
{
    size_t const elemSize = rt::utils::getTypeSize(mConfig.kvCacheType);
    size_t bytes = 0;
    for (int32_t i = 0; i < mConfig.numAttentionLayers; ++i)
    {
        if (isKVSharingRecipient(i))
        {
            continue;
        }
        bytes += isGrowable() && mRegions[i] != nullptr
            ? mRegions[i]->mappedTotal()
            : computeLayerBytes(mLayerNumPages[i], mConfig.layerConfigs[i], elemSize, mConfig.packedV);
    }
    return bytes;
}

size_t KVCacheManager::capacityBytes() const noexcept
{
    size_t const elemSize = rt::utils::getTypeSize(mConfig.kvCacheType);
    size_t bytes = 0;
    for (int32_t i = 0; i < mConfig.numAttentionLayers; ++i)
    {
        if (!isKVSharingRecipient(i))
        {
            bytes += computeLayerBytes(mLayerNumPages[i], mConfig.layerConfigs[i], elemSize, mConfig.packedV);
        }
    }
    return bytes;
}

size_t KVCacheManager::kPageBytes(int32_t attnLayerIdx) const noexcept
{
    KVLayerConfig const& lc = mConfig.layerConfigs[attnLayerIdx];
    return static_cast<size_t>(kTOKENS_PER_PAGE) * lc.numKVHeads * lc.headDim * rt::utils::getTypeSize(mConfig.kvCacheType);
}

size_t KVCacheManager::vPageBytes(int32_t attnLayerIdx) const noexcept
{
    KVLayerConfig const& lc = mConfig.layerConfigs[attnLayerIdx];
    return mConfig.packedV ? static_cast<size_t>(kTOKENS_PER_PAGE) * lc.numKVHeads * kernel::kVInt4PackedUsedBytes
                           : kPageBytes(attnLayerIdx);
}

int32_t KVCacheManager::storageLayer(int32_t attnLayerIdx) const noexcept
{
    return isKVSharingRecipient(attnLayerIdx) ? mConfig.kvSharingDonors[attnLayerIdx] : attnLayerIdx;
}

bool KVCacheManager::isKVSharingRecipient(int32_t attnLayerIdx) const noexcept
{
    return !mConfig.kvSharingDonors.empty() && mConfig.kvSharingDonors[attnLayerIdx] >= 0;
}

rt::Tensor& KVCacheManager::getCombinedKVCache(int32_t attnLayerIdx) noexcept
{
    return mLayerCaches[storageLayer(attnLayerIdx)];
}

rt::Tensor const& KVCacheManager::getCombinedKVCache(int32_t attnLayerIdx) const noexcept
{
    return mLayerCaches[storageLayer(attnLayerIdx)];
}

void KVCacheManager::clear(cudaStream_t stream)
{
    for (size_t i = 0; i < mLayerCaches.size(); ++i)
    {
        rt::Tensor& cache = mLayerCaches[i];
        if (i < mRegions.size() && mRegions[i] != nullptr)
        {
            // Fork: a growable (on-demand mapped) layer backs only mMappedPages per half; the rest of its virtual
            // range is unmapped, so zero the mapped K and V spans only.
            auto* const base = static_cast<std::byte*>(cache.rawPointer());
            int32_t const attnLayerIdx = static_cast<int32_t>(i);
            CUDA_CHECK(cudaMemsetAsync(base, 0, kPageBytes(attnLayerIdx) * static_cast<size_t>(mMappedPages), stream));
            CUDA_CHECK(cudaMemsetAsync(base + mRegions[i]->halfBytes(), 0,
                vPageBytes(attnLayerIdx) * static_cast<size_t>(mMappedPages), stream));
            continue;
        }
        CUDA_CHECK(cudaMemsetAsync(cache.rawPointer(), 0, cache.getMemoryCapacity(), stream));
    }
}

std::pair<rt::Tensor, rt::Tensor> KVCacheManager::getSeparateKVCache(int32_t attnLayerIdx) const noexcept
{
    check::check(!mConfig.packedV, "KVCacheManager: a packed-V pool has no FP-shaped separate V view.");
    KVLayerConfig const& lc = mConfig.layerConfigs[attnLayerIdx];
    if (mConfig.useBoundedSwaKVCache && isReducedKvCacheCapacity(lc.kvCacheCapacity, mConfig.maxSequenceLength))
    {
        rt::Coords const poolHalfShape{numPages(attnLayerIdx), kTOKENS_PER_PAGE, lc.numKVHeads, lc.headDim};
        rt::Tensor kView(kPoolPtr(attnLayerIdx), poolHalfShape, DeviceType::kGPU, mConfig.kvCacheType);
        rt::Tensor vView(vPoolPtr(attnLayerIdx), poolHalfShape, DeviceType::kGPU, mConfig.kvCacheType);
        return {std::move(kView), std::move(vView)};
    }
    // K-half / V-half of the NHD pool [2, maxBatch, capPadded, H, D] are each a contiguous
    // [maxBatch, capPadded, H, D] view; kPoolPtr()/vPoolPtr() already carry the V-half offset.
    rt::Tensor kView(kPoolPtr(attnLayerIdx),
        {mConfig.maxBatchSize, mLayerCapPadded[attnLayerIdx], lc.numKVHeads, lc.headDim}, DeviceType::kGPU,
        mConfig.kvCacheType);
    rt::Tensor vView(vPoolPtr(attnLayerIdx),
        {mConfig.maxBatchSize, mLayerCapPadded[attnLayerIdx], lc.numKVHeads, lc.headDim}, DeviceType::kGPU,
        mConfig.kvCacheType);
    return {std::move(kView), std::move(vView)};
}

int32_t KVCacheManager::maxCapPadded() const noexcept
{
    return mCapPadded;
}

int32_t KVCacheManager::maxCapPadded(int32_t attnLayerIdx) const noexcept
{
    return mLayerCapPadded[attnLayerIdx];
}

int32_t KVCacheManager::numPages() const noexcept
{
    return mNumPages;
}

int32_t KVCacheManager::numPages(int32_t attnLayerIdx) const noexcept
{
    return mLayerNumPages[attnLayerIdx];
}

bool KVCacheManager::hasReducedKVCache() const noexcept
{
    return mReducedKVCacheCapacity.has_value();
}

std::optional<int32_t> KVCacheManager::reducedKVCacheCapacity() const noexcept
{
    return mReducedKVCacheCapacity;
}

void* KVCacheManager::kPoolPtr(int32_t attnLayerIdx) const noexcept
{
    return const_cast<void*>(mLayerCaches[storageLayer(attnLayerIdx)].rawPointer());
}

void* KVCacheManager::vPoolPtr(int32_t attnLayerIdx) const noexcept
{
    KVLayerConfig const& lc = mConfig.layerConfigs[attnLayerIdx];
    size_t const elemSize = rt::utils::getTypeSize(mConfig.kvCacheType);
    int64_t const kCacheElems
        = static_cast<int64_t>(numPages(attnLayerIdx)) * kTOKENS_PER_PAGE * lc.numKVHeads * lc.headDim;
    return static_cast<char*>(kPoolPtr(attnLayerIdx)) + kCacheElems * static_cast<int64_t>(elemSize);
}

KVLayerConfig const& KVCacheManager::getLayerConfig(int32_t attnLayerIdx) const noexcept
{
    return mConfig.layerConfigs[attnLayerIdx];
}

KVLayerStorageMetadata KVCacheManager::getLayerStorageMetadata(int32_t attnLayerIdx) const noexcept
{
    KVLayerConfig const& layer = mConfig.layerConfigs[attnLayerIdx];
    bool const reduced
        = mConfig.useBoundedSwaKVCache && isReducedKvCacheCapacity(layer.kvCacheCapacity, mConfig.maxSequenceLength);
    return {reduced ? KVCacheStorageKind::kReducedSwa : KVCacheStorageKind::kFull, numPages(attnLayerIdx),
        computeMaxPagesPerSeq(mConfig.maxSequenceLength), layer.numKVHeads, layer.headDim};
}

int32_t KVCacheManager::numLayers() const noexcept
{
    return mConfig.numAttentionLayers;
}

bool KVCacheManager::isUniform() const noexcept
{
    return mIsUniform;
}

KVCacheManager::Config const& KVCacheManager::getConfig() const noexcept
{
    return mConfig;
}

} // namespace rt
} // namespace trt_edgellm
