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

#include "runtime/state/contextCache/hybridSnapshotStorage.h"

#include "common/cudaMacros.h"
#include "common/pagedKvTypes.h"

#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace trt_edgellm::rt;
using trt_edgellm::DataType;

namespace
{

HybridCacheManager::Config makeHybridConfig()
{
    HybridCacheManager::Config config;
    config.layerIsAttention = {true, false, true, false};
    config.kvConfig = KVCacheManager::Config{/*.numAttentionLayers=*/2, /*.maxBatchSize=*/2,
        /*.maxSequenceLength=*/256, /*.layerConfigs=*/{KVLayerConfig{2, 4}, KVLayerConfig{1, 8}},
        /*.kvCacheType=*/DataType::kHALF, /*.numPages=*/8};
    config.recurrentConfig = RecurrentCommitPolicy::Config{/*.numRecurrentLayers=*/2, /*.maxBatchSize=*/2,
        /*.recurrentStateNumHeads=*/2, /*.recurrentStateHeadDim=*/3, /*.recurrentStateSize=*/4,
        /*.convDim=*/5, /*.convKernel=*/6, /*.maxIntermediateSeqLen=*/0,
        /*.recurrentStateType=*/DataType::kHALF, /*.convStateType=*/DataType::kHALF};
    config.maxBatchSize = 2;
    return config;
}

//! The Qwen4-Exp n-gram injection's convolution state: one auxiliary state on an arbitrary layer,
//! sized independently of the recurrent mixers'.
HybridCacheManager::Config makeHybridConfigWithAuxConvState()
{
    HybridCacheManager::Config config = makeHybridConfig();
    config.auxConvStateConfigs = {HybridCacheManager::AuxConvStateConfig{/*.absLayerIdx=*/1, /*.stateIdx=*/1,
        /*.convDim=*/7, /*.convWidth=*/9, /*.dataType=*/DataType::kHALF}};
    return config;
}

} // namespace

TEST(HybridSnapshotStorageTests, ReportsExactBytesPerSlot)
{
    HybridCacheManager::Config const config = makeHybridConfig();
    EXPECT_EQ(HybridSnapshotStorage::recurrentBytesPerSlot(config), 216U);
    EXPECT_EQ(HybridSnapshotStorage::partialKvBytesPerSlot(config.kvConfig), 8192U);
}

// Given two standalone conv layers and two resident rows, when row 1 is captured, cleared and
// restored through snapshot slot 0, then both histories return byte-exactly and row 0 is unchanged.
TEST(HybridSnapshotStorageTests, StandaloneConvSnapshotPreservesOtherRows)
{
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    HybridCacheManager::Config config = makeHybridConfig();
    config.layerIsAttention = {true, false, true, false};
    config.layerIsRecurrent = {false, false, false, false};
    config.recurrentConfig = {};
    config.fixedStateSpecs
        = {{StateKind::kConv, 1, Coords{5, 3}, DataType::kHALF}, {StateKind::kConv, 3, Coords{7, 3}, DataType::kHALF}};
    {
        HybridCacheManager cache(config, stream);
        HybridSnapshotStorage storage(cache, 1, 1);
        EXPECT_EQ(HybridSnapshotStorage::recurrentBytesPerSlot(config), (5U + 7U) * 3U * sizeof(half));
        auto& states = cache.getFixedSizeStateManager();
        for (int32_t i = 0; i < states.numStates(); ++i)
        {
            auto* data = static_cast<uint8_t*>(cache.getConvState(config.fixedStateSpecs[i].absLayerIdx).rawPointer());
            size_t const bytes = states.stateBytesPerSlot(i);
            CUDA_CHECK(cudaMemsetAsync(data, 0x31 + i, bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(data + bytes, 0x61 + i, bytes, stream));
        }
        storage.captureRecurrent(0, 1, stream);
        cache.clearResidentSlot(1, stream);
        for (int32_t i = 0; i < states.numStates(); ++i)
        {
            size_t const bytes = states.stateBytesPerSlot(i);
            Tensor row({static_cast<int64_t>(bytes)}, DeviceType::kCPU, DataType::kUINT8);
            CUDA_CHECK(cudaMemcpyAsync(row.rawPointer(), static_cast<uint8_t*>(states.state(i).rawPointer()) + bytes,
                bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            auto const* rowData = row.dataPointer<uint8_t>();
            EXPECT_TRUE(std::all_of(rowData, rowData + bytes, [](uint8_t value) { return value == 0; }));
        }
        storage.restoreRecurrent(0, 1, stream);
        for (int32_t i = 0; i < states.numStates(); ++i)
        {
            size_t const bytes = states.stateBytesPerSlot(i);
            Tensor rows({static_cast<int64_t>(2 * bytes)}, DeviceType::kCPU, DataType::kUINT8);
            CUDA_CHECK(cudaMemcpyAsync(
                rows.rawPointer(), states.state(i).rawPointer(), 2 * bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            auto const* rowData = rows.dataPointer<uint8_t>();
            EXPECT_TRUE(std::all_of(rowData, rowData + bytes, [i](uint8_t value) { return value == 0x31 + i; }));
            EXPECT_TRUE(
                std::all_of(rowData + bytes, rowData + 2 * bytes, [i](uint8_t value) { return value == 0x61 + i; }));
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// Given a cache manager carrying an auxiliary conv state, when the recurrent per-slot footprint is
// priced, then the auxiliary state is charged too -- a slot budget that ignored it would size the
// snapshot pool past the caller's declared device-memory ceiling.
TEST(HybridSnapshotStorageTests, PricesAuxiliaryConvStateIntoTheRecurrentSlot)
{
    HybridCacheManager::Config const config = makeHybridConfigWithAuxConvState();
    size_t const auxBytes = static_cast<size_t>(7 * 9) * sizeof(half);
    EXPECT_EQ(HybridSnapshotStorage::recurrentBytesPerSlot(config), 216U + auxBytes);
}

// Given a checkpoint taken while an auxiliary conv state held data, when the live slot is zeroed and
// then restored, then the auxiliary state comes back byte for byte. Without this a reused prefix
// resumes with the n-gram injection's convolution starting from zero mid-stream, which is silent:
// the shapes all match and only the first (width-1)*dilation outputs after the reuse point are wrong.
TEST(HybridSnapshotStorageTests, CaptureAndRestoreRoundTripsAuxiliaryConvState)
{
    cudaStream_t stream{};
    HybridCacheManager::Config const config = makeHybridConfigWithAuxConvState();
    HybridCacheManager cacheManager(config, stream);
    HybridSnapshotStorage storage(cacheManager, 2, 2);

    int32_t constexpr kBatchSlot{1};
    int32_t constexpr kSnapshotSlot{1};
    uint8_t constexpr kPattern{0x5A};
    ASSERT_EQ(cacheManager.numAuxConvStates(), 1);
    size_t const auxBytes = static_cast<size_t>(7 * 9) * sizeof(half);
    auto* aux = static_cast<uint8_t*>(cacheManager.getAuxConvState(0).rawPointer());
    CUDA_CHECK(cudaMemsetAsync(aux + kBatchSlot * auxBytes, kPattern, auxBytes, stream));

    storage.captureRecurrent(kSnapshotSlot, kBatchSlot, stream);
    storage.zeroRecurrent(kBatchSlot, stream);

    std::vector<uint8_t> cleared(auxBytes, kPattern);
    ASSERT_EQ(cudaMemcpy(cleared.data(), aux + kBatchSlot * auxBytes, auxBytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::all_of(cleared.begin(), cleared.end(), [](uint8_t value) { return value == 0U; }))
        << "zeroRecurrent must clear the auxiliary state, or the restore below proves nothing";

    storage.restoreRecurrent(kSnapshotSlot, kBatchSlot, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<uint8_t> restored(auxBytes);
    ASSERT_EQ(cudaMemcpy(restored.data(), aux + kBatchSlot * auxBytes, auxBytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::all_of(restored.begin(), restored.end(), [](uint8_t value) { return value == kPattern; }));
}

// Given two resident slots, when one is checkpointed and restored, then the other slot's auxiliary
// state is untouched -- the per-slot offset must be the auxiliary state's own, not the mixer's.
TEST(HybridSnapshotStorageTests, AuxiliaryConvStateRestoreLeavesOtherSlotsAlone)
{
    cudaStream_t stream{};
    HybridCacheManager::Config const config = makeHybridConfigWithAuxConvState();
    HybridCacheManager cacheManager(config, stream);
    HybridSnapshotStorage storage(cacheManager, 2, 2);

    uint8_t constexpr kKeptPattern{0x3C};
    size_t const auxBytes = static_cast<size_t>(7 * 9) * sizeof(half);
    auto* aux = static_cast<uint8_t*>(cacheManager.getAuxConvState(0).rawPointer());
    CUDA_CHECK(cudaMemsetAsync(aux, kKeptPattern, auxBytes, stream));
    CUDA_CHECK(cudaMemsetAsync(aux + auxBytes, 0x11, auxBytes, stream));

    storage.captureRecurrent(/*snapshotSlot=*/0, /*batchSlot=*/1, stream);
    storage.zeroRecurrent(/*batchSlot=*/1, stream);
    storage.restoreRecurrent(/*snapshotSlot=*/0, /*batchSlot=*/1, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<uint8_t> kept(auxBytes);
    ASSERT_EQ(cudaMemcpy(kept.data(), aux, auxBytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::all_of(kept.begin(), kept.end(), [](uint8_t value) { return value == kKeptPattern; }));
}

TEST(HybridSnapshotStorageTests, DraftKvRingIsCopiedWholeWithTheRecurrentSnapshot)
{
    cudaStream_t stream{};
    HybridCacheManager::Config const config = makeHybridConfig();
    HybridCacheManager cacheManager(config, stream);
    // A block drafter's attention-only cache whose pool is a small static ring (3 pages for any logical length).
    HybridCacheManager::Config draftConfig;
    draftConfig.layerTypes = {HybridCacheManager::LayerType::kAttention, HybridCacheManager::LayerType::kAttention};
    draftConfig.kvConfig = KVCacheManager::Config{/*.numAttentionLayers=*/2, /*.maxBatchSize=*/1,
        /*.maxSequenceLength=*/256, /*.layerConfigs=*/{KVLayerConfig{2, 4}, KVLayerConfig{2, 4}},
        /*.kvCacheType=*/DataType::kHALF, /*.numPages=*/3};
    draftConfig.mambaConfig = MambaCacheManager::Config{};
    draftConfig.maxBatchSize = 1;
    HybridCacheManager draftManager(draftConfig, stream);
    KVCacheManager& draftKv = draftManager.getKVCacheManager();

    size_t const slotBytes = HybridSnapshotStorage::draftRingBytesPerSlot(draftKv);
    EXPECT_EQ(slotBytes, 2U * (2U * 3 * kTOKENS_PER_PAGE * 2 * 4) * sizeof(half));

    HybridSnapshotStorage storage(cacheManager, 2, 2, &draftManager, 0, DataType::kHALF, SnapshotMemory::kDevice,
        /*draftKvRing=*/true);
    int32_t constexpr kSnapshotSlot{1};
    size_t const layerBytes = slotBytes / 2;
    for (int32_t layer = 0; layer < draftKv.numLayers(); ++layer)
    {
        CUDA_CHECK(cudaMemsetAsync(
            draftKv.getCombinedKVCache(layer).rawPointer(), 0x50 + layer, layerBytes, stream));
    }
    storage.captureRecurrent(kSnapshotSlot, 0, stream);
    // The ring moves on after the capture (decode continues and overwrites pages) ...
    for (int32_t layer = 0; layer < draftKv.numLayers(); ++layer)
    {
        CUDA_CHECK(cudaMemsetAsync(draftKv.getCombinedKVCache(layer).rawPointer(), 0x11, layerBytes, stream));
    }
    // ... and a hit brings the captured ring back, layer by layer.
    storage.restoreRecurrent(kSnapshotSlot, 1, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (int32_t layer = 0; layer < draftKv.numLayers(); ++layer)
    {
        std::vector<uint8_t> host(layerBytes);
        CUDA_CHECK(cudaMemcpy(
            host.data(), draftKv.getCombinedKVCache(layer).rawPointer(), layerBytes, cudaMemcpyDeviceToHost));
        for (size_t byte = 0; byte < host.size(); ++byte)
        {
            ASSERT_EQ(host[byte], 0x50 + layer) << "layer " << layer << " byte " << byte;
        }
    }
}

namespace
{
HybridCacheManager::Config makeRingDraftConfig(int32_t ringPages = 3, int32_t initialMappedTokens = 0)
{
    HybridCacheManager::Config draftConfig;
    draftConfig.layerTypes = {HybridCacheManager::LayerType::kAttention, HybridCacheManager::LayerType::kAttention};
    draftConfig.kvConfig = KVCacheManager::Config{/*.numAttentionLayers=*/2, /*.maxBatchSize=*/1,
        /*.maxSequenceLength=*/256, /*.layerConfigs=*/{KVLayerConfig{2, 4}, KVLayerConfig{2, 4}},
        /*.kvCacheType=*/DataType::kHALF, /*.numPages=*/ringPages};
    draftConfig.kvConfig.initialMappedTokens = initialMappedTokens;
    draftConfig.mambaConfig = MambaCacheManager::Config{};
    draftConfig.maxBatchSize = 1;
    return draftConfig;
}

void fillRing(HybridCacheManager& draft, uint8_t base, cudaStream_t stream)
{
    KVCacheManager& kv = draft.getKVCacheManager();
    size_t const layerBytes = HybridSnapshotStorage::draftRingBytesPerSlot(kv) / static_cast<size_t>(kv.numLayers());
    for (int32_t layer = 0; layer < kv.numLayers(); ++layer)
    {
        CUDA_CHECK(cudaMemsetAsync(kv.getCombinedKVCache(layer).rawPointer(), base + layer, layerBytes, stream));
    }
}

//! Every byte of every layer's ring equals base + layer.
void expectRing(HybridCacheManager& draft, uint8_t base, cudaStream_t stream)
{
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    KVCacheManager& kv = draft.getKVCacheManager();
    size_t const layerBytes = HybridSnapshotStorage::draftRingBytesPerSlot(kv) / static_cast<size_t>(kv.numLayers());
    for (int32_t layer = 0; layer < kv.numLayers(); ++layer)
    {
        std::vector<uint8_t> host(layerBytes);
        CUDA_CHECK(cudaMemcpy(host.data(), kv.getCombinedKVCache(layer).rawPointer(), layerBytes, cudaMemcpyDeviceToHost));
        for (size_t byte = 0; byte < host.size(); ++byte)
        {
            ASSERT_EQ(host[byte], static_cast<uint8_t>(base + layer)) << "layer " << layer << " byte " << byte;
        }
    }
}
} // namespace

TEST(HybridSnapshotStorageTests, DraftKvRingSlotsAreIndependent)
{
    cudaStream_t stream{};
    HybridCacheManager cacheManager(makeHybridConfig(), stream);
    HybridCacheManager draft(makeRingDraftConfig(), stream);
    HybridSnapshotStorage storage(
        cacheManager, 3, 1, &draft, 0, DataType::kHALF, SnapshotMemory::kDevice, /*draftKvRing=*/true);

    // Three different rings in three slots (first, middle and last slot index).
    for (int32_t slot : {0, 1, 2})
    {
        fillRing(draft, static_cast<uint8_t>(0x20 + 0x10 * slot), stream);
        storage.captureRecurrent(slot, 0, stream);
    }
    // Restoring in a different order returns each ring exactly, not its neighbour's.
    for (int32_t slot : {2, 0, 1})
    {
        fillRing(draft, 0x77, stream);
        storage.restoreRecurrent(slot, 1, stream);
        expectRing(draft, static_cast<uint8_t>(0x20 + 0x10 * slot), stream);
    }
}

TEST(HybridSnapshotStorageTests, DraftKvRingRoundTripsThroughPinnedHostMemory)
{
    cudaStream_t stream{};
    HybridCacheManager cacheManager(makeHybridConfig(), stream);
    HybridCacheManager draft(makeRingDraftConfig(), stream);
    HybridSnapshotStorage storage(
        cacheManager, 2, 1, &draft, 0, DataType::kHALF, SnapshotMemory::kPinnedHost, /*draftKvRing=*/true);
    fillRing(draft, 0x41, stream);
    storage.captureRecurrent(1, 0, stream);
    fillRing(draft, 0x09, stream);
    storage.restoreRecurrent(1, 1, stream);
    expectRing(draft, 0x41, stream);
}

TEST(HybridSnapshotStorageTests, DraftKvRingLeavesTheBaseRecurrentRoundTripIntact)
{
    cudaStream_t stream{};
    HybridCacheManager cacheManager(makeHybridConfig(), stream);
    HybridCacheManager draft(makeRingDraftConfig(), stream);
    HybridSnapshotStorage storage(
        cacheManager, 2, 1, &draft, 0, DataType::kHALF, SnapshotMemory::kDevice, /*draftKvRing=*/true);
    MambaCacheManager& mamba = cacheManager.getMambaCacheManager();
    size_t const recurrentBytes = static_cast<size_t>(2 * 3 * 4) * sizeof(half);
    CUDA_CHECK(cudaMemsetAsync(mamba.getRecurrentState(0).rawPointer(), 0x31, recurrentBytes, stream));
    fillRing(draft, 0x50, stream);
    storage.captureRecurrent(0, 0, stream);
    storage.zeroRecurrent(0, stream);
    fillRing(draft, 0x01, stream);
    storage.restoreRecurrent(0, 0, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<uint8_t> host(recurrentBytes);
    CUDA_CHECK(cudaMemcpy(host.data(), mamba.getRecurrentState(0).rawPointer(), recurrentBytes, cudaMemcpyDeviceToHost));
    for (uint8_t const byte : host)
    {
        ASSERT_EQ(byte, 0x31);
    }
    expectRing(draft, 0x50, stream);
}

TEST(HybridSnapshotStorageTests, WithoutARingFlagTheDraftPoolIsNotCopied)
{
    cudaStream_t stream{};
    HybridCacheManager cacheManager(makeHybridConfig(), stream);
    HybridCacheManager draft(makeRingDraftConfig(), stream);
    // The paired (MTP) form: draft partial-KV pages ride on the partial axis, nothing is captured with the recurrent slot.
    HybridSnapshotStorage storage(cacheManager, 2, 1, &draft, 0, DataType::kHALF, SnapshotMemory::kDevice, false);
    fillRing(draft, 0x60, stream);
    storage.captureRecurrent(0, 0, stream);
    fillRing(draft, 0x0A, stream);
    storage.restoreRecurrent(0, 0, stream);
    expectRing(draft, 0x0A, stream);
}

TEST(HybridSnapshotStorageTests, DraftKvRingWithoutRecurrentSlotsAllocatesNothingAndCopiesNothing)
{
    cudaStream_t stream{};
    HybridCacheManager cacheManager(makeHybridConfig(), stream);
    HybridCacheManager draft(makeRingDraftConfig(), stream);
    HybridSnapshotStorage storage(
        cacheManager, 0, 0, &draft, 0, DataType::kHALF, SnapshotMemory::kDevice, /*draftKvRing=*/true);
    EXPECT_EQ(storage.recurrentSlotCount(), 0);
    EXPECT_THROW(storage.captureRecurrent(0, 0, stream), std::runtime_error) << "no slot to capture into";
}

TEST(HybridSnapshotStorageTests, DraftKvRingNeedsTheDraftCacheAndAFixedPool)
{
    cudaStream_t stream{};
    HybridCacheManager cacheManager(makeHybridConfig(), stream);
    EXPECT_THROW((void) HybridSnapshotStorage(cacheManager, 2, 1, nullptr, 0, DataType::kHALF, SnapshotMemory::kDevice,
                     /*draftKvRing=*/true),
        std::runtime_error);

    // A pool mapped on demand (growable) has no fixed bytes to snapshot.
    HybridCacheManager::Config growable = makeRingDraftConfig(8, /*initialMappedTokens=*/4096);
    growable.kvConfig.layerConfigs = {KVLayerConfig{2, 256}, KVLayerConfig{2, 256}};
    growable.kvConfig.kvCacheType = DataType::kINT8;
    growable.kvConfig.numPages = 0;
    growable.kvConfig.maxSequenceLength = 16384;
    HybridCacheManager draft(growable, stream);
    EXPECT_THROW((void) HybridSnapshotStorage(cacheManager, 2, 1, &draft, 0, DataType::kHALF,
                     SnapshotMemory::kDevice, /*draftKvRing=*/true),
        std::runtime_error);
}

TEST(HybridSnapshotStorageTests, DraftRingBytesPerSlotCountsEveryLayerAndBothHalves)
{
    cudaStream_t stream{};
    HybridCacheManager::Config config = makeRingDraftConfig(5);
    config.kvConfig.layerConfigs = {KVLayerConfig{2, 4}, KVLayerConfig{1, 8}};
    HybridCacheManager draft(config, stream);
    size_t const expected = (2U * 5 * kTOKENS_PER_PAGE * (2 * 4) + 2U * 5 * kTOKENS_PER_PAGE * (1 * 8)) * sizeof(half);
    EXPECT_EQ(HybridSnapshotStorage::draftRingBytesPerSlot(draft.getKVCacheManager()), expected);
}

TEST(HybridSnapshotStorageTests, RejectsLiveRecurrentShapeDrift)
{
    cudaStream_t stream{};
    HybridCacheManager::Config const config = makeHybridConfig();
    HybridCacheManager cacheManager(config, stream);
    Tensor& recurrent = cacheManager.getRecurrentState(1);
    ASSERT_TRUE(recurrent.reshape({config.recurrentConfig.maxBatchSize, config.recurrentConfig.recurrentStateNumHeads,
        config.recurrentConfig.recurrentStateHeadDim, config.recurrentConfig.recurrentStateSize - 1}));

    EXPECT_THROW((void) HybridSnapshotStorage(cacheManager, 2, 2), std::runtime_error);
}

TEST(HybridSnapshotStorageTests, RejectsLiveKvPageGeometryDrift)
{
    cudaStream_t stream{};
    HybridCacheManager::Config const config = makeHybridConfig();
    HybridCacheManager cacheManager(config, stream);
    KVCacheManager& kv = cacheManager.getKVCacheManager();
    KVLayerConfig const& layerConfig = kv.getLayerConfig(0);
    Tensor& pool = kv.getCombinedKVCache(0);
    ASSERT_TRUE(pool.reshape({2, kv.numPages(), kTOKENS_PER_PAGE / 2, layerConfig.numKVHeads, layerConfig.headDim}));

    EXPECT_THROW((void) HybridSnapshotStorage(cacheManager, 2, 2), std::runtime_error);
}

TEST(HybridSnapshotStorageTests, CaptureAndRestoreAreByteExactWithExtraRetainedPages)
{
    cudaStream_t stream{};
    HybridCacheManager::Config const config = makeHybridConfig();
    HybridCacheManager cacheManager(config, stream);
    HybridSnapshotStorage storage(cacheManager, 2, 2);

    int32_t constexpr kBatchSlot{1};
    int32_t constexpr kSnapshotSlot{1};
    std::vector<int32_t> recurrentLayers;
    for (int32_t i = 0; i < static_cast<int32_t>(config.layerIsAttention.size()); ++i)
    {
        if (!config.layerIsAttention[i])
        {
            recurrentLayers.push_back(i);
        }
    }
    size_t const recurrentBytes = static_cast<size_t>(2 * 3 * 4) * sizeof(half);
    size_t const convBytes = static_cast<size_t>(5 * 6) * sizeof(half);
    for (int32_t layer = 0; layer < static_cast<int32_t>(recurrentLayers.size()); ++layer)
    {
        int32_t const absIdx = recurrentLayers[layer];
        uint8_t const recurrentPattern = static_cast<uint8_t>(0x31 + layer);
        uint8_t const convPattern = static_cast<uint8_t>(0x61 + layer);
        auto* recurrent = static_cast<uint8_t*>(cacheManager.getRecurrentState(absIdx).rawPointer());
        auto* conv = static_cast<uint8_t*>(cacheManager.getConvState(absIdx).rawPointer());
        CUDA_CHECK(cudaMemsetAsync(recurrent + kBatchSlot * recurrentBytes, recurrentPattern, recurrentBytes, stream));
        CUDA_CHECK(cudaMemsetAsync(conv + kBatchSlot * convBytes, convPattern, convBytes, stream));
    }

    storage.captureRecurrent(kSnapshotSlot, kBatchSlot, stream);
    storage.zeroRecurrent(kBatchSlot, stream);
    storage.restoreRecurrent(kSnapshotSlot, kBatchSlot, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    for (int32_t layer = 0; layer < static_cast<int32_t>(recurrentLayers.size()); ++layer)
    {
        int32_t const absIdx = recurrentLayers[layer];
        std::vector<uint8_t> recurrentHost(recurrentBytes);
        std::vector<uint8_t> convHost(convBytes);
        auto const* recurrent = static_cast<uint8_t const*>(cacheManager.getRecurrentState(absIdx).rawPointer());
        auto const* conv = static_cast<uint8_t const*>(cacheManager.getConvState(absIdx).rawPointer());
        ASSERT_EQ(cudaMemcpy(recurrentHost.data(), recurrent + kBatchSlot * recurrentBytes, recurrentBytes,
                      cudaMemcpyDeviceToHost),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(convHost.data(), conv + kBatchSlot * convBytes, convBytes, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_TRUE(std::all_of(recurrentHost.begin(), recurrentHost.end(),
            [layer](uint8_t value) { return value == static_cast<uint8_t>(0x31 + layer); }));
        EXPECT_TRUE(std::all_of(convHost.begin(), convHost.end(),
            [layer](uint8_t value) { return value == static_cast<uint8_t>(0x61 + layer); }));
    }

    int32_t constexpr kSourcePage{7};
    int32_t constexpr kDestinationPage{0};
    int32_t constexpr kValidTokens{17};
    KVCacheManager& kv = cacheManager.getKVCacheManager();
    for (int32_t layer = 0; layer < kv.numLayers(); ++layer)
    {
        KVLayerConfig const& layerConfig = kv.getLayerConfig(layer);
        size_t const tokenBytes = static_cast<size_t>(layerConfig.numKVHeads * layerConfig.headDim) * sizeof(half);
        size_t const pageBytes = tokenBytes * static_cast<size_t>(kTOKENS_PER_PAGE);
        auto* keys = static_cast<uint8_t*>(kv.kPoolPtr(layer));
        auto* values = static_cast<uint8_t*>(kv.vPoolPtr(layer));
        CUDA_CHECK(
            cudaMemsetAsync(keys + kSourcePage * pageBytes, static_cast<uint8_t>(0x21 + layer), pageBytes, stream));
        CUDA_CHECK(
            cudaMemsetAsync(values + kSourcePage * pageBytes, static_cast<uint8_t>(0x71 + layer), pageBytes, stream));
        CUDA_CHECK(cudaMemsetAsync(keys + kDestinationPage * pageBytes, 0, pageBytes, stream));
        CUDA_CHECK(cudaMemsetAsync(values + kDestinationPage * pageBytes, 0, pageBytes, stream));
    }

    storage.capturePartialKv(kSnapshotSlot, kSourcePage, kValidTokens, stream);
    for (int32_t layer = 0; layer < kv.numLayers(); ++layer)
    {
        KVLayerConfig const& layerConfig = kv.getLayerConfig(layer);
        size_t const pageBytes = static_cast<size_t>(layerConfig.numKVHeads * layerConfig.headDim) * sizeof(half)
            * static_cast<size_t>(kTOKENS_PER_PAGE);
        CUDA_CHECK(
            cudaMemsetAsync(static_cast<uint8_t*>(kv.kPoolPtr(layer)) + kSourcePage * pageBytes, 0, pageBytes, stream));
        CUDA_CHECK(
            cudaMemsetAsync(static_cast<uint8_t*>(kv.vPoolPtr(layer)) + kSourcePage * pageBytes, 0, pageBytes, stream));
    }
    storage.restorePartialKv(kSnapshotSlot, kDestinationPage, kValidTokens, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    for (int32_t layer = 0; layer < kv.numLayers(); ++layer)
    {
        KVLayerConfig const& layerConfig = kv.getLayerConfig(layer);
        size_t const tokenBytes = static_cast<size_t>(layerConfig.numKVHeads * layerConfig.headDim) * sizeof(half);
        size_t const pageBytes = tokenBytes * static_cast<size_t>(kTOKENS_PER_PAGE);
        size_t const copiedBytes = tokenBytes * static_cast<size_t>(kValidTokens);
        std::vector<uint8_t> keyHost(pageBytes);
        std::vector<uint8_t> valueHost(pageBytes);
        ASSERT_EQ(
            cudaMemcpy(keyHost.data(), static_cast<uint8_t const*>(kv.kPoolPtr(layer)) + kDestinationPage * pageBytes,
                pageBytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(valueHost.data(), static_cast<uint8_t const*>(kv.vPoolPtr(layer)) + kDestinationPage * pageBytes,
                pageBytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
        for (size_t byte = 0; byte < pageBytes; ++byte)
        {
            EXPECT_EQ(keyHost[byte], byte < copiedBytes ? static_cast<uint8_t>(0x21 + layer) : 0U);
            EXPECT_EQ(valueHost[byte], byte < copiedBytes ? static_cast<uint8_t>(0x71 + layer) : 0U);
        }
    }
}

TEST(HybridSnapshotStorageTests, BoundaryHiddenCaptureAndRestoreIsByteExact)
{
    cudaStream_t stream{};
    HybridCacheManager::Config const config = makeHybridConfig();
    HybridCacheManager cacheManager(config, stream);
    int32_t constexpr kBoundaryHiddenDim{8};
    int32_t constexpr kBatch{2};
    int32_t constexpr kSeq{3};
    HybridSnapshotStorage storage(
        cacheManager, 2, 2, /*draftCacheManager=*/nullptr, kBoundaryHiddenDim, DataType::kHALF);
    ASSERT_EQ(storage.boundaryHiddenDim(), kBoundaryHiddenDim);

    size_t const rowBytes = static_cast<size_t>(kBoundaryHiddenDim) * sizeof(half);
    Tensor source({kBatch * kSeq, kBoundaryHiddenDim}, trt_edgellm::rt::DeviceType::kGPU, DataType::kHALF,
        "boundaryHiddenSource");
    Tensor destination(
        {kBatch * kSeq, kBoundaryHiddenDim}, trt_edgellm::rt::DeviceType::kGPU, DataType::kHALF, "boundaryHiddenDest");

    int32_t constexpr kSourceBatch{1};
    int32_t constexpr kSourcePosition{2};
    int32_t constexpr kSnapshotSlot{1};
    int32_t constexpr kDestBatch{0};
    int32_t constexpr kDestPosition{1};
    int32_t const sourceRow = kSourceBatch * kSeq + kSourcePosition;
    int32_t const destRow = kDestBatch * kSeq + kDestPosition;
    size_t const sourceOffset = static_cast<size_t>(sourceRow) * rowBytes;
    size_t const destOffset = static_cast<size_t>(destRow) * rowBytes;

    CUDA_CHECK(cudaMemsetAsync(source.rawPointer(), 0, static_cast<size_t>(kBatch * kSeq) * rowBytes, stream));
    CUDA_CHECK(cudaMemsetAsync(static_cast<uint8_t*>(source.rawPointer()) + sourceOffset, 0x5A, rowBytes, stream));
    CUDA_CHECK(cudaMemsetAsync(destination.rawPointer(), 0, static_cast<size_t>(kBatch * kSeq) * rowBytes, stream));

    storage.captureBoundaryHidden(kSnapshotSlot, source, sourceRow, stream);
    CUDA_CHECK(cudaMemsetAsync(source.rawPointer(), 0, static_cast<size_t>(kBatch * kSeq) * rowBytes, stream));
    storage.restoreBoundaryHidden(kSnapshotSlot, destination, destRow, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<uint8_t> destHost(static_cast<size_t>(kBatch * kSeq) * rowBytes);
    ASSERT_EQ(
        cudaMemcpy(destHost.data(), destination.rawPointer(), destHost.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    for (size_t byte = 0; byte < destHost.size(); ++byte)
    {
        bool const inRestoredRow = byte >= destOffset && byte < destOffset + rowBytes;
        EXPECT_EQ(destHost[byte], inRestoredRow ? 0x5AU : 0U);
    }
}

TEST(HybridSnapshotStorageTests, DisabledBoundaryAndDraftMethodsThrow)
{
    cudaStream_t stream{};
    HybridCacheManager::Config const config = makeHybridConfig();
    HybridCacheManager cacheManager(config, stream);
    HybridSnapshotStorage storage(cacheManager, 2, 2);
    EXPECT_EQ(storage.boundaryHiddenDim(), 0);

    Tensor hidden({6, 8}, trt_edgellm::rt::DeviceType::kGPU, DataType::kHALF, "hidden");
    EXPECT_THROW(storage.captureBoundaryHidden(0, hidden, 0, stream), std::runtime_error);
    EXPECT_THROW(storage.restoreBoundaryHidden(0, hidden, 0, stream), std::runtime_error);
    EXPECT_THROW(storage.capturePartialKv(0, /*base=*/0, /*draft=*/0, 4, stream), std::runtime_error);
    EXPECT_THROW(storage.restorePartialKv(0, /*base=*/0, /*draft=*/0, 4, stream), std::runtime_error);
}

TEST(HybridSnapshotStorageTests, PairedBaseAndDraftPartialKvRoundTrip)
{
    cudaStream_t stream{};
    HybridCacheManager::Config const config = makeHybridConfig();
    HybridCacheManager baseCache(config, stream);
    HybridCacheManager draftCache(config, stream);
    HybridSnapshotStorage storage(baseCache, 2, 2, &draftCache);

    int32_t constexpr kSnapshotSlot{1};
    int32_t constexpr kSourcePage{7};
    int32_t constexpr kDestinationPage{0};
    int32_t constexpr kValidTokens{17};

    auto fillPools = [&](HybridCacheManager& cache, uint8_t keyBase, uint8_t valueBase) {
        KVCacheManager& kv = cache.getKVCacheManager();
        for (int32_t layer = 0; layer < kv.numLayers(); ++layer)
        {
            KVLayerConfig const& layerConfig = kv.getLayerConfig(layer);
            size_t const pageBytes = static_cast<size_t>(layerConfig.numKVHeads * layerConfig.headDim) * sizeof(half)
                * static_cast<size_t>(kTOKENS_PER_PAGE);
            auto* keys = static_cast<uint8_t*>(kv.kPoolPtr(layer));
            auto* values = static_cast<uint8_t*>(kv.vPoolPtr(layer));
            CUDA_CHECK(cudaMemsetAsync(
                keys + kSourcePage * pageBytes, static_cast<uint8_t>(keyBase + layer), pageBytes, stream));
            CUDA_CHECK(cudaMemsetAsync(
                values + kSourcePage * pageBytes, static_cast<uint8_t>(valueBase + layer), pageBytes, stream));
            CUDA_CHECK(cudaMemsetAsync(keys + kDestinationPage * pageBytes, 0, pageBytes, stream));
            CUDA_CHECK(cudaMemsetAsync(values + kDestinationPage * pageBytes, 0, pageBytes, stream));
        }
    };
    fillPools(baseCache, 0x21, 0x71);
    fillPools(draftCache, 0x31, 0x81);

    storage.capturePartialKv(kSnapshotSlot, kSourcePage, kSourcePage, kValidTokens, stream);
    auto zeroSource = [&](HybridCacheManager& cache) {
        KVCacheManager& kv = cache.getKVCacheManager();
        for (int32_t layer = 0; layer < kv.numLayers(); ++layer)
        {
            KVLayerConfig const& layerConfig = kv.getLayerConfig(layer);
            size_t const pageBytes = static_cast<size_t>(layerConfig.numKVHeads * layerConfig.headDim) * sizeof(half)
                * static_cast<size_t>(kTOKENS_PER_PAGE);
            CUDA_CHECK(cudaMemsetAsync(
                static_cast<uint8_t*>(kv.kPoolPtr(layer)) + kSourcePage * pageBytes, 0, pageBytes, stream));
            CUDA_CHECK(cudaMemsetAsync(
                static_cast<uint8_t*>(kv.vPoolPtr(layer)) + kSourcePage * pageBytes, 0, pageBytes, stream));
        }
    };
    zeroSource(baseCache);
    zeroSource(draftCache);
    storage.restorePartialKv(kSnapshotSlot, kDestinationPage, kDestinationPage, kValidTokens, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    auto verify = [&](HybridCacheManager& cache, uint8_t keyBase, uint8_t valueBase) {
        KVCacheManager& kv = cache.getKVCacheManager();
        for (int32_t layer = 0; layer < kv.numLayers(); ++layer)
        {
            KVLayerConfig const& layerConfig = kv.getLayerConfig(layer);
            size_t const tokenBytes = static_cast<size_t>(layerConfig.numKVHeads * layerConfig.headDim) * sizeof(half);
            size_t const pageBytes = tokenBytes * static_cast<size_t>(kTOKENS_PER_PAGE);
            size_t const copiedBytes = tokenBytes * static_cast<size_t>(kValidTokens);
            std::vector<uint8_t> keyHost(pageBytes);
            std::vector<uint8_t> valueHost(pageBytes);
            ASSERT_EQ(cudaMemcpy(keyHost.data(),
                          static_cast<uint8_t const*>(kv.kPoolPtr(layer)) + kDestinationPage * pageBytes, pageBytes,
                          cudaMemcpyDeviceToHost),
                cudaSuccess);
            ASSERT_EQ(cudaMemcpy(valueHost.data(),
                          static_cast<uint8_t const*>(kv.vPoolPtr(layer)) + kDestinationPage * pageBytes, pageBytes,
                          cudaMemcpyDeviceToHost),
                cudaSuccess);
            for (size_t byte = 0; byte < pageBytes; ++byte)
            {
                EXPECT_EQ(keyHost[byte], byte < copiedBytes ? static_cast<uint8_t>(keyBase + layer) : 0U);
                EXPECT_EQ(valueHost[byte], byte < copiedBytes ? static_cast<uint8_t>(valueBase + layer) : 0U);
            }
        }
    };
    verify(baseCache, 0x21, 0x71);
    verify(draftCache, 0x31, 0x81);
}

namespace
{

class HybridSnapshotMemoryTests : public ::testing::TestWithParam<SnapshotMemory>
{
};

size_t recurrentSlotBytes()
{
    return static_cast<size_t>(2 * 3 * 4) * sizeof(half);
}

size_t convSlotBytes()
{
    return static_cast<size_t>(5 * 6) * sizeof(half);
}

void fillBatchSlot(HybridCacheManager& cacheManager, int32_t batchSlot, uint8_t pattern, cudaStream_t stream)
{
    MambaCacheManager& mamba = cacheManager.getMambaCacheManager();
    for (int32_t layer = 0; layer < mamba.numLayers(); ++layer)
    {
        CUDA_CHECK(cudaMemsetAsync(static_cast<uint8_t*>(mamba.getRecurrentState(layer).rawPointer())
                + static_cast<size_t>(batchSlot) * recurrentSlotBytes(),
            pattern + layer, recurrentSlotBytes(), stream));
        CUDA_CHECK(cudaMemsetAsync(static_cast<uint8_t*>(mamba.getConvState(layer).rawPointer())
                + static_cast<size_t>(batchSlot) * convSlotBytes(),
            pattern + 16 + layer, convSlotBytes(), stream));
    }
}

//! True when every byte of the batch slot holds the pattern that fillBatchSlot wrote.
bool batchSlotHolds(HybridCacheManager& cacheManager, int32_t batchSlot, uint8_t pattern)
{
    MambaCacheManager& mamba = cacheManager.getMambaCacheManager();
    for (int32_t layer = 0; layer < mamba.numLayers(); ++layer)
    {
        std::vector<uint8_t> recurrent(recurrentSlotBytes());
        std::vector<uint8_t> conv(convSlotBytes());
        CUDA_CHECK(cudaMemcpy(recurrent.data(),
            static_cast<uint8_t const*>(mamba.getRecurrentState(layer).rawPointer())
                + static_cast<size_t>(batchSlot) * recurrentSlotBytes(),
            recurrentSlotBytes(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(conv.data(),
            static_cast<uint8_t const*>(mamba.getConvState(layer).rawPointer())
                + static_cast<size_t>(batchSlot) * convSlotBytes(),
            convSlotBytes(), cudaMemcpyDeviceToHost));
        auto const holds = [](std::vector<uint8_t> const& bytes, uint8_t value)
        { return std::all_of(bytes.begin(), bytes.end(), [value](uint8_t byte) { return byte == value; }); };
        if (!holds(recurrent, static_cast<uint8_t>(pattern + layer)) || !holds(conv, static_cast<uint8_t>(pattern + 16 + layer)))
        {
            return false;
        }
    }
    return true;
}

} // namespace

INSTANTIATE_TEST_SUITE_P(Memory, HybridSnapshotMemoryTests,
    ::testing::Values(SnapshotMemory::kDevice, SnapshotMemory::kPinnedHost),
    [](::testing::TestParamInfo<SnapshotMemory> const& info)
    { return info.param == SnapshotMemory::kDevice ? "Device" : "PinnedHost"; });

TEST_P(HybridSnapshotMemoryTests, ReportsItsMemoryKind)
{
    cudaStream_t stream{};
    HybridCacheManager cacheManager(makeHybridConfig(), stream);
    HybridSnapshotStorage storage(cacheManager, 2, 2, nullptr, 0, DataType::kHALF, GetParam());
    EXPECT_EQ(storage.memory(), GetParam());
}

TEST_P(HybridSnapshotMemoryTests, RecurrentRoundTripIntoADifferentBatchSlot)
{
    cudaStream_t stream{};
    HybridCacheManager cacheManager(makeHybridConfig(), stream);
    HybridSnapshotStorage storage(cacheManager, 3, 1, nullptr, 0, DataType::kHALF, GetParam());
    fillBatchSlot(cacheManager, 0, 0x31, stream);
    storage.captureRecurrent(2, 0, stream);
    fillBatchSlot(cacheManager, 0, 0x55, stream);
    storage.restoreRecurrent(2, 1, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_TRUE(batchSlotHolds(cacheManager, 1, 0x31));
    EXPECT_TRUE(batchSlotHolds(cacheManager, 0, 0x55));
}

TEST_P(HybridSnapshotMemoryTests, SnapshotSlotsKeepTheirOwnContentsAndAreImmutable)
{
    cudaStream_t stream{};
    HybridCacheManager cacheManager(makeHybridConfig(), stream);
    HybridSnapshotStorage storage(cacheManager, 3, 1, nullptr, 0, DataType::kHALF, GetParam());
    fillBatchSlot(cacheManager, 0, 0x10, stream);
    storage.captureRecurrent(0, 0, stream);
    fillBatchSlot(cacheManager, 0, 0x20, stream);
    storage.captureRecurrent(1, 0, stream);
    fillBatchSlot(cacheManager, 0, 0x30, stream);
    storage.captureRecurrent(2, 0, stream);
    fillBatchSlot(cacheManager, 0, 0x70, stream);
    for (int32_t slot : {1, 2, 0})
    {
        storage.restoreRecurrent(slot, 1, stream);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_TRUE(batchSlotHolds(cacheManager, 1, static_cast<uint8_t>(0x10 * (slot + 1)))) << "snapshot slot " << slot;
    }
}

TEST_P(HybridSnapshotMemoryTests, RestoreAfterZeroingTheLiveStateGivesTheCapturedState)
{
    cudaStream_t stream{};
    HybridCacheManager cacheManager(makeHybridConfig(), stream);
    HybridSnapshotStorage storage(cacheManager, 2, 1, nullptr, 0, DataType::kHALF, GetParam());
    fillBatchSlot(cacheManager, 1, 0x41, stream);
    storage.captureRecurrent(1, 1, stream);
    storage.zeroRecurrent(1, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_FALSE(batchSlotHolds(cacheManager, 1, 0x41));
    storage.restoreRecurrent(1, 1, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_TRUE(batchSlotHolds(cacheManager, 1, 0x41));
}

TEST_P(HybridSnapshotMemoryTests, PartialKvKeepsTheValidTokensOnlyAndLeavesTheRestOfThePage)
{
    cudaStream_t stream{};
    HybridCacheManager cacheManager(makeHybridConfig(), stream);
    HybridSnapshotStorage storage(cacheManager, 1, 2, nullptr, 0, DataType::kHALF, GetParam());
    KVCacheManager& kv = cacheManager.getKVCacheManager();
    int32_t constexpr kSource{5};
    int32_t constexpr kDestination{2};
    for (int32_t validTokens : {1, 17, kTOKENS_PER_PAGE})
    {
        for (int32_t layer = 0; layer < kv.numLayers(); ++layer)
        {
            KVLayerConfig const& layerConfig = kv.getLayerConfig(layer);
            size_t const pageBytes
                = static_cast<size_t>(layerConfig.numKVHeads * layerConfig.headDim) * sizeof(half) * kTOKENS_PER_PAGE;
            CUDA_CHECK(cudaMemsetAsync(
                static_cast<uint8_t*>(kv.kPoolPtr(layer)) + kSource * pageBytes, 0x21 + layer, pageBytes, stream));
            CUDA_CHECK(cudaMemsetAsync(
                static_cast<uint8_t*>(kv.vPoolPtr(layer)) + kSource * pageBytes, 0x71 + layer, pageBytes, stream));
            CUDA_CHECK(cudaMemsetAsync(static_cast<uint8_t*>(kv.kPoolPtr(layer)) + kDestination * pageBytes, 0x01, pageBytes, stream));
            CUDA_CHECK(cudaMemsetAsync(static_cast<uint8_t*>(kv.vPoolPtr(layer)) + kDestination * pageBytes, 0x01, pageBytes, stream));
        }
        storage.capturePartialKv(1, kSource, validTokens, stream);
        storage.restorePartialKv(1, kDestination, validTokens, stream);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        for (int32_t layer = 0; layer < kv.numLayers(); ++layer)
        {
            KVLayerConfig const& layerConfig = kv.getLayerConfig(layer);
            size_t const tokenBytes = static_cast<size_t>(layerConfig.numKVHeads * layerConfig.headDim) * sizeof(half);
            size_t const pageBytes = tokenBytes * kTOKENS_PER_PAGE;
            std::vector<uint8_t> keys(pageBytes);
            CUDA_CHECK(cudaMemcpy(keys.data(), static_cast<uint8_t const*>(kv.kPoolPtr(layer)) + kDestination * pageBytes,
                pageBytes, cudaMemcpyDeviceToHost));
            for (size_t byte = 0; byte < pageBytes; ++byte)
            {
                ASSERT_EQ(keys[byte], byte < tokenBytes * validTokens ? 0x21 + layer : 0x01)
                    << "valid tokens " << validTokens << " layer " << layer << " byte " << byte;
            }
        }
    }
}

TEST_P(HybridSnapshotMemoryTests, BoundaryHiddenRoundTrip)
{
    cudaStream_t stream{};
    HybridCacheManager cacheManager(makeHybridConfig(), stream);
    int32_t constexpr kHidden{16};
    HybridSnapshotStorage storage(cacheManager, 2, 1, nullptr, kHidden, DataType::kHALF, GetParam());
    Tensor source({4, kHidden}, trt_edgellm::rt::DeviceType::kGPU, DataType::kHALF, "boundarySource");
    Tensor destination({4, kHidden}, trt_edgellm::rt::DeviceType::kGPU, DataType::kHALF, "boundaryDestination");
    CUDA_CHECK(cudaMemset(source.rawPointer(), 0x3C, source.getMemoryCapacity()));
    CUDA_CHECK(cudaMemset(destination.rawPointer(), 0, destination.getMemoryCapacity()));
    storage.captureBoundaryHidden(1, source, 3, stream);
    storage.restoreBoundaryHidden(1, destination, 2, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<uint8_t> host(destination.getMemoryCapacity());
    CUDA_CHECK(cudaMemcpy(host.data(), destination.rawPointer(), host.size(), cudaMemcpyDeviceToHost));
    size_t const rowBytes = kHidden * sizeof(half);
    for (size_t byte = 0; byte < host.size(); ++byte)
    {
        EXPECT_EQ(host[byte], byte / rowBytes == 2 ? 0x3C : 0) << "byte " << byte;
    }
}
