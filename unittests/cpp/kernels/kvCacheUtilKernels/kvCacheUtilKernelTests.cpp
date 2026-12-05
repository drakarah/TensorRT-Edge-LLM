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

#include "common/cudaUtils.h"
#include "common/pagedKvTypes.h"
#include "kernels/kvCacheUtilKernels/kvCacheUtilsKernels.h"
#include "kernels/posEncoding/kvInt4Quant.h"
#include "runtime/state/kvPageTable.h"
#include "testUtils.h"
#include <algorithm>
#include <cstdint>
#include <gtest/gtest.h>

using namespace trt_edgellm;

//=============================================================================
// gatherPagedKVToSplit tests
//=============================================================================
// gatherPagedKVToSplit reads a single flat pool per rt::KVPageTable's convention: V page ids are
// always K page id + numPages ("-1" stays "-1"), so both halves of the [B,2,maxPagesPerSeq] table
// index the SAME pool base. Tests build the table through KVPageTable itself (never hand-roll the
// +numPages convention) so it can't drift from the writer/page-table contract.
namespace
{
// Flat index into a [B, S, H, D] tensor.
size_t splitIdx(int32_t b, int32_t s, int32_t h, int32_t d, int32_t S, int32_t H, int32_t D)
{
    return ((((size_t) b * S + s) * H + h) * D + d);
}

// Builds a [2*numPages, kTOKENS_PER_PAGE, H, D] flat pool (K pages then V pages, per KVPageTable's
// kernel view) from [B, S, H, D] K/V reference arrays, using an identity page mapping: page
// (b * pagesPerBatch + l) holds slot b's K tokens [l*128, l*128+128); the V page at +numPages holds
// the corresponding V tokens. Tail tokens beyond S within the last page are left as zero.
template <typename T>
std::vector<T> buildIdentityFlatPool(std::vector<T> const& refK, std::vector<T> const& refV, int32_t B, int32_t S,
    int32_t H, int32_t D, int32_t pagesPerBatch)
{
    int32_t const numPages = B * pagesPerBatch;
    size_t const pageElems = (size_t) rt::kTOKENS_PER_PAGE * H * D;
    std::vector<T> pool(static_cast<size_t>(2) * numPages * pageElems, T{});
    for (int32_t b = 0; b < B; ++b)
        for (int32_t l = 0; l < pagesPerBatch; ++l)
            for (int32_t t = 0; t < rt::kTOKENS_PER_PAGE; ++t)
            {
                int32_t const s = l * rt::kTOKENS_PER_PAGE + t;
                if (s >= S)
                    continue;
                int32_t const kPage = b * pagesPerBatch + l;
                int32_t const vPage = kPage + numPages;
                for (int32_t h = 0; h < H; ++h)
                    for (int32_t d = 0; d < D; ++d)
                    {
                        size_t const elemOff = (size_t) t * H * D + h * D + d;
                        pool[(size_t) kPage * pageElems + elemOff] = refK[splitIdx(b, s, h, d, S, H, D)];
                        pool[(size_t) vPage * pageElems + elemOff] = refV[splitIdx(b, s, h, d, S, H, D)];
                    }
            }
    return pool;
}

// Uploads a per-slot live-length vector to a device [B] int32 tensor (gatherPagedKVToSplit's kvSeqLens).
rt::Tensor makeKvSeqLens(std::vector<int32_t> const& lens)
{
    rt::Tensor t({static_cast<int64_t>(lens.size())}, rt::DeviceType::kGPU, DataType::kINT32);
    copyHostToDevice(t, lens);
    return t;
}

} // namespace

TEST(GatherPagedKVToSplitTest, IdentityMatchesHostReference)
{
    cudaStream_t stream{nullptr};
    int32_t const B = 2, H = 3, D = 64, S = 257; // S spans 3 logical pages (2*128 + 1).
    int32_t const pagesPerBatch = (S + rt::kTOKENS_PER_PAGE - 1) / rt::kTOKENS_PER_PAGE;
    int32_t const numPages = B * pagesPerBatch;

    size_t const splitVol = (size_t) B * S * H * D;
    std::vector<half> refK(splitVol), refV(splitVol);
    uniformFloatInitialization(refK, -4.f, 4.f);
    uniformFloatInitialization(refV, -4.f, 4.f);

    // Paged pool + identity table (via KVPageTable) for gatherPagedKVToSplit.
    std::vector<half> const poolHost = buildIdentityFlatPool(refK, refV, B, S, H, D, pagesPerBatch);
    rt::Tensor poolTensor({(int64_t) poolHost.size()}, rt::DeviceType::kGPU, DataType::kHALF);
    copyHostToDevice(poolTensor, poolHost);

    rt::KVPageTable pageTable(B, pagesPerBatch, numPages);
    pageTable.setIdentity();
    pageTable.upload(stream);

    rt::Tensor kDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor vDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor kvSeqLens = makeKvSeqLens(std::vector<int32_t>(B, S));
    kernel::gatherPagedKVToSplit(poolTensor.rawPointer(), kDstTensor.rawPointer(), vDstTensor.rawPointer(),
        pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), pagesPerBatch, B, S, H, D,
        sizeof(half), kernel::KVPoolQuant::kNONE, /*kScale=*/1.f, /*vScale=*/1.f, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<half> const kOutHost = copyDeviceToHost<half>(kDstTensor);
    std::vector<half> const vOutHost = copyDeviceToHost<half>(vDstTensor);

    ASSERT_EQ(kOutHost.size(), refK.size());
    for (size_t i = 0; i < kOutHost.size(); ++i)
    {
        ASSERT_EQ(__half_raw(kOutHost[i]).x, __half_raw(refK[i]).x) << "K byte mismatch at flat idx " << i;
        ASSERT_EQ(__half_raw(vOutHost[i]).x, __half_raw(refV[i]).x) << "V byte mismatch at flat idx " << i;
    }
}

// Dtype-agnostic byte-wise copy: a 1-byte element type (uint8_t, standing in for FP8's width) with an
// identity page table must reproduce the source bytes exactly. gatherPagedKVToSplit never interprets
// element values, so this is checked against a host-computed reference.
TEST(GatherPagedKVToSplitTest, IdentityByteCopyIsDtypeAgnostic)
{
    cudaStream_t stream{nullptr};
    int32_t const B = 2, H = 2, D = 32, S = 150; // S spans 2 logical pages.
    int32_t const pagesPerBatch = (S + rt::kTOKENS_PER_PAGE - 1) / rt::kTOKENS_PER_PAGE;
    int32_t const numPages = B * pagesPerBatch;

    size_t const splitVol = (size_t) B * S * H * D;
    std::vector<uint8_t> refK(splitVol), refV(splitVol);
    uniformIntInitialization(refK, 0, 255);
    uniformIntInitialization(refV, 0, 255);

    std::vector<uint8_t> const poolHost = buildIdentityFlatPool(refK, refV, B, S, H, D, pagesPerBatch);
    rt::Tensor poolTensor({(int64_t) poolHost.size()}, rt::DeviceType::kGPU, DataType::kUINT8);
    copyHostToDevice(poolTensor, poolHost);

    rt::KVPageTable pageTable(B, pagesPerBatch, numPages);
    pageTable.setIdentity();
    pageTable.upload(stream);

    rt::Tensor kDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kUINT8);
    rt::Tensor vDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kUINT8);
    rt::Tensor kvSeqLens = makeKvSeqLens(std::vector<int32_t>(B, S));
    kernel::gatherPagedKVToSplit(poolTensor.rawPointer(), kDstTensor.rawPointer(), vDstTensor.rawPointer(),
        pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), pagesPerBatch, B, S, H, D,
        sizeof(uint8_t), kernel::KVPoolQuant::kNONE, /*kScale=*/1.f, /*vScale=*/1.f, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint8_t> const kOutHost = copyDeviceToHost<uint8_t>(kDstTensor);
    std::vector<uint8_t> const vOutHost = copyDeviceToHost<uint8_t>(vDstTensor);

    ASSERT_EQ(kOutHost, refK);
    ASSERT_EQ(vOutHost, refV);
}

// Scrambled page table (cross-request-reuse-style), built via KVPageTable::setRow: output must match
// a host-computed gather that follows the same table. One slot's row is short (a natural -1 tail,
// e.g. a slot with fewer allocated pages than the batch's runtime seqLen) to also cover zero-fill.
TEST(GatherPagedKVToSplitTest, ScrambledTableMatchesHostGather)
{
    cudaStream_t stream{nullptr};
    int32_t const B = 2, H = 2, D = 32, maxPagesPerSeq = 4;
    int32_t const S = 3 * rt::kTOKENS_PER_PAGE + 50; // 4 logical pages, last one partial.
    int32_t const numLogicalPages = (S + rt::kTOKENS_PER_PAGE - 1) / rt::kTOKENS_PER_PAGE;
    ASSERT_EQ(numLogicalPages, maxPagesPerSeq);

    int32_t const numPhysicalPages = 10; // Larger than needed so ids can be scrambled/shared/unused.
    size_t const pageElems = (size_t) rt::kTOKENS_PER_PAGE * H * D;
    std::vector<half> poolHost(static_cast<size_t>(2) * numPhysicalPages * pageElems);
    uniformFloatInitialization(poolHost, -4.f, 4.f);

    // Scrambled table: non-identity physical page order; slot 1 only has 2 of 4 pages allocated
    // (the rest fall back to the sentinel tail per KVPageTable's convention).
    rt::KVPageTable pageTable(B, maxPagesPerSeq, numPhysicalPages);
    std::vector<int32_t> const slot0KIds = {9, 3, 6, 5};
    std::vector<int32_t> const slot1KIds = {0, 7};
    pageTable.setRow(0, slot0KIds.data(), static_cast<int32_t>(slot0KIds.size()));
    pageTable.setRow(1, slot1KIds.data(), static_cast<int32_t>(slot1KIds.size()));
    pageTable.upload(stream);

    // Host-computed expected [B, S, H, D] output, reading the table the same way the kernel does:
    // row b's K ids at hostRow(b)[0..maxPagesPerSeq), V ids at hostRow(b)[maxPagesPerSeq..2*maxPagesPerSeq).
    std::vector<half> expectedK((size_t) B * S * H * D, half(0.f)), expectedV((size_t) B * S * H * D, half(0.f));
    for (int32_t b = 0; b < B; ++b)
    {
        int32_t const* row = pageTable.hostRow(b);
        for (int32_t l = 0; l < maxPagesPerSeq; ++l)
        {
            int32_t const tokenStart = l * rt::kTOKENS_PER_PAGE;
            int32_t const tokensInPage = std::min(rt::kTOKENS_PER_PAGE, S - tokenStart);
            int32_t const kPage = row[l];
            int32_t const vPage = row[maxPagesPerSeq + l];
            for (int32_t t = 0; t < tokensInPage; ++t)
                for (int32_t h = 0; h < H; ++h)
                    for (int32_t d = 0; d < D; ++d)
                    {
                        size_t const dstOff = splitIdx(b, tokenStart + t, h, d, S, H, D);
                        size_t const elemOff = (size_t) t * H * D + h * D + d;
                        if (kPage >= 0)
                            expectedK[dstOff] = poolHost[(size_t) kPage * pageElems + elemOff];
                        if (vPage >= 0)
                            expectedV[dstOff] = poolHost[(size_t) vPage * pageElems + elemOff];
                    }
        }
    }

    rt::Tensor poolTensor({(int64_t) poolHost.size()}, rt::DeviceType::kGPU, DataType::kHALF);
    copyHostToDevice(poolTensor, poolHost);

    rt::Tensor kDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor vDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    // Destinations start non-zero so a missed zero-fill would be caught.
    std::vector<half> const canary((size_t) B * S * H * D, half(123.f));
    copyHostToDevice(kDstTensor, canary);
    copyHostToDevice(vDstTensor, canary);

    // Slot 0 is fully live (S tokens); slot 1 only has 2 allocated pages, so its live length is 256 and
    // logical pages 2,3 are the legal padding tail (-1 -> zero-fill, NOT a violation).
    rt::Tensor kvSeqLens = makeKvSeqLens({S, 2 * rt::kTOKENS_PER_PAGE});
    kernel::gatherPagedKVToSplit(poolTensor.rawPointer(), kDstTensor.rawPointer(), vDstTensor.rawPointer(),
        pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), maxPagesPerSeq, B, S, H, D,
        sizeof(half), kernel::KVPoolQuant::kNONE, /*kScale=*/1.f, /*vScale=*/1.f, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<half> const kOutHost = copyDeviceToHost<half>(kDstTensor);
    std::vector<half> const vOutHost = copyDeviceToHost<half>(vDstTensor);

    for (size_t i = 0; i < kOutHost.size(); ++i)
    {
        ASSERT_EQ(__half_raw(kOutHost[i]).x, __half_raw(expectedK[i]).x) << "K mismatch at flat idx " << i;
        ASSERT_EQ(__half_raw(vOutHost[i]).x, __half_raw(expectedV[i]).x) << "V mismatch at flat idx " << i;
    }
}

// All-unallocated table (KVPageTable's default-constructed state, count=0) modeling a slot with zero
// live tokens (liveLen=0): every logical page is beyond the live range, so the entire output is
// zero-filled and NO violation is flagged.
TEST(GatherPagedKVToSplitTest, AllPagesUnallocatedZeroFills)
{
    cudaStream_t stream{nullptr};
    int32_t const B = 1, H = 2, D = 16, maxPagesPerSeq = 2;
    int32_t const S = 2 * rt::kTOKENS_PER_PAGE;

    rt::KVPageTable pageTable(B, maxPagesPerSeq, /*numPages=*/1);
    pageTable.setRow(0, nullptr, 0);
    pageTable.upload(stream);

    // Pool contents are irrelevant since every entry is -1; keep a valid non-null pointer.
    rt::Tensor poolTensor({1}, rt::DeviceType::kGPU, DataType::kHALF);

    rt::Tensor kDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor vDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    std::vector<half> const canary((size_t) B * S * H * D, half(42.f));
    copyHostToDevice(kDstTensor, canary);
    copyHostToDevice(vDstTensor, canary);

    rt::Tensor kvSeqLens = makeKvSeqLens({0}); // zero live tokens -> all pages are legal tail.
    kernel::gatherPagedKVToSplit(poolTensor.rawPointer(), kDstTensor.rawPointer(), vDstTensor.rawPointer(),
        pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), maxPagesPerSeq, B, S, H, D,
        sizeof(half), kernel::KVPoolQuant::kNONE, /*kScale=*/1.f, /*vScale=*/1.f, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<half> const kOutHost = copyDeviceToHost<half>(kDstTensor);
    std::vector<half> const vOutHost = copyDeviceToHost<half>(vDstTensor);

    for (size_t i = 0; i < kOutHost.size(); ++i)
    {
        ASSERT_EQ(__half_raw(kOutHost[i]).x, 0u) << "K not zero-filled at flat idx " << i;
        ASSERT_EQ(__half_raw(vOutHost[i]).x, 0u) << "V not zero-filled at flat idx " << i;
    }
}

#if SUPPORTS_FP8
// FP8 pool -> FP16 dequant gather: the destination must equal a host-computed dequant reference
// (fp8_value * scale), NOT the raw FP8 bytes. Identity table, distinct K vs V scales.
TEST(GatherPagedKVToSplitTest, Fp8DequantMatchesHostReference)
{
    cudaStream_t stream{nullptr};
    int32_t const B = 2, H = 2, D = 32, S = 200; // spans 2 logical pages.
    int32_t const pagesPerBatch = (S + rt::kTOKENS_PER_PAGE - 1) / rt::kTOKENS_PER_PAGE;
    int32_t const numPages = B * pagesPerBatch;
    float const kScale = 0.5f, vScale = 0.25f;

    // Reference K/V as FP8 e4m3 values (exactly representable so the comparison is exact).
    size_t const splitVol = (size_t) B * S * H * D;
    std::vector<__nv_fp8_e4m3> refK(splitVol), refV(splitVol);
    for (size_t i = 0; i < splitVol; ++i)
    {
        refK[i] = __nv_fp8_e4m3(static_cast<float>((i % 7) - 3)); // small integers, exact in e4m3.
        refV[i] = __nv_fp8_e4m3(static_cast<float>((i % 5) - 2));
    }

    std::vector<__nv_fp8_e4m3> const poolHost = buildIdentityFlatPool(refK, refV, B, S, H, D, pagesPerBatch);
    rt::Tensor poolTensor({(int64_t) poolHost.size()}, rt::DeviceType::kGPU, DataType::kFP8);
    copyHostToDevice(poolTensor, poolHost);

    rt::KVPageTable pageTable(B, pagesPerBatch, numPages);
    pageTable.setIdentity();
    pageTable.upload(stream);

    rt::Tensor kDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor vDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor kvSeqLens = makeKvSeqLens(std::vector<int32_t>(B, S));
    kernel::gatherPagedKVToSplit(poolTensor.rawPointer(), kDstTensor.rawPointer(), vDstTensor.rawPointer(),
        pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), pagesPerBatch, B, S, H, D,
        sizeof(__nv_fp8_e4m3), kernel::KVPoolQuant::kFP8, kScale, vScale, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<half> const kOutHost = copyDeviceToHost<half>(kDstTensor);
    std::vector<half> const vOutHost = copyDeviceToHost<half>(vDstTensor);

    for (size_t i = 0; i < splitVol; ++i)
    {
        half const expK = __float2half(static_cast<float>(refK[i]) * kScale);
        half const expV = __float2half(static_cast<float>(refV[i]) * vScale);
        ASSERT_EQ(__half_raw(kOutHost[i]).x, __half_raw(expK).x) << "K dequant mismatch at flat idx " << i;
        ASSERT_EQ(__half_raw(vOutHost[i]).x, __half_raw(expV).x) << "V dequant mismatch at flat idx " << i;
    }
}
#endif // SUPPORTS_FP8

// INT8 pool -> FP16 dequant gather: the destination must equal a host-computed dequant reference
// (int8_value * scale), NOT the raw INT8 bytes. Identity table, distinct K vs V scales. The scales are
// not powers of two, so a dropped or swapped scale changes the FP16 result.
TEST(GatherPagedKVToSplitTest, Int8DequantMatchesHostReference)
{
    cudaStream_t stream{nullptr};
    int32_t const B = 2, H = 2, D = 32, S = 200; // spans 2 logical pages.
    int32_t const pagesPerBatch = (S + rt::kTOKENS_PER_PAGE - 1) / rt::kTOKENS_PER_PAGE;
    int32_t const numPages = B * pagesPerBatch;
    float const kScale = 0.0371f, vScale = 0.0213f;

    // The KV-cache writer emits the symmetric range [-127, 127].
    size_t const splitVol = (size_t) B * S * H * D;
    std::vector<int8_t> refK(splitVol), refV(splitVol);
    uniformIntInitialization(refK, -127, 127);
    uniformIntInitialization(refV, -127, 127);

    std::vector<int8_t> const poolHost = buildIdentityFlatPool(refK, refV, B, S, H, D, pagesPerBatch);
    rt::Tensor poolTensor({(int64_t) poolHost.size()}, rt::DeviceType::kGPU, DataType::kINT8);
    copyHostToDevice(poolTensor, poolHost);

    rt::KVPageTable pageTable(B, pagesPerBatch, numPages);
    pageTable.setIdentity();
    pageTable.upload(stream);

    rt::Tensor kDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor vDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor kvSeqLens = makeKvSeqLens(std::vector<int32_t>(B, S));
    kernel::gatherPagedKVToSplit(poolTensor.rawPointer(), kDstTensor.rawPointer(), vDstTensor.rawPointer(),
        pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), pagesPerBatch, B, S, H, D,
        sizeof(int8_t), kernel::KVPoolQuant::kINT8, kScale, vScale, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<half> const kOutHost = copyDeviceToHost<half>(kDstTensor);
    std::vector<half> const vOutHost = copyDeviceToHost<half>(vDstTensor);

    for (size_t i = 0; i < splitVol; ++i)
    {
        half const expK = __float2half(static_cast<float>(refK[i]) * kScale);
        half const expV = __float2half(static_cast<float>(refV[i]) * vScale);
        ASSERT_EQ(__half_as_ushort(kOutHost[i]), __half_as_ushort(expK)) << "K dequant mismatch at flat idx " << i;
        ASSERT_EQ(__half_as_ushort(vOutHost[i]), __half_as_ushort(expV)) << "V dequant mismatch at flat idx " << i;
    }
}

// rawInt8K (INT8 Q·Kᵀ FMHA): K keeps the pool's bytes in an int8 destination, V is dequantized as usual.
// S = 300 with live length 190: pages 0-1 are live (copied whole, as in the dequant mode; attention masks the
// tokens past the live length) and page 2 starts beyond it, so both K and V are zero-filled there.
TEST(GatherPagedKVToSplitTest, Int8RawKCopiesBytesAndDequantizesV)
{
    cudaStream_t stream{nullptr};
    int32_t const B = 2, H = 2, D = 32, S = 300, live = 190;
    int32_t const pagesPerBatch = (S + rt::kTOKENS_PER_PAGE - 1) / rt::kTOKENS_PER_PAGE;
    int32_t const numPages = B * pagesPerBatch;
    float const kScale = 0.0371f, vScale = 0.0213f;

    size_t const splitVol = (size_t) B * S * H * D;
    std::vector<int8_t> refK(splitVol), refV(splitVol);
    uniformIntInitialization(refK, -127, 127);
    uniformIntInitialization(refV, -127, 127);

    std::vector<int8_t> const poolHost = buildIdentityFlatPool(refK, refV, B, S, H, D, pagesPerBatch);
    rt::Tensor poolTensor({(int64_t) poolHost.size()}, rt::DeviceType::kGPU, DataType::kINT8);
    copyHostToDevice(poolTensor, poolHost);

    rt::KVPageTable pageTable(B, pagesPerBatch, numPages);
    pageTable.setIdentity();
    pageTable.upload(stream);

    rt::Tensor kDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kINT8);
    rt::Tensor vDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor kvSeqLens = makeKvSeqLens(std::vector<int32_t>(B, live));
    kernel::gatherPagedKVToSplit(poolTensor.rawPointer(), kDstTensor.rawPointer(), vDstTensor.rawPointer(),
        pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), pagesPerBatch, B, S, H, D,
        sizeof(int8_t), kernel::KVPoolQuant::kINT8, kScale, vScale, stream, -1, -1, /*rawInt8K=*/true);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int8_t> const kOutHost = copyDeviceToHost<int8_t>(kDstTensor);
    std::vector<half> const vOutHost = copyDeviceToHost<half>(vDstTensor);

    size_t const tokenElems = (size_t) H * D;
    for (size_t i = 0; i < splitVol; ++i)
    {
        int32_t const token = static_cast<int32_t>((i / tokenElems) % S);
        bool const isLive = token / rt::kTOKENS_PER_PAGE * rt::kTOKENS_PER_PAGE < live;
        int8_t const expK = isLive ? refK[i] : int8_t{0};
        half const expV = __float2half(isLive ? static_cast<float>(refV[i]) * vScale : 0.F);
        ASSERT_EQ(kOutHost[i], expK) << "raw K mismatch at flat idx " << i;
        ASSERT_EQ(__half_as_ushort(vOutHost[i]), __half_as_ushort(expV)) << "V dequant mismatch at flat idx " << i;
    }
}

// Live-bounded mode (zeroFillTailTokens >= 0): a capacity-wide split for chunked/reuse prefill must
// cost O(live length). Live tokens are dequantized, pages starting before live + tail are written
// (zero past the live page), and pages starting at or beyond that bound are left untouched.
TEST(GatherPagedKVToSplitTest, Int8LiveBoundedTailLeavesFarPagesUntouched)
{
    cudaStream_t stream{nullptr};
    int32_t const B = 1, H = 2, D = 64, S = 1024; // capacity: 8 logical pages.
    int32_t const live = 200, tail = 100;          // bound 300: pages 0..2 written, 3..7 untouched.
    int32_t const pagesPerBatch = S / rt::kTOKENS_PER_PAGE;
    float const kScale = 0.05f, vScale = 0.02f;

    size_t const splitVol = (size_t) B * S * H * D;
    std::vector<int8_t> refK(splitVol), refV(splitVol);
    uniformIntInitialization(refK, -127, 127);
    uniformIntInitialization(refV, -127, 127);
    std::vector<int8_t> const poolHost = buildIdentityFlatPool(refK, refV, B, S, H, D, pagesPerBatch);
    rt::Tensor poolTensor({(int64_t) poolHost.size()}, rt::DeviceType::kGPU, DataType::kINT8);
    copyHostToDevice(poolTensor, poolHost);
    rt::KVPageTable pageTable(B, pagesPerBatch, B * pagesPerBatch);
    pageTable.setIdentity();
    pageTable.upload(stream);

    rt::Tensor kDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor vDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    CUDA_CHECK(cudaMemset(kDstTensor.rawPointer(), 0x77, splitVol * sizeof(half)));
    CUDA_CHECK(cudaMemset(vDstTensor.rawPointer(), 0x77, splitVol * sizeof(half)));
    rt::Tensor kvSeqLens = makeKvSeqLens({live});
    kernel::gatherPagedKVToSplit(poolTensor.rawPointer(), kDstTensor.rawPointer(), vDstTensor.rawPointer(),
        pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), pagesPerBatch, B, S, H, D,
        sizeof(int8_t), kernel::KVPoolQuant::kINT8, kScale, vScale, stream, tail);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<half> const kOut = copyDeviceToHost<half>(kDstTensor);
    std::vector<half> const vOut = copyDeviceToHost<half>(vDstTensor);

    size_t const tokenElems = static_cast<size_t>(H) * D;
    int32_t const livePageEnd = (live + rt::kTOKENS_PER_PAGE - 1) / rt::kTOKENS_PER_PAGE * rt::kTOKENS_PER_PAGE;
    for (int32_t t = 0; t < S; ++t)
    {
        int32_t const pageStart = t / rt::kTOKENS_PER_PAGE * rt::kTOKENS_PER_PAGE;
        for (size_t e = 0; e < tokenElems; ++e)
        {
            size_t const i = t * tokenElems + e;
            uint16_t const k = __half_as_ushort(kOut[i]);
            uint16_t const v = __half_as_ushort(vOut[i]);
            if (t < live)
            {
                ASSERT_EQ(k, __half_as_ushort(__float2half(static_cast<float>(refK[i]) * kScale))) << "K at token " << t;
                ASSERT_EQ(v, __half_as_ushort(__float2half(static_cast<float>(refV[i]) * vScale))) << "V at token " << t;
            }
            else if (t >= livePageEnd && pageStart < live + tail)
            {
                ASSERT_EQ(k, 0u) << "K not zero-filled at token " << t;
                ASSERT_EQ(v, 0u) << "V not zero-filled at token " << t;
            }
            else if (pageStart >= live + tail)
            {
                ASSERT_EQ(k, 0x7777u) << "K written past the bound at token " << t;
                ASSERT_EQ(v, 0x7777u) << "V written past the bound at token " << t;
            }
        }
    }
}

// Sliding-window consumers (keepTrailingTokens >= 0) read no key older than keepTrailingTokens before
// the live end: whole pages before that (one page of margin) are left untouched; the rest is exact.
TEST(GatherPagedKVToSplitTest, Int8SlidingWindowSkipsLeadingPages)
{
    cudaStream_t stream{nullptr};
    int32_t const B = 1, H = 2, D = 64, S = 2048; // capacity: 16 logical pages.
    int32_t const live = 1500, keep = 600;          // keep window: pages ending at or before 1500-600-128 skipped.
    int32_t const pagesPerBatch = S / rt::kTOKENS_PER_PAGE;
    float const kScale = 0.05f, vScale = 0.02f;
    size_t const splitVol = (size_t) B * S * H * D;
    std::vector<int8_t> refK(splitVol), refV(splitVol);
    uniformIntInitialization(refK, -127, 127);
    uniformIntInitialization(refV, -127, 127);
    std::vector<int8_t> const poolHost = buildIdentityFlatPool(refK, refV, B, S, H, D, pagesPerBatch);
    rt::Tensor poolTensor({(int64_t) poolHost.size()}, rt::DeviceType::kGPU, DataType::kINT8);
    copyHostToDevice(poolTensor, poolHost);
    rt::KVPageTable pageTable(B, pagesPerBatch, B * pagesPerBatch);
    pageTable.setIdentity();
    pageTable.upload(stream);
    rt::Tensor kDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor vDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    CUDA_CHECK(cudaMemset(kDstTensor.rawPointer(), 0x77, splitVol * sizeof(half)));
    CUDA_CHECK(cudaMemset(vDstTensor.rawPointer(), 0x77, splitVol * sizeof(half)));
    rt::Tensor kvSeqLens = makeKvSeqLens({live});
    kernel::gatherPagedKVToSplit(poolTensor.rawPointer(), kDstTensor.rawPointer(), vDstTensor.rawPointer(),
        pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), pagesPerBatch, B, S, H, D,
        sizeof(int8_t), kernel::KVPoolQuant::kINT8, kScale, vScale, stream, /*zeroFillTailTokens=*/0, keep);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<half> const kOut = copyDeviceToHost<half>(kDstTensor);
    std::vector<half> const vOut = copyDeviceToHost<half>(vDstTensor);
    size_t const tokenElems = static_cast<size_t>(H) * D;
    for (int32_t t = 0; t < live; ++t)
    {
        int32_t const pageStart = t / rt::kTOKENS_PER_PAGE * rt::kTOKENS_PER_PAGE;
        bool const skipped = pageStart + 2 * rt::kTOKENS_PER_PAGE <= live - keep;
        for (size_t e = 0; e < tokenElems; ++e)
        {
            size_t const i = t * tokenElems + e;
            uint16_t const k = __half_as_ushort(kOut[i]);
            uint16_t const v = __half_as_ushort(vOut[i]);
            if (skipped)
            {
                ASSERT_EQ(k, 0x7777u) << "K written before the window at token " << t;
                ASSERT_EQ(v, 0x7777u) << "V written before the window at token " << t;
            }
            else
            {
                ASSERT_EQ(k, __half_as_ushort(__float2half(static_cast<float>(refK[i]) * kScale))) << "K at token " << t;
                ASSERT_EQ(v, __half_as_ushort(__float2half(static_cast<float>(refV[i]) * vScale))) << "V at token " << t;
            }
        }
    }
    // Every token the consumer may read (the last `keep` before the live end) was gathered.
    ASSERT_NE(__half_as_ushort(kOut[(live - keep) * tokenElems]), 0x7777u);
}

// An unmapped page INSIDE the live range (a hole, not a trailing tail) cannot occur by construction
// (the runtime guarantees mapped coverage for live positions); if it ever does, the kernel must fail
// soft by zero-filling that page's destination span -- never reading a wild address or leaving
// uninitialized workspace for downstream consumers -- while still gathering the mapped pages.
TEST(GatherPagedKVToSplitTest, InRangeUnmappedPageZeroFillsDestination)
{
    cudaStream_t stream{nullptr};
    int32_t const B = 1, H = 2, D = 16, maxPagesPerSeq = 3;
    int32_t const S = 3 * rt::kTOKENS_PER_PAGE; // 3 logical pages, all within the live range.

    int32_t const numPhysicalPages = 8;
    size_t const pageElems = (size_t) rt::kTOKENS_PER_PAGE * H * D;
    rt::Tensor poolTensor(
        {static_cast<int64_t>(2) * numPhysicalPages * (int64_t) pageElems}, rt::DeviceType::kGPU, DataType::kHALF);
    std::vector<half> poolHost(static_cast<size_t>(2) * numPhysicalPages * pageElems, __float2half(3.0f));
    copyHostToDevice(poolTensor, poolHost);

    // Logical page 1's K id is -1 while the slot's live length spans all 3 pages -> an in-range hole. This
    // violates KVPageTable's "no live id after a sentinel" invariant on purpose, so we upload the raw
    // [B, 2, maxPagesPerSeq] table directly rather than through KVPageTable::upload.
    std::vector<int32_t> tableHost = {2, rt::kUNUSED_PAGE_ENTRY, 4,          // K row (page 1 unmapped)
        2 + numPhysicalPages, rt::kUNUSED_PAGE_ENTRY, 4 + numPhysicalPages}; // V row = K + numPages
    rt::Tensor pageTableTensor({B, 2, maxPagesPerSeq}, rt::DeviceType::kGPU, DataType::kINT32);
    copyHostToDevice(pageTableTensor, tableHost);

    // Canary-poison the destinations so "zero-filled" is distinguishable from "left untouched".
    rt::Tensor kDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor vDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    std::vector<half> canary(static_cast<size_t>(B) * S * H * D, __float2half(-9.0f));
    copyHostToDevice(kDstTensor, canary);
    copyHostToDevice(vDstTensor, canary);

    rt::Tensor kvSeqLens = makeKvSeqLens({S}); // all pages live.
    kernel::gatherPagedKVToSplit(poolTensor.rawPointer(), kDstTensor.rawPointer(), vDstTensor.rawPointer(),
        pageTableTensor.dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), maxPagesPerSeq, B, S, H, D,
        sizeof(half), kernel::KVPoolQuant::kNONE, /*kScale=*/1.f, /*vScale=*/1.f, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto const kOut = copyDeviceToHost<half>(kDstTensor);
    auto const vOut = copyDeviceToHost<half>(vDstTensor);
    size_t const pageSpan = static_cast<size_t>(rt::kTOKENS_PER_PAGE) * H * D;
    for (size_t i = 0; i < static_cast<size_t>(S) * H * D; ++i)
    {
        float const expected = (i >= pageSpan && i < 2 * pageSpan) ? 0.0f : 3.0f;
        ASSERT_EQ(static_cast<float>(kOut[i]), expected) << "K flat idx " << i;
        ASSERT_EQ(static_cast<float>(vOut[i]), expected) << "V flat idx " << i;
    }
}

TEST(GatherPagedKVToHeadMajorTest, NonIdentityRowsPreserveTokensAtPageBoundariesAndZeroFillTail)
{
    cudaStream_t stream{nullptr};
    constexpr int32_t B{3};
    constexpr int32_t H{2};
    constexpr int32_t D{4};
    constexpr int32_t maxPagesPerSeq{2};
    constexpr int32_t numPages{8};
    int32_t const S = rt::kTOKENS_PER_PAGE + 9;
    std::vector<int32_t> const lengths{rt::kTOKENS_PER_PAGE - 1, rt::kTOKENS_PER_PAGE, rt::kTOKENS_PER_PAGE + 1};

    size_t const pageElems = static_cast<size_t>(rt::kTOKENS_PER_PAGE) * H * D;
    std::vector<half> poolHost(static_cast<size_t>(2) * numPages * pageElems);
    for (int32_t page = 0; page < 2 * numPages; ++page)
    {
        for (int32_t token = 0; token < rt::kTOKENS_PER_PAGE; ++token)
        {
            for (int32_t head = 0; head < H; ++head)
            {
                for (int32_t dim = 0; dim < D; ++dim)
                {
                    size_t const offset
                        = static_cast<size_t>(page) * pageElems + static_cast<size_t>(token) * H * D + head * D + dim;
                    poolHost[offset]
                        = __float2half(static_cast<float>(page * 100 + token % 17 + head * 3 + dim) / 8.0F);
                }
            }
        }
    }

    rt::Tensor pool({static_cast<int64_t>(poolHost.size())}, rt::DeviceType::kGPU, DataType::kHALF);
    copyHostToDevice(pool, poolHost);
    rt::KVPageTable pageTable(B, maxPagesPerSeq, numPages);
    std::vector<std::vector<int32_t>> const rows{{5}, {3}, {7, 1}};
    for (int32_t slot = 0; slot < B; ++slot)
    {
        pageTable.setRow(slot, rows[slot].data(), static_cast<int32_t>(rows[slot].size()));
    }
    pageTable.upload(stream);
    rt::Tensor kvSeqLens = makeKvSeqLens(lengths);

    size_t const outputElements = static_cast<size_t>(B) * H * S * D;
    rt::Tensor kDst({B, H, S, D}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor vDst({B, H, S, D}, rt::DeviceType::kGPU, DataType::kHALF);
    std::vector<half> const canary(outputElements, __float2half(-7.0F));
    copyHostToDevice(kDst, canary);
    copyHostToDevice(vDst, canary);

    kernel::gatherPagedKVToHeadMajor(pool.rawPointer(), kDst.rawPointer(), vDst.rawPointer(),
        pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), maxPagesPerSeq, B, S, H, D,
        sizeof(half), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto const kOut = copyDeviceToHost<half>(kDst);
    auto const vOut = copyDeviceToHost<half>(vDst);
    for (int32_t slot = 0; slot < B; ++slot)
    {
        for (int32_t head = 0; head < H; ++head)
        {
            for (int32_t token = 0; token < S; ++token)
            {
                for (int32_t dim = 0; dim < D; ++dim)
                {
                    size_t const dst = (static_cast<size_t>(slot) * H + head) * S * D + token * D + dim;
                    half expectedK = __float2half(0.0F);
                    half expectedV = __float2half(0.0F);
                    if (token < lengths[slot])
                    {
                        int32_t const logicalPage = token / rt::kTOKENS_PER_PAGE;
                        int32_t const inPage = token % rt::kTOKENS_PER_PAGE;
                        int32_t const kPage = rows[slot][logicalPage];
                        size_t const src = static_cast<size_t>(kPage) * pageElems + static_cast<size_t>(inPage) * H * D
                            + head * D + dim;
                        expectedK = poolHost[src];
                        expectedV = poolHost[src + static_cast<size_t>(numPages) * pageElems];
                    }
                    ASSERT_EQ(__half_raw(kOut[dst]).x, __half_raw(expectedK).x)
                        << "K mismatch at slot/head/token/dim " << slot << "/" << head << "/" << token << "/" << dim;
                    ASSERT_EQ(__half_raw(vOut[dst]).x, __half_raw(expectedV).x)
                        << "V mismatch at slot/head/token/dim " << slot << "/" << head << "/" << token << "/" << dim;
                }
            }
        }
    }
}

TEST(GatherPagedKVToHeadMajorTest, OneByteKvPreservesFp8StorageLayout)
{
    cudaStream_t stream{nullptr};
    constexpr int32_t B{1};
    constexpr int32_t H{2};
    constexpr int32_t D{3};
    constexpr int32_t maxPagesPerSeq{2};
    constexpr int32_t numPages{4};
    int32_t const S = rt::kTOKENS_PER_PAGE + 1;
    size_t const pageElems = static_cast<size_t>(rt::kTOKENS_PER_PAGE) * H * D;
    std::vector<uint8_t> poolHost(static_cast<size_t>(2) * numPages * pageElems);
    for (size_t i = 0; i < poolHost.size(); ++i)
    {
        poolHost[i] = static_cast<uint8_t>((i * 37U + 11U) & 0xFFU);
    }
    rt::Tensor pool({static_cast<int64_t>(poolHost.size())}, rt::DeviceType::kGPU, DataType::kUINT8);
    copyHostToDevice(pool, poolHost);
    rt::KVPageTable pageTable(B, maxPagesPerSeq, numPages);
    std::vector<int32_t> const row{3, 0};
    pageTable.setRow(0, row.data(), static_cast<int32_t>(row.size()));
    pageTable.upload(stream);
    rt::Tensor kvSeqLens = makeKvSeqLens({S});
    rt::Tensor kDst({B, H, S, D}, rt::DeviceType::kGPU, DataType::kUINT8);
    rt::Tensor vDst({B, H, S, D}, rt::DeviceType::kGPU, DataType::kUINT8);

    kernel::gatherPagedKVToHeadMajor(pool.rawPointer(), kDst.rawPointer(), vDst.rawPointer(),
        pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), maxPagesPerSeq, B, S, H, D,
        sizeof(uint8_t), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto const kOut = copyDeviceToHost<uint8_t>(kDst);
    auto const vOut = copyDeviceToHost<uint8_t>(vDst);
    for (int32_t head = 0; head < H; ++head)
        for (int32_t token = 0; token < S; ++token)
            for (int32_t dim = 0; dim < D; ++dim)
            {
                int32_t const logicalPage = token / rt::kTOKENS_PER_PAGE;
                int32_t const inPage = token % rt::kTOKENS_PER_PAGE;
                size_t const src = static_cast<size_t>(row[logicalPage]) * pageElems
                    + static_cast<size_t>(inPage) * H * D + head * D + dim;
                size_t const dst = static_cast<size_t>(head) * S * D + token * D + dim;
                ASSERT_EQ(kOut[dst], poolHost[src]);
                ASSERT_EQ(vOut[dst], poolHost[src + static_cast<size_t>(numPages) * pageElems]);
            }
}

TEST(MergeGatheredSplitKVToHeadMajorTest, ReordersRankMajorShardsIntoGlobalHeads)
{
    cudaStream_t stream{nullptr};
    constexpr int32_t kTENSOR_PARALLEL_SIZE{2};
    constexpr int32_t kBATCH_SIZE{2};
    constexpr int32_t kSEQUENCE_LENGTH{4};
    constexpr int32_t kLOCAL_KV_HEADS{2};
    constexpr int32_t kHEAD_DIM{3};
    constexpr int32_t kGLOBAL_KV_HEADS{kTENSOR_PARALLEL_SIZE * kLOCAL_KV_HEADS};
    constexpr int32_t kKV_COMPONENTS{2};
    size_t const planeElements = static_cast<size_t>(kBATCH_SIZE) * kSEQUENCE_LENGTH * kLOCAL_KV_HEADS * kHEAD_DIM;

    // Given rank-major all-gather output laid out as [rank, K/V, B, S, Hlocal, D].
    std::vector<half> gatheredHost(static_cast<size_t>(kTENSOR_PARALLEL_SIZE) * kKV_COMPONENTS * planeElements);
    for (int32_t rank = 0; rank < kTENSOR_PARALLEL_SIZE; ++rank)
    {
        for (int32_t kv = 0; kv < kKV_COMPONENTS; ++kv)
        {
            for (int32_t batch = 0; batch < kBATCH_SIZE; ++batch)
            {
                for (int32_t token = 0; token < kSEQUENCE_LENGTH; ++token)
                {
                    for (int32_t head = 0; head < kLOCAL_KV_HEADS; ++head)
                    {
                        for (int32_t dim = 0; dim < kHEAD_DIM; ++dim)
                        {
                            size_t const source
                                = (((((static_cast<size_t>(rank) * kKV_COMPONENTS + kv) * kBATCH_SIZE + batch)
                                            * kSEQUENCE_LENGTH
                                        + token)
                                           * kLOCAL_KV_HEADS
                                       + head)
                                      * kHEAD_DIM)
                                + dim;
                            gatheredHost[source] = __float2half(
                                static_cast<float>(rank * 1000 + kv * 400 + batch * 100 + token * 20 + head * 5 + dim)
                                / 8.0F);
                        }
                    }
                }
            }
        }
    }
    rt::Tensor gathered(
        {kTENSOR_PARALLEL_SIZE, kKV_COMPONENTS, kBATCH_SIZE, kSEQUENCE_LENGTH, kLOCAL_KV_HEADS, kHEAD_DIM},
        rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor kDst(
        {kBATCH_SIZE, kGLOBAL_KV_HEADS, kSEQUENCE_LENGTH, kHEAD_DIM}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor vDst(
        {kBATCH_SIZE, kGLOBAL_KV_HEADS, kSEQUENCE_LENGTH, kHEAD_DIM}, rt::DeviceType::kGPU, DataType::kHALF);
    copyHostToDevice(gathered, gatheredHost);

    // When the shards are converted to the action engine's head-major tensors.
    kernel::mergeGatheredSplitKVToHeadMajor(gathered.rawPointer(), kDst.rawPointer(), vDst.rawPointer(),
        kTENSOR_PARALLEL_SIZE, kBATCH_SIZE, kSEQUENCE_LENGTH, kSEQUENCE_LENGTH, kLOCAL_KV_HEADS, kHEAD_DIM, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto const kOut = copyDeviceToHost<half>(kDst);
    auto const vOut = copyDeviceToHost<half>(vDst);

    // Then every global head contains the corresponding rank-local head for both K and V.
    for (int32_t batch = 0; batch < kBATCH_SIZE; ++batch)
    {
        for (int32_t globalHead = 0; globalHead < kGLOBAL_KV_HEADS; ++globalHead)
        {
            for (int32_t token = 0; token < kSEQUENCE_LENGTH; ++token)
            {
                for (int32_t dim = 0; dim < kHEAD_DIM; ++dim)
                {
                    int32_t const rank = globalHead / kLOCAL_KV_HEADS;
                    int32_t const localHead = globalHead % kLOCAL_KV_HEADS;
                    size_t const sourceK
                        = (((((static_cast<size_t>(rank) * kKV_COMPONENTS) * kBATCH_SIZE + batch) * kSEQUENCE_LENGTH
                                + token)
                                   * kLOCAL_KV_HEADS
                               + localHead)
                              * kHEAD_DIM)
                        + dim;
                    size_t const sourceV = sourceK + planeElements;
                    size_t const destination
                        = (((static_cast<size_t>(batch) * kGLOBAL_KV_HEADS + globalHead) * kSEQUENCE_LENGTH + token)
                              * kHEAD_DIM)
                        + dim;
                    ASSERT_EQ(__half_as_ushort(kOut[destination]), __half_as_ushort(gatheredHost[sourceK]));
                    ASSERT_EQ(__half_as_ushort(vOut[destination]), __half_as_ushort(gatheredHost[sourceV]));
                }
            }
        }
    }
}

TEST(MergeGatheredSplitKVToHeadMajorTest, CompactGatherZeroFillsActionCapacity)
{
    // Given TP2 KV shards shorter than the action-buffer capacity.
    cudaStream_t stream{nullptr};
    constexpr int32_t kTP{2};
    constexpr int32_t kBATCH{2};
    constexpr int32_t kGATHERED_SEQ{2};
    constexpr int32_t kACTION_SEQ{5};
    constexpr int32_t kLOCAL_HEADS{1};
    constexpr int32_t kHEAD_DIM{2};
    constexpr int32_t kKV_COMPONENTS{2};
    size_t const shardElements = static_cast<size_t>(kBATCH) * kGATHERED_SEQ * kLOCAL_HEADS * kHEAD_DIM;
    std::vector<half> gatheredHost(static_cast<size_t>(kTP) * kKV_COMPONENTS * shardElements);
    for (size_t i = 0; i < gatheredHost.size(); ++i)
    {
        gatheredHost[i] = __float2half(static_cast<float>(i + 1));
    }

    rt::Tensor gathered(
        {kTP, kKV_COMPONENTS, kBATCH, kGATHERED_SEQ, kLOCAL_HEADS, kHEAD_DIM}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor kDst({kBATCH, kTP * kLOCAL_HEADS, kACTION_SEQ, kHEAD_DIM}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor vDst({kBATCH, kTP * kLOCAL_HEADS, kACTION_SEQ, kHEAD_DIM}, rt::DeviceType::kGPU, DataType::kHALF);
    copyHostToDevice(gathered, gatheredHost);

    // When the shards are merged into head-major action buffers.
    kernel::mergeGatheredSplitKVToHeadMajor(gathered.rawPointer(), kDst.rawPointer(), vDst.rawPointer(), kTP, kBATCH,
        kGATHERED_SEQ, kACTION_SEQ, kLOCAL_HEADS, kHEAD_DIM, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto const kOut = copyDeviceToHost<half>(kDst);
    auto const vOut = copyDeviceToHost<half>(vDst);

    // Then live K/V values are preserved and every unused position is zero.
    for (int32_t batch = 0; batch < kBATCH; ++batch)
    {
        for (int32_t rank = 0; rank < kTP; ++rank)
        {
            for (int32_t token = 0; token < kACTION_SEQ; ++token)
            {
                for (int32_t dim = 0; dim < kHEAD_DIM; ++dim)
                {
                    size_t const dst
                        = ((static_cast<size_t>(batch) * kTP + rank) * kACTION_SEQ + token) * kHEAD_DIM + dim;
                    for (int32_t kv = 0; kv < kKV_COMPONENTS; ++kv)
                    {
                        uint16_t expected = 0;
                        if (token < kGATHERED_SEQ)
                        {
                            size_t const src
                                = ((((static_cast<size_t>(rank) * kKV_COMPONENTS + kv) * kBATCH + batch) * kGATHERED_SEQ
                                       + token)
                                      * kHEAD_DIM)
                                + dim;
                            expected = __half_as_ushort(gatheredHost[src]);
                        }
                        auto const& output = kv == 0 ? kOut : vOut;
                        ASSERT_EQ(__half_as_ushort(output[dst]), expected);
                    }
                }
            }
        }
    }
}

//=============================================================================
// Packed K8V4 pool: gatherPagedKVToSplit decodes V rows (code * scale + zero) to FP16
//=============================================================================
namespace
{
//! Random bytes everywhere, then the compact V plane (160-byte rows starting at @p vPlaneStart) gets metadata from finite fp16
//! with the awkward cases mixed in (zero scale, the smallest subnormal, the largest finite value, negative zero).
void fillPackedPool(std::vector<int8_t>& pool, std::mt19937& gen, size_t vPlaneStart)
{
    std::uniform_int_distribution<int32_t> byteDist(-128, 127);
    std::uniform_real_distribution<float> metaDist(-8.F, 8.F);
    for (auto& b : pool)
    {
        b = static_cast<int8_t>(byteDist(gen));
    }
    size_t const rows = (pool.size() - vPlaneStart) / kernel::kVInt4PackedUsedBytes;
    for (size_t r = 0; r < rows; ++r)
    {
        uint8_t* row = reinterpret_cast<uint8_t*>(pool.data()) + vPlaneStart + r * kernel::kVInt4PackedUsedBytes;
        for (int32_t g = 0; g < 8; ++g)
        {
            float scale = std::fabs(metaDist(gen)) * 0.1F;
            float zero = metaDist(gen);
            switch ((r + g) % 13)
            {
            case 0: scale = 0.F; break;
            case 1: scale = 5.9604645e-8F; break; // smallest fp16 subnormal
            case 2: scale = 60000.F / 15.F; zero = -30000.F; break;
            case 3: zero = -0.F; break;
            case 4: scale = 65504.F; zero = 65504.F; break; // code * scale + zero overflows to +inf in every channel with code > 0
            default: break;
            }
            __half const hs = __float2half_rn(scale);
            __half const hz = __float2half_rn(zero);
            std::memcpy(row + kernel::vInt4PackedScaleByte(g), &hs, 2);
            std::memcpy(row + kernel::vInt4PackedZeroByte(g), &hz, 2);
        }
    }
}

void runPackedGather(bool rawInt8K, int32_t zeroFillTail)
{
    SCOPED_TRACE(std::string("rawInt8K=") + (rawInt8K ? "1" : "0") + " tail=" + std::to_string(zeroFillTail));
    cudaStream_t stream{nullptr};
    int32_t const B = 2, H = 2, D = 256, maxPagesPerSeq = 4;
    int32_t const S = 3 * rt::kTOKENS_PER_PAGE + 50;
    int32_t const numPhysicalPages = 10;
    float const kScale = 0.0371f, vScale = 99.0f; // vScale must be ignored for packed V rows
    size_t const pageElems = (size_t) rt::kTOKENS_PER_PAGE * H * D;
    size_t const vPageBytes = (size_t) rt::kTOKENS_PER_PAGE * H * kernel::kVInt4PackedUsedBytes;
    size_t const vPlaneStart = (size_t) numPhysicalPages * pageElems;
    std::vector<int8_t> poolHost(vPlaneStart + (size_t) numPhysicalPages * vPageBytes);
    std::mt19937 gen(777U);
    fillPackedPool(poolHost, gen, vPlaneStart);

    rt::KVPageTable pageTable(B, maxPagesPerSeq, numPhysicalPages);
    std::vector<int32_t> const slot0KIds = {9, 3, 6, 5};
    std::vector<int32_t> const slot1KIds = {0, 7};
    pageTable.setRow(0, slot0KIds.data(), static_cast<int32_t>(slot0KIds.size()));
    pageTable.setRow(1, slot1KIds.data(), static_cast<int32_t>(slot1KIds.size()));
    pageTable.upload(stream);

    // Slot 0 is live only up to 3 * 128 + 20 tokens: the rows after it, in the same page, hold NaN metadata like a pool that
    // was never written.
    std::vector<int32_t> const lens = {3 * rt::kTOKENS_PER_PAGE + 20, 2 * rt::kTOKENS_PER_PAGE};
    {
        // The rows after the live length of slot 0's last page hold NaN metadata, as a pool that was never written would.
        int32_t const vPage = slot0KIds[3] + numPhysicalPages;
        for (int32_t token = lens[0] - 3 * rt::kTOKENS_PER_PAGE; token < rt::kTOKENS_PER_PAGE; ++token)
        {
            for (int32_t h = 0; h < H; ++h)
            {
                uint8_t* row = reinterpret_cast<uint8_t*>(&poolHost[vPlaneStart + (size_t) (vPage - numPhysicalPages) * vPageBytes
                    + ((size_t) token * H + h) * kernel::kVInt4PackedUsedBytes]);
                for (int32_t g = 0; g < 8; ++g)
                {
                    uint32_t const nanPair = 0x7E007E00U;
                    std::memcpy(row + kernel::vInt4PackedScaleByte(g), &nanPair, 4);
                }
            }
        }
    }
    size_t const vol = (size_t) B * S * H * D;
    std::vector<int8_t> expectedKRaw(vol, 0);
    std::vector<half> expectedKHalf(vol, half(0.f)), expectedV(vol, half(0.f));
    std::vector<int8_t> kUntouched(vol, 0);
    for (int32_t b = 0; b < B; ++b)
    {
        int32_t const* row = pageTable.hostRow(b);
        for (int32_t l = 0; l < maxPagesPerSeq; ++l)
        {
            int32_t const tokenStart = l * rt::kTOKENS_PER_PAGE;
            int32_t const tokensInPage = std::min(rt::kTOKENS_PER_PAGE, S - tokenStart);
            int32_t const kPage = row[l];
            int32_t const vPage = row[maxPagesPerSeq + l];
            for (int32_t t = 0; t < tokensInPage; ++t)
            {
                for (int32_t h = 0; h < H; ++h)
                {
                    size_t const dstRow = splitIdx(b, tokenStart + t, h, 0, S, H, D);
                    size_t const srcRow = (size_t) t * H * D + h * D;
                    if (kPage >= 0)
                    {
                        for (int32_t d = 0; d < D; ++d)
                        {
                            int8_t const kv = poolHost[(size_t) kPage * pageElems + srcRow + d];
                            expectedKRaw[dstRow + d] = kv;
                            expectedKHalf[dstRow + d] = __float2half(static_cast<float>(kv) * kScale);
                        }
                    }
                    if (vPage >= 0 && tokenStart + t < lens[b])
                    {
                        std::vector<float> decoded(D);
                        kernel::vInt4UnpackRowHost(
                            reinterpret_cast<uint8_t const*>(&poolHost[vPlaneStart + (size_t) (vPage - numPhysicalPages) * vPageBytes
                                + ((size_t) t * H + h) * kernel::kVInt4PackedUsedBytes]),
                            decoded.data());
                        for (int32_t d = 0; d < D; ++d)
                        {
                            expectedV[dstRow + d] = __float2half(decoded[d]);
                        }
                    }
                }
            }
        }
    }

    rt::Tensor poolTensor({(int64_t) poolHost.size()}, rt::DeviceType::kGPU, DataType::kINT8);
    copyHostToDevice(poolTensor, poolHost);
    rt::Tensor kDstTensor({B, S, H, D}, rt::DeviceType::kGPU, rawInt8K ? DataType::kINT8 : DataType::kHALF);
    rt::Tensor vDstTensor({B, S, H, D}, rt::DeviceType::kGPU, DataType::kHALF);
    std::vector<half> const canaryV(vol, half(123.f));
    copyHostToDevice(vDstTensor, canaryV);
    if (rawInt8K)
    {
        copyHostToDevice(kDstTensor, std::vector<int8_t>(vol, int8_t{77}));
    }
    else
    {
        copyHostToDevice(kDstTensor, std::vector<half>(vol, half(123.f)));
    }
    rt::Tensor kvSeqLens = makeKvSeqLens(lens);
    kernel::gatherPagedKVToSplit(poolTensor.rawPointer(), kDstTensor.rawPointer(), vDstTensor.rawPointer(),
        pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), maxPagesPerSeq, B, S, H, D,
        sizeof(int8_t), kernel::KVPoolQuant::kINT8PackedV, kScale, vScale, stream, zeroFillTail, -1, rawInt8K,
        numPhysicalPages);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<half> const vOut = copyDeviceToHost<half>(vDstTensor);
    int32_t bad = 0;
    for (size_t i = 0; i < vol && bad < 10; ++i)
    {
        int32_t const token = static_cast<int32_t>((i / ((size_t) H * D)) % S);
        int32_t const b = static_cast<int32_t>(i / ((size_t) S * H * D));
        if (zeroFillTail == 0 && token / rt::kTOKENS_PER_PAGE * rt::kTOKENS_PER_PAGE >= lens[b])
        {
            // A page starting at or beyond the live length is left untouched in live-bounded mode: the canary must survive.
            if (__half_as_ushort(vOut[i]) != __half_as_ushort(half(123.f)))
            {
                ++bad;
                ADD_FAILURE() << "untouched page was written at flat idx " << i;
            }
            continue;
        }
        if (__half_as_ushort(vOut[i]) != __half_as_ushort(expectedV[i]))
        {
            ++bad;
            ADD_FAILURE() << "V mismatch at flat idx " << i << " (token " << token << ")";
        }
    }
    EXPECT_EQ(bad, 0);
    if (rawInt8K)
    {
        std::vector<int8_t> const kOut = copyDeviceToHost<int8_t>(kDstTensor);
        for (size_t i = 0; i < vol; ++i)
        {
            int32_t const token = static_cast<int32_t>((i / ((size_t) H * D)) % S);
            int32_t const b = static_cast<int32_t>(i / ((size_t) S * H * D));
            if (zeroFillTail == 0 && token / rt::kTOKENS_PER_PAGE * rt::kTOKENS_PER_PAGE >= lens[b])
            {
                continue;
            }
            ASSERT_EQ(kOut[i], expectedKRaw[i]) << "raw K mismatch at " << i;
        }
    }
    else
    {
        std::vector<half> const kOut = copyDeviceToHost<half>(kDstTensor);
        for (size_t i = 0; i < vol; ++i)
        {
            int32_t const token = static_cast<int32_t>((i / ((size_t) H * D)) % S);
            int32_t const b = static_cast<int32_t>(i / ((size_t) S * H * D));
            if (zeroFillTail == 0 && token / rt::kTOKENS_PER_PAGE * rt::kTOKENS_PER_PAGE >= lens[b])
            {
                continue;
            }
            ASSERT_EQ(__half_as_ushort(kOut[i]), __half_as_ushort(expectedKHalf[i])) << "K mismatch at " << i;
        }
    }
}
} // namespace

TEST(GatherPagedKVToSplitTest, PackedVScrambledTableMatchesHostDecode)
{
    runPackedGather(/*rawInt8K=*/false, -1);
}

TEST(GatherPagedKVToSplitTest, PackedVRawKScrambledTableMatchesHostDecode)
{
    runPackedGather(/*rawInt8K=*/true, -1);
}

TEST(GatherPagedKVToSplitTest, PackedVLiveBoundedTail)
{
    runPackedGather(/*rawInt8K=*/false, 0);
}

TEST(GatherPagedKVToSplitTest, PackedVRejectsOtherHeadDimsAndElementSizes)
{
    cudaStream_t stream{nullptr};
    rt::Tensor pool({1 << 20}, rt::DeviceType::kGPU, DataType::kINT8);
    rt::Tensor kDst({1, 128, 1, 128}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor vDst({1, 128, 1, 128}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::KVPageTable pageTable(1, 1, 2);
    pageTable.setIdentity();
    pageTable.upload(stream);
    rt::Tensor kvSeqLens = makeKvSeqLens({128});
    EXPECT_THROW(kernel::gatherPagedKVToSplit(pool.rawPointer(), kDst.rawPointer(), vDst.rawPointer(),
                     pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), 1, 1, 128, 1, 128,
                     sizeof(int8_t), kernel::KVPoolQuant::kINT8PackedV, 1.F, 1.F, stream),
        std::exception);
    EXPECT_THROW(kernel::gatherPagedKVToSplit(pool.rawPointer(), kDst.rawPointer(), vDst.rawPointer(),
                     pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), 1, 1, 128, 1, 256,
                     sizeof(half), kernel::KVPoolQuant::kINT8PackedV, 1.F, 1.F, stream),
        std::exception);
    // A compact pool needs its plane size.
    rt::Tensor kDst256({1, 128, 1, 256}, rt::DeviceType::kGPU, DataType::kHALF);
    rt::Tensor vDst256({1, 128, 1, 256}, rt::DeviceType::kGPU, DataType::kHALF);
    EXPECT_THROW(kernel::gatherPagedKVToSplit(pool.rawPointer(), kDst256.rawPointer(), vDst256.rawPointer(),
                     pageTable.kernelView().dataPointer<int32_t>(), kvSeqLens.dataPointer<int32_t>(), 1, 1, 128, 1, 256,
                     sizeof(int8_t), kernel::KVPoolQuant::kINT8PackedV, 1.F, 1.F, stream),
        std::exception);
}
