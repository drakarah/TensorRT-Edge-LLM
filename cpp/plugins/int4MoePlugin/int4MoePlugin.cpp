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

#include <cmath>
#include "int4MoePlugin.h"

#include "common/checkMacros.h"
#include "common/cudaUtils.h"
#include "common/logger.h"
#include "common/stringUtils.h"
#include "common/tensor.h"
#include "common/trtInterop.h"
#include "cpuMissPool.h"
#include "kernels/moe/moeActivationKernels.h"
#include "kernels/moe/moeAlignSumKernels.h"
#include "kernels/moe/moeMarlinIndicesKernels.h"
#include "kernels/moe/moeTopkSoftmaxKernels.h"
#include "kernels/moe/moe_marlin/moeMarlin.h"
#include "routedExpertRing.h"
#include "plugins/utils/pluginUtils.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <cuda_fp16.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>

using namespace nvinfer1;
namespace trt_edgellm
{
namespace plugins
{
using nvinfer1::DataType;

namespace
{
constexpr char const* kINT4_MOE_PLUGIN_VERSION{"1"};
constexpr char const* kINT4_MOE_PLUGIN_NAME{"Int4MoePlugin"};

// Supported plugin-level activation types.
constexpr auto kACTIVATION_SILU = static_cast<ActivationType>(0);
constexpr auto kACTIVATION_GEGLU = static_cast<ActivationType>(5);
constexpr std::array<ActivationType, 2> kSUPPORTED_ACTIVATION_TYPES{kACTIVATION_SILU, kACTIVATION_GEGLU};
constexpr int32_t kSMALL_TOKEN_BLOCK_SIZE{8};
constexpr int32_t kLARGE_TOKEN_BLOCK_SIZE{32};
constexpr int32_t kTOKEN_MAJOR_SMALL_TOKEN_THRESHOLD{8};

bool getTokenCount(Dims const& hidden, int32_t hiddenSize, int64_t& tokenCount) noexcept
{
    if (hidden.nbDims != 2 || hidden.d[1] != hiddenSize || hidden.d[0] <= 0)
    {
        return false;
    }
    tokenCount = hidden.d[0];
    return true;
}

bool hasSameDims(Dims const& lhs, Dims const& rhs) noexcept
{
    if (lhs.nbDims != rhs.nbDims)
    {
        return false;
    }
    for (int32_t index = 0; index < lhs.nbDims; ++index)
    {
        if (lhs.d[index] != rhs.d[index])
        {
            return false;
        }
    }
    return true;
}

//! Selects a Marlin tile by aggregate token count. This is a performance heuristic; both tiles preserve the same
//! routing semantics and do not identify the execution phase.
int32_t getTunedMoeBlockSize(int64_t numTokens) noexcept
{
    //! EDGELLM_MOE_SMALL_THRESHOLD (read once at run time): token count up to which the 8-row block is used (default 8). With a
    //! verify tree of 16 the MoE sees 16 tokens x top-k rows spread over all experts, about one row per expert, so the 8-row
    //! block (smaller activation tile, no padding to 32 rows) is faster: 26B-A4B on the Orin decode +13-17% (METRICS 112).
    static int64_t const threshold = []() {
        char const* const env = std::getenv("EDGELLM_MOE_SMALL_THRESHOLD");
        return static_cast<int64_t>(env != nullptr ? std::atoi(env) : kTOKEN_MAJOR_SMALL_TOKEN_THRESHOLD);
    }();
    return numTokens <= threshold ? kSMALL_TOKEN_BLOCK_SIZE : kLARGE_TOKEN_BLOCK_SIZE;
}

bool hasValidRoutedRowCapacity(int64_t numTokens, int32_t numExperts, int32_t topK) noexcept
{
    int64_t const padding = static_cast<int64_t>(numExperts) * kLARGE_TOKEN_BLOCK_SIZE;
    return numTokens > 0 && numExperts > 0 && topK > 0 && padding < std::numeric_limits<int32_t>::max()
        && numTokens <= (std::numeric_limits<int32_t>::max() - padding) / topK;
}

// Workspace size for Int4 MoE plugin using accumulateWorkspaceSize (same order as assignTensorFromWorkspace in
// enqueue).
//! EDGELLM_MOE_STAGE_EXPERTS=1 at engine build: experts that live in pinned host memory (EDGELLM_HOST_EXTERNAL_WEIGHTS) are
//! copied to a device staging area, only the ones the routing selected, instead of being read by the GEMM over PCIe.
//! 0 = off, 1 = stage into the head of the TRT workspace, 2 = stage into private device buffers (no workspace reservation; the buffers also serve the
//! prefill prefetch, EDGELLM_MOE_PREFILL_OVERLAP).
int32_t stageExpertsFromEnv()
{
    char const* const value = std::getenv("EDGELLM_MOE_STAGE_EXPERTS");
    int32_t const mode = value != nullptr ? std::atoi(value) : 0;
    return mode < 0 ? 0 : (mode > 2 ? 2 : mode);
}

//! EDGELLM_MOE_TOKEN_TILE=<tokens> at engine build: the expert GEMM pipeline of a prefill pass runs over tiles of that many tokens (the experts are
//! staged once per layer for all tokens), so the workspace holds the intermediates of one tile instead of the whole prompt. 0 = off (default).
int32_t tokenTileFromEnv()
{
    char const* const value = std::getenv("EDGELLM_MOE_TOKEN_TILE");
    int32_t const tile = value != nullptr ? std::atoi(value) : 0;
    return tile < 16 ? 0 : tile;
}

//! Bytes of one staged layer: the four per-expert weight / scale tensors (inputs 2..5), 256-byte aligned each.
//! Element size of the expert weight inputs: int8 (packed Marlin bytes), int32 (the same bytes viewed as words) or fp16 (scales).
size_t expertElementBytes(nvinfer1::DataType type) noexcept
{
    return type == nvinfer1::DataType::kHALF ? 2 : (type == nvinfer1::DataType::kINT32 ? 4 : 1);
}

size_t stagedExpertBytes(nvinfer1::Dims const* const dims[4], nvinfer1::DataType const types[4]) noexcept
{
    size_t total = 0;
    for (int32_t i = 0; i < 4; ++i)
    {
        size_t bytes = 1;
        for (int32_t d = 0; d < dims[i]->nbDims; ++d)
        {
            bytes *= static_cast<size_t>(dims[i]->d[d]);
        }
        bytes *= (types[i] == nvinfer1::DataType::kHALF || types[i] == nvinfer1::DataType::kBF16)
            ? 2
            : (types[i] == nvinfer1::DataType::kINT32 || types[i] == nvinfer1::DataType::kFLOAT) ? 4 : 1;
        total += (bytes + 255) & ~static_cast<size_t>(255);
    }
    return total + 256; // + the routed-expert bitmap
}

//! EDGELLM_MOE_PREFILL_OVERLAP=1 (runtime): during prefill passes (>= kPrefetchMinTokens tokens) the experts of layer L+1 are copied by DMA on a
//! side stream into one of two private device buffers while layer L computes, so the PCIe copy that the routed-expert staging puts in front of every
//! layer's GEMMs (about 40% of a 3k-token prefill, METRICS R25m) is hidden behind compute. With that many tokens nearly every expert is routed in
//! every layer, so copying the whole layer is not wasteful. The first layer of a pass, chunks below the threshold and decode steps keep the staging
//! kernel / the expert cache. With stage mode 2 (engine built with EDGELLM_MOE_STAGE_EXPERTS=2) the staging kernel writes into buffer 0 of the same
//! private pair instead of the TRT workspace, so the pair replaces the workspace head (net cost: one layer of INT4 experts, ~386 MB for the 26B).
constexpr int32_t kPrefetchMinTokens = 128;

//! EDGELLM_MOE_TRACE=<file>: the fused routing kernel appends the 8 routed experts of every decode step (one row per layer visit, in call order) to a device
//! buffer that is written to <file> at exit (int32 [rows, 8]); analysis tool for expert unions across consecutive tokens. Debug only.
struct RouteTrace
{
    int32_t* rows{nullptr};
    int32_t* counter{nullptr};
    int32_t capacity{0};
    std::string path;
};

RouteTrace& routeTrace()
{
    static RouteTrace trace = []
    {
        RouteTrace t;
        char const* const value = std::getenv("EDGELLM_MOE_TRACE");
        if (value != nullptr && value[0] != '\0')
        {
            t.path = value;
            t.capacity = 48 * 8192;
            cudaError_t const e1 = cudaMalloc(&t.rows, static_cast<size_t>(t.capacity) * 8 * 4);
            cudaError_t const e2 = cudaMalloc(&t.counter, 4);
            cudaError_t const e3 = cudaMemset(t.counter, 0, 4);
            (void) e1;
            (void) e2;
            (void) e3;
        }
        return t;
    }();
    return trace;
}

//! Writes the trace file (rewritten when more rows arrived since the last dump); called from plugin destructors, while the CUDA context is still alive.
void dumpRouteTrace()
{
    RouteTrace& r = routeTrace();
    static int32_t lastRows = 0;
    if (r.rows == nullptr)
    {
        return;
    }
    int32_t n = 0;
    cudaDeviceSynchronize();
    if (cudaMemcpy(&n, r.counter, 4, cudaMemcpyDeviceToHost) != cudaSuccess)
    {
        return;
    }
    n = std::min(n, r.capacity);
    if (n == lastRows)
    {
        return;
    }
    lastRows = n;
    std::vector<int32_t> host(static_cast<size_t>(n) * 8);
    if (cudaMemcpy(host.data(), r.rows, host.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
    {
        return;
    }
    if (FILE* f = std::fopen(r.path.c_str(), "wb"))
    {
        std::fwrite(host.data(), 4, host.size(), f);
        std::fclose(f);
    }
}

//! EDGELLM_MOE_FUSED_ROUTING=0 disables the single-kernel routing preparation of small decode / verify steps (default on).
bool fusedRoutingEnabled()
{
    static bool const enabled = []
    {
        char const* const value = std::getenv("EDGELLM_MOE_FUSED_ROUTING");
        return value == nullptr || std::string(value) != "0";
    }();
    return enabled;
}

//! Number of SMs: the Marlin lock array has at most 4 ints per SM.
int32_t numSmsForLocks()
{
    static int32_t const sms = []
    {
        int32_t dev = 0;
        int32_t count = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev);
        return count;
    }();
    return sms;
}

bool prefillOverlapFromEnv()
{
    char const* const value = std::getenv("EDGELLM_MOE_PREFILL_OVERLAP");
    return value != nullptr && std::atoi(value) != 0;
}

//! EDGELLM_MOE_PREFILL_FROM_CACHE (default on, 0 = off): the prefill prefetch copies the experts that the decode cache already holds with a device-to-device copy
//! from their cache slot instead of over PCIe (the cache is not modified during prefill).
bool prefillFromCacheFromEnv()
{
    static bool const on = []() {
        char const* const v = std::getenv("EDGELLM_MOE_PREFILL_FROM_CACHE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

//! EDGELLM_MOE_RING_FROM_CACHE=1 (default off): the chunk ring copies resident experts from the decode cache as well. Measured slower than plain PCIe copies of every
//! expert on the 4060 (934 against 1,112 tok/s on an 8K prompt, engine built for 4,096-token passes): the batched small copies and the per-pass snapshot cost more than
//! the 15% of the bytes they save.
bool ringFromCacheFromEnv()
{
    static bool const on = []() {
        char const* const v = std::getenv("EDGELLM_MOE_RING_FROM_CACHE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

//! EDGELLM_MOE_CACHE_BIAS=<beta> (lossy, decode only; default 0.5, measured on Qwen3.6 only, set 0 for exact routing): the router prefers experts that are resident in the per-layer GPU expert cache by adding beta to their
//! logits before the top-k selection (combine weights stay the softmax of the original logits over the selected experts). Default 0.5 when unset; EDGELLM_MOE_CACHE_BIAS=0 gives exact routing.
//! beta 0.5: ~65% fewer cache misses for +0.09% perplexity, beta 1: 85% fewer for +1.5% (METRICS R25ar/R25av, Qwen3.6).
//! EDGELLM_MOE_ROUTE_BIAS=<beta> (lossy, decode steps only, route_mode 1; default 0 = exact routing): the sigmoid-routing score of an expert that is
//! resident in the layer's GPU expert cache gets beta added before the top-k selection (the combine weights stay the plain scores).
float routeBiasFromEnv()
{
    static float const beta = []() {
        char const* const v = std::getenv("EDGELLM_MOE_ROUTE_BIAS");
        return v != nullptr ? std::max(0.0f, static_cast<float>(std::atof(v))) : 0.0f;
    }();
    return beta;
}

float cacheBiasFromEnv()
{
    static float const beta = []() {
        char const* const v = std::getenv("EDGELLM_MOE_CACHE_BIAS");
        return v != nullptr ? std::max(0.0f, static_cast<float>(std::atof(v))) : 0.5f;
    }();
    return beta;
}

//! EDGELLM_MOE_TAIL_SKIP=<N> (lossy, opt-in, decode only; default 0 = off): with N > 0 an expert that is not resident in the cache and ranks at place N+1 or lower of the top-k is skipped
//! (not fetched, its weight dropped without renormalising), the rule of PolyStrata's --tail-skip. Measured offline on Qwen3.6 at 55 slots (METRICS R25bw): N=6 on exact routing removes 38% of the loaded
//! misses for +0.04% perplexity, N=5 54% for +0.26%; on top of EDGELLM_MOE_CACHE_BIAS=0.5 it adds +0.56% perplexity for 2.7 fewer miss points, so it is meant for exact routing (beta 0).
int32_t tailSkipFromEnv()
{
    static int32_t const n = []() {
        char const* const v = std::getenv("EDGELLM_MOE_TAIL_SKIP");
        return v != nullptr ? std::max(0, std::atoi(v)) : 0;
    }();
    return n;
}

//! EDGELLM_MOE_TAIL_ALL=1 (lossy, opt-in, decode only): with every expert resident (no expert cache, as on the Orin) EDGELLM_MOE_TAIL_SKIP=N skips every expert ranked N+1 or lower whose
//! normalised routing weight is below EDGELLM_MOE_TAIL_MIN_WEIGHT; the skipped slots point at the top-ranked expert with weight 0, so Marlin reads fewer distinct experts.
bool tailAllFromEnv()
{
    static bool const on = []() {
        char const* const v = std::getenv("EDGELLM_MOE_TAIL_ALL");
        return v != nullptr && std::string(v) == "1";
    }();
    return on;
}

//! EDGELLM_MOE_TAIL_MIN_WEIGHT=<w> (sigmoid routing, with EDGELLM_MOE_TAIL_SKIP=N): a tail expert is only skipped when its normalised routing weight is below w
//! (default 1e9 = every non-resident tail expert is skipped).
float tailMaxWeightFromEnv()
{
    static float const w = []() {
        char const* const v = std::getenv("EDGELLM_MOE_TAIL_MIN_WEIGHT");
        return v != nullptr ? static_cast<float>(std::atof(v)) : 1e9F;
    }();
    return w;
}

//! EDGELLM_MOE_TAIL_RENORM=1: the weights of the kept experts are renormalised after a tail skip (sigmoid routing only).
int32_t tailRenormFromEnv()
{
    static int32_t const n = []() {
        char const* const v = std::getenv("EDGELLM_MOE_TAIL_RENORM");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return n;
}

//! EDGELLM_MOE_PREFETCH=<M> (decode steps of <= 4 tokens, engines built with prefetch inputs; default 0 = off): the M best experts of the router logits
//! predicted for the next visit are filled into its cache on a side stream while the current visit computes. Exact: only the cache contents change.
int32_t prefetchFromEnv()
{
    static int32_t const m = []() {
        char const* const v = std::getenv("EDGELLM_MOE_PREFETCH");
        return v != nullptr ? std::clamp(std::atoi(v), 0, 16) : 0;
    }();
    return m;
}

//! The chain of consecutive visits: the event the next visit's side stream waits on, and the side stream itself. Visits are enqueued in execution order.
struct PrefetchChain
{
    cudaEvent_t prev{nullptr};
    cudaStream_t side{nullptr};
    static PrefetchChain& get()
    {
        static PrefetchChain chain;
        return chain;
    }
};

//! EDGELLM_MOE_CPU_MISS=1 (decode steps of <= 4 tokens served by the expert cache): a routed expert outside the cache is computed on the CPU from the pinned
//! host copy instead of being copied in. EDGELLM_MOE_CPU_ADMIT=<n> (default 2): the n-th miss of an expert brings it into the cache; 0 never does.
//! EDGELLM_MOE_CPU_THREADS=<n> (default 8): threads that spin for the work; EDGELLM_MOE_CPU_IDLE_MS=<ms> (default 1000, 0 = never): idle time after which they sleep 1 ms at a time.
bool cpuMissFromEnv()
{
    static bool const on = []() { char const* v = std::getenv("EDGELLM_MOE_CPU_MISS"); return v != nullptr && v[0] == '1'; }();
    return on;
}

int32_t cpuMissAdmitFromEnv()
{
    static int32_t const n = []() { char const* v = std::getenv("EDGELLM_MOE_CPU_ADMIT"); return v != nullptr ? std::atoi(v) : 2; }();
    return n;
}

//! EDGELLM_MOE_CPU_BUDGET=<n> (default 0 = no limit): at most n missed experts of one layer visit go to the CPU; the rest are copied over PCIe at the same time,
//! so both paths work on every visit instead of the CPU taking all of them.
int32_t cpuMissBudgetFromEnv()
{
    static int32_t const n = []() { char const* v = std::getenv("EDGELLM_MOE_CPU_BUDGET"); return v != nullptr ? std::max(0, std::atoi(v)) : 0; }();
    return n;
}

int32_t cpuMissThreadsFromEnv()
{
    static int32_t const n = []() { char const* v = std::getenv("EDGELLM_MOE_CPU_THREADS"); return v != nullptr ? std::clamp(std::atoi(v), 1, 64) : 8; }();
    return n;
}

//! Layer position inside the engine: the trailing integer of the plugin node name ("n0_18" -> 18); layers run in ascending order.
int32_t layerIdFromName(std::string const& name) noexcept
{
    size_t const pos = name.find_last_of('_');
    return pos == std::string::npos ? -1 : std::atoi(name.c_str() + pos + 1);
}

//! EDGELLM_FINITE_WATCH=1: every MoE layer records, for its input and output, the count of non-finite values, the largest finite |x| and the count of
//! |x| >= 30000 (fp16 limit 65504). A host thread reads the device counters on its own stream and logs changes; nothing else synchronises with it.
class FiniteWatch
{
public:
    static constexpr int32_t kSlots = 512;

    static FiniteWatch* get() noexcept
    {
        static FiniteWatch* instance = []() -> FiniteWatch* {
            char const* value = std::getenv("EDGELLM_FINITE_WATCH");
            if (value == nullptr || std::atoi(value) == 0)
            {
                return nullptr;
            }
            auto* watch = new FiniteWatch();
            return watch->mReady ? watch : nullptr;
        }();
        return instance;
    }

    uint32_t* counters(int32_t layerId, int32_t which) noexcept
    {
        int32_t const slot = layerId >= 0 && layerId < kSlots ? layerId : 0;
        return mDevice + (static_cast<size_t>(slot) * 2 + which) * 3;
    }

private:
    FiniteWatch()
    {
        size_t const bytes = static_cast<size_t>(kSlots) * 2 * 3 * sizeof(uint32_t);
        if (cudaMalloc(reinterpret_cast<void**>(&mDevice), bytes) != cudaSuccess || cudaMemset(mDevice, 0, bytes) != cudaSuccess
            || cudaStreamCreateWithFlags(&mStream, cudaStreamNonBlocking) != cudaSuccess)
        {
            cudaGetLastError();
            return;
        }
        mHost.assign(static_cast<size_t>(kSlots) * 2 * 3, 0);
        mLast.assign(mHost.size(), 0);
        mReady = true;
        std::thread([this]() { run(); }).detach();
    }

    void run() noexcept
    {
        int32_t tick = 0;
        while (true)
        {
            std::this_thread::sleep_for(std::chrono::seconds(5));
            if (cudaMemcpyAsync(mHost.data(), mDevice, mHost.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, mStream) != cudaSuccess
                || cudaStreamSynchronize(mStream) != cudaSuccess)
            {
                cudaGetLastError();
                continue;
            }
            float worst = 0.0F;
            int32_t worstSlot = -1;
            for (int32_t slot = 0; slot < kSlots * 2; ++slot)
            {
                uint32_t const bad = mHost[slot * 3];
                float maxAbs;
                std::memcpy(&maxAbs, &mHost[slot * 3 + 1], sizeof(float));
                if (bad != mLast[slot * 3])
                {
                    LOG_ERROR("FINITE: layer node %d %s: %u non-finite values so far (largest finite |x| %.1f)", slot / 2, slot % 2 == 0 ? "input" : "output", bad, maxAbs);
                    mLast[slot * 3] = bad;
                }
                if (maxAbs > worst)
                {
                    worst = maxAbs;
                    worstSlot = slot;
                }
            }
            if (++tick % 12 == 0 && worstSlot >= 0)
            {
                uint32_t near = 0;
                for (int32_t slot = 0; slot < kSlots * 2; ++slot)
                {
                    near += mHost[slot * 3 + 2];
                }
                LOG_INFO("FINITE: largest |x| %.1f (%.0f%% of the fp16 limit) at layer node %d %s; values >= 30000 so far: %u", worst, 100.0F * worst / 65504.0F,
                    worstSlot / 2, worstSlot % 2 == 0 ? "input" : "output", near);
            }
        }
    }

    uint32_t* mDevice{nullptr};
    cudaStream_t mStream{nullptr};
    std::vector<uint32_t> mHost;
    std::vector<uint32_t> mLast;
    bool mReady{false};
};

//! Layer ids of the MoE plugins of this process (for the automatic cache sizing). The node name carries a " [profile N]" suffix per optimisation
//! profile, so the layers are counted by their id, not by the name string.
std::set<int32_t>& moeLayerNames()
{
    static std::set<int32_t> names;
    return names;
}

std::mutex& moeLayerNamesMutex()
{
    static std::mutex mutex;
    return mutex;
}

void registerMoeLayerName(std::string const& name)
{
    std::lock_guard<std::mutex> lock(moeLayerNamesMutex());
    moeLayerNames().insert(layerIdFromName(name));
}

size_t moeLayerCount()
{
    std::lock_guard<std::mutex> lock(moeLayerNamesMutex());
    return moeLayerNames().size();
}

class PrefillExpertPrefetcher
{
public:
    enum class Result
    {
        kNone,       //!< no private buffer available
        kPrefetched, //!< ptrs hold this layer's experts, copied during the previous layer: no staging needed
        kTarget      //!< ptrs is an empty private buffer the staging kernel must fill (mode 2 only)
    };

    static PrefillExpertPrefetcher& get()
    {
        static PrefillExpertPrefetcher instance;
        return instance;
    }

    //! Allocate the private buffers (one, or two when prefetching) for layers of `bytes` bytes; false when the device is full.
    bool reserve(size_t bytes, bool two) noexcept
    {
        std::lock_guard<std::mutex> lock(mMutex);
        return ensure(bytes, two);
    }

    //! Called at the start of a layer's enqueue that needs staged experts (main stream `stream`). `prefetch` = this pass is long enough to prefetch the
    //! next layer; `wantTarget` = stage mode 2, a not-prefetched layer is staged into buffer 0 by the staging kernel.
    Result begin(int32_t layerId, void const* const src[4], size_t const bytes[4], cudaStream_t stream, bool prefetch, bool wantTarget,
        uint8_t* outPtrs[4]) noexcept
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (layerId < 0)
        {
            return Result::kNone;
        }
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess)
        {
            cudaGetLastError();
        }
        bool const capturing = capture != cudaStreamCaptureStatusNone; // graph capture: no cross-stream events, no prefetch
        if (capturing)
        {
            prefetch = false;
        }
        Layer& layer = mLayers[layerId];
        size_t total = 0;
        for (int32_t i = 0; i < 4; ++i)
        {
            layer.src[i] = src[i];
            layer.bytes[i] = bytes[i];
            layer.offset[i] = total;
            total += (bytes[i] + 255) & ~static_cast<size_t>(255);
        }
        layer.total = total;
        if (!ensure(total, prefetch || mTwo))
        {
            return Result::kNone;
        }
        int32_t current = -1;
        if (prefetch && mPendingLayer == layerId && mPendingBuf >= 0)
        {
            cudaStreamWaitEvent(stream, mCopyDone[mPendingBuf], 0);
            current = mPendingBuf;
        }
        else if (wantTarget && !capturing)
        {
            // a stale prefetch into buffer 0 may still be in flight: the staging kernel must not overwrite it before it lands
            for (int32_t b = 0; b < 2; ++b)
            {
                if (mCopyRecorded[b])
                {
                    cudaStreamWaitEvent(stream, mCopyDone[b], 0);
                }
            }
        }
        if (current < 0)
        {
            // first layer of a pass (nothing was prefetched for it): decode steps replay as a CUDA graph, so no host call tells us the cache changed since the snapshot
            mSnapshotValid = false;
        }
        mPendingLayer = -1;
        mPendingBuf = -1;
        int32_t const used = current >= 0 ? current : 0;
        if (current >= 0 || wantTarget)
        {
            for (int32_t i = 0; i < 4; ++i)
            {
                outPtrs[i] = mBuf[used] + layer.offset[i];
            }
        }
        auto next = mLayers.upper_bound(layerId);
        if (prefetch && mTwo && next != mLayers.end() && next->second.total <= mBufBytes)
        {
            int32_t const target = 1 - used;
            // everything queued on the main stream so far (the previous layer's GEMMs, which may still read this buffer) must finish first
            cudaEventRecord(mBufFree, stream);
            cudaStreamWaitEvent(mSide, mBufFree, 0);
            bool ok = true;
            CacheView const* const view = prefillFromCacheFromEnv() && snapshotCaches(stream) ? cacheView(next->first, next->second) : nullptr;
            mBatchDst.clear();
            mBatchSrc.clear();
            mBatchSize.clear();
            for (int32_t i = 0; i < 4 && ok; ++i)
            {
                uint8_t* const dst = mBuf[target] + next->second.offset[i];
                if (view == nullptr)
                {
                    ok = cudaMemcpyAsync(dst, next->second.src[i], next->second.bytes[i], cudaMemcpyHostToDevice, mSide) == cudaSuccess;
                    continue;
                }
                size_t const bpe = view->bytesPerExpert[i];
                int32_t const* const slots = mSnapshot.data() + static_cast<size_t>(view->snapshotAt) * view->numExperts;
                for (int32_t e = 0; e < view->numExperts;)
                {
                    if (slots[e] >= 0)
                    {
                        mBatchDst.push_back(dst + e * bpe);
                        mBatchSrc.push_back(view->tensors[i] + static_cast<size_t>(slots[e]) * bpe);
                        mBatchSize.push_back(bpe);
                        ++e;
                        continue;
                    }
                    int32_t run = e;
                    while (run < view->numExperts && slots[run] < 0)
                    {
                        ++run;
                    }
                    mBatchDst.push_back(dst + e * bpe);
                    mBatchSrc.push_back(static_cast<uint8_t const*>(next->second.src[i]) + e * bpe);
                    mBatchSize.push_back((run - e) * bpe);
                    e = run;
                }
            }
            if (ok && !mBatchDst.empty())
            {
                // one driver call for the whole layer instead of a few hundred cudaMemcpyAsync calls
                cudaMemcpyAttributes attrs{};
                attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
                size_t attrsIdx = 0;
                if (cudaMemcpyBatchAsync(mBatchDst.data(), mBatchSrc.data(), mBatchSize.data(), mBatchDst.size(), &attrs, &attrsIdx, 1, mSide)
                    != cudaSuccess)
                {
                    cudaGetLastError();
                    for (size_t k = 0; k < mBatchDst.size() && ok; ++k)
                    {
                        ok = cudaMemcpyAsync(mBatchDst[k], mBatchSrc[k], mBatchSize[k], cudaMemcpyDefault, mSide) == cudaSuccess;
                    }
                }
            }
            if (ok && cudaEventRecord(mCopyDone[target], mSide) == cudaSuccess)
            {
                mPendingLayer = next->first;
                mPendingBuf = target;
                mCopyRecorded[target] = true;
            }
            else
            {
                cudaGetLastError();
            }
        }
        if (current >= 0)
        {
            return Result::kPrefetched;
        }
        return wantTarget ? Result::kTarget : Result::kNone;
    }

    //! The decode cache of a layer (device slotOf[numExperts] and the four slot-major tensors); called by the plugin once its cache is allocated.
    void registerCache(int32_t layerId, int32_t const* slotOf, uint8_t const* const tensors[4], size_t const bytesPerExpert[4], int32_t numExperts) noexcept
    {
        std::lock_guard<std::mutex> lock(mMutex);
        CacheView& view = mCache[layerId];
        view.slotOf = slotOf;
        view.numExperts = numExperts;
        for (int32_t i = 0; i < 4; ++i)
        {
            view.tensors[i] = tensors[i];
            view.bytesPerExpert[i] = bytesPerExpert[i];
        }
        mSnapshotValid = false;
    }

    //! The plugin gave its cache up (a failed resize): drop the view so the freed memory is not read.
    void unregisterCache(int32_t layerId) noexcept
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mCache.erase(layerId);
        mSnapshotValid = false;
    }

    //! What the chunk ring needs of a layer's decode cache: the slot of every expert (-1 = not resident, host snapshot valid until the next refresh) and the slot-major
    //! tensors. `refresh` re-reads the slot maps (a pass starts: decode may have changed the caches since; the stream is synchronised). False when unavailable.
    struct ResidentView
    {
        int32_t const* slots{nullptr};
        uint8_t const* const* tensors{nullptr};
        size_t const* bytesPerExpert{nullptr};
        int32_t numExperts{0};
    };

    bool residentView(int32_t layerId, cudaStream_t stream, bool refresh, ResidentView* out) noexcept
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (refresh)
        {
            mSnapshotValid = false;
        }
        if (!snapshotCaches(stream))
        {
            return false;
        }
        auto const it = mCache.find(layerId);
        if (it == mCache.end() || it->second.snapshotAt < 0 || it->second.numExperts <= 0)
        {
            return false;
        }
        out->slots = mSnapshot.data() + static_cast<size_t>(it->second.snapshotAt) * it->second.numExperts;
        out->tensors = it->second.tensors;
        out->bytesPerExpert = it->second.bytesPerExpert;
        out->numExperts = it->second.numExperts;
        return true;
    }

    //! A decode step (or any non-prefill call) breaks the layer sequence: a prefetch issued for a layer that now will not run must not be consumed.
    void invalidate() noexcept
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mPendingLayer = -1;
        mPendingBuf = -1;
        mSnapshotValid = false;
    }

private:
    struct CacheView
    {
        int32_t const* slotOf{nullptr};
        uint8_t const* tensors[4]{};
        size_t bytesPerExpert[4]{};
        int32_t numExperts{0};
        int32_t snapshotAt{-1}; //!< index of this layer's slotOf copy in the host snapshot
    };

    struct Layer
    {
        void const* src[4]{};
        size_t bytes[4]{};
        size_t offset[4]{};
        size_t total{0};
    };

    bool ensure(size_t needed, bool two) noexcept
    {
        if (mFailed)
        {
            return false;
        }
        if (mReady && (mTwo || !two))
        {
            return needed <= mBufBytes;
        }
        // layer sizes are equal across the layers of this model; sized for the first layer seen
        size_t const size = mReady ? mBufBytes : needed;
        if (mBuf[0] == nullptr && cudaMalloc(reinterpret_cast<void**>(&mBuf[0]), size) != cudaSuccess)
        {
            cudaGetLastError();
            mFailed = true;
            LOG_WARNING("Int4MoePlugin: private expert buffer (%zu bytes) not allocated", size);
            return false;
        }
        if (two)
        {
            if (cudaMalloc(reinterpret_cast<void**>(&mBuf[1]), size) != cudaSuccess || cudaStreamCreateWithFlags(&mSide, cudaStreamNonBlocking) != cudaSuccess
                || cudaEventCreateWithFlags(&mCopyDone[0], cudaEventDisableTiming) != cudaSuccess
                || cudaEventCreateWithFlags(&mCopyDone[1], cudaEventDisableTiming) != cudaSuccess
                || cudaEventCreateWithFlags(&mBufFree, cudaEventDisableTiming) != cudaSuccess)
            {
                cudaGetLastError();
                if (mBuf[1] != nullptr)
                {
                    cudaFree(mBuf[1]);
                    mBuf[1] = nullptr;
                }
                LOG_WARNING("Int4MoePlugin: prefill prefetch buffer (%zu bytes) not allocated; staging without overlap", size);
                two = false;
            }
            else
            {
                mTwo = true;
            }
        }
        if (!mReady)
        {
            mBufBytes = size;
            mReady = true;
            LOG_INFO("Int4MoePlugin: private expert buffers %d x %.1f MiB (prefill overlap %s)", mTwo ? 2 : 1, size / 1048576.0, mTwo ? "on" : "off");
        }
        return needed <= mBufBytes;
    }

    //! Copies every registered layer's slotOf to the host once per run of prefill passes (decode steps invalidate it); the stream is synchronised once.
    bool snapshotCaches(cudaStream_t stream) noexcept
    {
        if (mSnapshotValid)
        {
            return true;
        }
        if (mCache.empty())
        {
            return false;
        }
        size_t const perLayer = mCache.begin()->second.numExperts;
        size_t const needed = perLayer * mCache.size();
        if (mSnapshotHost == nullptr || mSnapshotCapacity < needed)
        {
            if (mSnapshotHost != nullptr)
            {
                cudaFreeHost(mSnapshotHost);
            }
            mSnapshotHost = nullptr;
            if (cudaMallocHost(reinterpret_cast<void**>(&mSnapshotHost), needed * sizeof(int32_t)) != cudaSuccess)
            {
                cudaGetLastError();
                return false;
            }
            mSnapshotCapacity = needed;
        }
        int32_t index = 0;
        for (auto& entry : mCache)
        {
            CacheView& view = entry.second;
            if (view.numExperts != static_cast<int32_t>(perLayer)
                || cudaMemcpyAsync(mSnapshotHost + static_cast<size_t>(index) * perLayer, view.slotOf, perLayer * sizeof(int32_t), cudaMemcpyDeviceToHost, stream)
                    != cudaSuccess)
            {
                cudaGetLastError();
                return false;
            }
            view.snapshotAt = index++;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
        mSnapshot.assign(mSnapshotHost, mSnapshotHost + needed);
        mSnapshotValid = true;
        return true;
    }

    //! The cache view of a layer when its tensors have the cache's per-expert sizes, else null.
    CacheView const* cacheView(int32_t layerId, Layer const& layer) const noexcept
    {
        auto const it = mCache.find(layerId);
        if (it == mCache.end() || it->second.snapshotAt < 0 || it->second.numExperts <= 0)
        {
            return nullptr;
        }
        for (int32_t i = 0; i < 4; ++i)
        {
            if (layer.bytes[i] != it->second.bytesPerExpert[i] * it->second.numExperts)
            {
                return nullptr;
            }
        }
        return &it->second;
    }

    std::mutex mMutex;
    std::map<int32_t, CacheView> mCache;
    int32_t* mSnapshotHost{nullptr};
    size_t mSnapshotCapacity{0};
    std::vector<int32_t> mSnapshot;
    std::vector<void*> mBatchDst;
    std::vector<void const*> mBatchSrc;
    std::vector<size_t> mBatchSize;
    bool mSnapshotValid{false};
    std::map<int32_t, Layer> mLayers;
    uint8_t* mBuf[2]{nullptr, nullptr};
    size_t mBufBytes{0};
    cudaStream_t mSide{nullptr};
    cudaEvent_t mCopyDone[2]{nullptr, nullptr};
    cudaEvent_t mBufFree{nullptr};
    bool mCopyRecorded[2]{false, false};
    int32_t mPendingLayer{-1};
    int32_t mPendingBuf{-1};
    bool mReady{false};
    bool mTwo{false};
    bool mFailed{false};
};

//! EDGELLM_MOE_PREFILL_CHUNK=<experts> (serve time, needs an engine built with EDGELLM_MOE_STAGE_EXPERTS=2): the prefill expert GEMMs run in chunks of that many
//! experts. The experts of every chunk (gate/up tensors, then down tensors) are copied by DMA on a side stream into a small ring of private device buffers
//! (EDGELLM_MOE_PREFILL_RING slots, default 3) while the previous chunk's GEMM runs, across the layer boundary as well, so the whole layer never has to
//! be resident: the cost is RING x one chunk instead of one or two whole layers, and it does not grow with the number of experts. The Marlin GEMM is run once
//! per chunk on a compact copy of the routing arrays of that chunk (no kernel change).
int32_t prefillChunkFromEnv()
{
    char const* const value = std::getenv("EDGELLM_MOE_PREFILL_CHUNK");
    int32_t const chunk = value != nullptr ? std::atoi(value) : 0;
    return chunk > 0 ? chunk : 0;
}

//! EDGELLM_MOE_PREFILL_ROUTED_CHUNK=<experts> (serve time, default 0 = off, a value such as 16 turns it on; needs an engine built with EDGELLM_MOE_STAGE_EXPERTS=2): prefill passes that fit one
//! token tile run the expert GEMMs in chunks of that many routed experts; after the router has run, only the routed experts are copied by DMA into a small ring
//! (EDGELLM_MOE_PREFILL_ROUTED_RING slots, default 4) while the previous chunk's GEMM runs. Costs one host round trip of the routed list per layer. Pays only when a
//! pass routes to a small share of the experts: prompts of ordinary text do, application prompts route to 80-90% of them and run slower than with the whole-layer overlap.
int32_t routedChunkFromEnv()
{
    char const* const value = std::getenv("EDGELLM_MOE_PREFILL_ROUTED_CHUNK");
    int32_t const chunk = value != nullptr ? std::atoi(value) : 0;
    return chunk > 0 ? chunk : 0;
}

int32_t routedRingFromEnv()
{
    char const* const value = std::getenv("EDGELLM_MOE_PREFILL_ROUTED_RING");
    int32_t const slots = value != nullptr ? std::atoi(value) : 4;
    return slots < 2 ? 2 : (slots > 16 ? 16 : slots);
}

class ExpertChunkRing
{
public:
    static ExpertChunkRing& get()
    {
        static ExpertChunkRing instance;
        return instance;
    }

    //! Allocate the ring for experts with `bpe[i]` bytes per expert in tensor i (0/1 gate-up weights/scales, 2/3 down weights/scales).
    bool reserve(size_t const bpe[4], int32_t numExperts, int32_t chunkExperts) noexcept
    {
        std::lock_guard<std::mutex> lock(mMutex);
        return ensure(bpe, numExperts, chunkExperts);
    }

    size_t ringBytes(size_t const bpe[4], int32_t chunkExperts) const noexcept
    {
        return static_cast<size_t>(slotCount()) * slotBytesFor(bpe, chunkExperts);
    }

    void registerLayer(int32_t layerId, void const* const src[4], size_t const bpe[4])
    {
        std::lock_guard<std::mutex> lock(mMutex);
        LayerSrc& layer = mLayers[layerId];
        for (int32_t i = 0; i < 4; ++i)
        {
            layer.src[i] = src[i];
            layer.bpe[i] = bpe[i];
        }
    }

    //! Wait for the copy of task (layerId, phase, chunk) (phase 0 = gate-up, 1 = down) and return its slot base pointer; the copies of the next tasks are
    //! issued first. Call release() after the GEMM of the task has been enqueued.
    bool acquire(int32_t layerId, int32_t phase, int32_t chunk, cudaStream_t stream, uint8_t** base, int32_t* weightsOffset, int32_t* scalesOffset) noexcept
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (!mReady)
        {
            return false;
        }
        if (mQueue.empty() || mQueue.front().layerId != layerId || mQueue.front().phase != phase || mQueue.front().chunk != chunk)
        {
            // a new pass (or a break in the sequence): start the pipeline at this task; stale copies already queued on the side stream finish first
            // (single side stream, in order), so reusing their slots is safe
            mQueue.clear();
            mCursorValid = false;
            mFreshPass = true;
            issue(layerId, phase, chunk, stream);
        }
        issueAhead(stream);
        if (mQueue.empty())
        {
            return false;
        }
        Issued const& task = mQueue.front();
        cudaStreamWaitEvent(stream, mCopyDone[task.slot], 0);
        *base = mBuf[task.slot];
        *weightsOffset = 0;
        *scalesOffset = static_cast<int32_t>(mScalesOffset[phase]);
        return true;
    }

    void release(cudaStream_t stream) noexcept
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (mQueue.empty())
        {
            return;
        }
        int32_t const slot = mQueue.front().slot;
        cudaEventRecord(mSlotFree[slot], stream);
        mSlotUsed[slot] = true;
        mQueue.pop_front();
        issueAhead(stream);
    }

    int32_t chunkExperts() const noexcept
    {
        return mChunk;
    }

private:
    struct LayerSrc
    {
        void const* src[4]{};
        size_t bpe[4]{};
    };
    struct Issued
    {
        int32_t layerId;
        int32_t phase;
        int32_t chunk;
        int32_t slot;
    };

    static int32_t slotCount() noexcept
    {
        char const* const value = std::getenv("EDGELLM_MOE_PREFILL_RING");
        int32_t const slots = value != nullptr ? std::atoi(value) : 3;
        return slots < 2 ? 2 : (slots > 8 ? 8 : slots);
    }

    static size_t align256(size_t bytes) noexcept
    {
        return (bytes + 255) & ~static_cast<size_t>(255);
    }

    //! Bytes of one ring slot: the larger of a gate-up chunk (tensors 0 + 1) and a down chunk (tensors 2 + 3), each tensor 256-byte aligned.
    static size_t slotBytesFor(size_t const bpe[4], int32_t chunkExperts) noexcept
    {
        size_t const e = static_cast<size_t>(chunkExperts);
        size_t const gateUp = align256(e * bpe[0]) + align256(e * bpe[1]);
        size_t const down = align256(e * bpe[2]) + align256(e * bpe[3]);
        return std::max(gateUp, down);
    }

    bool ensure(size_t const bpe[4], int32_t numExperts, int32_t chunkExperts) noexcept
    {
        if (mFailed)
        {
            return false;
        }
        if (mReady)
        {
            return true;
        }
        mNumExperts = numExperts;
        mChunk = std::min(chunkExperts, numExperts);
        mRing = slotCount();
        for (int32_t i = 0; i < 4; ++i)
        {
            mBpe[i] = bpe[i];
        }
        mScalesOffset[0] = align256(static_cast<size_t>(mChunk) * bpe[0]);
        mScalesOffset[1] = align256(static_cast<size_t>(mChunk) * bpe[2]);
        mSlotBytes = slotBytesFor(bpe, mChunk);
        bool ok = cudaStreamCreateWithFlags(&mSide, cudaStreamNonBlocking) == cudaSuccess;
        for (int32_t i = 0; i < mRing && ok; ++i)
        {
            ok = cudaMalloc(reinterpret_cast<void**>(&mBuf[i]), mSlotBytes) == cudaSuccess
                && cudaEventCreateWithFlags(&mCopyDone[i], cudaEventDisableTiming) == cudaSuccess
                && cudaEventCreateWithFlags(&mSlotFree[i], cudaEventDisableTiming) == cudaSuccess;
        }
        if (!ok)
        {
            cudaGetLastError();
            for (int32_t i = 0; i < mRing; ++i)
            {
                if (mBuf[i] != nullptr)
                {
                    cudaFree(mBuf[i]);
                    mBuf[i] = nullptr;
                }
            }
            mFailed = true;
            LOG_ERROR("Int4MoePlugin: prefill chunk ring (%d x %zu bytes) not allocated", mRing, mSlotBytes);
            return false;
        }
        mReady = true;
        LOG_INFO("Int4MoePlugin: prefill chunk ring %d x %.1f MiB (%d experts per chunk)", mRing, mSlotBytes / 1048576.0, mChunk);
        return true;
    }

    int32_t chunksPerPhase() const noexcept
    {
        return (mNumExperts + mChunk - 1) / mChunk;
    }

    //! The task that follows (layer, phase, chunk) in execution order, false when the next layer is not known yet.
    bool nextTask(int32_t& layer, int32_t& phase, int32_t& chunk) const
    {
        if (chunk + 1 < chunksPerPhase())
        {
            ++chunk;
            return true;
        }
        if (phase == 0)
        {
            phase = 1;
            chunk = 0;
            return true;
        }
        auto it = mLayers.upper_bound(layer);
        if (it == mLayers.end())
        {
            return false;
        }
        layer = it->first;
        phase = 0;
        chunk = 0;
        return true;
    }

    void issue(int32_t layerId, int32_t phase, int32_t chunk, cudaStream_t mainStream) noexcept
    {
        auto it = mLayers.find(layerId);
        if (it == mLayers.end())
        {
            return;
        }
        int32_t const slot = mIssueCounter % mRing;
        ++mIssueCounter;
        if (mSlotUsed[slot])
        {
            cudaStreamWaitEvent(mSide, mSlotFree[slot], 0); // the GEMM that last read this slot has been enqueued on the main stream
        }
        (void) mainStream;
        int32_t const e0 = chunk * mChunk;
        int32_t const count = std::min(mChunk, mNumExperts - e0);
        int32_t const t0 = phase == 0 ? 0 : 2;
        size_t offset = 0;
        // experts that the decode cache holds are copied from their slot on the device instead of over PCIe (the cache is not modified during prefill)
        PrefillExpertPrefetcher::ResidentView view{};
        bool const fresh = mFreshPass;
        bool haveView = ringFromCacheFromEnv() && prefillFromCacheFromEnv() && PrefillExpertPrefetcher::get().residentView(layerId, mainStream, mFreshPass, &view)
            && view.numExperts == mNumExperts;
        mFreshPass = false;
        if (fresh)
        {
            LOG_DEBUG("Int4MoePlugin chunk ring: pass starts at layer %d, previous pass copied %.1f MiB from the cache and %.1f MiB over PCIe, cache view %s", layerId,
                mCopiedFromCache / 1048576.0, mCopiedFromHost / 1048576.0, haveView ? "on" : "off");
            mCopiedFromCache = 0;
            mCopiedFromHost = 0;
        }
        for (int32_t t = 0; t < 2 && haveView; ++t)
        {
            haveView = view.bytesPerExpert[t0 + t] == it->second.bpe[t0 + t];
        }
        mBatchDst.clear();
        mBatchSrc.clear();
        mBatchSize.clear();
        for (int32_t t = 0; t < 2; ++t)
        {
            size_t const bpe = it->second.bpe[t0 + t];
            uint8_t* const dst = mBuf[slot] + offset;
            uint8_t const* const host = static_cast<uint8_t const*>(it->second.src[t0 + t]);
            if (!haveView)
            {
                cudaMemcpyAsync(dst, host + static_cast<size_t>(e0) * bpe, static_cast<size_t>(count) * bpe, cudaMemcpyHostToDevice, mSide);
                mCopiedFromHost += static_cast<size_t>(count) * bpe;
            }
            else
            {
                for (int32_t e = 0; e < count;)
                {
                    int32_t const cached = view.slots[e0 + e];
                    if (cached >= 0)
                    {
                        mBatchDst.push_back(dst + static_cast<size_t>(e) * bpe);
                        mBatchSrc.push_back(view.tensors[t0 + t] + static_cast<size_t>(cached) * bpe);
                        mBatchSize.push_back(bpe);
                        mCopiedFromCache += bpe;
                        ++e;
                        continue;
                    }
                    int32_t run = e;
                    while (run < count && view.slots[e0 + run] < 0)
                    {
                        ++run;
                    }
                    mBatchDst.push_back(dst + static_cast<size_t>(e) * bpe);
                    mBatchSrc.push_back(host + static_cast<size_t>(e0 + e) * bpe);
                    mBatchSize.push_back(static_cast<size_t>(run - e) * bpe);
                    mCopiedFromHost += static_cast<size_t>(run - e) * bpe;
                    e = run;
                }
            }
            offset = align256(static_cast<size_t>(mChunk) * it->second.bpe[t0]);
        }
        if (!mBatchDst.empty())
        {
            cudaMemcpyAttributes attrs{};
            attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
            size_t attrsIdx = 0;
            if (cudaMemcpyBatchAsync(mBatchDst.data(), mBatchSrc.data(), mBatchSize.data(), mBatchDst.size(), &attrs, &attrsIdx, 1, mSide) != cudaSuccess)
            {
                cudaGetLastError();
                for (size_t k = 0; k < mBatchDst.size(); ++k)
                {
                    cudaMemcpyAsync(mBatchDst[k], mBatchSrc[k], mBatchSize[k], cudaMemcpyDefault, mSide);
                }
            }
        }
        cudaEventRecord(mCopyDone[slot], mSide);
        mQueue.push_back({layerId, phase, chunk, slot});
        mCursorLayer = layerId;
        mCursorPhase = phase;
        mCursorChunk = chunk;
        mCursorValid = true;
    }

    void issueAhead(cudaStream_t mainStream) noexcept
    {
        while (static_cast<int32_t>(mQueue.size()) < mRing && mCursorValid)
        {
            int32_t layer = mCursorLayer;
            int32_t phase = mCursorPhase;
            int32_t chunk = mCursorChunk;
            if (!nextTask(layer, phase, chunk))
            {
                break;
            }
            issue(layer, phase, chunk, mainStream);
        }
    }

    std::mutex mMutex;
    std::map<int32_t, LayerSrc> mLayers;
    std::deque<Issued> mQueue;
    uint8_t* mBuf[8]{};
    cudaEvent_t mCopyDone[8]{};
    cudaEvent_t mSlotFree[8]{};
    bool mSlotUsed[8]{};
    cudaStream_t mSide{nullptr};
    size_t mBpe[4]{};
    size_t mScalesOffset[2]{};
    size_t mSlotBytes{0};
    int32_t mNumExperts{0};
    int32_t mChunk{0};
    int32_t mRing{0};
    int32_t mIssueCounter{0};
    int32_t mCursorLayer{-1};
    int32_t mCursorPhase{0};
    int32_t mCursorChunk{0};
    bool mCursorValid{false};
    bool mFreshPass{false};
    size_t mCopiedFromCache{0};
    size_t mCopiedFromHost{0};
    std::vector<void*> mBatchDst;
    std::vector<void const*> mBatchSrc;
    std::vector<size_t> mBatchSize;
    bool mReady{false};
    bool mFailed{false};
};

//! Workspace bytes reserved for staging: the whole layer in mode 1, only the routed-expert bitmap in mode 2.
size_t stagedWorkspaceBytes(int32_t mode, nvinfer1::Dims const* const dims[4], nvinfer1::DataType const types[4]) noexcept
{
    return mode == 1 ? stagedExpertBytes(dims, types) : (mode == 2 ? 256 : 0);
}

size_t computeInt4MoeWorkspaceSize(
    int64_t numTokens, int32_t numExperts, int32_t topK, int32_t hiddenSize, int32_t moeInterSize, int32_t tokenTile) noexcept
{
    try
    {
        if (!hasValidRoutedRowCapacity(numTokens, numExperts, topK))
        {
            return 0;
        }

        int32_t dev = 0;
        int32_t sms = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));

        int32_t const tileTokens = tokenTile > 0 ? static_cast<int32_t>(std::min<int64_t>(numTokens, tokenTile)) : static_cast<int32_t>(numTokens);
        int32_t const totalSlots = tileTokens * topK;
        int32_t const maxPaddedSlots = totalSlots + numExperts * kLARGE_TOKEN_BLOCK_SIZE;
        int32_t const maxPaddedBlocks = std::max(
            static_cast<int32_t>(divUp(totalSlots + numExperts * kSMALL_TOKEN_BLOCK_SIZE, kSMALL_TOKEN_BLOCK_SIZE)),
            static_cast<int32_t>(divUp(maxPaddedSlots, kLARGE_TOKEN_BLOCK_SIZE)));
        size_t softmaxWorkspaceSizeBytes
            = trt_edgellm::kernel::getMoeTopkSoftmaxWorkspaceSize(static_cast<int32_t>(numTokens), numExperts);
        int64_t marlinWorkspaceSize{};
        for (int32_t const blockSize : {kSMALL_TOKEN_BLOCK_SIZE, kLARGE_TOKEN_BLOCK_SIZE})
        {
            marlinWorkspaceSize = std::max(marlinWorkspaceSize,
                trt_edgellm::kernel::getMoeMarlinWorkspaceSize(maxPaddedSlots, 2 * moeInterSize, blockSize, sms));
            marlinWorkspaceSize = std::max(marlinWorkspaceSize,
                trt_edgellm::kernel::getMoeMarlinWorkspaceSize(maxPaddedSlots, hiddenSize, blockSize, sms));
        }

        size_t size = 0;
        // TopK softmax outputs: selected expert weights and indices per token [numTokens, topK]
        size = accumulateWorkspaceSize(size, rt::Coords{numTokens, topK}, DataType::kFLOAT);
        size = accumulateWorkspaceSize(size, rt::Coords{numTokens, topK}, DataType::kINT32);
        // Optional softmax fallback workspace when numExperts is not a power of 2 (cub/radix sort etc.)
        if (softmaxWorkspaceSizeBytes > 0)
        {
            size = accumulateWorkspaceSize(
                size, rt::Coords{static_cast<int64_t>(softmaxWorkspaceSizeBytes)}, DataType::kINT8);
        }
        // Marlin GEMM indices: token order and expert id per block after padding for coalesced access
        size = accumulateWorkspaceSize(size, rt::Coords{maxPaddedSlots}, DataType::kINT32);
        size = accumulateWorkspaceSize(size, rt::Coords{maxPaddedBlocks}, DataType::kINT32);
        size = accumulateWorkspaceSize(size, rt::Coords{1}, DataType::kINT32);
        size = accumulateWorkspaceSize(size, rt::Coords{maxPaddedSlots}, DataType::kFLOAT);
        // Per-expert padded slot counts/offsets used to build sorted indices
        size = accumulateWorkspaceSize(size, rt::Coords{numExperts}, DataType::kINT32);
        size = accumulateWorkspaceSize(size, rt::Coords{numExperts}, DataType::kINT32);
        // Slot lists per expert and slot count per expert (buildMarlinIndices / countSlotsPerExpert / buildSlotLists)
        size = accumulateWorkspaceSize(
            size, rt::Coords{static_cast<int64_t>(numExperts) * totalSlots}, DataType::kINT32);
        size = accumulateWorkspaceSize(size, rt::Coords{numExperts}, DataType::kINT32);
        // Expert GEMM intermediates: gate-up output, post-activation, down projection output
        size = accumulateWorkspaceSize(size, rt::Coords{totalSlots, 2 * moeInterSize}, DataType::kHALF);
        size = accumulateWorkspaceSize(size, rt::Coords{totalSlots, moeInterSize}, DataType::kHALF);
        size = accumulateWorkspaceSize(size, rt::Coords{totalSlots, hiddenSize}, DataType::kHALF);
        // Marlin W4A16 GEMM workspace (locks + FP32 reduction buffer)
        size = accumulateWorkspaceSize(size, rt::Coords{marlinWorkspaceSize}, DataType::kINT32);
        // Routing arrays of one expert chunk (chunked prefill GEMMs, EDGELLM_MOE_PREFILL_CHUNK)
        size = accumulateWorkspaceSize(size, rt::Coords{maxPaddedSlots}, DataType::kINT32);
        size = accumulateWorkspaceSize(size, rt::Coords{maxPaddedBlocks}, DataType::kINT32);
        size = accumulateWorkspaceSize(size, rt::Coords{1}, DataType::kINT32);
        // Routing weights in padded slot order for down GEMM (mulTopkWeights=true)
        size = accumulateWorkspaceSize(size, rt::Coords{maxPaddedSlots}, DataType::kFLOAT);
        return size;
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("Failed to compute Int4MoePlugin workspace size: %s", e.what());
        return 0;
    }
}
} // namespace

// Static class fields initialization
PluginFieldCollection Int4MoePluginCreator::mFieldCollection{};
std::vector<PluginField> Int4MoePluginCreator::mPluginAttributes;

REGISTER_TENSORRT_PLUGIN(Int4MoePluginCreator);

Int4MoePlugin::Int4MoePlugin(std::string const& name, int32_t const numExperts, int32_t const topK,
    int32_t const hiddenSize, int32_t const moeInterSize, ActivationType const activationType,
    int32_t const quantizationGroupSize)
    : mLayerName(name)
    , mNumExperts(numExperts)
    , mTopK(topK)
    , mHiddenSize(hiddenSize)
    , mMoeInterSize(moeInterSize)
    , mActivationType(activationType)
    , mQuantizationGroupSize(quantizationGroupSize)
{
    registerMoeLayerName(mLayerName);
    FiniteWatch::get();
    if (std::find(kSUPPORTED_ACTIVATION_TYPES.begin(), kSUPPORTED_ACTIVATION_TYPES.end(), mActivationType)
        == kSUPPORTED_ACTIVATION_TYPES.end())
    {
        LOG_ERROR("Int4MoePlugin supports SiLU (type 0) and GeGLU (type 5), got type %d",
            static_cast<int32_t>(mActivationType));
    }
}

Int4MoePlugin::Int4MoePlugin(std::string const& name, PluginFieldCollection const* fc)
    : mLayerName(name)
{
    registerMoeLayerName(mLayerName);
    FiniteWatch::get();
    for (int32_t i = 0; i < fc->nbFields; ++i)
    {
        std::string fieldName(fc->fields[i].name);
        if (fieldName == "num_experts")
        {
            mNumExperts = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        else if (fieldName == "top_k")
        {
            mTopK = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        else if (fieldName == "hidden_size")
        {
            mHiddenSize = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        else if (fieldName == "moe_inter_size")
        {
            mMoeInterSize = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        else if (fieldName == "activation_type")
        {
            mActivationType = *static_cast<nvinfer1::ActivationType const*>(fc->fields[i].data);
        }
        else if (fieldName == "quantization_group_size")
        {
            mQuantizationGroupSize = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        else if (fieldName == "weight_format")
        {
            mWeightFormat = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        else if (fieldName == "route_mode")
        {
            mRouteMode = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        else if (fieldName == "prefetch_self")
        {
            mPrefetchSelf = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        else if (fieldName == "prefetch_next")
        {
            mPrefetchNext = *static_cast<int32_t const*>(fc->fields[i].data);
        }
        else if (fieldName == "gate_softcap")
        {
            mGateSoftcap = *static_cast<float const*>(fc->fields[i].data);
        }
        else if (fieldName == "up_softcap")
        {
            mUpSoftcap = *static_cast<float const*>(fc->fields[i].data);
        }
        else if (fieldName == "stage_experts")
        {
            mStageExperts = *static_cast<int32_t const*>(fc->fields[i].data);
            mStageExpertsFieldSeen = true;
        }
        else if (fieldName == "token_tile")
        {
            mTokenTile = *static_cast<int32_t const*>(fc->fields[i].data);
            mTokenTileFieldSeen = true;
        }
    }

    if (std::find(kSUPPORTED_ACTIVATION_TYPES.begin(), kSUPPORTED_ACTIVATION_TYPES.end(), mActivationType)
        == kSUPPORTED_ACTIVATION_TYPES.end())
    {
        LOG_ERROR("Int4MoePlugin supports SiLU (type 0) and GeGLU (type 5), got type %d",
            static_cast<int32_t>(mActivationType));
    }
    if (mRouteMode != kRouteModeSoftmax && mRouteMode != kRouteModeSigmoidBias)
    {
        throw std::invalid_argument("Int4MoePlugin: route_mode must be 0 (softmax top-k of the router logits) or 1 (sigmoid scores with a selection bias input)");
    }
    if (mWeightFormat != kWeightFormatInt4 && mWeightFormat != kWeightFormatNvfp4)
    {
        throw std::invalid_argument("Int4MoePlugin: weight_format must be 0 (GPTQ/AWQ INT4) or 1 (NVFP4)");
    }
    if (mWeightFormat == kWeightFormatNvfp4 && mQuantizationGroupSize != 16)
    {
        throw std::invalid_argument("Int4MoePlugin: NVFP4 weights use blocks of 16 (quantization_group_size 16)");
    }
    bool const capGate = mGateSoftcap != 0.0F;
    bool const capUp = mUpSoftcap != 0.0F;
    bool const capsValid = std::isfinite(mGateSoftcap) && mGateSoftcap > 0.0F && std::isfinite(mUpSoftcap) && mUpSoftcap > 0.0F;
    if (capGate != capUp || (capGate && (!capsValid || mActivationType == kACTIVATION_GEGLU)))
    {
        throw std::invalid_argument(
            "Int4MoePlugin: gate_softcap and up_softcap must be given together, finite and positive, and apply to SwiGLU only");
    }
}

namespace
{
//! EDGELLM_MOE_HOSTFUNC_PROBE=1: add a device-to-host copy of the router ids and an empty host node to every cached decode layer (cost probe for a CPU miss path).
bool hostRoundTripProbeFromEnv()
{
    static bool const on = []() { char const* v = std::getenv("EDGELLM_MOE_HOSTFUNC_PROBE"); return v != nullptr && v[0] == '1'; }();
    return on;
}
} // namespace

namespace
{
//! EDGELLM_MOE_STATS=<prefix>: every 15 s (and at destruction) the selection counters of a layer instance are written
//! to <prefix>.<layer>.json: {"decode":[per expert], "prefill":[per expert], "cache":{lookups, needed, misses}} (decode = passes of <= 16 rows;
//! cache = device expert cache lookups, distinct experts needed and misses summed over all calls, present once the cache is allocated).
void writeMoeStats(std::string const& prefix, std::string const& layer, int32_t const* device, int32_t numExperts,
    int32_t const* cacheTally)
{
    std::vector<int32_t> host(2 * static_cast<size_t>(numExperts));
    if (cudaMemcpy(host.data(), device, host.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
    {
        cudaGetLastError();
        return;
    }
    std::string text = "{\"decode\":[";
    for (int32_t e = 0; e < numExperts; ++e)
    {
        text += (e ? "," : "") + std::to_string(host[e]);
    }
    text += "],\"prefill\":[";
    for (int32_t e = 0; e < numExperts; ++e)
    {
        text += (e ? "," : "") + std::to_string(host[numExperts + e]);
    }
    text += "]";
    int32_t tally[3]{};
    if (cacheTally != nullptr && cudaMemcpy(tally, cacheTally, sizeof(tally), cudaMemcpyDeviceToHost) == cudaSuccess)
    {
        text += ",\"cache\":{\"lookups\":" + std::to_string(tally[0]) + ",\"needed\":" + std::to_string(tally[1])
            + ",\"misses\":" + std::to_string(tally[2]) + "}";
    }
    text += "}\n";
    std::string safe = layer;
    for (char& c : safe)
    {
        if (c == '/' || c == ' ')
        {
            c = '_';
        }
    }
    FILE* file = std::fopen((prefix + "." + safe + ".json").c_str(), "w");
    if (file != nullptr)
    {
        std::fputs(text.c_str(), file);
        std::fclose(file);
    }
}
} // namespace

namespace
{
std::mutex gLiveCacheMutex;
std::atomic<int64_t> gCacheAllocFailures{0};

std::vector<Int4MoePlugin*>& liveCachePlugins()
{
    static std::vector<Int4MoePlugin*> plugins;
    return plugins;
}

void unregisterLiveCache(Int4MoePlugin* plugin)
{
    std::lock_guard<std::mutex> lock(gLiveCacheMutex);
    auto& plugins = liveCachePlugins();
    plugins.erase(std::remove(plugins.begin(), plugins.end(), plugin), plugins.end());
}
} // namespace

namespace
{
//! One device expert cache that several plugin instances reading the same weights use together (EDGELLM_MOE_CACHE_SHARE=1).
//! Device memory the runtime lends to the expert caches: the part of its execution-context memory that the decode profile does not use (the prefill profile of an
//! engine built for long passes needs far more). Caches placed here are invalidated whenever a prefill pass runs, because its activations overwrite them.
struct ExecOverlay
{
    std::mutex mutex;
    uint8_t* base{nullptr};
    size_t bytes{0};
    size_t cursor{0};
    struct CacheStateRef
    {
        int32_t* state;
        int32_t experts;
        int32_t slots;
    };
    std::vector<CacheStateRef> states;
    static ExecOverlay& get()
    {
        static ExecOverlay overlay;
        return overlay;
    }
    size_t remaining()
    {
        std::lock_guard<std::mutex> lock(mutex);
        return bytes - cursor;
    }
    void addState(int32_t* state, int32_t experts, int32_t slots)
    {
        std::lock_guard<std::mutex> lock(mutex);
        states.push_back({state, experts, slots});
    }
    void removeState(int32_t* state)
    {
        std::lock_guard<std::mutex> lock(mutex);
        states.erase(std::remove_if(states.begin(), states.end(), [&](CacheStateRef const& r) { return r.state == state; }), states.end());
    }
    //! A 256-byte aligned slice of `size` bytes, or null when it does not fit.
    void* take(size_t size)
    {
        std::lock_guard<std::mutex> lock(mutex);
        size_t const aligned = (size + 255) & ~static_cast<size_t>(255);
        if (base == nullptr || cursor + aligned > bytes)
        {
            return nullptr;
        }
        void* const p = base + cursor;
        cursor += aligned;
        return p;
    }
};

bool execOverlayFromEnv()
{
    static bool const on = []() {
        char const* const v = std::getenv("EDGELLM_MOE_EXEC_OVERLAY");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

struct SharedCacheBlock
{
    void* mem{nullptr};
    bool overlay{false};
    int32_t* state{nullptr};
    uint8_t* tensors[4]{};
    int32_t slots{0};
    std::vector<Int4MoePlugin*> users; //!< instances using the block (the first one is the owner that resizes it)
    ~SharedCacheBlock()
    {
        if (mem != nullptr && !overlay)
        {
            cudaFree(mem);
        }
        if (state != nullptr)
        {
            if (overlay)
            {
                ExecOverlay::get().removeState(state);
            }
            cudaFree(state);
        }
    }
};

std::mutex& sharedCacheMutex()
{
    static std::mutex m;
    return m;
}

std::map<void const*, std::weak_ptr<SharedCacheBlock>>& sharedCaches()
{
    static std::map<void const*, std::weak_ptr<SharedCacheBlock>> caches;
    return caches;
}

bool cacheShareFromEnv()
{
    static bool const on = []() { char const* v = std::getenv("EDGELLM_MOE_CACHE_SHARE"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
} // namespace

Int4MoePlugin::~Int4MoePlugin() noexcept
{
    dumpRouteTrace();
    unregisterLiveCache(this);
    if (mCacheShared && mCacheHold)
    {
        std::lock_guard<std::mutex> lock(sharedCacheMutex());
        auto& users = static_cast<SharedCacheBlock*>(mCacheHold.get())->users;
        users.erase(std::remove(users.begin(), users.end(), this), users.end());
    }
    if (mStatsThread.joinable())
    {
        mStatsStop = true;
        mStatsThread.join();
    }
    if (mStats != nullptr)
    {
        cudaFree(mStats);
    }
    if (mCacheMem != nullptr && !mCacheShared && !mCacheOverlay)
    {
        cudaFree(mCacheMem);
    }
    if (mPrefetchIds != nullptr)
    {
        cudaFree(mPrefetchIds);
        cudaFree(mPrefetchWeights);
    }
    if (mPrefetchReady != nullptr)
    {
        cudaEventDestroy(mPrefetchReady);
        cudaEventDestroy(mPrefetchDone);
    }
    if (mCacheState != nullptr && !mCacheShared)
    {
        if (mCacheOverlay)
        {
            ExecOverlay::get().removeState(mCacheState);
        }
        cudaFree(mCacheState);
        if (mCpuAdmit != nullptr)
        {
            cudaFree(mCpuAdmit);
        }
    }
}


bool Int4MoePlugin::ensureExpertCache(nvinfer1::PluginTensorDesc const* inputDesc, void const* weightPtr) noexcept
{
    if (mCacheSlots < 0)
    {
        char const* value = std::getenv("EDGELLM_MOE_CACHE_SLOTS");
        if (value != nullptr && std::string(value) == "auto")
        {
            // EDGELLM_MOE_CACHE_SLOTS=auto: as many slots per layer as the free device memory holds, decided once (first decode step: the engine,
            // KV and every plugin workspace exist by then), after the private staging / prefetch buffers are reserved. EDGELLM_MOE_CACHE_RESERVE_MB
            // (default 250) stays free for transient allocations.
            static std::mutex autoMutex;
            static int32_t autoSlots = -1;
            std::lock_guard<std::mutex> lock(autoMutex);
            if (autoSlots < 0)
            {
                size_t perSlot = 0;
                size_t layerBytes = 0;
                for (int32_t i = 0; i < 4; ++i)
                {
                    size_t bytes = 1;
                    for (int32_t d = 0; d < inputDesc[2 + i].dims.nbDims; ++d)
                    {
                        bytes *= static_cast<size_t>(inputDesc[2 + i].dims.d[d]);
                    }
                    bytes *= expertElementBytes(inputDesc[2 + i].type);
                    perSlot += bytes / mNumExperts + 256;
                    layerBytes += (bytes + 255) & ~static_cast<size_t>(255);
                }
                if (mStageExperts == 2 && routedChunkFromEnv() > 0 && mNumExperts <= 1024)
                {
                    size_t bpe[4];
                    for (int32_t i = 0; i < 4; ++i)
                    {
                        size_t bytes = 1;
                        for (int32_t d = 0; d < inputDesc[2 + i].dims.nbDims; ++d)
                        {
                            bytes *= static_cast<size_t>(inputDesc[2 + i].dims.d[d]);
                        }
                        bpe[i] = bytes * expertElementBytes(inputDesc[2 + i].type) / mNumExperts;
                    }
                    routedring::RoutedExpertRing::get().reserve(bpe, mNumExperts, routedChunkFromEnv(), routedRingFromEnv());
                }
                if (mStageExperts == 2 && prefillChunkFromEnv() > 0)
                {
                    size_t bpe[4];
                    for (int32_t i = 0; i < 4; ++i)
                    {
                        size_t bytes = 1;
                        for (int32_t d = 0; d < inputDesc[2 + i].dims.nbDims; ++d)
                        {
                            bytes *= static_cast<size_t>(inputDesc[2 + i].dims.d[d]);
                        }
                        bpe[i] = bytes * expertElementBytes(inputDesc[2 + i].type) / mNumExperts;
                    }
                    ExpertChunkRing::get().reserve(bpe, mNumExperts, prefillChunkFromEnv());
                }
                else if (mStageExperts == 2 || prefillOverlapFromEnv())
                {
                    PrefillExpertPrefetcher::get().reserve(layerBytes, prefillOverlapFromEnv());
                }
                size_t freeBytes = 0;
                size_t totalBytes = 0;
                cudaMemGetInfo(&freeBytes, &totalBytes);
                // EDGELLM_MOE_MAX_VRAM_MB: total device memory the server may occupy (what is in use now, the engine, KV, workspaces and the private
                // buffers, counts against it); makes the slot count independent of other GPU tenants and emulates a smaller card.
                if (char const* maxEnv = std::getenv("EDGELLM_MOE_MAX_VRAM_MB"))
                {
                    size_t const maxBytes = static_cast<size_t>(std::atoll(maxEnv)) << 20;
                    size_t const usedBytes = totalBytes - freeBytes;
                    size_t const capFree = maxBytes > usedBytes ? maxBytes - usedBytes : 0;
                    freeBytes = std::min(freeBytes, capFree);
                }
                char const* reserveEnv = std::getenv("EDGELLM_MOE_CACHE_RESERVE_MB");
                size_t const reserve = (reserveEnv != nullptr ? static_cast<size_t>(std::atoi(reserveEnv)) : 250) << 20;
                size_t layers = std::max<size_t>(1, moeLayerCount());
                // EDGELLM_MOE_CACHE_LAYERS=<n>: number of distinct caches the budget is split over (with sharing, fewer than plugin instances)
                if (char const* layersEnv = std::getenv("EDGELLM_MOE_CACHE_LAYERS"))
                {
                    layers = std::max<size_t>(1, static_cast<size_t>(std::atoll(layersEnv)));
                }
                // the lent execution-context memory holds whole layer caches too, so it counts towards the budget
                size_t const lent = execOverlayFromEnv() ? ExecOverlay::get().remaining() : 0;
                size_t const fit = freeBytes + lent > reserve ? (freeBytes + lent - reserve) / (layers * perSlot) : 0;
                autoSlots = static_cast<int32_t>(std::min<size_t>(fit, static_cast<size_t>(mNumExperts)));
                if (autoSlots < static_cast<int32_t>(mTopK))
                {
                    autoSlots = 0;
                }
                LOG_INFO("Int4MoePlugin: automatic expert cache size %d slots per layer x %zu layers (usable free %.0f MiB, reserve %.0f MiB, %.2f MiB per slot-layer)",
                    autoSlots, layers, freeBytes / 1048576.0, reserve / 1048576.0, perSlot / 1048576.0);
            }
            mCacheSlots = autoSlots;
        }
        else
        {
            mCacheSlots = value != nullptr ? std::atoi(value) : 0;
        }
    }
    if (mCacheSlots <= 0)
    {
        return false;
    }
    if (mCacheReady)
    {
        return true;
    }
    size_t total = 0;
    for (int32_t i = 0; i < 4; ++i)
    {
        size_t bytes = 1;
        for (int32_t d = 0; d < inputDesc[2 + i].dims.nbDims; ++d)
        {
            bytes *= static_cast<size_t>(inputDesc[2 + i].dims.d[d]);
        }
        bytes *= expertElementBytes(inputDesc[2 + i].type);
        mCacheBytesPerExpert[i] = bytes / mNumExperts;
        if (mCacheBytesPerExpert[i] % 16 != 0)
        {
            // the fill kernel moves 16-byte vectors
            LOG_WARNING("Int4MoePlugin %s: expert cache disabled, tensor %d holds %zu bytes per expert (not a multiple of 16)", mLayerName.c_str(), i,
                mCacheBytesPerExpert[i]);
            mCacheSlots = 0;
            return false;
        }
        total += (mCacheBytesPerExpert[i] * mCacheSlots + 255) & ~static_cast<size_t>(255);
    }
    size_t const stateInts = mNumExperts + 2 * static_cast<size_t>(mCacheSlots) + 1 + 1 + 2 * mCacheSlots + 3;
    bool const share = cacheShareFromEnv() && weightPtr != nullptr;
    if (share)
    {
        std::lock_guard<std::mutex> lock(sharedCacheMutex());
        auto it = sharedCaches().find(weightPtr);
        std::shared_ptr<SharedCacheBlock> block = it != sharedCaches().end() ? it->second.lock() : nullptr;
        if (block && block->slots == mCacheSlots)
        {
            mCacheHold = block;
            mCacheShared = true;
            mCacheOverlay = block->overlay;
            block->users.push_back(this);
            mCacheMem = block->mem;
            mCacheState = block->state;
            for (int32_t i = 0; i < 4; ++i)
            {
                mCacheTensors[i] = block->tensors[i];
            }
            mCacheTally = mCacheState + stateInts - 3;
            mCacheReady = true;
            if (!mCacheOverlay)
            {
                PrefillExpertPrefetcher::get().registerCache(layerIdFromName(mLayerName), mCacheState, mCacheTensors, mCacheBytesPerExpert, mNumExperts);
            }
            LOG_INFO("Int4MoePlugin %s: shares the expert cache of an earlier pass (%d slots)", mLayerName.c_str(), mCacheSlots);
            return true;
        }
    }
    if (execOverlayFromEnv())
    {
        mCacheMem = ExecOverlay::get().take(total);
        mCacheOverlay = mCacheMem != nullptr;
    }
    if ((mCacheMem == nullptr && cudaMalloc(&mCacheMem, total) != cudaSuccess) || cudaMalloc(reinterpret_cast<void**>(&mCacheState), stateInts * 4) != cudaSuccess)
    {
        cudaGetLastError();
        LOG_WARNING("Int4MoePlugin %s: expert cache of %d slots not allocated (%zu bytes); using staging", mLayerName.c_str(),
            mCacheSlots, total);
        ++gCacheAllocFailures;
        mCacheSlots = 0;
        return false;
    }
    uint8_t* cursor = static_cast<uint8_t*>(mCacheMem);
    for (int32_t i = 0; i < 4; ++i)
    {
        mCacheTensors[i] = cursor;
        cursor += (mCacheBytesPerExpert[i] * mCacheSlots + 255) & ~static_cast<size_t>(255);
    }
    cudaMemset(mCacheState, 0xFF, (static_cast<size_t>(mNumExperts) + mCacheSlots) * 4); // slotOf, expertOf = -1
    cudaMemset(mCacheState + mNumExperts + mCacheSlots, 0, (stateInts - mNumExperts - mCacheSlots) * 4);
    mCacheTally = mCacheState + stateInts - 3;
    mCacheReady = true;
    if (prefetchFromEnv() > 0 && (mPrefetchSelf != 0 || mPrefetchNext != 0) && mRouteMode == kRouteModeSigmoidBias)
    {
        size_t const count = 4 * 16;
        bool ok = cudaMalloc(reinterpret_cast<void**>(&mPrefetchIds), count * sizeof(int32_t)) == cudaSuccess
            && cudaMalloc(reinterpret_cast<void**>(&mPrefetchWeights), count * sizeof(float)) == cudaSuccess
            && cudaEventCreateWithFlags(&mPrefetchReady, cudaEventDisableTiming) == cudaSuccess
            && cudaEventCreateWithFlags(&mPrefetchDone, cudaEventDisableTiming) == cudaSuccess;
        PrefetchChain& chain = PrefetchChain::get();
        if (ok && chain.side == nullptr)
        {
            ok = cudaStreamCreateWithFlags(&chain.side, cudaStreamNonBlocking) == cudaSuccess;
        }
        if (!ok)
        {
            cudaGetLastError();
            LOG_WARNING("Int4MoePlugin %s: predicted prefetch unavailable (allocation failed)", mLayerName.c_str());
            if (mPrefetchReady != nullptr)
            {
                cudaEventDestroy(mPrefetchReady);
                mPrefetchReady = nullptr;
            }
        }
    }
    if (cpuMissFromEnv() && cudaMalloc(reinterpret_cast<void**>(&mCpuAdmit), (static_cast<size_t>(mNumExperts) + 1) * sizeof(int32_t)) == cudaSuccess)
    {
        cudaMemset(mCpuAdmit, 0, (static_cast<size_t>(mNumExperts) + 1) * sizeof(int32_t));
    }
    if (mCacheOverlay)
    {
        ExecOverlay::get().addState(mCacheState, mNumExperts, mCacheSlots);
    }
    else
    {
        PrefillExpertPrefetcher::get().registerCache(layerIdFromName(mLayerName), mCacheState, mCacheTensors, mCacheBytesPerExpert, mNumExperts);
    }
    if (share)
    {
        // the block owns the allocation from here on; a shared cache is never resized (borrowers would keep stale pointers)
        auto block = std::make_shared<SharedCacheBlock>();
        block->mem = mCacheMem;
        block->overlay = mCacheOverlay;
        block->state = mCacheState;
        block->slots = mCacheSlots;
        for (int32_t i = 0; i < 4; ++i)
        {
            block->tensors[i] = mCacheTensors[i];
        }
        mCacheHold = block;
        mCacheShared = true;
        mCacheOwner = true;
        {
            std::lock_guard<std::mutex> lock(sharedCacheMutex());
            block->users.push_back(this);
            sharedCaches()[weightPtr] = block;
        }
        // the owner is the instance a release or growth request resizes; its borrowers follow (syncSharedUsers)
        std::lock_guard<std::mutex> liveLock(gLiveCacheMutex);
        liveCachePlugins().push_back(this);
    }
    else
    {
        std::lock_guard<std::mutex> lock(gLiveCacheMutex);
        liveCachePlugins().push_back(this);
    }
    LOG_INFO("Int4MoePlugin %s: expert cache %d slots, %.1f MiB", mLayerName.c_str(), mCacheSlots, total / 1048576.0);
    return true;
}

size_t Int4MoePlugin::cacheBytesPerSlot() const noexcept
{
    size_t bytes = 0;
    for (int32_t i = 0; i < 4; ++i)
    {
        bytes += mCacheBytesPerExpert[i];
    }
    return mCacheReady ? bytes : 0;
}

int64_t Int4MoePlugin::resizeExpertCache(int32_t newSlots) noexcept
{
    if (!mCacheReady || newSlots == mCacheSlots || newSlots < 1 || newSlots > mNumExperts || mCacheOverlay)
    {
        return 0; // a cache in the lent execution-context memory is never resized: its bytes belong to the runtime
    }
    int32_t const oldSlots = mCacheSlots;
    size_t const experts = static_cast<size_t>(mNumExperts);
    auto stateInts = [experts](int32_t slots) { return experts + 4 * static_cast<size_t>(slots) + 5; };
    auto tensorBytes = [this](int32_t i, int32_t slots) { return (mCacheBytesPerExpert[i] * slots + 255) & ~static_cast<size_t>(255); };
    auto totalBytes = [&](int32_t slots) {
        size_t total = 0;
        for (int32_t i = 0; i < 4; ++i)
        {
            total += tensorBytes(i, slots);
        }
        return total;
    };

    // Everything that survives goes through host memory, so the old block can be freed before the new one is allocated: a shrink must
    // work when the device has no free memory left.
    int32_t const kept = std::min(oldSlots, newSlots);
    std::vector<int32_t> oldState(stateInts(oldSlots));
    std::vector<uint8_t> keptTensors[4];
    cudaError_t status = cudaDeviceSynchronize();
    if (status == cudaSuccess)
    {
        status = cudaMemcpy(oldState.data(), mCacheState, oldState.size() * 4, cudaMemcpyDeviceToHost);
    }
    for (int32_t i = 0; i < 4 && status == cudaSuccess; ++i)
    {
        try
        {
            keptTensors[i].resize(mCacheBytesPerExpert[i] * kept);
        }
        catch (std::exception const&)
        {
            status = cudaErrorMemoryAllocation;
            break;
        }
        status = cudaMemcpy(keptTensors[i].data(), mCacheTensors[i], keptTensors[i].size(), cudaMemcpyDeviceToHost);
    }
    if (status != cudaSuccess)
    {
        LOG_WARNING("Int4MoePlugin %s: expert cache resize cannot read the cache: %s", mLayerName.c_str(), cudaGetErrorString(status));
        cudaGetLastError();
        return 0;
    }

    auto buildState = [&](int32_t slots) {
        // slotOf[E], expertOf[S], lastUse[S], counter[1], missList[1 + 2S], tally[3]
        std::vector<int32_t> state(stateInts(slots), 0);
        int32_t const live = std::min(kept, slots);
        for (size_t e = 0; e < experts; ++e)
        {
            state[e] = oldState[e] >= live ? -1 : oldState[e];
        }
        for (int32_t s = 0; s < slots; ++s)
        {
            state[experts + s] = s < live ? oldState[experts + s] : -1;
            state[experts + slots + s] = s < live ? oldState[experts + oldSlots + s] : 0;
        }
        state[experts + 2 * static_cast<size_t>(slots)] = oldState[experts + 2 * static_cast<size_t>(oldSlots)];
        for (size_t k = 0; k < 3; ++k)
        {
            state[state.size() - 3 + k] = oldState[oldState.size() - 3 + k];
        }
        return state;
    };

    size_t const oldTotal = totalBytes(oldSlots) + stateInts(oldSlots) * 4;
    void* const retiredMem = mCacheMem;
    int32_t* const retiredState = mCacheState;
    mCacheTally = nullptr;
    PrefillExpertPrefetcher::get().invalidate();
    cudaFree(retiredMem);
    cudaFree(retiredState);
    mCacheMem = nullptr;
    mCacheState = nullptr;

    // Allocate the requested size; if a growth does not fit, fall back to the old size, which is always free again.
    for (int32_t slots : {newSlots, oldSlots})
    {
        if (slots == oldSlots && newSlots < oldSlots)
        {
            break;
        }
        std::vector<int32_t> state = buildState(slots);
        size_t const total = totalBytes(slots);
        void* mem = nullptr;
        int32_t* deviceState = nullptr;
        cudaError_t allocStatus = cudaMalloc(&mem, total);
        if (allocStatus == cudaSuccess)
        {
            allocStatus = cudaMalloc(reinterpret_cast<void**>(&deviceState), state.size() * 4);
        }
        if (allocStatus == cudaSuccess)
        {
            allocStatus = cudaMemcpy(deviceState, state.data(), state.size() * 4, cudaMemcpyHostToDevice);
        }
        uint8_t* cursor = static_cast<uint8_t*>(mem);
        uint8_t* tensors[4]{};
        for (int32_t i = 0; i < 4 && allocStatus == cudaSuccess; ++i)
        {
            tensors[i] = cursor;
            if (!keptTensors[i].empty())
            {
                allocStatus = cudaMemcpy(cursor, keptTensors[i].data(), mCacheBytesPerExpert[i] * std::min(kept, slots), cudaMemcpyHostToDevice);
            }
            cursor += tensorBytes(i, slots);
        }
        if (allocStatus != cudaSuccess)
        {
            LOG_WARNING("Int4MoePlugin %s: expert cache resize to %d slots failed (%zu bytes): %s", mLayerName.c_str(), slots, total,
                cudaGetErrorString(allocStatus));
            cudaGetLastError();
            cudaFree(mem);
            cudaFree(deviceState);
            continue;
        }
        mCacheMem = mem;
        mCacheState = deviceState;
        mCacheSlots = slots;
        for (int32_t i = 0; i < 4; ++i)
        {
            mCacheTensors[i] = tensors[i];
        }
        mCacheTally = mCacheState + state.size() - 3;
        PrefillExpertPrefetcher::get().registerCache(layerIdFromName(mLayerName), mCacheState, mCacheTensors, mCacheBytesPerExpert, mNumExperts);
        syncSharedUsers();
        return static_cast<int64_t>(oldTotal) - static_cast<int64_t>(total + state.size() * 4);
    }

    // No cache could be rebuilt: continue without one (decode falls back to staging).
    LOG_WARNING("Int4MoePlugin %s: expert cache disabled after a failed resize.", mLayerName.c_str());
    mCacheReady = false;
    mCacheSlots = 0;
    PrefillExpertPrefetcher::get().unregisterCache(layerIdFromName(mLayerName));
    syncSharedUsers();
    return static_cast<int64_t>(oldTotal);
}

//! After the owner of a shared cache resized (or lost) it, every instance that shares it takes over the new buffers.
void Int4MoePlugin::syncSharedUsers() noexcept
{
    if (!mCacheShared || !mCacheOwner || !mCacheHold)
    {
        return;
    }
    std::lock_guard<std::mutex> lock(sharedCacheMutex());
    auto* block = static_cast<SharedCacheBlock*>(mCacheHold.get());
    block->mem = mCacheMem;
    block->overlay = mCacheOverlay;
    block->state = mCacheState;
    block->slots = mCacheSlots;
    for (int32_t i = 0; i < 4; ++i)
    {
        block->tensors[i] = mCacheTensors[i];
    }
    for (Int4MoePlugin* user : block->users)
    {
        if (user == this)
        {
            continue;
        }
        user->mCacheMem = mCacheMem;
        user->mCacheState = mCacheState;
        user->mCacheSlots = mCacheSlots;
        user->mCacheReady = mCacheReady;
        user->mCacheTally = mCacheTally.load();
        for (int32_t i = 0; i < 4; ++i)
        {
            user->mCacheTensors[i] = mCacheTensors[i];
        }
    }
}

bool Int4MoePlugin::prepareCpuMiss(void const* const* inputs) noexcept
{
    if (mCpuMissChecked)
    {
        return mCpuMissReady;
    }
    mCpuMissChecked = true;
    if (mCpuAdmit == nullptr)
    {
        return false;
    }
    size_t const hidden = static_cast<size_t>(mHiddenSize);
    size_t const inter = static_cast<size_t>(mMoeInterSize);
    size_t const n1 = 2 * inter;
    bool const fp4 = mWeightFormat == kWeightFormatNvfp4;
    // int4: [K/16][2N] int32 words and [K/128][N] fp16 scales; NVFP4: gate | up concatenated (4 * inter words per row), [K/16][N] E4M3 scale bytes
    size_t const expected[4] = {fp4 ? (hidden / 16) * 4 * inter * 4 : (hidden / 16) * 2 * n1 * 4, fp4 ? (hidden / 16) * n1 : (hidden / 128) * n1 * 2,
        (inter / 16) * 2 * hidden * 4, fp4 ? (inter / 16) * hidden : (inter / 128) * hidden * 2};
    bool softcapOk = fp4 || (mGateSoftcap <= 0.0F && mUpSoftcap <= 0.0F);
    bool ok = mActivationType != kACTIVATION_GEGLU && softcapOk
        && (fp4 ? cpumiss::shapeSupportedFp4(mHiddenSize, mMoeInterSize, kernel::kCpuMissMaxHidden)
                : cpumiss::shapeSupported(mHiddenSize, mMoeInterSize, mQuantizationGroupSize, kernel::kCpuMissMaxHidden));
    for (int32_t i = 0; i < 4; ++i)
    {
        ok = ok && mCacheBytesPerExpert[i] == expected[i];
    }
    int32_t const layerId = layerIdFromName(mLayerName);
    ok = ok && layerId >= 0 && layerId < cpumiss::Pool::kMaxLayers && cpumiss::Pool::get().init(cpuMissThreadsFromEnv());
    // The packed weights sit in pinned host memory, which the CPU reads at its own address; the scales may sit in device memory, so they are mirrored once.
    uint8_t const* host[4]{};
    bool mirrored[4]{};
    for (int32_t i = 0; i < 4 && ok; ++i)
    {
        cudaPointerAttributes attributes{};
        bool const known = cudaPointerGetAttributes(&attributes, inputs[2 + i]) == cudaSuccess;
        cudaGetLastError();
        if (known && attributes.type == cudaMemoryTypeHost && attributes.hostPointer != nullptr)
        {
            host[i] = static_cast<uint8_t const*>(attributes.hostPointer);
            continue;
        }
        size_t const bytes = mCacheBytesPerExpert[i] * static_cast<size_t>(mNumExperts);
        mCpuMirror[i].resize(bytes);
        if (cudaMemcpy(mCpuMirror[i].data(), inputs[2 + i], bytes, cudaMemcpyDefault) != cudaSuccess)
        {
            cudaGetLastError();
            ok = false;
            break;
        }
        host[i] = mCpuMirror[i].data();
        mirrored[i] = true;
    }
    mCpuMissReady = ok;
    LOG_INFO("Int4MoePlugin %s: CPU miss path %s (%d threads, admit after %d misses; tensors mirrored to host: %d%d%d%d)", mLayerName.c_str(),
        ok ? "on" : "unavailable for this layer shape, CPU or memory", cpuMissThreadsFromEnv(), cpuMissAdmitFromEnv(), mirrored[0], mirrored[1], mirrored[2],
        mirrored[3]);
    if (!ok)
    {
        return false;
    }
    cpumiss::LayerWeights weights;
    weights.guW = host[0];
    weights.guS = host[1];
    weights.dnW = host[2];
    weights.dnS = host[3];
    weights.guWBytes = mCacheBytesPerExpert[0];
    weights.guSBytes = mCacheBytesPerExpert[1];
    weights.dnWBytes = mCacheBytesPerExpert[2];
    weights.dnSBytes = mCacheBytesPerExpert[3];
    weights.hidden = mHiddenSize;
    weights.inter = mMoeInterSize;
    if (fp4)
    {
        // the global scales hold multiplier * 2^7 (Marlin's skip-flop factor) and are unified per layer, so the first entry is the layer's
        half globals[2]{};
        bool const read = cudaMemcpy(&globals[0], inputs[6], sizeof(half), cudaMemcpyDefault) == cudaSuccess
            && cudaMemcpy(&globals[1], inputs[7], sizeof(half), cudaMemcpyDefault) == cudaSuccess;
        cudaGetLastError();
        if (!read)
        {
            mCpuMissReady = false;
            return false;
        }
        weights.fp4 = true;
        weights.guMult = __half2float(globals[0]) / 128.0F;
        weights.dnMult = __half2float(globals[1]) / 128.0F;
        weights.gateCap = mGateSoftcap;
        weights.upCap = mUpSoftcap;
    }
    cpumiss::Pool::get().registerLayer(layerId, weights);
    return true;
}

void Int4MoePlugin::startStats(std::string const& prefix)
{
    size_t const bytes = 2 * static_cast<size_t>(mNumExperts) * sizeof(int32_t);
    if (cudaMalloc(reinterpret_cast<void**>(&mStats), bytes) != cudaSuccess)
    {
        mStats = nullptr;
        return;
    }
    cudaMemset(mStats, 0, bytes);
    mStatsThread = std::thread([this, prefix]() {
        int32_t waited = 0;
        while (!mStatsStop)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            if (++waited % 30 == 0 || mStatsStop)
            {
                writeMoeStats(prefix, mLayerName, mStats, mNumExperts, mCacheTally.load());
            }
        }
        writeMoeStats(prefix, mLayerName, mStats, mNumExperts, mCacheTally.load());
    });
}

IPluginCapability* Int4MoePlugin::getCapabilityInterface(PluginCapabilityType type) noexcept
{
    if (type == PluginCapabilityType::kBUILD)
    {
        return static_cast<IPluginV3OneBuild*>(this);
    }
    if (type == PluginCapabilityType::kRUNTIME)
    {
        return static_cast<IPluginV3OneRuntime*>(this);
    }
    return static_cast<IPluginV3OneCore*>(this);
}

IPluginV3* Int4MoePlugin::clone() noexcept
{
    try
    {
        auto* plugin = new Int4MoePlugin(
            mLayerName, mNumExperts, mTopK, mHiddenSize, mMoeInterSize, mActivationType, mQuantizationGroupSize);
        plugin->mGateSoftcap = mGateSoftcap;
        plugin->mUpSoftcap = mUpSoftcap;
        plugin->mWeightFormat = mWeightFormat;
        plugin->mRouteMode = mRouteMode;
        plugin->mPrefetchSelf = mPrefetchSelf;
        plugin->mPrefetchNext = mPrefetchNext;
        plugin->setPluginNamespace(mNamespace.c_str());
        plugin->setStageExperts(mStageExperts);
        plugin->setTokenTile(mTokenTile);
        return plugin;
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("Failed to clone Int4MoePlugin: %s", e.what());
        return nullptr;
    }
}

char const* Int4MoePlugin::getPluginName() const noexcept
{
    return kINT4_MOE_PLUGIN_NAME;
}

char const* Int4MoePlugin::getPluginVersion() const noexcept
{
    return kINT4_MOE_PLUGIN_VERSION;
}

char const* Int4MoePlugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void Int4MoePlugin::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = std::string(pluginNamespace);
}

int32_t Int4MoePlugin::getNbOutputs() const noexcept
{
    return 1;
}

int32_t Int4MoePlugin::getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs,
    [[maybe_unused]] DataType const* inputTypes, [[maybe_unused]] int32_t nbInputs) const noexcept
{
    assert(nbOutputs == 1);
    outputTypes[0] = DataType::kHALF;
    return 0;
}

int32_t Int4MoePlugin::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
    [[maybe_unused]] DimsExprs const* shapeInputs, [[maybe_unused]] int32_t nbShapeInputs, DimsExprs* outputs,
    int32_t nbOutputs, [[maybe_unused]] IExprBuilder& exprBuilder) noexcept
{
    if (inputs == nullptr || outputs == nullptr || nbInputs != inputCount() || nbOutputs != 1 || inputs[1].nbDims != 2)
    {
        return -1;
    }
    outputs[0].nbDims = inputs[1].nbDims;
    for (int32_t index = 0; index < outputs[0].nbDims; ++index)
    {
        outputs[0].d[index] = inputs[1].d[index];
    }
    return 0;
}

bool Int4MoePlugin::supportsFormatCombination(
    int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    bool const ok = supportsFormatCombinationImpl(pos, inOut, nbInputs, nbOutputs);
    if (!ok && std::getenv("EDGELLM_DEBUG_PLUGIN_FORMATS") != nullptr && pos >= 0 && pos < nbInputs + nbOutputs)
    {
        auto const& d = inOut[pos].desc;
        LOG_WARNING("Int4MoePlugin %s: position %d rejected: type %d format %d dims [%ld, %ld, %ld] (nbDims %d)", mLayerName.c_str(), pos,
            static_cast<int>(d.type), static_cast<int>(d.format), static_cast<long>(d.dims.d[0]), static_cast<long>(d.dims.nbDims > 1 ? d.dims.d[1] : -1),
            static_cast<long>(d.dims.nbDims > 2 ? d.dims.d[2] : -1), d.dims.nbDims);
    }
    return ok;
}

bool Int4MoePlugin::supportsFormatCombinationImpl(
    int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    auto checkHiddenStates = [this](nvinfer1::PluginTensorDesc const& tensorDesc) {
        bool status{true};
        status &= tensorDesc.type == DataType::kHALF;
        status &= tensorDesc.format == TensorFormat::kLINEAR;
        status &= tensorDesc.dims.nbDims == 2;
        auto const tensorDim = tensorDesc.dims;
        if (status)
        {
            status &= tensorDim.d[1] == mHiddenSize;
        }
        return status;
    };

    // router_logits (numTokens, numExperts) FP32; d[0] may be -1 (dynamic)
    auto checkRouterLogits = [this](nvinfer1::PluginTensorDesc const& tensorDesc) {
        bool status{true};
        status &= tensorDesc.type == DataType::kFLOAT;
        status &= tensorDesc.format == TensorFormat::kLINEAR;
        status &= tensorDesc.dims.nbDims == 2;
        auto const tensorDim = tensorDesc.dims;
        if (status)
        {
            status &= tensorDim.d[1] == mNumExperts;
        }
        return status;
    };

    // Marlin packed format: int8 view of int32-packed weights [E, K//16, 2*N]
    // gate_up: N=2*moeInterSize, so int32 last dim = 2*N = 4*moeInterSize; int8 = 16*moeInterSize
    auto checkFcGateUpQWeights = [this](nvinfer1::PluginTensorDesc const& tensorDesc) {
        bool status{true};
        status &= tensorDesc.type == DataType::kINT8 || tensorDesc.type == DataType::kINT32;
        status &= tensorDesc.format == TensorFormat::kLINEAR;
        status &= tensorDesc.dims.nbDims == 3;
        auto const tensorDim = tensorDesc.dims;
        int32_t const expectedLastDim = (2 * 2 * mMoeInterSize) * 4; // 2*N int32 -> int8: 16*moeInterSize
        if (status)
        {
            status &= tensorDim.d[0] == mNumExperts;
            status &= tensorDim.d[1] == mHiddenSize / 16;
            status &= tensorDim.d[2] == (tensorDesc.type == DataType::kINT32 ? expectedLastDim / 4 : expectedLastDim);
        }
        return status;
    };

    // gate_up scales: [E, hiddenSize/quantization_group_size, 2*moeInterSize]
    auto checkFcGateUpScales = [this](nvinfer1::PluginTensorDesc const& tensorDesc) {
        bool status{true};
        // NVFP4 block scales are E4M3 bytes, bound as INT8 or (to keep the network free of INT8 tensors) as INT32 words
        bool const words = mWeightFormat == kWeightFormatNvfp4 && tensorDesc.type == DataType::kINT32;
        status &= words || tensorDesc.type == (mWeightFormat == kWeightFormatNvfp4 ? DataType::kINT8 : DataType::kHALF);
        status &= tensorDesc.format == TensorFormat::kLINEAR;
        status &= tensorDesc.dims.nbDims == 3;
        auto const tensorDim = tensorDesc.dims;
        if (status)
        {
            status &= tensorDim.d[0] == mNumExperts;
            status &= tensorDim.d[1] == mHiddenSize / mQuantizationGroupSize;
            status &= tensorDim.d[2] == (words ? 2 * mMoeInterSize / 4 : 2 * mMoeInterSize); // Fused gate+up
        }
        return status;
    };

    // down: [E, K//16, 2*N*4] for GEMM input K=moeInterSize, output N=hiddenSize
    auto checkFcDownQWeights = [this](nvinfer1::PluginTensorDesc const& tensorDesc) {
        bool status{true};
        status &= tensorDesc.type == DataType::kINT8 || tensorDesc.type == DataType::kINT32;
        status &= tensorDesc.format == TensorFormat::kLINEAR;
        status &= tensorDesc.dims.nbDims == 3;
        auto const tensorDim = tensorDesc.dims;
        if (status)
        {
            status &= tensorDim.d[0] == mNumExperts;
            status &= tensorDim.d[1] == mMoeInterSize / 16;
            status &= tensorDim.d[2] == (tensorDesc.type == DataType::kINT32 ? 2 * mHiddenSize : (2 * mHiddenSize) * 4); // int8 view of int32
        }
        return status;
    };

    // down scales: [E, moeInterSize/quantization_group_size, hiddenSize]
    auto checkFcDownScales = [this](nvinfer1::PluginTensorDesc const& tensorDesc) {
        bool status{true};
        bool const words = mWeightFormat == kWeightFormatNvfp4 && tensorDesc.type == DataType::kINT32;
        status &= words || tensorDesc.type == (mWeightFormat == kWeightFormatNvfp4 ? DataType::kINT8 : DataType::kHALF);
        status &= tensorDesc.format == TensorFormat::kLINEAR;
        status &= tensorDesc.dims.nbDims == 3;
        auto const tensorDim = tensorDesc.dims;
        if (status)
        {
            status &= tensorDim.d[0] == mNumExperts;
            status &= tensorDim.d[1] == mMoeInterSize / mQuantizationGroupSize;
            status &= tensorDim.d[2] == (words ? mHiddenSize / 4 : mHiddenSize);
        }
        return status;
    };

    assert(nbInputs == inputCount() && nbOutputs == 1);
    assert(pos < (nbInputs + nbOutputs));

    auto const& tensorDesc = inOut[pos].desc;

    // NVFP4 weights take two more inputs (the per-expert global scales of FC1 and FC2) between the scales and the output.
    auto checkGlobalScales = [this](nvinfer1::PluginTensorDesc const& desc) {
        return desc.type == DataType::kHALF && desc.format == TensorFormat::kLINEAR && desc.dims.nbDims == 1
            && desc.dims.d[0] == mNumExperts;
    };
    if (pos == nbInputs)
    {
        return checkHiddenStates(tensorDesc); // the output
    }
    if (mRouteMode == kRouteModeSigmoidBias && pos == nbInputs - 1)
    {
        return tensorDesc.type == DataType::kFLOAT && tensorDesc.format == TensorFormat::kLINEAR && tensorDesc.dims.nbDims == 1
            && tensorDesc.dims.d[0] == mNumExperts;
    }
    if (mWeightFormat == kWeightFormatNvfp4 && (pos == 6 || pos == 7))
    {
        return checkGlobalScales(tensorDesc);
    }
    if ((mPrefetchSelf != 0 && pos == predSelfIndex()) || (mPrefetchNext != 0 && pos == predNextIndex()))
    {
        return tensorDesc.type == DataType::kFLOAT && tensorDesc.format == TensorFormat::kLINEAR && tensorDesc.dims.nbDims == 2
            && tensorDesc.dims.d[1] == mNumExperts;
    }
    switch (pos)
    {
    case 0: return checkRouterLogits(tensorDesc);
    case 1: return checkHiddenStates(tensorDesc);
    case 2: return checkFcGateUpQWeights(tensorDesc);
    case 3: return checkFcGateUpScales(tensorDesc);
    case 4: return checkFcDownQWeights(tensorDesc);
    case 5: return checkFcDownScales(tensorDesc);
    case 6: return checkHiddenStates(tensorDesc);
    default: return false;
    }
}

int32_t Int4MoePlugin::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    if (in == nullptr || out == nullptr || nbInputs != inputCount() || nbOutputs != 1)
    {
        return -1;
    }
    auto validateEndpoint = [this](Dims const& hidden, Dims const& router, Dims const& output) {
        int64_t numTokens{};
        return getTokenCount(hidden, mHiddenSize, numTokens) && router.nbDims == 2 && router.d[0] == numTokens
            && router.d[1] == mNumExperts && hasSameDims(output, hidden);
    };
    if (!validateEndpoint(in[1].min, in[0].min, out[0].min) || !validateEndpoint(in[1].opt, in[0].opt, out[0].opt)
        || !validateEndpoint(in[1].max, in[0].max, out[0].max))
    {
        LOG_ERROR("Int4MoePlugin: profile router/output shapes must match rank-2 hidden_states");
        return -1;
    }
    int64_t maxTokens{};
    if (!getTokenCount(in[1].max, mHiddenSize, maxTokens) || !hasValidRoutedRowCapacity(maxTokens, mNumExperts, mTopK))
    {
        LOG_ERROR("Int4MoePlugin: profile maximum exceeds the routed-row index capacity");
        return -1;
    }
    return 0;
}

size_t Int4MoePlugin::getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
    [[maybe_unused]] DynamicPluginTensorDesc const* outputs, [[maybe_unused]] int32_t nbOutputs) const noexcept
{
    if (inputs == nullptr || outputs == nullptr || nbInputs != inputCount() || nbOutputs != 1)
    {
        return 0;
    }
    auto const& hiddenStatesMaxDims = inputs[1].max;
    int64_t maxTokens{};
    if (!getTokenCount(hiddenStatesMaxDims, mHiddenSize, maxTokens) || inputs[0].max.nbDims != 2
        || inputs[0].max.d[0] != maxTokens || inputs[0].max.d[1] != mNumExperts
        || !hasSameDims(outputs[0].max, hiddenStatesMaxDims))
    {
        LOG_ERROR("Int4MoePlugin: invalid profile maximum shapes while computing workspace");
        return 0;
    }
    size_t staged = 0;
    if (mStageExperts != 0)
    {
        nvinfer1::Dims const* const dims[4] = {&inputs[2].desc.dims, &inputs[3].desc.dims, &inputs[4].desc.dims, &inputs[5].desc.dims};
        nvinfer1::DataType const types[4] = {inputs[2].desc.type, inputs[3].desc.type, inputs[4].desc.type, inputs[5].desc.type};
        staged = stagedWorkspaceBytes(mStageExperts, dims, types);
    }
    return computeInt4MoeWorkspaceSize(maxTokens, mNumExperts, mTopK, mHiddenSize, mMoeInterSize, mTokenTile) + staged;
}

int32_t Int4MoePlugin::enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
    void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    try
    {
        using namespace trt_edgellm::kernel;
        using namespace trt_edgellm::rt;

        if (inputDesc == nullptr || outputDesc == nullptr || inputs == nullptr || outputs == nullptr
            || workspace == nullptr || outputs[0] == nullptr)
        {
            LOG_ERROR("Int4MoePlugin: enqueue received a null descriptor or buffer");
            return -1;
        }
        for (int32_t index = 0; index < inputCount(); ++index)
        {
            if (inputs[index] == nullptr)
            {
                LOG_ERROR("Int4MoePlugin: null runtime input at position %d", index);
                return -1;
            }
        }

        // inputs[0] = router_logits (numTokens, numExperts), inputs[1] = hidden_states, then expert weights
        PluginTensorDesc const& hiddenStatesDesc = inputDesc[1];
        int64_t numTokens64{};
        if (!getTokenCount(hiddenStatesDesc.dims, mHiddenSize, numTokens64)
            || !hasValidRoutedRowCapacity(numTokens64, mNumExperts, mTopK) || inputDesc[0].dims.nbDims != 2
            || inputDesc[0].dims.d[0] != numTokens64 || inputDesc[0].dims.d[1] != mNumExperts
            || !hasSameDims(outputDesc[0].dims, hiddenStatesDesc.dims))
        {
            LOG_ERROR("Int4MoePlugin: runtime router/output shapes must match rank-2 hidden_states");
            return -1;
        }
        int32_t const numTokens = static_cast<int32_t>(numTokens64);
        if (FiniteWatch* watch = FiniteWatch::get(); watch != nullptr && hiddenStatesDesc.type == DataType::kHALF)
        {
            kernel::launchFiniteWatch(static_cast<half const*>(inputs[1]), numTokens64 * mHiddenSize, watch->counters(layerIdFromName(mLayerName), 0), stream);
        }
        int32_t const tileTokens = mTokenTile > 0 ? std::min(numTokens, mTokenTile) : numTokens;
        int32_t const moeBlockSize = getTunedMoeBlockSize(tileTokens);

        rt::Tensor hiddenStatesTensor(const_cast<void*>(inputs[1]), rt::toCoords(hiddenStatesDesc.dims),
            rt::DeviceType::kGPU, fromTrt(hiddenStatesDesc.type));

        // With staging on, expert weights that live in pinned host memory are copied (routed experts only) into the head of the
        // workspace and the GEMMs read that copy; otherwise the GEMMs read the engine input directly.
        void const* weightPtrs[4] = {inputs[2], inputs[3], inputs[4], inputs[5]};
        std::byte* alignedWorkspacePtr = static_cast<std::byte*>(workspace);
        bool stageNow = false;
        trt_edgellm::kernel::ExpertStagingCopy stagingCopy{};
        uint8_t* neededPtr = nullptr;
        if (mStageExperts != 0)
        {
            cudaPointerAttributes attributes{};
            if (cudaPointerGetAttributes(&attributes, inputs[2]) != cudaSuccess)
            {
                cudaGetLastError();
            }
            else
            {
                stageNow = attributes.type == cudaMemoryTypeHost;
            }
        }
        bool useCache = false;
        static bool const prefillOverlap = prefillOverlapFromEnv();
        nvinfer1::Dims const* const stageDims[4] = {&inputDesc[2].dims, &inputDesc[3].dims, &inputDesc[4].dims, &inputDesc[5].dims};
        nvinfer1::DataType const stageTypes[4] = {inputDesc[2].type, inputDesc[3].type, inputDesc[4].type, inputDesc[5].type};
        size_t tensorBytes[4];
        for (int32_t i = 0; i < 4; ++i)
        {
            size_t bytes = 1;
            for (int32_t d = 0; d < inputDesc[2 + i].dims.nbDims; ++d)
            {
                bytes *= static_cast<size_t>(inputDesc[2 + i].dims.d[d]);
            }
            tensorBytes[i] = bytes * expertElementBytes(inputDesc[2 + i].type);
        }
        // decode steps served by the expert cache never stage
        bool const cacheStep = stageNow && numTokens <= 4 && ensureExpertCache(inputDesc, inputs[2]) && numTokens * mTopK <= mCacheSlots;
        if (mCacheOverlay && mCacheReady && stageNow && !cacheStep && numTokens > 4 && mCacheState != nullptr)
        {
            // this pass's activations overwrite the lent memory the cache lives in: forget what it held (slotOf, expertOf, last use, miss list, counters)
            size_t const stateInts = mNumExperts + 4 * static_cast<size_t>(mCacheSlots) + 5;
            CUDA_CHECK(cudaMemsetAsync(mCacheState, 0xFF, (static_cast<size_t>(mNumExperts) + mCacheSlots) * 4, stream));
            CUDA_CHECK(cudaMemsetAsync(mCacheState + mNumExperts + mCacheSlots, 0, (stateInts - mNumExperts - mCacheSlots) * 4, stream));
        }
        auto pfResult = PrefillExpertPrefetcher::Result::kNone;
        uint8_t* privatePtrs[4]{};
        static int32_t const chunkExperts = prefillChunkFromEnv();
        bool chunkMode = false;
        static int32_t const routedChunk = routedChunkFromEnv();
        bool routedMode = false;
        if (routedChunk > 0 && mStageExperts == 2 && stageNow && !cacheStep && tileTokens == numTokens && mNumExperts <= 1024)
        {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess)
            {
                cudaGetLastError();
            }
            if (capture == cudaStreamCaptureStatusNone)
            {
                size_t bpe[4];
                for (int32_t i = 0; i < 4; ++i)
                {
                    bpe[i] = tensorBytes[i] / mNumExperts;
                }
                routedMode = routedring::RoutedExpertRing::get().reserve(bpe, mNumExperts, routedChunk, routedRingFromEnv());
            }
        }
        if (!routedMode && chunkExperts > 0 && mStageExperts == 2 && stageNow && !cacheStep && tileTokens == numTokens)
        {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess)
            {
                cudaGetLastError();
            }
            if (capture == cudaStreamCaptureStatusNone)
            {
                size_t bpe[4];
                for (int32_t i = 0; i < 4; ++i)
                {
                    bpe[i] = tensorBytes[i] / mNumExperts;
                }
                void const* srcPtrs[4] = {inputs[2], inputs[3], inputs[4], inputs[5]};
                if (ExpertChunkRing::get().reserve(bpe, mNumExperts, chunkExperts))
                {
                    ExpertChunkRing::get().registerLayer(layerIdFromName(mLayerName), srcPtrs, bpe);
                    chunkMode = true;
                }
            }
        }
        if (stageNow && !cacheStep && !chunkMode && !routedMode && (prefillOverlap || mStageExperts == 2))
        {
            void const* srcPtrs[4] = {inputs[2], inputs[3], inputs[4], inputs[5]};
            pfResult = PrefillExpertPrefetcher::get().begin(layerIdFromName(mLayerName), srcPtrs, tensorBytes, stream,
                prefillOverlap && numTokens >= kPrefetchMinTokens, mStageExperts == 2, privatePtrs);
            if (mStageExperts == 2 && pfResult == PrefillExpertPrefetcher::Result::kNone)
            {
                LOG_ERROR("Int4MoePlugin %s: private staging buffer unavailable", mLayerName.c_str());
                return 1;
            }
        }
        else if (stageNow && prefillOverlap)
        {
            PrefillExpertPrefetcher::get().invalidate();
        }
        if (chunkMode || routedMode)
        {
            // the GEMMs run chunk by chunk on the ring buffers: no layer-wide staging
            alignedWorkspacePtr += stagedWorkspaceBytes(mStageExperts, stageDims, stageTypes);
            stageNow = false;
        }
        else if (pfResult == PrefillExpertPrefetcher::Result::kPrefetched)
        {
            // this layer's experts were copied during the previous layer: the GEMMs read the private buffer, the staging kernel is skipped
            for (int32_t i = 0; i < 4; ++i)
            {
                weightPtrs[i] = privatePtrs[i];
            }
            alignedWorkspacePtr += stagedWorkspaceBytes(mStageExperts, stageDims, stageTypes); // the staging region stays unused
            stageNow = false;
        }
        else if (cacheStep)
        {
            useCache = true;
            for (int32_t i = 0; i < 4; ++i)
            {
                stagingCopy.src[i] = static_cast<uint8_t const*>(inputs[2 + i]);
                stagingCopy.dst[i] = mCacheTensors[i];
                stagingCopy.bytesPerExpert[i] = mCacheBytesPerExpert[i];
                weightPtrs[i] = mCacheTensors[i];
            }
            stagingCopy.numTensors = 4;
            alignedWorkspacePtr += stagedWorkspaceBytes(mStageExperts, stageDims, stageTypes); // the staging region stays unused
        }
        else if (stageNow)
        {
            for (int32_t i = 0; i < 4; ++i)
            {
                size_t const bytes = tensorBytes[i];
                stagingCopy.src[i] = static_cast<uint8_t const*>(inputs[2 + i]);
                stagingCopy.bytesPerExpert[i] = bytes / mNumExperts;
                if (mStageExperts == 2)
                {
                    stagingCopy.dst[i] = privatePtrs[i];
                    weightPtrs[i] = privatePtrs[i];
                }
                else
                {
                    stagingCopy.dst[i] = reinterpret_cast<uint8_t*>(alignedWorkspacePtr);
                    weightPtrs[i] = alignedWorkspacePtr;
                    alignedWorkspacePtr += (bytes + 255) & ~static_cast<size_t>(255);
                }
            }
            stagingCopy.numTensors = 4;
            neededPtr = reinterpret_cast<uint8_t*>(alignedWorkspacePtr);
            alignedWorkspacePtr += 256;
        }
        else if (mStageExperts != 0)
        {
            // staging space is reserved but unused; skip it so the later carving matches the size computation
            alignedWorkspacePtr += stagedWorkspaceBytes(mStageExperts, stageDims, stageTypes);
        }

        // Weights arrive as INT8 (view of Marlin int32-packed); Marlin expects INT32
        // the NVFP4 kernel wants the packed width as 2 * outDim words for both projections (the AWQ entry point takes the
        // gate-up width as written here)
        rt::Tensor gateUpQWeightsTensor(const_cast<void*>(weightPtrs[0]),
            rt::Coords{mNumExperts, mHiddenSize / 16, (mWeightFormat == kWeightFormatNvfp4 ? 4 : 2) * mMoeInterSize},
            rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);

        bool const fp4 = mWeightFormat == kWeightFormatNvfp4;
        rt::Tensor gateUpScalesTensor = fp4
            ? rt::Tensor(const_cast<void*>(weightPtrs[1]), rt::Coords{mNumExperts, mHiddenSize / 16, 2 * mMoeInterSize},
                rt::DeviceType::kGPU, trt_edgellm::DataType::kINT8)
            : rt::Tensor(const_cast<void*>(weightPtrs[1]), rt::toCoords(inputDesc[3].dims), rt::DeviceType::kGPU,
                fromTrt(inputDesc[3].type));

        rt::Tensor downQWeightsTensor(const_cast<void*>(weightPtrs[2]),
            rt::Coords{mNumExperts, mMoeInterSize / 16, 2 * mHiddenSize}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);

        rt::Tensor downScalesTensor = fp4
            ? rt::Tensor(const_cast<void*>(weightPtrs[3]), rt::Coords{mNumExperts, mMoeInterSize / 16, mHiddenSize},
                rt::DeviceType::kGPU, trt_edgellm::DataType::kINT8)
            : rt::Tensor(const_cast<void*>(weightPtrs[3]), rt::toCoords(inputDesc[5].dims), rt::DeviceType::kGPU,
                fromTrt(inputDesc[5].type));

        rt::Tensor outputTensor(outputs[0], rt::toCoords(outputDesc[0].dims), rt::DeviceType::kGPU, fromTrt(outputDesc[0].type));

        // Get GPU info
        int32_t dev = 0;
        int32_t sms = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));

        // ==================== Workspace Allocation ====================
        int32_t totalSlots = tileTokens * mTopK;
        int32_t maxPaddedSlots = totalSlots + mNumExperts * moeBlockSize;
        int32_t maxPaddedBlocks = divUp(maxPaddedSlots, moeBlockSize);

        // Step 1: TopK Softmax outputs (router_logits from inputs[0] FP32, cast done in Python)
        rt::Tensor routerLogitsTensor(const_cast<void*>(inputs[0]), rt::toCoords(inputDesc[0].dims), rt::DeviceType::kGPU,
            trt_edgellm::DataType::kFLOAT);
        // Selected expert weights and indices per token [numTokens, topK] for routing and aggregation
        float* topkWeightsPtr = static_cast<float*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {numTokens, mTopK}, DataType::kFLOAT).rawPointer());
        int32_t* topkIndicesPtr = static_cast<int32_t*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {numTokens, mTopK}, DataType::kINT32).rawPointer());
        // Optional workspace for MoE top-k softmax when numExperts is not a power of 2 (cub/radix sort fallback)
        size_t softmaxWorkspaceSizeBytes = getMoeTopkSoftmaxWorkspaceSize(numTokens, mNumExperts);
        void* softmaxWorkspacePtr = (softmaxWorkspaceSizeBytes > 0)
            ? assignTensorFromWorkspace(
                  alignedWorkspacePtr, {static_cast<int64_t>(softmaxWorkspaceSizeBytes)}, DataType::kINT8)
                  .rawPointer()
            : nullptr;

        // Step 2: Marlin GEMM indices — token order and expert id per block after padding for coalesced GEMM
        int32_t* sortedTokenIdsPtr = static_cast<int32_t*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {maxPaddedSlots}, DataType::kINT32).rawPointer());
        int32_t* expertIdsPtr = static_cast<int32_t*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {maxPaddedBlocks}, DataType::kINT32).rawPointer());
        int32_t* numTokensPostPaddedPtr
            = static_cast<int32_t*>(assignTensorFromWorkspace(alignedWorkspacePtr, {1}, DataType::kINT32).rawPointer());
        float* topkWeightsFlatPtr = static_cast<float*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {maxPaddedSlots}, DataType::kFLOAT).rawPointer());
        // Per-expert padded slot counts and offsets used to build sorted indices
        int32_t* paddedCountsPtr = static_cast<int32_t*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {mNumExperts}, DataType::kINT32).rawPointer());
        int32_t* paddedOffsetsPtr = static_cast<int32_t*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {mNumExperts}, DataType::kINT32).rawPointer());

        // Slot lists per expert and slot count per expert (buildMarlinIndices / countSlotsPerExpert / buildSlotLists)
        int32_t* slotsByExpertWorkspace = static_cast<int32_t*>(assignTensorFromWorkspace(
            alignedWorkspacePtr, {static_cast<int64_t>(mNumExperts) * totalSlots}, DataType::kINT32)
                .rawPointer());
        int32_t* slotsPerExpertWorkspace = static_cast<int32_t*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {mNumExperts}, DataType::kINT32).rawPointer());

        // Step 3: Expert GEMM intermediates — gate-up output, post–SwiGLU, down projection output
        half* gateUpOutputPtr = static_cast<half*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {totalSlots, 2 * mMoeInterSize}, DataType::kHALF)
                .rawPointer());
        half* activationOutputPtr = static_cast<half*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {totalSlots, mMoeInterSize}, DataType::kHALF).rawPointer());
        half* downOutputPtr = static_cast<half*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {totalSlots, mHiddenSize}, DataType::kHALF).rawPointer());

        // Marlin W4A16 GEMM workspace (locks + FP32 reduction buffer)
        int64_t marlinWorkspaceSize = std::max(
            trt_edgellm::kernel::getMoeMarlinWorkspaceSize(maxPaddedSlots, 2 * mMoeInterSize, moeBlockSize, sms),
            trt_edgellm::kernel::getMoeMarlinWorkspaceSize(maxPaddedSlots, mHiddenSize, moeBlockSize, sms));
        int32_t* marlinWorkspacePtr = static_cast<int32_t*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {marlinWorkspaceSize}, DataType::kINT32).rawPointer());
        int32_t* chunkSortedIdsPtr = static_cast<int32_t*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {maxPaddedSlots}, DataType::kINT32).rawPointer());
        int32_t* chunkExpertIdsPtr = static_cast<int32_t*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {maxPaddedBlocks}, DataType::kINT32).rawPointer());
        int32_t* chunkNumPostPtr
            = static_cast<int32_t*>(assignTensorFromWorkspace(alignedWorkspacePtr, {1}, DataType::kINT32).rawPointer());

        // ==================== Step 1: TopK Softmax on router_logits ====================
        rt::Tensor topkWeightsTensor(
            topkWeightsPtr, {numTokens, mTopK}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT);
        rt::Tensor topkIndicesTensor(
            topkIndicesPtr, {numTokens, mTopK}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);

        // Fork (Qwen4): softmax-routed models with more experts than the decode routing kernel takes (it covers <= 128) fold the
        // top-k softmax into the wide fused routing kernel (moeAlignSumKernels, <= 1024 experts); EDGELLM_MOE_FUSED_TOPK=0 off.
        static bool const fusedTopkEnabled = []() {
            char const* value = std::getenv("EDGELLM_MOE_FUSED_TOPK");
            return value == nullptr || std::atoi(value) != 0;
        }();
        bool const fusedTopk = mRouteMode != kRouteModeSigmoidBias && fusedTopkEnabled && fusedRoutingEnabled() && !useCache
            && !stageNow && !chunkMode && !routedMode && tileTokens == numTokens && inputDesc[0].type == nvinfer1::DataType::kFLOAT
            && !kernel::canUseFusedDecodeRouting(numTokens * mTopK, mNumExperts, moeBlockSize)
            && kernel::fusedSmallTopkSupported(numTokens, mTopK, mNumExperts);

        // Predicted prefetch: this visit's side stream fills the experts predicted from the previous visit's router input, starting when the previous
        // visit started (its event); the main stream joins just before this visit's own cache lookup. The chain relies on visits being enqueued in order.
        bool joinPrefetch = false;
        if (useCache && mRouteMode == kRouteModeSigmoidBias && mPrefetchReady != nullptr && mPrefetchDone != nullptr && prefetchFromEnv() > 0 && numTokens <= 4)
        {
            PrefetchChain& chain = PrefetchChain::get();
            if (mPrefetchSelf != 0 && chain.prev != nullptr && chain.side != nullptr)
            {
                int32_t const m = prefetchFromEnv();
                kernel::ExpertCacheState const prefetchState{mCacheState, mCacheState + mNumExperts, mCacheState + mNumExperts + mCacheSlots,
                    mCacheState + mNumExperts + 2 * mCacheSlots, mCacheState + mNumExperts + 2 * mCacheSlots + 1, mCacheSlots, mCacheTally.load()};
                CUDA_CHECK(cudaStreamWaitEvent(chain.side, chain.prev, 0));
                kernel::launchSigmoidBiasTopk(static_cast<float const*>(inputs[predSelfIndex()]), static_cast<float const*>(inputs[inputCount() - 1]),
                    numTokens, mNumExperts, m, 0.0F, nullptr, 0, 0, 1e9F, mPrefetchIds, mPrefetchWeights, chain.side);
                kernel::launchExpertCacheLookup(mPrefetchIds, numTokens * m, mNumExperts, prefetchState, chain.side);
                kernel::launchExpertCacheFill(prefetchState, stagingCopy, numTokens * m, chain.side);
                CUDA_CHECK(cudaEventRecord(mPrefetchDone, chain.side));
                joinPrefetch = true;
            }
            if (mPrefetchNext != 0)
            {
                CUDA_CHECK(cudaEventRecord(mPrefetchReady, stream));
                chain.prev = mPrefetchReady;
            }
            else
            {
                chain.prev = nullptr;
            }
        }

        // Small plain steps: the warp top-k runs inside the routing-preparation launch (one launch fewer); EDGELLM_MOE_TOPK_ROUTING=0 turns it off.
        bool topkInRouting = false;
        if (mRouteMode == kRouteModeSigmoidBias)
        {
            topkInRouting = !useCache && !stageNow && !routedMode && !chunkMode && fusedRoutingEnabled() && tileTokens == numTokens
                && !(tailAllFromEnv() && tailSkipFromEnv() > 0) && mTopK <= kernel::kRouterMaxTopK && inputDesc[0].type == nvinfer1::DataType::kFLOAT
                && kernel::canFuseTopkRouting(numTokens, mNumExperts, mTopK)
                && kernel::canUseFusedDecodeRouting(numTokens * mTopK, mNumExperts, moeBlockSize) && marlinWorkspaceSize >= 4 * numSmsForLocks();
        }
        if (mRouteMode == kRouteModeSigmoidBias && !topkInRouting)
        {
            if (mTopK > kernel::kRouterMaxTopK || inputDesc[0].type != nvinfer1::DataType::kFLOAT)
            {
                LOG_ERROR("Int4MoePlugin %s: sigmoid routing needs FP32 logits and top-k <= %d", mLayerName.c_str(), kernel::kRouterMaxTopK);
                return -1;
            }
            kernel::ExpertCacheState routeState{};
            if (useCache)
            {
                routeState = kernel::ExpertCacheState{mCacheState, mCacheState + mNumExperts, mCacheState + mNumExperts + mCacheSlots,
                    mCacheState + mNumExperts + 2 * mCacheSlots, mCacheState + mNumExperts + 2 * mCacheSlots + 1, mCacheSlots, mCacheTally.load()};
            }
            kernel::launchSigmoidBiasTopk(static_cast<float const*>(inputs[0]), static_cast<float const*>(inputs[inputCount() - 1]), numTokens,
                mNumExperts, mTopK, useCache ? routeBiasFromEnv() : 0.0f, useCache ? &routeState : nullptr, (useCache && numTokens <= 4) ? tailSkipFromEnv() : ((!useCache && tailAllFromEnv() && numTokens <= 8) ? tailSkipFromEnv() : 0), tailRenormFromEnv(), tailMaxWeightFromEnv(), topkIndicesPtr, topkWeightsPtr, stream);
        }
        else if (topkInRouting)
        {
            // launched with the routing preparation in runTile
        }
        else if (fusedTopk)
        {
            // computed in runTile by launchFusedSmallTopkRouting
        }
        else if (useCache && (cacheBiasFromEnv() > 0.0f || tailSkipFromEnv() > 0) && inputDesc[0].type == nvinfer1::DataType::kFLOAT)
        {
            kernel::ExpertCacheState const biasState{mCacheState, mCacheState + mNumExperts, mCacheState + mNumExperts + mCacheSlots,
                mCacheState + mNumExperts + 2 * mCacheSlots, mCacheState + mNumExperts + 2 * mCacheSlots + 1, mCacheSlots, mCacheTally.load()};
            if (mTopK > kernel::kRouterMaxTopK)
            {
                LOG_ERROR("Int4MoePlugin %s: cache-aware routing supports at most %d experts per token (top-k %d)", mLayerName.c_str(), kernel::kRouterMaxTopK, mTopK);
                return -1;
            }
            kernel::launchCacheAwareTopk(static_cast<float const*>(inputs[0]), numTokens, mNumExperts, mTopK, cacheBiasFromEnv(), tailSkipFromEnv(), biasState,
                topkIndicesPtr, topkWeightsPtr, stream);
        }
        else
        {
            moeTopkSoftmax(routerLogitsTensor, topkWeightsTensor, topkIndicesTensor, mTopK, softmaxWorkspacePtr,
                softmaxWorkspaceSizeBytes, stream, true, 0.0f);
        }
        CUDA_CHECK(cudaGetLastError());

        bool const cpuMiss = useCache && cpuMissFromEnv() && numTokens <= kernel::kCpuMissMaxTokens
            && numTokens * mTopK <= kernel::kCpuMissMaxSlots && tileTokens == numTokens && prepareCpuMiss(inputs);
        if (useCache && hostRoundTripProbeFromEnv())
        {
            // rtx4060/moe-cpu-miss step 1: cost of the host round trip a CPU miss path needs (router ids to pinned host memory + a stream-blocking host node), no compute
            static int32_t* const probeHost = []() { void* p = nullptr; cudaMallocHost(&p, 4096); return static_cast<int32_t*>(p); }();
            cudaMemcpyAsync(probeHost, topkIndicesPtr, static_cast<size_t>(numTokens) * mTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaLaunchHostFunc(stream, [](void*) {}, nullptr);
        }
        if (useCache)
        {
            kernel::ExpertCacheState state{mCacheState, mCacheState + mNumExperts, mCacheState + mNumExperts + mCacheSlots,
                mCacheState + mNumExperts + 2 * mCacheSlots, mCacheState + mNumExperts + 2 * mCacheSlots + 1, mCacheSlots, mCacheTally.load()};
            if (cpuMiss)
            {
                cpumiss::Pool& pool = cpumiss::Pool::get();
                kernel::launchCpuMissDoorbell(topkIndicesPtr, topkWeightsPtr, numTokens, mTopK, mNumExperts,
                    static_cast<half const*>(hiddenStatesTensor.rawPointer()), mHiddenSize, state, mCpuAdmit, cpuMissAdmitFromEnv(), cpuMissBudgetFromEnv(),
                    pool.mailboxDevice(), pool.stateDevice(), layerIdFromName(mLayerName), stream);
            }
            if (joinPrefetch)
            {
                CUDA_CHECK(cudaStreamWaitEvent(stream, mPrefetchDone, 0));
            }
            kernel::launchExpertCacheLookup(topkIndicesPtr, numTokens * mTopK, mNumExperts, state, stream);
            kernel::launchExpertCacheFill(state, stagingCopy, numTokens * mTopK, stream);
            CUDA_CHECK(cudaGetLastError());
        }
        else if (stageNow)
        {
            kernel::launchStageRoutedExperts(topkIndicesPtr, numTokens * mTopK, mNumExperts, neededPtr, stagingCopy, stream,
                mStats == nullptr ? nullptr : mStats + (numTokens > 16 ? mNumExperts : 0));
            CUDA_CHECK(cudaGetLastError());
        }

        float* const topkWeightsPaddedPtr = static_cast<float*>(
            assignTensorFromWorkspace(alignedWorkspacePtr, {maxPaddedSlots}, DataType::kFLOAT).rawPointer());

        // Everything below runs once per tile of tokens: the workspace holds the intermediates of one tile.
        auto runTile = [&](int32_t t0, int32_t tokens)
        {
            int32_t const tileSlots = tokens * mTopK;
            int32_t const tilePadded = tileSlots + mNumExperts * moeBlockSize;
            int32_t const tileBlocks = divUp(tilePadded, moeBlockSize);
            int32_t* const tileTopkIdx = topkIndicesPtr + static_cast<int64_t>(t0) * mTopK;
            float* const tileTopkW = topkWeightsPtr + static_cast<int64_t>(t0) * mTopK;
        // Reshape hidden_states to 2D for expert GEMMs
        rt::Tensor hiddenStates2D(const_cast<half*>(static_cast<half const*>(hiddenStatesTensor.rawPointer())) + static_cast<int64_t>(t0) * mHiddenSize,
            {tokens, mHiddenSize}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF);

        // ==================== Step 2: Prepare Marlin GEMM Indices ====================
        // Small decode / verify steps: one fused kernel replaces the count, scan, list and index kernels, 3 memsets and the memcpy of the routing weights
        // (EDGELLM_MOE_FUSED_ROUTING=0 turns it off). It also zeroes the lock ints of the first Marlin GEMM.
        bool const fusedRouting = !routedMode && !chunkMode && fusedRoutingEnabled() && kernel::canUseFusedDecodeRouting(tileSlots, mNumExperts, moeBlockSize)
            && marlinWorkspaceSize >= 4 * numSmsForLocks();
        // Fork (Qwen4): the wide fused routing kernel for expert counts above that kernel's limit (it leaves the Marlin locks to Marlin).
        bool const wideFusedRouting = !fusedRouting
            && (fusedTopk || (fusedRoutingEnabled() && !routedMode && !chunkMode && kernel::fusedSmallRoutingSupported(tileSlots, mNumExperts)));
        bool const anyFusedRouting = fusedRouting || wideFusedRouting;
        if (fusedRouting && topkInRouting)
        {
            kernel::launchTopkRoutingFused(static_cast<float const*>(inputs[0]), static_cast<float const*>(inputs[inputCount() - 1]), tokens, mNumExperts, mTopK,
                tileTopkIdx, tileTopkW, moeBlockSize, paddedCountsPtr, paddedOffsetsPtr, numTokensPostPaddedPtr, sortedTokenIdsPtr, topkWeightsFlatPtr,
                expertIdsPtr, topkWeightsPaddedPtr, tilePadded, marlinWorkspacePtr, 4 * numSmsForLocks(), stream, routeTrace().rows, routeTrace().counter,
                routeTrace().capacity);
        }
        else if (fusedRouting)
        {
            kernel::launchFusedDecodeRouting(tileTopkIdx, tileTopkW, tileSlots, mNumExperts, moeBlockSize, paddedCountsPtr, paddedOffsetsPtr,
                numTokensPostPaddedPtr, sortedTokenIdsPtr, topkWeightsFlatPtr, expertIdsPtr, topkWeightsPaddedPtr, tilePadded,
                marlinWorkspacePtr, 4 * numSmsForLocks(), stream, routeTrace().rows, routeTrace().counter, routeTrace().capacity);
        }
        else if (fusedTopk)
        {
            kernel::launchFusedSmallTopkRouting(static_cast<float const*>(inputs[0]), tokens, mTopK, mNumExperts, moeBlockSize,
                tilePadded, tileTopkIdx, tileTopkW, slotsPerExpertWorkspace, paddedCountsPtr, paddedOffsetsPtr,
                numTokensPostPaddedPtr, sortedTokenIdsPtr, topkWeightsFlatPtr, expertIdsPtr, topkWeightsPaddedPtr, stream);
            CUDA_CHECK(cudaGetLastError());
        }
        else if (wideFusedRouting)
        {
            kernel::launchFusedSmallRouting(tileTopkIdx, tileTopkW, tileSlots, mNumExperts, moeBlockSize, tilePadded,
                slotsPerExpertWorkspace, paddedCountsPtr, paddedOffsetsPtr, numTokensPostPaddedPtr, sortedTokenIdsPtr,
                topkWeightsFlatPtr, expertIdsPtr, topkWeightsPaddedPtr, stream);
            CUDA_CHECK(cudaGetLastError());
        }
        else
        {
            CUDA_CHECK(cudaMemsetAsync(slotsPerExpertWorkspace, 0, mNumExperts * sizeof(int32_t), stream));
            kernel::launchCountSlotsPerExpertKernel(
                tileTopkIdx, slotsPerExpertWorkspace, tokens, mTopK, mNumExperts, stream);
            CUDA_CHECK(cudaGetLastError());
            if (routedMode)
            {
                routedring::RoutedExpertRing& ring = routedring::RoutedExpertRing::get();
                kernel::launchBuildRoutedList(
                    slotsPerExpertWorkspace, mNumExperts, ring.routedListDevice(), ring.rankOfDevice(), ring.numRoutedDevice(), stream);
                void const* const srcPtrs[4] = {inputs[2], inputs[3], inputs[4], inputs[5]};
                if (ring.readRouted(stream) < 1 || !ring.beginLayer(srcPtrs, stream))
                {
                    throw std::runtime_error("routed expert ring: layer not available");
                }
            }

            kernel::launchComputePaddedOffsetsKernel(slotsPerExpertWorkspace, paddedCountsPtr, paddedOffsetsPtr,
                numTokensPostPaddedPtr, mNumExperts, moeBlockSize, stream);
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaMemsetAsync(slotsPerExpertWorkspace, 0, mNumExperts * sizeof(int32_t), stream));
            kernel::launchBuildSlotListsKernel(
                tileTopkIdx, slotsByExpertWorkspace, slotsPerExpertWorkspace, tokens, mTopK, mNumExperts, stream);
            CUDA_CHECK(cudaGetLastError());
        }

        rt::Tensor sortedTokenIdsTensor(
            sortedTokenIdsPtr, {tilePadded}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
        rt::Tensor expertIdsTensor(expertIdsPtr, {tileBlocks}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
        rt::Tensor numTokensPostPaddedTensor(
            numTokensPostPaddedPtr, {1}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
        rt::Tensor topkWeightsFlatTensor(
            topkWeightsFlatPtr, {tilePadded}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT);
        rt::Tensor marlinWorkspaceTensor(
            marlinWorkspacePtr, {marlinWorkspaceSize}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);

        if (!anyFusedRouting)
        {
            kernel::launchBuildMarlinIndicesKernel(slotsByExpertWorkspace, slotsPerExpertWorkspace, paddedCountsPtr,
                paddedOffsetsPtr, tileTopkW, sortedTokenIdsPtr, topkWeightsFlatPtr, expertIdsPtr, tokens, mTopK,
                mNumExperts, moeBlockSize, stream);
        }

        // ==================== Step 3: Gate-Up Projection (Marlin INT4 GEMM) ====================
        rt::Tensor gateUpOutputTensor(
            gateUpOutputPtr, {tileSlots, 2 * mMoeInterSize}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF);

        // Chunked prefill (EDGELLM_MOE_PREFILL_CHUNK): the same GEMM once per chunk of experts, weights from the ring, routing arrays sliced per chunk.
        // phase 0 = gate-up, 1 = down; the weight tensors are the chunk's slice with the chunk's expert count as leading dimension.
        bool const fp4Chunks = mWeightFormat == kWeightFormatNvfp4;
        // NVFP4 chunks: same ring (copies are byte ranges), scales are INT8 [count, K / 16, N] and the per-layer global scale is not chunked
        auto chunkGemm = [&](rt::Tensor const& gemmInput, rt::Tensor& gemmOutput, rt::Tensor const& chunkWeights, rt::Tensor const& chunkScales,
                             rt::Tensor const& chunkSortedIds, rt::Tensor const& chunkExpertIds, rt::Tensor const& chunkNumPost,
                             rt::Tensor const& gemmTopkWeights, rt::Tensor& marlinWorkspace, int64_t gemmTopK, bool mulTopkWeights, int32_t phase)
        {
            if (fp4Chunks)
            {
                // per-layer unified global scale: any chunk-sized prefix is valid
                rt::Tensor global(const_cast<void*>(inputs[phase == 0 ? 6 : 7]), {chunkWeights.getShape()[0]}, rt::DeviceType::kGPU,
                    trt_edgellm::DataType::kHALF);
                moeNvfp4A16MarlinGemm(gemmInput, gemmOutput, chunkWeights, chunkScales, global, chunkSortedIds, chunkExpertIds, chunkNumPost,
                    gemmTopkWeights, marlinWorkspace, moeBlockSize, gemmTopK, mulTopkWeights, stream);
            }
            else
            {
                moeAwqW4A16MarlinGemm(gemmInput, gemmOutput, chunkWeights, chunkScales, chunkSortedIds, chunkExpertIds, chunkNumPost,
                    gemmTopkWeights, marlinWorkspace, moeBlockSize, gemmTopK, mulTopkWeights, stream);
            }
        };
        auto runChunkedGemm = [&](int32_t phase, rt::Tensor const& gemmInput, rt::Tensor& gemmOutput, int64_t kTile, int64_t nOut,
                                  nvinfer1::PluginTensorDesc const& scalesDesc, rt::Tensor const& gemmTopkWeights, int64_t gemmTopK,
                                  bool mulTopkWeights)
        {
            if (routedMode)
            {
                routedring::RoutedExpertRing& routed = routedring::RoutedExpertRing::get();
                for (int32_t c = 0; c < routed.chunksPerPhase(); ++c)
                {
                    int32_t const count = routed.chunkCount(c);
                    kernel::launchBuildRoutedChunkIndices(paddedOffsetsPtr, paddedCountsPtr, sortedTokenIdsPtr, expertIdsPtr,
                        routed.routedListDevice(), routed.rankOfDevice(), c * routed.chunkExperts(), count, moeBlockSize, tilePadded,
                        chunkSortedIdsPtr, chunkExpertIdsPtr, chunkNumPostPtr, stream);
                    uint8_t* base = nullptr;
                    int32_t weightsOffset = 0;
                    int32_t scalesOffset = 0;
                    if (!routed.acquire(phase, c, stream, &base, &weightsOffset, &scalesOffset))
                    {
                        throw std::runtime_error("routed expert ring: task not available");
                    }
                    rt::Tensor chunkWeights(base + weightsOffset, rt::Coords{count, kTile, nOut * (fp4Chunks && phase == 0 ? 2 : 1)}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
                    rt::Tensor chunkScales(base + scalesOffset,
                        fp4Chunks ? rt::Coords{count, kTile, phase == 0 ? nOut : nOut / 2} : rt::Coords{count, scalesDesc.dims.d[1], scalesDesc.dims.d[2]},
                        rt::DeviceType::kGPU, fp4Chunks ? trt_edgellm::DataType::kINT8 : fromTrt(scalesDesc.type));
                    rt::Tensor chunkSortedIds(chunkSortedIdsPtr, {tilePadded}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
                    rt::Tensor chunkExpertIds(chunkExpertIdsPtr, {tileBlocks}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
                    rt::Tensor chunkNumPost(chunkNumPostPtr, {1}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
                    chunkGemm(gemmInput, gemmOutput, chunkWeights, chunkScales, chunkSortedIds, chunkExpertIds, chunkNumPost, gemmTopkWeights,
                        marlinWorkspaceTensor, gemmTopK, mulTopkWeights, phase);
                    CUDA_CHECK(cudaGetLastError());
                    routed.release(stream);
                }
                return;
            }
            ExpertChunkRing& ring = ExpertChunkRing::get();
            int32_t const chunk = ring.chunkExperts();
            for (int32_t e0 = 0, c = 0; e0 < mNumExperts; e0 += chunk, ++c)
            {
                int32_t const e1 = std::min(e0 + chunk, mNumExperts);
                kernel::launchBuildChunkMarlinIndicesKernel(paddedOffsetsPtr, numTokensPostPaddedPtr, sortedTokenIdsPtr, expertIdsPtr, e0, e1,
                    mNumExperts, moeBlockSize, tilePadded, chunkSortedIdsPtr, chunkExpertIdsPtr, chunkNumPostPtr, stream);
                uint8_t* base = nullptr;
                int32_t weightsOffset = 0;
                int32_t scalesOffset = 0;
                if (!ring.acquire(layerIdFromName(mLayerName), phase, c, stream, &base, &weightsOffset, &scalesOffset))
                {
                    throw std::runtime_error("expert chunk ring: task not available");
                }
                int64_t const count = e1 - e0;
                rt::Tensor chunkWeights(base + weightsOffset, rt::Coords{count, kTile, nOut * (fp4Chunks && phase == 0 ? 2 : 1)}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
                rt::Tensor chunkScales(base + scalesOffset,
                    fp4Chunks ? rt::Coords{count, kTile, phase == 0 ? nOut : nOut / 2} : rt::Coords{count, scalesDesc.dims.d[1], scalesDesc.dims.d[2]},
                    rt::DeviceType::kGPU, fp4Chunks ? trt_edgellm::DataType::kINT8 : fromTrt(scalesDesc.type));
                rt::Tensor chunkSortedIds(chunkSortedIdsPtr, {tilePadded}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
                rt::Tensor chunkExpertIds(chunkExpertIdsPtr, {tileBlocks}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
                rt::Tensor chunkNumPost(chunkNumPostPtr, {1}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
                chunkGemm(gemmInput, gemmOutput, chunkWeights, chunkScales, chunkSortedIds, chunkExpertIds, chunkNumPost, gemmTopkWeights,
                    marlinWorkspaceTensor, gemmTopK, mulTopkWeights, phase);
                CUDA_CHECK(cudaGetLastError());
                ring.release(stream);
            }
        };

        if (chunkMode || routedMode)
        {
            runChunkedGemm(0, hiddenStates2D, gateUpOutputTensor, mHiddenSize / 16, 2 * mMoeInterSize, inputDesc[3], topkWeightsFlatTensor, mTopK, false);
        }
        else
        {
            if (mWeightFormat == kWeightFormatNvfp4)
            {
                rt::Tensor fc1Global(const_cast<void*>(inputs[6]), {mNumExperts}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF);
                moeNvfp4A16MarlinGemm(hiddenStates2D, gateUpOutputTensor, gateUpQWeightsTensor, gateUpScalesTensor, fc1Global,
                    sortedTokenIdsTensor, expertIdsTensor, numTokensPostPaddedTensor, topkWeightsFlatTensor,
                    marlinWorkspaceTensor, moeBlockSize, mTopK, false, stream, fusedRouting);
            }
            else
            {
                moeAwqW4A16MarlinGemm(hiddenStates2D, gateUpOutputTensor, gateUpQWeightsTensor, gateUpScalesTensor,
                    sortedTokenIdsTensor, expertIdsTensor, numTokensPostPaddedTensor, topkWeightsFlatTensor,
                    marlinWorkspaceTensor, moeBlockSize, mTopK, false, stream, fusedRouting);
            }
        }
        CUDA_CHECK(cudaGetLastError());

        // ==================== Step 4: Gated Activation ====================
        rt::Tensor activationOutputTensor(
            activationOutputPtr, {tileSlots, mMoeInterSize}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF);

        bool const softcapped = mGateSoftcap > 0.0F && mUpSoftcap > 0.0F;
        int32_t const kernelActivationType = (mActivationType == kACTIVATION_GEGLU)
            ? trt_edgellm::kernel::MoeActivationType::kMoeGeGlu
            : (softcapped ? trt_edgellm::kernel::MoeActivationType::kMoeSoftcapSwiGlu
                          : trt_edgellm::kernel::MoeActivationType::kMoeSwiGlu);
        moeActivation(gateUpOutputTensor, activationOutputTensor, tileSlots, mMoeInterSize, kernelActivationType, stream,
            mGateSoftcap, mUpSoftcap);
        CUDA_CHECK(cudaGetLastError());

        // ==================== Step 5: Down Projection (Marlin INT4 GEMM) ====================
        rt::Tensor downOutputTensor(
            downOutputPtr, {tileSlots, mHiddenSize}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF);

        // Routing weights in padded slot order for down GEMM (mulTopkWeights=true); the fused routing kernels wrote them
        if (!anyFusedRouting)
        {
            cudaMemsetAsync(topkWeightsPaddedPtr, 0, tilePadded * sizeof(float), stream);
            cudaMemcpyAsync(
                topkWeightsPaddedPtr, tileTopkW, tileSlots * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
        rt::Tensor topkWeightsPaddedTensor(
            topkWeightsPaddedPtr, {tilePadded}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT);

        if (chunkMode || routedMode)
        {
            runChunkedGemm(1, activationOutputTensor, downOutputTensor, mMoeInterSize / 16, 2 * mHiddenSize, inputDesc[5], topkWeightsPaddedTensor, 1, true);
        }
        else
        {
            if (mWeightFormat == kWeightFormatNvfp4)
            {
                rt::Tensor fc2Global(const_cast<void*>(inputs[7]), {mNumExperts}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF);
                // after the gate-up GEMM of this call the lock array is zero again (Marlin resets the locks it takes, MarlinLockReset test), so the
                // fused routing path skips the memset here too
                moeNvfp4A16MarlinGemm(activationOutputTensor, downOutputTensor, downQWeightsTensor, downScalesTensor, fc2Global,
                    sortedTokenIdsTensor, expertIdsTensor, numTokensPostPaddedTensor, topkWeightsPaddedTensor,
                    marlinWorkspaceTensor, moeBlockSize, 1, true, stream, fusedRouting);
            }
            else
            {
                moeAwqW4A16MarlinGemm(activationOutputTensor, downOutputTensor, downQWeightsTensor, downScalesTensor,
                    sortedTokenIdsTensor, expertIdsTensor, numTokensPostPaddedTensor, topkWeightsPaddedTensor,
                    marlinWorkspaceTensor, moeBlockSize, 1, true, stream);
            }
        }
        CUDA_CHECK(cudaGetLastError());

        // ==================== Step 6: Aggregate Slots to Tokens ====================
        kernel::launchAggregateSlotOutputsKernel(
            downOutputPtr, static_cast<half*>(outputTensor.rawPointer()) + static_cast<int64_t>(t0) * mHiddenSize, tokens, mTopK, mHiddenSize, stream);
        if (cpuMiss)
        {
            cpumiss::Pool& pool = cpumiss::Pool::get();
            kernel::launchCpuMissWaitAdd(static_cast<half*>(outputTensor.rawPointer()) + static_cast<int64_t>(t0) * mHiddenSize, tokens, mHiddenSize,
                pool.mailboxDevice(), pool.stateDevice(), stream);
        }
        };
        for (int32_t t0 = 0; t0 < numTokens; t0 += tileTokens)
        {
            runTile(t0, std::min(tileTokens, numTokens - t0));
        }
        if (FiniteWatch* watch = FiniteWatch::get(); watch != nullptr && outputDesc[0].type == DataType::kHALF)
        {
            kernel::launchFiniteWatch(static_cast<half const*>(outputs[0]), numTokens64 * mHiddenSize, watch->counters(layerIdFromName(mLayerName), 1), stream);
        }
        return 0;
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("Int4MoePlugin enqueue failed: %s", e.what());
        return -1;
    }
}

int32_t Int4MoePlugin::onShapeChange(
    PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    if (in == nullptr || out == nullptr || nbInputs != inputCount() || nbOutputs != 1)
    {
        return -1;
    }
    int64_t numTokens{};
    if (!getTokenCount(in[1].dims, mHiddenSize, numTokens) || !hasValidRoutedRowCapacity(numTokens, mNumExperts, mTopK)
        || in[0].dims.nbDims != 2 || in[0].dims.d[0] != numTokens || in[0].dims.d[1] != mNumExperts
        || !hasSameDims(out[0].dims, in[1].dims))
    {
        LOG_ERROR("Int4MoePlugin: runtime router/output shapes must match rank-2 hidden_states");
        return -1;
    }
    return 0;
}

IPluginV3* Int4MoePlugin::attachToContext([[maybe_unused]] IPluginResourceContext* context) noexcept
{
    auto* plugin = static_cast<Int4MoePlugin*>(clone());
    if (plugin != nullptr && mStageExperts != 0 && std::getenv("EDGELLM_MOE_STATS") != nullptr)
    {
        plugin->startStats(std::getenv("EDGELLM_MOE_STATS"));
    }
    return plugin;
}

PluginFieldCollection const* Int4MoePlugin::getFieldsToSerialize() noexcept
{
    try
    {
        mDataToSerialize.clear();
        mDataToSerialize.emplace_back("num_experts", &mNumExperts, PluginFieldType::kINT32, 1);
        mDataToSerialize.emplace_back("top_k", &mTopK, PluginFieldType::kINT32, 1);
        mDataToSerialize.emplace_back("hidden_size", &mHiddenSize, PluginFieldType::kINT32, 1);
        mDataToSerialize.emplace_back("moe_inter_size", &mMoeInterSize, PluginFieldType::kINT32, 1);
        mDataToSerialize.emplace_back("activation_type", &mActivationType, PluginFieldType::kINT32, 1);
        mDataToSerialize.emplace_back("quantization_group_size", &mQuantizationGroupSize, PluginFieldType::kINT32, 1);
        mDataToSerialize.emplace_back("stage_experts", &mStageExperts, PluginFieldType::kINT32, 1);
        mDataToSerialize.emplace_back("token_tile", &mTokenTile, PluginFieldType::kINT32, 1);
        mDataToSerialize.emplace_back("weight_format", &mWeightFormat, PluginFieldType::kINT32, 1);
        mDataToSerialize.emplace_back("route_mode", &mRouteMode, PluginFieldType::kINT32, 1);
        mDataToSerialize.emplace_back("prefetch_self", &mPrefetchSelf, PluginFieldType::kINT32, 1);
        mDataToSerialize.emplace_back("prefetch_next", &mPrefetchNext, PluginFieldType::kINT32, 1);
        mDataToSerialize.emplace_back("gate_softcap", &mGateSoftcap, PluginFieldType::kFLOAT32, 1);
        mDataToSerialize.emplace_back("up_softcap", &mUpSoftcap, PluginFieldType::kFLOAT32, 1);

        mFCToSerialize.nbFields = mDataToSerialize.size();
        mFCToSerialize.fields = mDataToSerialize.data();
        return &mFCToSerialize;
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("Failed to serialize Int4MoePlugin fields: %s", e.what());
        return nullptr;
    }
}

Int4MoePluginCreator::Int4MoePluginCreator()
{
    static std::mutex sMutex;
    std::lock_guard<std::mutex> lock(sMutex);

    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(PluginField("num_experts", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("top_k", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("hidden_size", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("moe_inter_size", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("activation_type", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("quantization_group_size", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("stage_experts", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("token_tile", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("weight_format", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("route_mode", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("prefetch_self", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("prefetch_next", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("gate_softcap", nullptr, PluginFieldType::kFLOAT32, 1));
    mPluginAttributes.emplace_back(PluginField("up_softcap", nullptr, PluginFieldType::kFLOAT32, 1));

    mFieldCollection.nbFields = mPluginAttributes.size();
    mFieldCollection.fields = mPluginAttributes.data();
}

char const* Int4MoePluginCreator::getPluginName() const noexcept
{
    return kINT4_MOE_PLUGIN_NAME;
}

nvinfer1::PluginFieldCollection const* Int4MoePluginCreator::getFieldNames() noexcept
{
    return &mFieldCollection;
}

void Int4MoePluginCreator::setPluginNamespace(char const* libNamespace) noexcept
{
    mNamespace = libNamespace;
}

char const* Int4MoePluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

char const* Int4MoePluginCreator::getPluginVersion() const noexcept
{
    return kINT4_MOE_PLUGIN_VERSION;
}

IPluginV3* Int4MoePluginCreator::createPlugin(
    char const* name, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept
{
    try
    {
        Int4MoePlugin* plugin = new Int4MoePlugin(std::string(name), fc);
        if (!plugin->hasStageExpertsField() && phase == TensorRTPhase::kBUILD)
        {
            plugin->setStageExperts(stageExpertsFromEnv());
        }
        if (!plugin->hasTokenTileField() && phase == TensorRTPhase::kBUILD)
        {
            plugin->setTokenTile(tokenTileFromEnv());
        }
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("Failed to create Int4MoePlugin: %s", e.what());
        return nullptr;
    }
}

//! Entry point for the runtime (resolved with dlsym): shrink every layer's expert cache so that at least @p bytesNeeded
//! device bytes are released, keeping at least 2 * top-k slots (a single-token decode needs top-k; larger verify steps fall back to staging).
//! Returns the bytes released.
int64_t releaseLiveCacheBytes(int64_t bytesNeeded)
{
    std::lock_guard<std::mutex> lock(gLiveCacheMutex);
    auto& plugins = liveCachePlugins();
    if (plugins.empty() || bytesNeeded <= 0)
    {
        LOG_WARNING("Expert cache release: %zu caches registered, %lld bytes requested.", plugins.size(), static_cast<long long>(bytesNeeded));
        return 0;
    }
    size_t perSlotAll = 0;
    int32_t slots = std::numeric_limits<int32_t>::max();
    int32_t floorSlots = 1;
    for (Int4MoePlugin* plugin : plugins)
    {
        if (plugin->cacheSlots() == 0)
        {
            continue;
        }
        perSlotAll += plugin->cacheBytesPerSlot();
        slots = std::min(slots, plugin->cacheSlots());
        floorSlots = std::max(floorSlots, 2 * plugin->topK());
    }
    if (perSlotAll == 0 || slots <= floorSlots)
    {
        LOG_WARNING("Expert cache release: nothing to give (%zu caches, %d slots, floor %d, %zu bytes per slot).", plugins.size(), slots,
            floorSlots, perSlotAll);
        return 0;
    }
    int64_t const drop = (bytesNeeded + static_cast<int64_t>(perSlotAll) - 1) / static_cast<int64_t>(perSlotAll);
    int32_t const target = static_cast<int32_t>(std::max<int64_t>(floorSlots, slots - drop));
    int64_t released = 0;
    for (Int4MoePlugin* plugin : plugins)
    {
        if (plugin->cacheSlots() > 0)
        {
            released += plugin->resizeExpertCache(target);
        }
    }
    if (released <= 0)
    {
        LOG_WARNING("Expert cache release: resizing %zu caches from %d to %d slots freed nothing.", plugins.size(), slots, target);
    }
    return released;
}

//! Entry point for the runtime: give up to @p bytes of device memory to every layer's expert cache (more slots, never more than one per
//! expert). Returns the bytes taken; the new slots start empty.
int64_t growLiveCacheBytes(int64_t bytes)
{
    std::lock_guard<std::mutex> lock(gLiveCacheMutex);
    auto& plugins = liveCachePlugins();
    if (plugins.empty() || bytes <= 0)
    {
        return 0;
    }
    size_t perSlotAll = 0;
    int32_t slots = std::numeric_limits<int32_t>::max();
    for (Int4MoePlugin* plugin : plugins)
    {
        if (plugin->cacheSlots() == 0)
        {
            continue;
        }
        perSlotAll += plugin->cacheBytesPerSlot();
        slots = std::min(slots, plugin->cacheSlots());
    }
    if (perSlotAll == 0)
    {
        return 0;
    }
    int32_t const target = static_cast<int32_t>(std::min<int64_t>(std::numeric_limits<int32_t>::max(), slots + bytes / static_cast<int64_t>(perSlotAll)));
    int64_t taken = 0;
    for (Int4MoePlugin* plugin : plugins)
    {
        int32_t const wanted = std::min(target, plugin->maxCacheSlots());
        if (plugin->cacheSlots() > 0 && wanted > plugin->cacheSlots())
        {
            taken -= plugin->resizeExpertCache(wanted);
        }
    }
    return taken;
}

//! Entry point for the runtime: fills @p out with {layers with a cache, slots per layer (smallest), most slots a layer can
//! hold, device bytes of one slot over all layers, device bytes of all caches, cache allocations that failed so far};
//! returns the number of values written.
int32_t liveCacheInfo(int64_t* out, int32_t capacity)
{
    constexpr int32_t kValues = 6;
    if (out == nullptr || capacity < kValues)
    {
        return 0;
    }
    std::lock_guard<std::mutex> lock(gLiveCacheMutex);
    int64_t layers = 0;
    int64_t minSlots = std::numeric_limits<int32_t>::max();
    int64_t maxSlots = 0;
    int64_t perSlotAll = 0;
    int64_t total = 0;
    for (Int4MoePlugin* plugin : liveCachePlugins())
    {
        if (plugin->cacheSlots() == 0)
        {
            continue;
        }
        ++layers;
        minSlots = std::min<int64_t>(minSlots, plugin->cacheSlots());
        maxSlots = std::max<int64_t>(maxSlots, plugin->maxCacheSlots());
        perSlotAll += static_cast<int64_t>(plugin->cacheBytesPerSlot());
        total += static_cast<int64_t>(plugin->cacheSlots()) * static_cast<int64_t>(plugin->cacheBytesPerSlot());
    }
    out[0] = layers;
    out[1] = layers > 0 ? minSlots : 0;
    out[2] = maxSlots;
    out[3] = perSlotAll;
    out[4] = total;
    out[5] = gCacheAllocFailures.load();
    return kValues;
}
} // namespace plugins
} // namespace trt_edgellm

extern "C" __attribute__((visibility("default"))) int64_t edgellmMoeReleaseCacheBytes(int64_t bytesNeeded)
{
    return trt_edgellm::plugins::releaseLiveCacheBytes(bytesNeeded);
}

extern "C" __attribute__((visibility("default"))) int64_t edgellmMoeGrowCacheBytes(int64_t bytes)
{
    return trt_edgellm::plugins::growLiveCacheBytes(bytes);
}

extern "C" __attribute__((visibility("default"))) int32_t edgellmMoeCacheInfo(int64_t* out, int32_t capacity)
{
    return trt_edgellm::plugins::liveCacheInfo(out, capacity);
}

//! The runtime lends the part of its execution-context memory that the decode profile does not use; the expert caches are placed there (EDGELLM_MOE_EXEC_OVERLAY=1).
extern "C" __attribute__((visibility("default"))) void edgellmMoeRegisterExecOverlay(void* base, int64_t bytes)
{
    auto& overlay = trt_edgellm::plugins::ExecOverlay::get();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    overlay.base = static_cast<uint8_t*>(base);
    overlay.bytes = bytes > 0 ? static_cast<size_t>(bytes) : 0;
    overlay.cursor = 0;
}

//! Called by the runtime once a prefill pass has finished: its activations overwrote the lent memory, so every cache placed there is forgotten.
extern "C" __attribute__((visibility("default"))) void edgellmMoeInvalidateExecOverlay(void* stream)
{
    auto& overlay = trt_edgellm::plugins::ExecOverlay::get();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    for (auto const& ref : overlay.states)
    {
        size_t const stateInts = static_cast<size_t>(ref.experts) + 4 * static_cast<size_t>(ref.slots) + 5;
        size_t const tagInts = static_cast<size_t>(ref.experts) + ref.slots;
        cudaMemsetAsync(ref.state, 0xFF, tagInts * 4, static_cast<cudaStream_t>(stream));
        cudaMemsetAsync(ref.state + tagInts, 0, (stateInts - tagInts) * 4, static_cast<cudaStream_t>(stream));
    }
}
