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

#include "runtime/decoding/mtpDecoder.h"
#include "runtime/preprocess/qwen4NgramPreprocessor.h"
#include "common/bindingNames.h"
#include "common/checkMacros.h"
#include "common/cudaUtils.h"
#include "common/logger.h"
#include "common/mathUtils.h"
#include "common/safetensorsUtils.h"
#include "kernels/embeddingKernels/embeddingKernels.h"
#include "kernels/gdnKernels/gdnTreeChunkKernels.h"
#include "kernels/posEncoding/applyRopeWriteKV.h"
#include "kernels/speculative/batchEvictKernels.h"
#include "kernels/speculative/ddtreeKernels.h"
#include "kernels/speculative/eagleAcceptKernels.h"
#include "kernels/speculative/eagleUtilKernels.h"
#include "profiling/metrics.h"
#include "profiling/nvtx_wrapper.h"
#include "profiling/timer.h"
#include "runtime/config/llmEngineConfig.h"
#include "runtime/decoding/decoderUtils.h"
#include "runtime/decoding/guidedDecoder.h"
#include "runtime/decoding/logitBias.h"
#include "runtime/preprocess/embeddingPreprocessor.h"
#include "sampler/sampling.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace trt_edgellm
{
namespace rt
{
namespace
{
constexpr uint64_t kMtpSamplingSeed{0x4D5450534D504C45ULL};

void checkChainAcceptIsInPlace(
    Tensor const& acceptedIndices, Tensor const& acceptLength, int32_t batch, int32_t maxAcceptDepth, cudaStream_t stream);

constexpr int32_t kPrefillProfile{0};
constexpr int32_t kDecodeProfile{1};
} // namespace

MTPDecoder::MTPDecoder(DecodingRuntimeContext& runtime, std::filesystem::path const& engineDir,
    SpecDecodeDraftingConfig const& draftingConfig, std::unique_ptr<EngineExecutor> draftExecutor,
    ExternalWeightManager draftWeights, cudaStream_t stream)
    : mRuntime(runtime)
    , mDraftCacheManager(*runtime.base.sharedResources.cacheManagers[1])
    , mDraftExecutor(std::move(draftExecutor))
{
    check::check(mRuntime.deployment.draft.has_value(), "SpecDecode drafting strategy requires a draft model config.");
    check::check(
        mRuntime.deployment.specConfig.has_value(), "SpecDecode drafting strategy requires a drafting config.");
    check::check(runtime.deployment.base.specDecodeType == SpecDecodeMode::kMTP,
        "MTP decoding requires a base engine exported with spec_decode_type=mtp and engine_role=base.");

    ELLM_CHECK(mDraftExecutor != nullptr, "MTP decoding requires a validated draft engine.");

    int32_t const maxRuntimeBatchSize = mRuntime.maxRuntimeBatchSize;
    int32_t const effectiveMaxDraftProposalSize = mRuntime.deployment.effectiveMaxDraftProposalSize();
    // Tree drafting (draftingTopK > 1) does NOT expand branches with the draft engine:
    // the engine walks one greedy chain (top-1 per round) and keeps each round's full
    // logits row; branching happens afterwards in ddtreeBuild, which picks the top
    // draftingTopK candidates per depth row. The EAGLE draft-table machinery below only
    // drives that chain walk, so it is sized with topK = 1 in tree mode; draftingTopK
    // itself is consumed as the tree-build candidate fanout (see buildTreeVerifyInputs).
    mUseTree = mtpDraftsTree(draftingConfig.draftingTopK);
    int32_t const effectiveDraftTopK = mUseTree ? 1 : draftingConfig.draftingTopK;
    mServedVerifySize = draftingConfig.verifySize;
    if (char const* env = std::getenv("EDGELLM_MTP_LOOKUP"); env != nullptr && std::atoi(env) > 0)
    {
        // The widest window must fit the engine's verify profile, the accept kernels' path buffers and the policy.
        int32_t const wanted = std::atoi(env) + 1;
        int32_t const window = std::min({wanted, static_cast<int32_t>(mRuntime.deployment.base.maxVerifyTreeSize),
            kernel::kEagleMaxAcceptedPathLength, LookupDraftPolicy::kMaxWindow});
        if (mUseTree)
        {
            LOG_WARNING("MTPDecoder: EDGELLM_MTP_LOOKUP is ignored with tree drafting (draftingTopK > 1).");
        }
        else if (window <= mServedVerifySize)
        {
            LOG_WARNING(
                "MTPDecoder: EDGELLM_MTP_LOOKUP ignored: the engine verifies at most %d rows and the drafter's window "
                "is %d (build the base with a larger --maxVerifyTreeSize and the draft with --maxDraftTreeSize).",
                window, mServedVerifySize);
        }
        else
        {
            mLookupMaxLength = window - 1;
            mLookupPolicy = std::make_unique<LookupDraftPolicy>(window);
            if (char const* minEnv = std::getenv("EDGELLM_MTP_LOOKUP_MIN"); minEnv != nullptr)
            {
                mLookupMinLength = std::max(1, std::atoi(minEnv));
            }
            if (char const* promptEnv = std::getenv("EDGELLM_MTP_LOOKUP_PROMPT"); promptEnv != nullptr)
            {
                mLookupPromptTokens = std::max(0, std::atoi(promptEnv));
            }
            LOG_INFO("MTPDecoder: n-gram lookup windows up to %d rows (proposals of at least %d tokens, prompt index %d).",
                window, mLookupMinLength, mLookupPromptTokens);
        }
    }
    int32_t const lookupWindow = mLookupMaxLength > 0 ? mLookupMaxLength + 1 : 0;
    int32_t const effectiveMaxAcceptDepth = std::max(draftingConfig.draftingStep + 1, lookupWindow);
    int32_t const draftFullTableLength
        = 1 + effectiveDraftTopK + (draftingConfig.draftingStep - 1) * effectiveDraftTopK * effectiveDraftTopK;

    mDraftProposalSize
        = Tensor({maxRuntimeBatchSize}, DeviceType::kGPU, nvinfer1::DataType::kINT32, "SpecDecode::draftProposalSize");
    int32_t const maskSize = std::max(effectiveMaxDraftProposalSize, lookupWindow);
    mDraftAttentionMask = Tensor({maxRuntimeBatchSize, maskSize, maskSize}, DeviceType::kGPU,
        nvinfer1::DataType::kINT8, "SpecDecode::draftAttentionMask");

    buildTensorMapForSpecDecodeDraft(
        mDraftTensorMap, mRuntime.base.pipelineIO, mRuntime.base.sharedResources, *mRuntime.deployment.draft);

    // Publish externalized draft-engine weights into the draft tensor map, mirroring the base engine. A no-op
    // when the draft was exported without --externalize-weights.
    mDraftExternalWeightManager = std::move(draftWeights);
    mDraftExternalWeightManager.registerTensorMapEntries(mDraftTensorMap);

    mDraftTokenIdsFullTable = Tensor({maxRuntimeBatchSize, draftFullTableLength}, DeviceType::kGPU,
        nvinfer1::DataType::kINT32, "SpecDecode::idsFull");
    mDraftTokenScoreFullTable = Tensor({maxRuntimeBatchSize, draftFullTableLength}, DeviceType::kGPU,
        nvinfer1::DataType::kFLOAT, "SpecDecode::scoreFull");
    mDraftTokenPredecessorFullTable = Tensor({maxRuntimeBatchSize, draftFullTableLength}, DeviceType::kGPU,
        nvinfer1::DataType::kINT32, "SpecDecode::predFull");
    mDraftVocabMappingTable = Tensor({mRuntime.deployment.draft->outputVocabSize}, DeviceType::kGPU,
        nvinfer1::DataType::kINT32, "SpecDecode::draftVocabMap");
    mDraftRootTokenId
        = Tensor({maxRuntimeBatchSize}, DeviceType::kGPU, nvinfer1::DataType::kINT32, "SpecDecode::rootToken");
    mDraftTokenIdsTable = Tensor({maxRuntimeBatchSize, effectiveDraftTopK * effectiveDraftTopK}, DeviceType::kGPU,
        nvinfer1::DataType::kINT32, "SpecDecode::idsTable");
    mDraftTokenScoresTable = Tensor({maxRuntimeBatchSize, effectiveDraftTopK * effectiveDraftTopK}, DeviceType::kGPU,
        nvinfer1::DataType::kFLOAT, "SpecDecode::scoresTable");
    mDraftTokenIntermediateScores = Tensor({maxRuntimeBatchSize, effectiveDraftTopK}, DeviceType::kGPU,
        nvinfer1::DataType::kFLOAT, "SpecDecode::intermediateScores");
    mDraftTokenIntermediateParents = Tensor({maxRuntimeBatchSize, effectiveDraftTopK}, DeviceType::kGPU,
        nvinfer1::DataType::kINT32, "SpecDecode::intermediateParents");
    mAcceptedTokenIds = Tensor({maxRuntimeBatchSize, effectiveMaxAcceptDepth}, DeviceType::kGPU,
        nvinfer1::DataType::kINT32, "SpecDecode::acceptedIds");
    mAcceptedTokenIndices = Tensor({maxRuntimeBatchSize, effectiveMaxAcceptDepth}, DeviceType::kGPU,
        nvinfer1::DataType::kINT32, "SpecDecode::acceptedIndices");
    mAcceptLength
        = Tensor({maxRuntimeBatchSize}, DeviceType::kGPU, nvinfer1::DataType::kINT32, "SpecDecode::acceptLength");
    mSampledIds = Tensor({static_cast<int64_t>(maxRuntimeBatchSize) * LookupDraftPolicy::kMaxWindow, 1},
        DeviceType::kGPU, nvinfer1::DataType::kINT32, "SpecDecode::sampledIds");
    mHostAcceptLengths
        = Tensor({maxRuntimeBatchSize}, DeviceType::kCPU, nvinfer1::DataType::kINT32, "SpecDecode::hostAcceptLengths");
    mHostAcceptedTokenIds = Tensor({maxRuntimeBatchSize, effectiveMaxAcceptDepth}, DeviceType::kCPU,
        nvinfer1::DataType::kINT32, "SpecDecode::hostAcceptedIds");

    if (mUseTree)
    {
        int32_t const verifySize = draftingConfig.verifySize;
        int32_t const draftVocabSize = mRuntime.deployment.draft->outputVocabSize;
        // Tree proposal rows: row 0 is the root placeholder (ignored by the builder),
        // rows 1..draftingStep hold the per-depth candidate logits.
        int32_t const proposalDepthSize = draftingConfig.draftingStep + 1;
        mStackedDraftLogits = Tensor({maxRuntimeBatchSize, proposalDepthSize, draftVocabSize}, DeviceType::kGPU,
            nvinfer1::DataType::kFLOAT, "SpecDecode::stackedDraftLogits");
        mTreeTokenIds = Tensor({maxRuntimeBatchSize, verifySize}, DeviceType::kGPU, nvinfer1::DataType::kINT32,
            "SpecDecode::treeTokenIds");
        mTreeNodeScores = Tensor({maxRuntimeBatchSize, verifySize}, DeviceType::kGPU, nvinfer1::DataType::kFLOAT,
            "SpecDecode::treeNodeScores");
        mValidCounts
            = Tensor({maxRuntimeBatchSize}, DeviceType::kGPU, nvinfer1::DataType::kINT32, "SpecDecode::validCounts");
        mVerifyTreeMask = Tensor({maxRuntimeBatchSize, verifySize, verifySize}, DeviceType::kGPU,
            nvinfer1::DataType::kINT8, "SpecDecode::verifyTreeMask");
        size_t const buildWorkspaceSize = kernel::getDDTreeBuildWorkspaceSize(
            maxRuntimeBatchSize, proposalDepthSize, verifySize, draftVocabSize, draftingConfig.draftingTopK);
        ELLM_CHECK(buildWorkspaceSize > 0, "MTPDecoder: invalid tree-build workspace size.");
        mTreeBuildWorkspace = Tensor({static_cast<int64_t>(buildWorkspaceSize)}, DeviceType::kGPU,
            nvinfer1::DataType::kUINT8, "SpecDecode::treeBuildWorkspace");
        CUDA_CHECK(
            cudaMemsetAsync(mStackedDraftLogits.rawPointer(), 0, mStackedDraftLogits.getMemoryCapacity(), stream));
        // Zero the root ids as well so the capture-time tree build (which runs on the
        // zero-initialized logits) is fully deterministic.
        CUDA_CHECK(cudaMemsetAsync(mDraftRootTokenId.rawPointer(), 0, mDraftRootTokenId.getMemoryCapacity(), stream));
    }

    if (mRuntime.deployment.draft->reducedVocabSize > 0)
    {
        // The sidecar is DIRECT (full = T[i]), while the EAGLE utility kernels consume
        // OFFSETS (full = i + T[i]); normalize it once at load.
        ELLM_CHECK(!mUseTree,
            "MTP tree drafting (draftingTopK > 1) does not support a reduced draft vocabulary; use "
            "--specDraftTopK 1 or re-export the draft without --draft-reduced-vocab-dir.");
        auto const draftVocabMapPath = engineDir / binding_names::kDraftVocabMapFileName;
        ELLM_CHECK(std::filesystem::exists(draftVocabMapPath),
            "Draft engine declares reduced_vocab_size > 0 but " + std::string(binding_names::kDraftVocabMapFileName)
                + " is missing from engine directory");
        std::vector<Tensor> vocabMapTensors;
        ELLM_CHECK(safetensors::loadSafetensors(draftVocabMapPath, vocabMapTensors, stream),
            "Failed to load " + std::string(binding_names::kDraftVocabMapFileName) + " from engine directory");
        check::check(vocabMapTensors.size() == 1,
            std::string(binding_names::kDraftVocabMapFileName) + " should contain exactly one tensor");
        // dataPointer<int32_t>() below is an unchecked reinterpret_cast: a
        // wrong-dtype sidecar (e.g. int64) of the right length would pass the
        // shape/range checks and silently corrupt the table, so refuse it here.
        check::check(
            vocabMapTensors[0].getDataType() == nvinfer1::DataType::kINT32, "draft vocab_map tensor should be INT32");
        check::check(vocabMapTensors[0].getShape().getNumDims() == 1, "draft vocab_map tensor should be 1D");
        int32_t const reducedVocabSize = static_cast<int32_t>(vocabMapTensors[0].getShape()[0]);
        check::check(reducedVocabSize == mRuntime.deployment.draft->outputVocabSize,
            "draft vocab_map tensor length should match the draft model reduced vocab size");

        int32_t const baseVocabSize = mRuntime.deployment.base.vocabSize;
        std::vector<int32_t> hostMap(static_cast<size_t>(reducedVocabSize));
        CUDA_CHECK(cudaMemcpyAsync(hostMap.data(), vocabMapTensors[0].dataPointer<int32_t>(),
            static_cast<size_t>(reducedVocabSize) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        decoder_utils::directVocabMapToOffsets(hostMap, baseVocabSize);
        CUDA_CHECK(cudaMemcpyAsync(mDraftVocabMappingTable.dataPointer<int32_t>(), hostMap.data(),
            static_cast<size_t>(reducedVocabSize) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        LOG_INFO(
            "MTPDecoder: reduced draft vocabulary active (%d of %d base tokens); "
            "loaded %s as an offset table",
            reducedVocabSize, baseVocabSize, binding_names::kDraftVocabMapFileName);
    }
    else
    {
        // MTP full-vocab: identity vocab mapping (zero-fill offsets)
        CUDA_CHECK(cudaMemsetAsync(
            mDraftVocabMappingTable.rawPointer(), 0, mDraftVocabMappingTable.getMemoryCapacity(), stream));
    }
}

DecodingKvHeadroom MTPDecoder::requiredKvHeadroom() const
{
    auto const& config = *mRuntime.deployment.specConfig;
    ELLM_CHECK(config.verifySize > 0 && config.draftingStep > 0, "MTP KV headroom must be positive");
    return {std::max(config.verifySize, mLookupMaxLength + 1), config.draftingStep};
}

int64_t MTPDecoder::getRequiredContextMemorySize() const noexcept
{
    return mDraftExecutor ? mDraftExecutor->getRequiredContextMemorySize() : 0;
}

void MTPDecoder::setContextMemory(Tensor& memory)
{
    if (mDraftExecutor)
    {
        mDraftExecutor->setContextMemory(memory);
    }
}

bool MTPDecoder::initializeForGeneration(DecodingInferenceContext& context)
{
    // Default MTP keeps its decode-round-0 draft prefill; only the Hybrid+MTP endpoint-reuse path runs the draft
    // prefill here (pre-publication), mirroring EagleDecoder::initializeForGeneration. The runtime folds the reused
    // checkpoint boundary into baseHiddenStates and prepends the boundary token before this call, so the standard
    // runDraftModelPrefill body is reused unchanged.
    if (!(context.hybridMtpEndpointReuse || context.draftPrefillPerPass) || context.speculativeDraftPrefillComplete)
    {
        return true;
    }
    if (!runDraftModelPrefill(context))
    {
        LOG_ERROR("Failed to run the Hybrid+MTP pre-publication draft prefill.");
        return false;
    }
    context.speculativeDraftPrefillComplete = true;
    return true;
}

bool MTPDecoder::decodeStep(DecodingInferenceContext& context)
{
    if (mUseTree && ::trt_edgellm::shouldUseNonGreedySampling(context.temperature, context.topK, context.topP))
    {
        LOG_ERROR(
            "MTPDecoder: tree drafting supports greedy decoding only; route the request through vanilla or use "
            "draftingTopK=1.");
        return false;
    }
    mRoundStart = std::chrono::steady_clock::now();
    mLookupRound = false;
    mRoundWindow = mServedVerifySize;
    mRoundMatch = 0;
    if (mLookupMaxLength > 0)
    {
        // A lookup round widens the verify window; every other round, and every error path, runs at the served size.
        mRuntime.deployment.specConfig->verifySize = mServedVerifySize;
        if (context.generationRound == 0)
        {
            mLookupIndexed = 0;
        }
    }
    struct VerifySizeGuard
    {
        MTPDecoder& self;

        ~VerifySizeGuard()
        {
            if (self.mLookupMaxLength > 0)
            {
                self.mRuntime.deployment.specConfig->verifySize = self.mServedVerifySize;
            }
        }
    } verifySizeGuard{*this};

    // Draft KV for a round's accepted tokens is written lazily, by the *next* round's accept-token pass, so the draft
    // cache trails the base cache by the last accepted span (see ContextCacheCommitPolicy::kPrefillStateOnly).
    if (context.generationRound == 0)
    {
        // Skip when the Hybrid+MTP endpoint-reuse path already ran the draft prefill in initializeForGeneration.
        if (!context.speculativeDraftPrefillComplete)
        {
            if (!runDraftModelPrefill(context))
            {
                LOG_ERROR("Failed to execute prefill step for draft model.");
                return false;
            }
            context.speculativeDraftPrefillComplete = true;
        }
    }
    else if (!runDraftModelAcceptToken(context))
    {
        LOG_ERROR("Failed to execute accept token step for draft model.");
        return false;
    }

    // The lookup replaces the drafter's proposal for this round when the policy expects it to pay.
    bool const lookupWindow = mLookupMaxLength > 0 && context.generationRound > 0 && prepareLookupWindow(context);
    if (!lookupWindow && !constructDraftProposal(context))
    {
        LOG_ERROR("Failed to construct draft proposal.");
        return false;
    }

    if (!runBaseModelVerification(context))
    {
        LOG_ERROR("Failed to verify draft proposal with base model.");
        return false;
    }
    return true;
}

bool MTPDecoder::runDraftModelPrefill(DecodingInferenceContext& context)
{
    mRuntime.base.pipelineIO.waitForStepHostStaging();
    assert(mDraftExecutor != nullptr);
    assert(mRuntime.deployment.specConfig.has_value());
    assert(mRuntime.deployment.draft.has_value());
    TIME_STAGE(metrics::StageNames::kSPEC_DECODE_DRAFT_PREFILL, context.stream);
    NVTX_SCOPED_RANGE(nvtx_draft_prefill,
        ("SPEC_DECODE_DRAFT_PREFILL[R" + std::to_string(context.generationRound) + ","
            + std::to_string(context.activeBatchSize) + "]")
            .c_str(),
        nvtx_colors::DARK_ORANGE);

    int32_t const activeBatchSize = context.activeBatchSize;
    int32_t const draftHiddenSize = mRuntime.deployment.specConfig->draftHiddenSize;
    int32_t const draftStateWidth = mRuntime.deployment.specConfig->draftHiddenStateWidth;
    int32_t const draftVocabSize = mRuntime.deployment.draft->outputVocabSize;
    int32_t const inputIdsLength
        = *std::max_element(context.effectivePrefillLengths.begin(), context.effectivePrefillLengths.end());

    check::check(mRuntime.base.pipelineIO.baseHiddenStates.getShape().getNumDims() == 2
            && mRuntime.base.pipelineIO.baseHiddenStates.getShape()[0] == activeBatchSize * inputIdsLength,
        "BaseHiddenStates token dimension shall match the physical prefill token count.");

    check::check(mRuntime.preprocess.idsInput.reshape({activeBatchSize, inputIdsLength}), "Tensor reshape failed");
    check::check(
        mRuntime.base.pipelineIO.draftHiddenStatesIn.reshape({activeBatchSize, inputIdsLength, draftStateWidth}),
        "Tensor reshape failed");
    check::check(
        mRuntime.base.pipelineIO.outputLogits.reshape({activeBatchSize, draftVocabSize}), "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.draftHiddenStatesOut.reshape({activeBatchSize, draftStateWidth}),
        "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.hostContextLengths.reshape({activeBatchSize}), "Tensor reshape failed");

    decoder_utils::zeroActiveRegion(mRuntime.base.pipelineIO.draftHiddenStatesIn, context.stream);

    check::check(
        mRuntime.sampling.hostPackedTokenIds.reshape({activeBatchSize, inputIdsLength}), "Tensor reshape failed");
    int32_t* hostPackedTokenIdsData = mRuntime.sampling.hostPackedTokenIds.dataPointer<int32_t>();
    std::fill_n(hostPackedTokenIdsData, activeBatchSize * inputIdsLength, 0);
    for (int32_t i = 0; i < activeBatchSize; ++i)
    {
        std::copy(
            context.tokenIds[i].begin() + 1, context.tokenIds[i].end(), hostPackedTokenIdsData + i * inputIdsLength);
    }
    CUDA_CHECK(cudaMemcpyAsync(mRuntime.preprocess.idsInput.rawPointer(), hostPackedTokenIdsData,
        activeBatchSize * inputIdsLength * sizeof(int32_t), cudaMemcpyHostToDevice, context.stream));
    mRuntime.base.pipelineIO.recordStepHostUploads(context.stream);

    check::check(mRuntime.base.pipelineIO.inputsEmbeds.reshape({activeBatchSize, inputIdsLength, draftHiddenSize}),
        "Tensor reshape failed");
    // Unified embedding lookup (text, or vision by inserting image embeddings at the image
    // placeholder positions). Reuses the shared EmbeddingPreprocessor, which generates the
    // multimodal indices on-device and shares this decoder's embedding table.
    mRuntime.preprocess.embeddingPreprocessor.embed(
        mRuntime.preprocess.idsInput, context.visualEmbeddings, std::nullopt, mRuntime.base.pipelineIO, context.stream);
    if (mRuntime.preprocess.gemma4Ple)
    {
        mRuntime.preprocess.gemma4Ple->embed(mRuntime.preprocess.idsInput, context.stream);
    }

    int32_t* ctxLenData = mRuntime.base.pipelineIO.hostContextLengths.dataPointer<int32_t>();
    for (int32_t i = 0; i < activeBatchSize; ++i)
    {
        ctxLenData[i] = context.effectivePrefillLengths[i];
    }
    CUDA_CHECK(cudaMemcpyAsync(mRuntime.base.pipelineIO.contextLengths.rawPointer(), ctxLenData,
        activeBatchSize * sizeof(int32_t), cudaMemcpyHostToDevice, context.stream));
    mRuntime.base.pipelineIO.recordStepHostUploads(context.stream);

    check::check(mRuntime.base.pipelineIO.selectTokenIndices.reshape({activeBatchSize, 1}), "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.hostSelectTokenIndices.reshape({activeBatchSize, 1}),
        "hostSelectTokenIndices reshape failed");
    int64_t* selectData = mRuntime.base.pipelineIO.hostSelectTokenIndices.dataPointer<int64_t>();
    for (int32_t i = 0; i < activeBatchSize; ++i)
    {
        selectData[i] = context.effectivePrefillLengths[i] - 1;
    }
    CUDA_CHECK(cudaMemcpyAsync(mRuntime.base.pipelineIO.selectTokenIndices.rawPointer(),
        mRuntime.base.pipelineIO.hostSelectTokenIndices.rawPointer(), activeBatchSize * sizeof(int64_t),
        cudaMemcpyHostToDevice, context.stream));
    mRuntime.base.pipelineIO.recordStepHostUploads(context.stream);

    ExecutionPhase const phase = decoder_utils::contextPrefillPhase(context.prefillStartLengths, activeBatchSize);
    auto const prefillDims = mRuntime.deployment.draft->prefillDims(activeBatchSize, inputIdsLength, phase);
    decoder_utils::prepareSpecPrefillRaggedBindings(
        mRuntime, *mRuntime.deployment.draft, 1, context, inputIdsLength, prefillDims, context.stream);
    int32_t const physicalTokens = activeBatchSize * inputIdsLength;
    check::check(
        mRuntime.base.pipelineIO.inputsEmbeds.reshape({physicalTokens, draftHiddenSize}), "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.baseHiddenStates.reshape(
                     {physicalTokens, mRuntime.deployment.specConfig->baseOutputHiddenDim}),
        "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.draftHiddenStatesIn.reshape({physicalTokens, draftStateWidth}),
        "Tensor reshape failed");
    check::check(
        mRuntime.base.pipelineIO.outputLogits.reshape({activeBatchSize, draftVocabSize}), "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.draftHiddenStatesOut.reshape({activeBatchSize, draftStateWidth}),
        "Tensor reshape failed");

    bool prefillSuccess = mDraftExecutor->prepare(kPrefillProfile, prefillDims, mDraftTensorMap, context.stream);
    if (prefillSuccess)
    {
        prefillSuccess = mDraftExecutor->execute(context.stream);
    }
    if (prefillSuccess)
    {
        mDraftCacheManager.commitSequenceLength(mRuntime.base.pipelineIO.contextLengths, context.stream);
    }
    return prefillSuccess;
}

bool MTPDecoder::constructDraftProposal(DecodingInferenceContext& context)
{
    assert(mDraftExecutor != nullptr);
    assert(mRuntime.deployment.specConfig.has_value());
    assert(mRuntime.deployment.draft.has_value());
    TIME_STAGE(metrics::StageNames::kSPEC_DECODE_DRAFT_PROPOSAL, context.stream);
    NVTX_SCOPED_RANGE(nvtx_construct_proposal,
        ("SPEC_DECODE_DRAFT_PROPOSAL[R" + std::to_string(context.generationRound) + ","
            + std::to_string(context.activeBatchSize) + "]")
            .c_str(),
        nvtx_colors::LIGHT_ORANGE);

    int32_t const activeBatchSize = context.activeBatchSize;
    int32_t const draftHiddenSize = mRuntime.deployment.specConfig->draftHiddenSize;
    int32_t const draftStateWidth = mRuntime.deployment.specConfig->draftHiddenStateWidth;
    int32_t const baseOutputHiddenDim = mRuntime.deployment.specConfig->baseOutputHiddenDim;
    int32_t const draftVocabSize = mRuntime.deployment.draft->outputVocabSize;
    // Tree mode drafts the chain with topK=1 mechanics; draftingTopK only sets the
    // tree-build candidate fanout consumed in buildTreeVerifyInputs.
    int32_t const draftTopK = mUseTree ? 1 : mRuntime.deployment.specConfig->draftingTopK;
    int32_t const draftFullTableLength = static_cast<int32_t>(mDraftTokenIdsFullTable.getShape()[1]);

    // Tree mode: stash the current frontier's full logits row per batch as the
    // depth-`depthRow` candidates for the tree builder. outputLogits holds one
    // contiguous [draftVocabSize] FLOAT row per batch entry at every call site.
    auto const copyLogitsRowToStack = [&](int32_t depthRow) {
        int32_t const proposalDepthSize = mRuntime.deployment.specConfig->draftingStep + 1;
        size_t const rowBytes = static_cast<size_t>(draftVocabSize) * sizeof(float);
        CUDA_CHECK(cudaMemcpy2DAsync(
            static_cast<char*>(mStackedDraftLogits.rawPointer()) + static_cast<size_t>(depthRow) * rowBytes,
            static_cast<size_t>(proposalDepthSize) * rowBytes, mRuntime.base.pipelineIO.outputLogits.rawPointer(),
            rowBytes, rowBytes, activeBatchSize, cudaMemcpyDeviceToDevice, context.stream));
    };

    check::check(mDraftTokenIdsFullTable.reshape({activeBatchSize, draftFullTableLength}), "Tensor reshape failed");
    check::check(mDraftTokenScoreFullTable.reshape({activeBatchSize, draftFullTableLength}), "Tensor reshape failed");
    check::check(
        mDraftTokenPredecessorFullTable.reshape({activeBatchSize, draftFullTableLength}), "Tensor reshape failed");
    check::check(mDraftRootTokenId.reshape({activeBatchSize}), "Tensor reshape failed");
    check::check(mDraftTokenIdsTable.reshape({activeBatchSize, draftTopK * draftTopK}), "Tensor reshape failed");
    check::check(mDraftTokenScoresTable.reshape({activeBatchSize, draftTopK * draftTopK}), "Tensor reshape failed");
    check::check(mDraftTokenIntermediateScores.reshape({activeBatchSize, draftTopK}), "Tensor reshape failed");
    check::check(mDraftTokenIntermediateParents.reshape({activeBatchSize, draftTopK}), "Tensor reshape failed");

    std::vector<int32_t> rootTokenIds(activeBatchSize);
    for (int32_t i = 0; i < activeBatchSize; ++i)
    {
        rootTokenIds[i] = context.tokenIds[i].back();
    }
    CUDA_CHECK(cudaMemcpyAsync(mDraftRootTokenId.rawPointer(), rootTokenIds.data(), activeBatchSize * sizeof(int32_t),
        cudaMemcpyHostToDevice, context.stream));

    if (mUseTree)
    {
        // Depth-1 candidates come "for free" from the logits that predicted the root's
        // successor (base prefill logits on round 0, draft accept-step logits afterwards).
        copyLogitsRowToStack(/*depthRow=*/1);
    }

    check::check(mRuntime.sampling.indices.reshape({activeBatchSize, draftTopK}), "Tensor reshape failed");
    check::check(mRuntime.sampling.scores.reshape({activeBatchSize, draftTopK}), "Tensor reshape failed");
    selectAllTopK(mRuntime.base.pipelineIO.outputLogits, std::ref(mRuntime.sampling.scores), mRuntime.sampling.indices,
        draftTopK, mRuntime.sampling.workspace, context.stream);

    kernel::initializeDraftTreeTables(mRuntime.sampling.indices, mRuntime.sampling.scores, mDraftRootTokenId,
        mDraftVocabMappingTable, mDraftTokenIdsFullTable, mDraftTokenScoreFullTable, mDraftTokenPredecessorFullTable,
        draftTopK, context.stream);

    int32_t const paddedDraftProposalSize = mRuntime.deployment.specConfig->draftingStep * draftTopK;
    check::check(
        mRuntime.preprocess.idsInput.reshape({activeBatchSize, paddedDraftProposalSize}), "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.baseHiddenStates.reshape(
                     {activeBatchSize, paddedDraftProposalSize, baseOutputHiddenDim}),
        "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.draftHiddenStatesIn.reshape(
                     {activeBatchSize, paddedDraftProposalSize, draftStateWidth}),
        "Tensor reshape failed");

    // Must stay below the reshapes: only the bound region is cleared.
    decoder_utils::zeroActiveRegion(mRuntime.base.pipelineIO.baseHiddenStates, context.stream);
    decoder_utils::zeroActiveRegion(mRuntime.base.pipelineIO.draftHiddenStatesIn, context.stream);

    check::check(mDraftProposalSize.reshape({activeBatchSize}), "Tensor reshape failed");
    check::check(mDraftAttentionMask.reshape({activeBatchSize, paddedDraftProposalSize, paddedDraftProposalSize}),
        "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape({activeBatchSize, paddedDraftProposalSize,
                     static_cast<int64_t>(divUp(paddedDraftProposalSize, 32))}),
        "Tensor reshape failed");

    kernel::assembleInitialDraftTreeInput(mDraftTokenIdsFullTable, mRuntime.base.pipelineIO.draftHiddenStatesOut,
        mRuntime.preprocess.idsInput, mRuntime.base.pipelineIO.draftHiddenStatesIn, mDraftProposalSize,
        mDraftAttentionMask, draftTopK, context.stream);

    check::check(mRuntime.base.pipelineIO.outputLogits.reshape({activeBatchSize, draftTopK, draftVocabSize}),
        "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.draftHiddenStatesOut.reshape({activeBatchSize, draftTopK, draftStateWidth}),
        "Tensor reshape failed");

    for (int32_t round = 0; round < mRuntime.deployment.specConfig->draftingStep - 1; round++)
    {
        if (round == 0)
        {
            kernel::assembleInitialIntermediateData(mRuntime.sampling.scores, mDraftTokenIntermediateParents,
                mDraftTokenIntermediateScores, draftTopK, context.stream);
        }
        else
        {
            check::check(mRuntime.sampling.indices.reshape({activeBatchSize, draftTopK}), "Tensor reshape failed");
            check::check(mRuntime.sampling.scores.reshape({activeBatchSize, draftTopK}), "Tensor reshape failed");
            selectAllTopK(mDraftTokenScoresTable, std::ref(mRuntime.sampling.scores), mRuntime.sampling.indices,
                draftTopK, mRuntime.sampling.workspace, context.stream);
            check::check(mRuntime.base.pipelineIO.draftHiddenStatesIn.reshape(
                             {activeBatchSize, paddedDraftProposalSize, draftStateWidth}),
                "Tensor reshape failed");
            kernel::assembleDraftTreeInput(mDraftTokenIdsTable, mRuntime.base.pipelineIO.draftHiddenStatesOut,
                mRuntime.sampling.indices, mRuntime.preprocess.idsInput, mRuntime.base.pipelineIO.draftHiddenStatesIn,
                mDraftProposalSize, mDraftAttentionMask, draftTopK, round, context.stream);
            kernel::assembleIntermediateData(mRuntime.sampling.scores, mRuntime.sampling.indices,
                mDraftTokenIntermediateScores, mDraftTokenIntermediateParents, draftTopK, round, context.stream);
        }

        check::check(mRuntime.base.pipelineIO.outputLogits.reshape({activeBatchSize, draftTopK, draftVocabSize}),
            "Tensor reshape failed");
        check::check(
            mRuntime.base.pipelineIO.draftHiddenStatesOut.reshape({activeBatchSize, draftTopK, draftStateWidth}),
            "Tensor reshape failed");
        check::check(
            mRuntime.base.pipelineIO.inputsEmbeds.reshape({activeBatchSize, paddedDraftProposalSize, draftHiddenSize}),
            "Tensor reshape failed");
        kernel::embeddingLookup(mRuntime.preprocess.idsInput, mRuntime.preprocess.embedding.table,
            mRuntime.preprocess.embedding.scalesAsOptional(), mRuntime.base.pipelineIO.inputsEmbeds, context.stream);

        {
            Tensor const& draftKVCacheLengths = mDraftCacheManager.getKVCacheLengths();
            check::check(mRuntime.base.pipelineIO.selectTokenIndices.reshape({activeBatchSize, draftTopK}),
                "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.contextLengths.reshape({activeBatchSize}), "Tensor reshape failed");
            check::check(
                mRuntime.base.pipelineIO.specDecodePositionIds.reshape({activeBatchSize, paddedDraftProposalSize}),
                "Tensor reshape failed");
            kernel::prepareEagleDraftProposalInputs(mDraftAttentionMask, mDraftProposalSize, draftKVCacheLengths,
                mRuntime.base.pipelineIO.packedAttentionMask, mRuntime.base.pipelineIO.specDecodePositionIds,
                mRuntime.base.pipelineIO.selectTokenIndices, mRuntime.base.pipelineIO.contextLengths, context.stream);
            decoder_utils::prepareSpecRaggedBindings(mRuntime, *mRuntime.deployment.draft, 1,
                mRuntime.base.pipelineIO.specDecodePositionIds, draftKVCacheLengths, &mDraftProposalSize,
                mRuntime.base.pipelineIO.selectTokenIndices, activeBatchSize * draftTopK, &context.residentRefs,
                activeBatchSize, paddedDraftProposalSize,
                mRuntime.deployment.draft->proposalDims(activeBatchSize, paddedDraftProposalSize, draftTopK),
                context.stream);
        }

        int32_t const proposalTokens = activeBatchSize * paddedDraftProposalSize;
        check::check(
            mRuntime.base.pipelineIO.inputsEmbeds.reshape({proposalTokens, draftHiddenSize}), "Tensor reshape failed");
        check::check(mRuntime.base.pipelineIO.baseHiddenStates.reshape({proposalTokens, baseOutputHiddenDim}),
            "Tensor reshape failed");
        check::check(mRuntime.base.pipelineIO.draftHiddenStatesIn.reshape({proposalTokens, draftStateWidth}),
            "Tensor reshape failed");
        check::check(mRuntime.base.pipelineIO.outputLogits.reshape({activeBatchSize * draftTopK, draftVocabSize}),
            "Tensor reshape failed");
        check::check(
            mRuntime.base.pipelineIO.draftHiddenStatesOut.reshape({activeBatchSize * draftTopK, draftStateWidth}),
            "Tensor reshape failed");
        check::check(mRuntime.base.pipelineIO.specDecodePositionIds.reshape({proposalTokens}), "Tensor reshape failed");
        check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape(
                         {proposalTokens, static_cast<int64_t>(divUp(paddedDraftProposalSize, 32))}),
            "Tensor reshape failed");

        auto const proposalDims
            = mRuntime.deployment.draft->proposalDims(activeBatchSize, paddedDraftProposalSize, draftTopK);
        check::check(mDraftExecutor->prepare(kDecodeProfile, proposalDims, mDraftTensorMap, context.stream),
            "Failed to prepare draft model for draft proposal step.");
        check::check(mDraftExecutor->execute(context.stream), "Failed to execute draft model for draft proposal step.");

        check::check(mRuntime.base.pipelineIO.outputLogits.reshape({activeBatchSize * draftTopK, draftVocabSize}),
            "Tensor reshape failed");
        if (mUseTree)
        {
            // This round's chain-frontier logits are the depth-(round+2) candidates.
            copyLogitsRowToStack(/*depthRow=*/round + 2);
        }
        check::check(
            mRuntime.base.pipelineIO.draftHiddenStatesOut.reshape({activeBatchSize * draftTopK, draftStateWidth}),
            "Tensor reshape failed");
        check::check(
            mRuntime.sampling.indices.reshape({activeBatchSize * draftTopK, draftTopK}), "Tensor reshape failed");
        check::check(
            mRuntime.sampling.scores.reshape({activeBatchSize * draftTopK, draftTopK}), "Tensor reshape failed");
        selectAllTopK(mRuntime.base.pipelineIO.outputLogits, std::ref(mRuntime.sampling.scores),
            mRuntime.sampling.indices, draftTopK, mRuntime.sampling.workspace, context.stream);

        check::check(
            mRuntime.sampling.indices.reshape({activeBatchSize, draftTopK * draftTopK}), "Tensor reshape failed");
        check::check(
            mRuntime.sampling.scores.reshape({activeBatchSize, draftTopK * draftTopK}), "Tensor reshape failed");
        kernel::computeCuScoresAndTranslateToken(mRuntime.sampling.indices, mRuntime.sampling.scores,
            mDraftTokenIntermediateScores, mDraftVocabMappingTable, mDraftTokenIdsTable, mDraftTokenScoresTable,
            draftTopK, context.stream);
        kernel::updateDraftTreeFullTables(mDraftTokenIdsTable, mDraftTokenScoresTable, mDraftTokenIntermediateParents,
            mDraftTokenIdsFullTable, mDraftTokenScoreFullTable, mDraftTokenPredecessorFullTable, draftTopK, round,
            context.stream);
    }

    if (mUseTree)
    {
        // Tree mode: the tree builder consumes the stacked per-depth logits and
        // emits all base-verify inputs directly; the EAGLE full-table selection below
        // is chain-only.
        if (!buildTreeVerifyInputs(activeBatchSize, context.stream))
        {
            return false;
        }
        if (context.hasGuidedDecoding)
        {
            // Outside buildTreeVerifyInputs on purpose: graph capture calls that function with
            // an unpopulated tree, and copying it would leave the host buffer holding garbage
            // for the first real step.
            mRuntime.guidedDecoder.captureDraftTree(mTreeTokenIds, mRuntime.base.pipelineIO.specTreeParentIds,
                std::ref(mValidCounts), activeBatchSize, mRuntime.deployment.specConfig->verifySize, context.stream);
        }
        return true;
    }

    check::check(mRuntime.sampling.indices.reshape({activeBatchSize, mRuntime.deployment.specConfig->verifySize}),
        "Tensor reshape failed");
    selectAllTopK(mDraftTokenScoreFullTable, std::nullopt, mRuntime.sampling.indices,
        mRuntime.deployment.specConfig->verifySize, mRuntime.sampling.workspace, context.stream);

    check::check(mRuntime.preprocess.idsInput.reshape({activeBatchSize, mRuntime.deployment.specConfig->verifySize}),
        "Tensor reshape failed");
    check::check(mDraftAttentionMask.reshape({activeBatchSize, mRuntime.deployment.specConfig->verifySize,
                     mRuntime.deployment.specConfig->verifySize}),
        "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape(
                     {activeBatchSize, mRuntime.deployment.specConfig->verifySize,
                         static_cast<int64_t>(divUp(mRuntime.deployment.specConfig->verifySize, 32))}),
        "Tensor reshape failed");
    kernel::constructVerificationDraftTree(mDraftTokenIdsFullTable, mDraftTokenPredecessorFullTable,
        mRuntime.sampling.indices, mRuntime.preprocess.idsInput, mDraftAttentionMask, std::nullopt, context.stream);

    if (context.hasGuidedDecoding)
    {
        // Copy the chain out while the stream still holds only drafting work, so the mask fill
        // can wait on just this copy instead of on the verify forward enqueued after it.
        mRuntime.guidedDecoder.captureDraftChains(
            mRuntime.preprocess.idsInput, activeBatchSize, mRuntime.deployment.specConfig->verifySize, context.stream);
    }

    return true;
}

bool MTPDecoder::buildTreeVerifyInputs(int32_t activeBatchSize, cudaStream_t stream)
{
    NVTX_SCOPED_RANGE(nvtx_mtp_tree_build, "MTPDecoder::buildTreeVerifyInputs", nvtx_colors::LIGHT_ORANGE);

    int32_t const verifySize = mRuntime.deployment.specConfig->verifySize;
    int32_t const proposalDepthSize = mRuntime.deployment.specConfig->draftingStep + 1;
    int32_t const draftVocabSize = mRuntime.deployment.draft->outputVocabSize;

    check::check(
        mStackedDraftLogits.reshape({activeBatchSize, proposalDepthSize, draftVocabSize}), "Tensor reshape failed");
    // Also reshape here (not only in constructDraftProposal): graph capture calls this
    // directly, and ddtreeBuild requires rootTokenIds to be [batch].
    check::check(mDraftRootTokenId.reshape({activeBatchSize}), "Tensor reshape failed");
    check::check(mTreeTokenIds.reshape({activeBatchSize, verifySize}), "Tensor reshape failed");
    check::check(mTreeNodeScores.reshape({activeBatchSize, verifySize}), "Tensor reshape failed");
    check::check(mValidCounts.reshape({activeBatchSize}), "Tensor reshape failed");
    check::check(
        mRuntime.base.pipelineIO.specTreeParentIds.reshape({activeBatchSize, verifySize}), "Tensor reshape failed");
    check::check(
        mRuntime.base.pipelineIO.specTreeDepths.reshape({activeBatchSize, verifySize}), "Tensor reshape failed");
    check::check(mRuntime.preprocess.idsInput.reshape({activeBatchSize, verifySize}), "Tensor reshape failed");
    check::check(
        mRuntime.base.pipelineIO.specDecodePositionIds.reshape({activeBatchSize, verifySize}), "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape(
                     {activeBatchSize, verifySize, static_cast<int64_t>(divUp(verifySize, 32))}),
        "Tensor reshape failed");
    check::check(mVerifyTreeMask.reshape({activeBatchSize, verifySize, verifySize}), "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.contextLengths.reshape({activeBatchSize}), "Tensor reshape failed");
    check::check(
        mRuntime.base.pipelineIO.selectTokenIndices.reshape({activeBatchSize, verifySize}), "Tensor reshape failed");

    // Reduced-vocabulary MTP is chain-only. ddtreeBuild expects a DIRECT map
    // (full = T[i]), while mDraftVocabMappingTable holds OFFSETS (full = i + T[i]).
    Tensor const& baseKVCacheLengths = mRuntime.base.cacheManager.getKVCacheLengths();
    kernel::DDTreeBuildParams const buildParams{{mStackedDraftLogits, mDraftRootTokenId, baseKVCacheLengths, nullptr},
        {mTreeTokenIds, mRuntime.base.pipelineIO.specTreeDepths, mRuntime.base.pipelineIO.specTreeParentIds,
            mTreeNodeScores, mValidCounts, mRuntime.preprocess.idsInput, mRuntime.base.pipelineIO.specDecodePositionIds,
            mRuntime.base.pipelineIO.packedAttentionMask, mVerifyTreeMask, mRuntime.base.pipelineIO.contextLengths,
            mRuntime.base.pipelineIO.selectTokenIndices},
        mRuntime.deployment.specConfig->draftingTopK, mTreeBuildWorkspace.rawPointer(),
        static_cast<size_t>(mTreeBuildWorkspace.getMemoryCapacity()), stream};
    kernel::ddtreeBuild(buildParams);

    return true;
}

bool MTPDecoder::runBaseModelVerification(DecodingInferenceContext& context)
{
    assert(mDraftExecutor != nullptr);
    assert(mRuntime.deployment.specConfig.has_value());
    TIME_STAGE(metrics::StageNames::kSPEC_DECODE_BASE_VERIFICATION, context.stream);
    NVTX_SCOPED_RANGE(nvtx_verify,
        ("SPEC_DECODE_VERIFY[R" + std::to_string(context.generationRound) + ","
            + std::to_string(context.activeBatchSize) + "]")
            .c_str(),
        nvtx_colors::MAGENTA);

    int32_t const activeBatchSize = context.activeBatchSize;
    int32_t const baseOutputHiddenDim = mRuntime.deployment.specConfig->baseOutputHiddenDim;

    Tensor const& verifyTreeMask = mUseTree ? mVerifyTreeMask : mDraftAttentionMask;
    check::check(mRuntime.preprocess.idsInput.getShape()[0] == activeBatchSize
            && mRuntime.preprocess.idsInput.getShape()[1] == mRuntime.deployment.specConfig->verifySize,
        "IdsInput shall have shape [batch_size, verify_size]");
    check::check(verifyTreeMask.getShape()[0] == activeBatchSize
            && verifyTreeMask.getShape()[1] == mRuntime.deployment.specConfig->verifySize
            && verifyTreeMask.getShape()[2] == mRuntime.deployment.specConfig->verifySize,
        "Verify tree mask shall have shape [batch_size, verify_size, verify_size]");

    check::check(mRuntime.base.pipelineIO.inputsEmbeds.reshape({activeBatchSize,
                     mRuntime.deployment.specConfig->verifySize, mRuntime.deployment.base.hiddenSize}),
        "Tensor reshape failed");
    kernel::embeddingLookup(mRuntime.preprocess.idsInput, mRuntime.preprocess.embedding.table,
        mRuntime.preprocess.embedding.scalesAsOptional(), mRuntime.base.pipelineIO.inputsEmbeds, context.stream);
    if (mRuntime.preprocess.gemma4Ple)
    {
        mRuntime.preprocess.gemma4Ple->embed(mRuntime.preprocess.idsInput, context.stream);
    }
    if (mRuntime.preprocess.qwen4Ngram)
    {
        // Qwen4 n-gram rows of the verify tokens: per sequence the accepted token followed by its chain of drafts. A
        // tree's n-gram context would be its ancestors, not the linear predecessors: chain mode only.
        ELLM_CHECK(!mUseTree, "Qwen4 MTP supports chain drafting only (the n-gram embedding needs linear predecessors)");
        int32_t const verifySize = mRuntime.deployment.specConfig->verifySize;
        std::vector<int32_t> hostIds(static_cast<size_t>(activeBatchSize) * verifySize);
        CUDA_CHECK(cudaMemcpyAsync(hostIds.data(), mRuntime.preprocess.idsInput.rawPointer(),
            hostIds.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, context.stream));
        CUDA_CHECK(cudaStreamSynchronize(context.stream));
        // previousTokens() needs the absolute position of each sequence's last live token (the accepted token that
        // opens the verify run): full prompt length + generated count - 1.
        RaggedExecutionBatch anchor;
        std::vector<int32_t> starts(activeBatchSize), lengths(activeBatchSize, verifySize);
        for (int32_t k = 0; k < activeBatchSize; ++k)
        {
            starts[k] = k * verifySize;
            anchor.queryLengths.push_back(1);
            anchor.pastLengths.push_back(static_cast<int32_t>(context.rawBatchedInputIds[k].size())
                + context.currentGenerateLengths[k] - 1);
        }
        mRuntime.preprocess.qwen4Ngram->embedRuns(hostIds.data(), starts, lengths,
            Qwen4NgramPreprocessor::previousTokens(context.rawBatchedInputIds, context.tokenIds, anchor),
            static_cast<int64_t>(activeBatchSize) * verifySize, context.stream);
    }

    int32_t const selectTokenSize = activeBatchSize * mRuntime.deployment.specConfig->verifySize;
    check::check(
        mRuntime.base.pipelineIO.outputLogits.reshape({selectTokenSize, mRuntime.deployment.base.outputVocabSize}),
        "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.baseHiddenStates.reshape({selectTokenSize, baseOutputHiddenDim}),
        "Tensor reshape failed");

    // Tree mode: ddtreeBuild already emitted the packed mask, position ids, select
    // indices, and context lengths in buildTreeVerifyInputs.
    if (!mUseTree)
    {
        int32_t const verifySize = mRuntime.deployment.specConfig->verifySize;
        Tensor const& baseKVCacheLengths = mRuntime.base.cacheManager.getKVCacheLengths();
        check::check(mRuntime.base.pipelineIO.selectTokenIndices.reshape({activeBatchSize, verifySize}),
            "Tensor reshape failed");
        check::check(mRuntime.base.pipelineIO.contextLengths.reshape({activeBatchSize}), "Tensor reshape failed");
        check::check(mRuntime.base.pipelineIO.specDecodePositionIds.reshape({activeBatchSize, verifySize}),
            "Tensor reshape failed");
        kernel::prepareEagleBaseTreeDecodingInputs(mDraftAttentionMask, baseKVCacheLengths,
            mRuntime.base.pipelineIO.packedAttentionMask, mRuntime.base.pipelineIO.specDecodePositionIds,
            mRuntime.base.pipelineIO.selectTokenIndices, mRuntime.base.pipelineIO.contextLengths, context.stream);
    }
    int32_t const verifySize = mRuntime.deployment.specConfig->verifySize;
    Tensor const* validCounts = mUseTree ? &mValidCounts : nullptr;
    decoder_utils::prepareSpecRaggedBindings(mRuntime, mRuntime.deployment.base, 0,
        mRuntime.base.pipelineIO.specDecodePositionIds, mRuntime.base.cacheManager.getKVCacheLengths(), validCounts,
        mRuntime.base.pipelineIO.selectTokenIndices, activeBatchSize * verifySize, &context.residentRefs,
        activeBatchSize, verifySize, mRuntime.deployment.base.specVerifyDims(activeBatchSize, verifySize),
        context.stream);
    check::check(mRuntime.base.pipelineIO.inputsEmbeds.reshape(
                     {activeBatchSize * verifySize, mRuntime.deployment.base.hiddenSize}),
        "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.specDecodePositionIds.reshape({activeBatchSize * verifySize}),
        "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape(
                     {activeBatchSize * verifySize, static_cast<int64_t>(divUp(verifySize, 32))}),
        "Tensor reshape failed");
    if (mUseTree)
    {
        check::check(mRuntime.base.pipelineIO.specTreeParentIds.reshape({activeBatchSize * verifySize}),
            "Tensor reshape failed");
        check::check(
            mRuntime.base.pipelineIO.specTreeDepths.reshape({activeBatchSize * verifySize}), "Tensor reshape failed");
    }

    if (mRuntime.preprocess.deepstack)
    {
        mRuntime.preprocess.deepstack->useZeroTarget(mRuntime.base.tensorMap);
    }

    // MTP: inline prepareBaseVerificationState
    mRuntime.base.cacheManager.getMambaCacheManager().reshapeIntermediateStates(
        context.activeBatchSize, mRuntime.deployment.specConfig->verifySize);

    auto const verifyDims
        = mRuntime.deployment.base.specVerifyDims(activeBatchSize, mRuntime.deployment.specConfig->verifySize);
    bool verifySuccess
        = mRuntime.base.executor.prepare(kDecodeProfile, verifyDims, mRuntime.base.tensorMap, context.stream);
    if (verifySuccess)
    {
        verifySuccess = mRuntime.base.executor.execute(context.stream);
    }
    if (!verifySuccess)
    {
        LOG_ERROR("Failed to execute base verification step for base model.");
        return false;
    }

    // GCOVR_EXCL_START
    if (context.hasLogitBias)
    {
        applyLogitBiasRepeatedRows(mRuntime.logitBias, mRuntime.base.pipelineIO.outputLogits, context,
            mRuntime.deployment.specConfig->verifySize, context.stream);
    }
    // GCOVR_EXCL_STOP

    if (context.hasGuidedDecoding)
    {
        // After the logit bias, as in vanilla decode: the grammar is a hard constraint and has to
        // land last. eagleAccept below takes the base's top-1 per row, so masking here is what
        // makes every accepted token grammar-legal.
        applyGuidedDecodingMaskForDraftTree(mRuntime.guidedDecoder, context, mRuntime.base.pipelineIO.outputLogits,
            activeBatchSize, mRuntime.deployment.specConfig->verifySize, context.stream);
    }

    // A tree with fewer verify nodes than the full chain depth caps the acceptable
    // path length at verifySize.
    int32_t const chainAcceptDepth
        = mLookupRound ? mRuntime.deployment.specConfig->verifySize : mRuntime.deployment.specConfig->draftingStep + 1;
    int32_t const maxAcceptDepth
        = mUseTree ? std::min(chainAcceptDepth, mRuntime.deployment.specConfig->verifySize) : chainAcceptDepth;
    check::check(mAcceptedTokenIds.reshape({activeBatchSize, maxAcceptDepth}), "Tensor reshape failed");
    check::check(mAcceptedTokenIndices.reshape({activeBatchSize, maxAcceptDepth}), "Tensor reshape failed");
    check::check(mAcceptLength.reshape({activeBatchSize}), "Tensor reshape failed");

    OptionalInputTensor vocabMappingTable = (mRuntime.deployment.base.reducedVocabSize > 0)
        ? std::optional{std::ref(mRuntime.sampling.baseVocabMappingTable)}
        : std::nullopt;
    Tensor const& acceptTokenIds = mUseTree ? mTreeTokenIds : mRuntime.preprocess.idsInput;
    if (!mUseTree && context.reasoningBudget.enabled() && activeBatchSize == 1)
    {
        // Reasoning budget inside a window: row r of the window predicts the (r+1)-th next token. Counting ends after
        // `remaining` more tokens, so row `remaining` has to emit the forced token (drafts after it are rejected, and
        // a forcing that is already running is continued one token per round).
        auto& budget = context.reasoningBudget;
        decoder_utils::syncReasoningBudget(context);
        int32_t const window = mRuntime.deployment.specConfig->verifySize;
        if (auto const forced = budget.forcedToken())
        {
            forceTokenInRow(mRuntime.base.pipelineIO.outputLogits, 0, *forced, context.stream);
        }
        else if (budget.state() == ReasoningBudget::State::kCounting && budget.remaining() < window)
        {
            int32_t const rowToForce = budget.remaining();
            std::vector<int32_t> ids(static_cast<size_t>(window));
            CUDA_CHECK(cudaMemcpyAsync(ids.data(), mRuntime.preprocess.idsInput.rawPointer(),
                ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, context.stream));
            CUDA_CHECK(cudaStreamSynchronize(context.stream));
            bool naturalEnd = false;
            for (int32_t i = 1; i <= rowToForce; ++i)
            {
                naturalEnd = naturalEnd || budget.isEndToken(ids[static_cast<size_t>(i)]);
            }
            // The block may already end inside the drafted prefix, and the character before the forced token has to
            // be complete: in both cases the budget machine decides in a later round.
            if (!naturalEnd && budget.tokenEndsUtf8(ids[static_cast<size_t>(rowToForce)]))
            {
                forceTokenInRow(mRuntime.base.pipelineIO.outputLogits, rowToForce, budget.firstForced(), context.stream);
            }
        }
    }
    bool const presence = !mUseTree && context.presencePenalty != 0.0f && activeBatchSize == 1;
    if (presence)
    {
        if (context.presenceFlagsPending)
        {
            CUDA_CHECK(cudaMemsetAsync(mRuntime.sampling.presenceSeen.rawPointer(), 0,
                mRuntime.sampling.presenceSeen.getMemoryCapacity(), context.stream));
            context.presenceFlagsPending = false;
        }
        applyWindowPresencePenalty(mRuntime.base.pipelineIO.outputLogits, mRuntime.preprocess.idsInput,
            mRuntime.sampling.presenceSeen, context.presencePenalty, context.stream);
    }
    if (!mUseTree && ::trt_edgellm::shouldUseNonGreedySampling(context.temperature, context.topK, context.topP))
    {
        // Sampling with a chain draft (one proposed token per position, so the draft distribution is a point mass):
        // sample the base's token for every verify row, then let the greedy accept kernel compare. A draft token is
        // accepted exactly when the sample equals it, and the first mismatch commits the sample: the output
        // distribution is the base model's. The chain is cut at the first mismatch, so rows after it are unused.
        int32_t const rows = activeBatchSize * mRuntime.deployment.specConfig->verifySize;
        auto const vocab = mRuntime.base.pipelineIO.outputLogits.getShape()[1];
        check::check(mSampledIds.reshape({rows, 1}), "Tensor reshape failed");
        SamplingParams params(rows, static_cast<int32_t>(vocab), context.temperature, static_cast<int32_t>(context.topK),
            context.topP);
        topKtopPSamplingFromLogits(mRuntime.base.pipelineIO.outputLogits, mSampledIds, params,
            mRuntime.sampling.workspace, context.stream, kMtpSamplingSeed, mSamplingOffset++);
        forceRowTokens(mRuntime.base.pipelineIO.outputLogits, mSampledIds, context.stream);
    }
    kernel::eagleAccept(mRuntime.base.pipelineIO.outputLogits, acceptTokenIds, verifyTreeMask, mAcceptedTokenIds,
        mAcceptedTokenIndices, mAcceptLength, vocabMappingTable, mRuntime.sampling.workspace.rawPointer(),
        mRuntime.sampling.workspace.getMemoryCapacity(), context.stream);

    auto& cacheMgrBase = mRuntime.base.cacheManager;
    Tensor const& kvCacheLengths = cacheMgrBase.getKVCacheLengths();
    auto& kvMgrBase = cacheMgrBase.getKVCacheManager();
    auto const kvHeadDimGroups = cacheMgrBase.getKVHeadDimGroups();
    auto const kvCacheType = kvMgrBase.getConfig().kvCacheType;

    check::check(mRuntime.base.pipelineIO.baseHiddenStates.reshape(
                     {activeBatchSize, mRuntime.deployment.specConfig->verifySize, baseOutputHiddenDim}),
        "Tensor reshape failed");

    auto const& basePageTable = *mRuntime.base.sharedResources.kvPageTables[0];
    int32_t const* basePageTablePtr = basePageTable.kernelView().dataPointer<int32_t>();
    int32_t const baseNumPages = kvMgrBase.numPages();
    int32_t const baseMaxPagesPerSeq = basePageTable.maxPagesPerSeq();

    decoder_utils::clampAcceptLengthsToRemainingGeneration(context, mAcceptLength, context.stream);
    if (presence)
    {
        markWindowSeen(mRuntime.sampling.presenceSeen, mRuntime.preprocess.idsInput, mAcceptLength, context.stream);
    }

    // Few-layer-validation teacher forcing (no-op unless EDGELLM_FORCE_TOKENS_FILE is set). Must
    // run before the KV-cache commit below: trimming the acceptance is what keeps a replaced
    // token's stale cache entry from being committed.
    std::vector<int32_t> ownTokens;
    decoder_utils::applyForcedAcceptance(context, mHostAcceptLengths, mHostAcceptedTokenIds, mAcceptLength,
        mAcceptedTokenIds, ownTokens, maxAcceptDepth, context.stream);

    static bool const sCheckChainCommit = std::getenv("EDGELLM_MTP_CHECK_CHAIN_COMMIT") != nullptr;
    if (sCheckChainCommit && !mUseTree)
    {
        checkChainAcceptIsInPlace(mAcceptedTokenIndices, mAcceptLength, activeBatchSize, maxAcceptDepth, context.stream);
    }
    bool const commitCopy
        = decoder_utils::baseKvCommitCopyNeeded(mUseTree, mRuntime.deployment.base.kvCacheVPacked);
    if (commitCopy)
    {
        for (auto const& group : kvHeadDimGroups)
        {
            kernel::eagleBaseCommitKVCache(mAcceptedTokenIndices, mAcceptLength, kvCacheLengths,
                mRuntime.base.pipelineIO.stateIndices, group.deviceLayerInfos, group.numLayers, group.headDim,
                group.maxKVHeads, activeBatchSize, mRuntime.deployment.base.recurrentPoolRows, maxAcceptDepth,
                kvCacheType, context.stream, basePageTablePtr, baseNumPages, baseMaxPagesPerSeq);
        }
    }
    kernel::eagleBaseAssembleHiddenState(
        mAcceptedTokenIndices, mAcceptLength, mRuntime.base.pipelineIO.baseHiddenStates, context.stream);
    mRuntime.base.cacheManager.commitSequenceLength(mAcceptLength, context.stream);

    // MTP: inline commitAcceptedBaseState
    auto& mambaMgr = mRuntime.base.cacheManager.getMambaCacheManager();
    if (mUseTree)
    {
        if (mambaMgr.hasIntermediateRecurrentStates() || mambaMgr.hasIntermediateConvStates())
        {
            int32_t const verifySize = mRuntime.deployment.specConfig->verifySize;
            if (mambaMgr.recurrentUsesReplay() || kernel::gdnTreeChunkVerifyEnabled(verifySize))
            {
                mambaMgr.replayCommitAcceptedTreeStates(
                    mAcceptedTokenIndices, mAcceptLength, mRuntime.base.pipelineIO.stateIndices, context.stream);
            }
            else
            {
                mambaMgr.scatterAcceptedTreeStates(
                    mAcceptedTokenIndices, mAcceptLength, mRuntime.base.pipelineIO.stateIndices, context.stream);
            }
        }
    }
    else
    {
        mambaMgr.scatterAcceptedLinearStates(mAcceptLength, mRuntime.base.pipelineIO.stateIndices, context.stream);
    }

    check::check(
        mRuntime.base.pipelineIO.baseHiddenStates.reshape({activeBatchSize, maxAcceptDepth, baseOutputHiddenDim}),
        "Tensor reshape failed");

    // Enqueue logprobs device work + D2H before appendAcceptedTokens so everything rides
    // that call's single round synchronization.
    if (context.numLogprobs > 0)
    {
        int32_t const verifyTreeSize = mRuntime.deployment.specConfig->verifySize;
        int32_t const vocabSize = mRuntime.deployment.base.outputVocabSize;
        int32_t const gatheredRows = activeBatchSize * maxAcceptDepth;
        check::check(mRuntime.logprobs.gatheredLogits.reshape({gatheredRows, vocabSize}), "Tensor reshape failed");
        gatherSpecVerifyAcceptedLogitRows(mRuntime.base.pipelineIO.outputLogits, mAcceptedTokenIndices,
            mRuntime.logprobs.gatheredLogits, activeBatchSize, verifyTreeSize, maxAcceptDepth, vocabSize,
            context.stream);
        decoder_utils::enqueueLogprobsD2H(
            mRuntime.logprobs.gatheredLogits, gatheredRows, mRuntime, context.numLogprobs, context.stream);
    }

    decoder_utils::appendAcceptedTokens(context, mHostAcceptLengths, mHostAcceptedTokenIds, mAcceptLength,
        mAcceptedTokenIds, maxAcceptDepth, mRuntime.tokenizer, context.stream,
        mRuntime.deployment.specConfig->verifySize - 1);

    if (context.hasGuidedDecoding)
    {
        // Uses the accept lengths appendAcceptedTokens just rewrote, so the grammar advances over
        // exactly the tokens that reached the output and stops where EOS or max length did.
        advanceGuidedDecodingForCommitted(mRuntime.guidedDecoder, context, mHostAcceptedTokenIds.dataPointer<int32_t>(),
            mHostAcceptLengths.dataPointer<int32_t>(), maxAcceptDepth, activeBatchSize);
    }

    // Few-layer-validation dump (no-op unless EDGELLM_DUMP_LOGITS_KVCACHE_* are set).
    decoder_utils::dumpSpecRound(context, mRuntime.base.cacheManager, *mRuntime.base.sharedResources.kvPageTables[0],
        mRuntime.base.sharedResources.getSwaKVPageTable(0), mRuntime.base.pipelineIO.outputLogits,
        mAcceptedTokenIndices, mHostAcceptLengths, ownTokens, mRuntime.deployment.specConfig->verifySize,
        maxAcceptDepth, context.stream);

    if (context.numLogprobs > 0)
    {
        decoder_utils::collectSpecLogprobsFromHost(mRuntime, context, activeBatchSize, maxAcceptDepth,
            mHostAcceptLengths.dataPointer<int32_t>(), context.numLogprobs);
    }

    observeLookupRound(context);
    return true;
}

void MTPDecoder::indexLookupTokens(DecodingInferenceContext& context)
{
    // Outputs of the running request (and, with EDGELLM_MTP_LOOKUP_PROMPT, the tail of its prompt) feed the cache.
    std::vector<int32_t> const& tokens = context.tokenIds[0];
    int32_t const generated = std::min<int32_t>(context.currentGenerateLengths[0], static_cast<int32_t>(tokens.size()));
    mLookupIndexed = std::min(mLookupIndexed, generated);
    if (mLookupIndexed == 0)
    {
        mLookupCache.beginSequence();
        if (mLookupPromptTokens > 0)
        {
            size_t const promptEnd = tokens.size() - generated;
            size_t const promptBegin
                = promptEnd > static_cast<size_t>(mLookupPromptTokens) ? promptEnd - mLookupPromptTokens : 0;
            for (size_t pos = promptBegin; pos < promptEnd; ++pos)
            {
                mLookupCache.append(tokens[pos]);
            }
        }
    }
    for (size_t pos = tokens.size() - generated + mLookupIndexed; pos < tokens.size(); ++pos)
    {
        mLookupCache.append(tokens[pos]);
    }
    mLookupIndexed = generated;
}

bool MTPDecoder::prepareLookupWindow(DecodingInferenceContext& context)
{
    if (context.activeBatchSize != 1 || context.hasGuidedDecoding || context.numLogprobs > 0)
    {
        return false;
    }
    indexLookupTokens(context);
    std::vector<int32_t> const& tokens = context.tokenIds[0];
    int32_t match = 0;
    std::vector<int32_t> proposal = mLookupCache.proposeWithMatch(
        tokens.data(), static_cast<int32_t>(tokens.size()), mLookupMaxLength, match);
    if (static_cast<int32_t>(proposal.size()) < mLookupMinLength)
    {
        return false;
    }
    auto const pick = mLookupPolicy->choose(mServedVerifySize, static_cast<int32_t>(proposal.size()), match);
    if (!pick.lookup)
    {
        return false;
    }
    int32_t const window = pick.window;
    proposal.resize(static_cast<size_t>(window - 1));

    // The window is a chain: [last committed token, proposal...], every row attends to itself and the rows before it.
    std::vector<int32_t> ids(static_cast<size_t>(window));
    ids[0] = tokens.back();
    std::copy(proposal.begin(), proposal.end(), ids.begin() + 1);
    std::vector<int8_t> mask(static_cast<size_t>(window) * window, 0);
    for (int32_t row = 0; row < window; ++row)
    {
        std::fill(mask.begin() + static_cast<size_t>(row) * window, mask.begin() + static_cast<size_t>(row) * window + row + 1, 1);
    }
    check::check(mRuntime.preprocess.idsInput.reshape({1, window}), "Tensor reshape failed");
    check::check(mDraftAttentionMask.reshape({1, window, window}), "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape({1, window, static_cast<int64_t>(divUp(window, 32))}),
        "Tensor reshape failed");
    CUDA_CHECK(cudaMemcpyAsync(mRuntime.preprocess.idsInput.rawPointer(), ids.data(), ids.size() * sizeof(int32_t),
        cudaMemcpyHostToDevice, context.stream));
    CUDA_CHECK(cudaMemcpyAsync(
        mDraftAttentionMask.rawPointer(), mask.data(), mask.size(), cudaMemcpyHostToDevice, context.stream));
    // pageable host memory: the copies above are staged before they return, so the vectors may go out of scope

    mRuntime.deployment.specConfig->verifySize = window;
    mLookupRound = true;
    mRoundWindow = window;
    mRoundMatch = match;
    return true;
}

void MTPDecoder::observeLookupRound(DecodingInferenceContext& context)
{
    if (mLookupMaxLength <= 0 || context.activeBatchSize != 1)
    {
        return;
    }
    int32_t const accepted = std::max(0, mHostAcceptLengths.dataPointer<int32_t>()[0] - 1);
    double const roundMs
        = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mRoundStart).count();
    mLookupPolicy->observe(mLookupRound, mRoundWindow, accepted, mRoundMatch, roundMs);
    mStatRounds += 1;
    mStatTokens += accepted + 1;
    if (mLookupRound)
    {
        mStatLookupRounds += 1;
        mStatLookupAccepted += accepted;
    }
    if (mStatRounds % 256 == 0)
    {
        LOG_INFO("MTP lookup: %lld rounds, %lld lookup windows (%.1f accepted per lookup window), %.2f tokens per round",
            static_cast<long long>(mStatRounds), static_cast<long long>(mStatLookupRounds),
            mStatLookupRounds > 0 ? static_cast<double>(mStatLookupAccepted) / mStatLookupRounds : 0.0,
            static_cast<double>(mStatTokens) / mStatRounds);
    }
}

bool MTPDecoder::runDraftModelAcceptToken(DecodingInferenceContext& context)
{
    assert(mDraftExecutor != nullptr);
    assert(mRuntime.deployment.specConfig.has_value());
    assert(mRuntime.deployment.draft.has_value());
    NVTX_SCOPED_RANGE(nvtx_draft_accept,
        ("SPEC_DECODE_DRAFT_ACCEPT[R" + std::to_string(context.generationRound) + ","
            + std::to_string(context.activeBatchSize) + "]")
            .c_str(),
        nvtx_colors::YELLOW);
    TIME_STAGE(metrics::StageNames::kSPEC_DECODE_DRAFT_ACCEPT, context.stream);

    int32_t const activeBatchSize = context.activeBatchSize;
    int32_t const draftHiddenSize = mRuntime.deployment.specConfig->draftHiddenSize;
    int32_t const draftStateWidth = mRuntime.deployment.specConfig->draftHiddenStateWidth;
    int32_t const draftVocabSize = mRuntime.deployment.draft->outputVocabSize;
    int64_t const inputIdsLength = mAcceptedTokenIds.getShape()[1];

    check::check(mRuntime.preprocess.idsInput.reshape({activeBatchSize, inputIdsLength}), "Tensor reshape failed");
    check::check(
        mRuntime.base.pipelineIO.draftHiddenStatesIn.reshape({activeBatchSize, inputIdsLength, draftStateWidth}),
        "Tensor reshape failed");
    check::check(
        mRuntime.base.pipelineIO.outputLogits.reshape({activeBatchSize, draftVocabSize}), "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.draftHiddenStatesOut.reshape({activeBatchSize, draftStateWidth}),
        "Tensor reshape failed");

    decoder_utils::zeroActiveRegion(mRuntime.base.pipelineIO.draftHiddenStatesIn, context.stream);

    for (int32_t i = 0; i < activeBatchSize; ++i)
    {
        CUDA_CHECK(
            cudaMemcpyAsync(static_cast<int32_t*>(mRuntime.preprocess.idsInput.rawPointer()) + i * inputIdsLength,
                static_cast<int32_t*>(mAcceptedTokenIds.rawPointer()) + i * mAcceptedTokenIds.getShape()[1],
                inputIdsLength * sizeof(int32_t), cudaMemcpyDeviceToDevice, context.stream));
    }

    check::check(mRuntime.base.pipelineIO.inputsEmbeds.reshape({activeBatchSize, inputIdsLength, draftHiddenSize}),
        "Tensor reshape failed");
    kernel::embeddingLookup(mRuntime.preprocess.idsInput, mRuntime.preprocess.embedding.table,
        mRuntime.preprocess.embedding.scalesAsOptional(), mRuntime.base.pipelineIO.inputsEmbeds, context.stream);
    if (mRuntime.preprocess.gemma4Ple)
    {
        mRuntime.preprocess.gemma4Ple->embed(mRuntime.preprocess.idsInput, context.stream);
    }

    {
        int32_t const acceptedTokenNum = static_cast<int32_t>(inputIdsLength);
        Tensor const& draftKVCacheLengths = mDraftCacheManager.getKVCacheLengths();
        check::check(
            mRuntime.base.pipelineIO.selectTokenIndices.reshape({activeBatchSize, 1}), "Tensor reshape failed");
        check::check(mRuntime.base.pipelineIO.contextLengths.reshape({activeBatchSize}), "Tensor reshape failed");
        check::check(mRuntime.base.pipelineIO.specDecodePositionIds.reshape({activeBatchSize, acceptedTokenNum}),
            "Tensor reshape failed");
        check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape(
                         {activeBatchSize, acceptedTokenNum, static_cast<int64_t>(divUp(acceptedTokenNum, 32))}),
            "Tensor reshape failed");
        kernel::prepareEagleAcceptDecodeTokenInputs(draftKVCacheLengths, mAcceptLength,
            mRuntime.base.pipelineIO.packedAttentionMask, mRuntime.base.pipelineIO.specDecodePositionIds,
            mRuntime.base.pipelineIO.selectTokenIndices, mRuntime.base.pipelineIO.contextLengths, context.stream);
        decoder_utils::prepareSpecRaggedBindings(mRuntime, *mRuntime.deployment.draft, 1,
            mRuntime.base.pipelineIO.specDecodePositionIds, draftKVCacheLengths, &mAcceptLength,
            mRuntime.base.pipelineIO.selectTokenIndices, activeBatchSize, &context.residentRefs, activeBatchSize,
            static_cast<int32_t>(inputIdsLength),
            mRuntime.deployment.draft->acceptDims(activeBatchSize, inputIdsLength), context.stream);
    }

    int32_t const physicalTokens = activeBatchSize * static_cast<int32_t>(inputIdsLength);
    check::check(
        mRuntime.base.pipelineIO.inputsEmbeds.reshape({physicalTokens, draftHiddenSize}), "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.baseHiddenStates.reshape(
                     {physicalTokens, mRuntime.deployment.specConfig->baseOutputHiddenDim}),
        "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.draftHiddenStatesIn.reshape({physicalTokens, draftStateWidth}),
        "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.specDecodePositionIds.reshape({physicalTokens}), "Tensor reshape failed");
    check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape(
                     {physicalTokens, static_cast<int64_t>(divUp(inputIdsLength, 32))}),
        "Tensor reshape failed");

    auto const acceptDims = mRuntime.deployment.draft->acceptDims(activeBatchSize, inputIdsLength);
    check::check(mDraftExecutor->prepare(kDecodeProfile, acceptDims, mDraftTensorMap, context.stream),
        "Failed to prepare draft model for accept token step.");
    check::check(mDraftExecutor->execute(context.stream), "Failed to execute draft model for accept token step.");
    mDraftCacheManager.commitSequenceLength(mAcceptLength, context.stream);

    return true;
}

bool MTPDecoder::captureCudaGraphs(cudaStream_t stream)
{
    bool draftProposalCaptureStatus{true};
    bool draftAcceptCaptureStatus{true};
    bool baseVerificationCaptureStatus{true};

    static constexpr int32_t kSimulateCacheLength{128};

    struct ScopeGuard
    {
        std::function<void()> cleanup;
        ~ScopeGuard() noexcept
        {
            if (cleanup)
            {
                cleanup();
            }
        }
    } stateGuard{[&]() noexcept {
        std::vector<int32_t> zeroCacheLens(mRuntime.maxRuntimeBatchSize, 0);
        Tensor zeroCacheLensTensor(
            zeroCacheLens.data(), {mRuntime.maxRuntimeBatchSize}, DeviceType::kCPU, nvinfer1::DataType::kINT32);
        mRuntime.base.cacheManager.resetForNewSequences(zeroCacheLensTensor, stream);
        mDraftCacheManager.resetForNewSequences(zeroCacheLensTensor, stream);
        if (!mRuntime.base.executor.prepare(
                kDecodeProfile, mRuntime.deployment.base.resetDims(), mRuntime.base.tensorMap, stream))
        {
            LOG_ERROR("failed to reset base executor context during graph-capture teardown");
        }
    }};

    // Tree mode drafts a chain (topK=1 shapes); draftingTopK is only the tree candidate fanout.
    int32_t const draftTopK = mUseTree ? 1 : mRuntime.deployment.specConfig->draftingTopK;
    int32_t const paddedDraftProposalSize = mRuntime.deployment.specConfig->draftingStep * draftTopK;
    int32_t const draftingStep = mRuntime.deployment.specConfig->draftingStep;
    int32_t const draftHiddenSize = mRuntime.deployment.specConfig->draftHiddenSize;
    int32_t const draftStateWidth = mRuntime.deployment.specConfig->draftHiddenStateWidth;
    int32_t const baseOutputHiddenDim = mRuntime.deployment.specConfig->baseOutputHiddenDim;
    int32_t const draftVocabSize = mRuntime.deployment.draft->outputVocabSize;

    for (int32_t batchSize = 1; batchSize <= mRuntime.maxRuntimeBatchSize; ++batchSize)
    {
        std::vector<int32_t> simCacheLens(batchSize, kSimulateCacheLength);
        Tensor simCacheLensTensor(simCacheLens.data(), {batchSize}, DeviceType::kCPU, nvinfer1::DataType::kINT32);
        mRuntime.base.cacheManager.resetForNewSequences(simCacheLensTensor, stream);
        mDraftCacheManager.resetForNewSequences(simCacheLensTensor, stream);
        std::vector<int32_t> simCtxLens(batchSize, kSimulateCacheLength + paddedDraftProposalSize);
        CUDA_CHECK(cudaMemcpyAsync(mRuntime.base.pipelineIO.contextLengths.rawPointer(), simCtxLens.data(),
            batchSize * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        {
            check::check(mRuntime.base.pipelineIO.baseHiddenStates.reshape(
                             {batchSize, paddedDraftProposalSize, baseOutputHiddenDim}),
                "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.draftHiddenStatesIn.reshape(
                             {batchSize, paddedDraftProposalSize, draftStateWidth}),
                "Tensor reshape failed");
            check::check(mDraftProposalSize.reshape({batchSize}), "Tensor reshape failed");
            check::check(mDraftAttentionMask.reshape({batchSize, paddedDraftProposalSize, paddedDraftProposalSize}),
                "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape({batchSize, paddedDraftProposalSize,
                             static_cast<int64_t>(divUp(paddedDraftProposalSize, 32))}),
                "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.outputLogits.reshape({batchSize, draftTopK, draftVocabSize}),
                "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.draftHiddenStatesOut.reshape({batchSize, draftTopK, draftStateWidth}),
                "Tensor reshape failed");
            check::check(
                mRuntime.base.pipelineIO.inputsEmbeds.reshape({batchSize, paddedDraftProposalSize, draftHiddenSize}),
                "Tensor reshape failed");

            Tensor const& draftKVCacheLengths = mDraftCacheManager.getKVCacheLengths();
            check::check(
                mRuntime.base.pipelineIO.selectTokenIndices.reshape({batchSize, draftTopK}), "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.specDecodePositionIds.reshape({batchSize, paddedDraftProposalSize}),
                "Tensor reshape failed");
            kernel::prepareEagleDraftProposalInputs(mDraftAttentionMask, mDraftProposalSize, draftKVCacheLengths,
                mRuntime.base.pipelineIO.packedAttentionMask, mRuntime.base.pipelineIO.specDecodePositionIds,
                mRuntime.base.pipelineIO.selectTokenIndices, mRuntime.base.pipelineIO.contextLengths, stream);
            decoder_utils::prepareSpecRaggedBindings(mRuntime, *mRuntime.deployment.draft, 1,
                mRuntime.base.pipelineIO.specDecodePositionIds, draftKVCacheLengths, &mDraftProposalSize,
                mRuntime.base.pipelineIO.selectTokenIndices, batchSize * draftTopK, nullptr, batchSize,
                paddedDraftProposalSize,
                mRuntime.deployment.draft->proposalDims(batchSize, paddedDraftProposalSize, draftTopK), stream);
            int32_t const proposalTokens = batchSize * paddedDraftProposalSize;
            check::check(mRuntime.base.pipelineIO.inputsEmbeds.reshape({proposalTokens, draftHiddenSize}),
                "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.baseHiddenStates.reshape({proposalTokens, baseOutputHiddenDim}),
                "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.draftHiddenStatesIn.reshape({proposalTokens, draftStateWidth}),
                "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.outputLogits.reshape({batchSize * draftTopK, draftVocabSize}),
                "Tensor reshape failed");
            check::check(
                mRuntime.base.pipelineIO.draftHiddenStatesOut.reshape({batchSize * draftTopK, draftStateWidth}),
                "Tensor reshape failed");
            check::check(
                mRuntime.base.pipelineIO.specDecodePositionIds.reshape({proposalTokens}), "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape(
                             {proposalTokens, static_cast<int64_t>(divUp(paddedDraftProposalSize, 32))}),
                "Tensor reshape failed");

            auto const proposalDims
                = mRuntime.deployment.draft->proposalDims(batchSize, paddedDraftProposalSize, draftTopK);
            if (mDraftExecutor->prepare(kDecodeProfile, proposalDims, mDraftTensorMap, stream))
            {
                draftProposalCaptureStatus &= mDraftExecutor->captureGraph(stream);
            }
            else
            {
                draftProposalCaptureStatus = false;
            }
        }

        {
            check::check(
                mRuntime.base.pipelineIO.outputLogits.reshape({batchSize, draftVocabSize}), "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.draftHiddenStatesOut.reshape({batchSize, draftStateWidth}),
                "Tensor reshape failed");
            // Tree mode caps the accepted path length at verifySize (see runBaseModelVerification).
            int32_t const maxAcceptDepth
                = mUseTree ? std::min(draftingStep + 1, mRuntime.deployment.specConfig->verifySize) : draftingStep + 1;
            for (int32_t acceptLength = 1; acceptLength <= maxAcceptDepth; acceptLength++)
            {
                check::check(
                    mRuntime.base.pipelineIO.baseHiddenStates.reshape({batchSize, acceptLength, baseOutputHiddenDim}),
                    "Tensor reshape failed");
                check::check(
                    mRuntime.base.pipelineIO.draftHiddenStatesIn.reshape({batchSize, acceptLength, draftStateWidth}),
                    "Tensor reshape failed");
                check::check(mAcceptLength.reshape({batchSize}), "Tensor reshape failed");
                std::vector<int32_t> acceptLengthsVec(batchSize, acceptLength);
                CUDA_CHECK(cudaMemcpyAsync(mAcceptLength.rawPointer(), acceptLengthsVec.data(),
                    batchSize * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                check::check(mRuntime.base.pipelineIO.inputsEmbeds.reshape({batchSize, acceptLength, draftHiddenSize}),
                    "Tensor reshape failed");
                check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape(
                                 {batchSize, acceptLength, static_cast<int64_t>(divUp(acceptLength, 32))}),
                    "Tensor reshape failed");

                Tensor const& draftKVCacheLengths = mDraftCacheManager.getKVCacheLengths();
                check::check(
                    mRuntime.base.pipelineIO.selectTokenIndices.reshape({batchSize, 1}), "Tensor reshape failed");
                check::check(mRuntime.base.pipelineIO.contextLengths.reshape({batchSize}), "Tensor reshape failed");
                check::check(mRuntime.base.pipelineIO.specDecodePositionIds.reshape({batchSize, acceptLength}),
                    "Tensor reshape failed");
                kernel::prepareEagleAcceptDecodeTokenInputs(draftKVCacheLengths, mAcceptLength,
                    mRuntime.base.pipelineIO.packedAttentionMask, mRuntime.base.pipelineIO.specDecodePositionIds,
                    mRuntime.base.pipelineIO.selectTokenIndices, mRuntime.base.pipelineIO.contextLengths, stream);
                decoder_utils::prepareSpecRaggedBindings(mRuntime, *mRuntime.deployment.draft, 1,
                    mRuntime.base.pipelineIO.specDecodePositionIds, draftKVCacheLengths, &mAcceptLength,
                    mRuntime.base.pipelineIO.selectTokenIndices, batchSize, nullptr, batchSize, acceptLength,
                    mRuntime.deployment.draft->acceptDims(batchSize, acceptLength), stream);
                int32_t const acceptTokens = batchSize * acceptLength;
                check::check(mRuntime.base.pipelineIO.inputsEmbeds.reshape({acceptTokens, draftHiddenSize}),
                    "Tensor reshape failed");
                check::check(mRuntime.base.pipelineIO.baseHiddenStates.reshape({acceptTokens, baseOutputHiddenDim}),
                    "Tensor reshape failed");
                check::check(mRuntime.base.pipelineIO.draftHiddenStatesIn.reshape({acceptTokens, draftStateWidth}),
                    "Tensor reshape failed");
                check::check(
                    mRuntime.base.pipelineIO.specDecodePositionIds.reshape({acceptTokens}), "Tensor reshape failed");
                check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape(
                                 {acceptTokens, static_cast<int64_t>(divUp(acceptLength, 32))}),
                    "Tensor reshape failed");

                auto const acceptDims = mRuntime.deployment.draft->acceptDims(batchSize, acceptLength);
                if (mDraftExecutor->prepare(kDecodeProfile, acceptDims, mDraftTensorMap, stream))
                {
                    draftAcceptCaptureStatus &= mDraftExecutor->captureGraph(stream);
                }
                else
                {
                    draftAcceptCaptureStatus = false;
                }
            }
        }

        {
            int32_t const verifySize = mRuntime.deployment.specConfig->verifySize;
            int32_t const selectTokenSize = batchSize * verifySize;
            int32_t const packedMaskLen = static_cast<int32_t>(divUp(verifySize, 32));
            check::check(mRuntime.base.pipelineIO.outputLogits.reshape(
                             {selectTokenSize, mRuntime.deployment.base.outputVocabSize}),
                "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.baseHiddenStates.reshape({selectTokenSize, baseOutputHiddenDim}),
                "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape({batchSize, verifySize, packedMaskLen}),
                "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.inputsEmbeds.reshape(
                             {batchSize, verifySize, mRuntime.deployment.base.hiddenSize}),
                "Tensor reshape failed");
            check::check(mRuntime.preprocess.idsInput.reshape({batchSize, verifySize}), "Tensor reshape failed");
            check::check(
                mRuntime.base.pipelineIO.selectTokenIndices.reshape({batchSize, verifySize}), "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.contextLengths.reshape({batchSize}), "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.specDecodePositionIds.reshape({batchSize, verifySize}),
                "Tensor reshape failed");
            if (mRuntime.preprocess.gemma4Ple)
            {
                mRuntime.preprocess.gemma4Ple->reshapeOutputsTokenMajor(batchSize * verifySize);
            }
            if (mRuntime.preprocess.qwen4Ngram)
            {
                // Capture-time rows are stale buffer contents; replays bind the rows embedRuns writes per verify.
                mRuntime.preprocess.qwen4Ngram->reshapeOutputsTokenMajor(batchSize * verifySize);
            }

            if (!mUseTree)
            {
                Tensor const& baseKVCacheLengths = mRuntime.base.cacheManager.getKVCacheLengths();
                check::check(mDraftAttentionMask.reshape({batchSize, verifySize, verifySize}), "Tensor reshape failed");
                kernel::prepareEagleBaseTreeDecodingInputs(mDraftAttentionMask, baseKVCacheLengths,
                    mRuntime.base.pipelineIO.packedAttentionMask, mRuntime.base.pipelineIO.specDecodePositionIds,
                    mRuntime.base.pipelineIO.selectTokenIndices, mRuntime.base.pipelineIO.contextLengths, stream);
            }
            else
            {
                // Run the real tree builder to populate all verify metadata. At capture
                // time the stacked logits buffer holds its zero initialization, which is
                // a valid uniform distribution and yields a deterministic tree; replays
                // read whatever metadata later real builds write into these same buffers.
                buildTreeVerifyInputs(batchSize, stream);
            }
            Tensor const* validCounts = mUseTree ? &mValidCounts : nullptr;
            Tensor const& baseKVCacheLengths = mRuntime.base.cacheManager.getKVCacheLengths();
            decoder_utils::prepareSpecRaggedBindings(mRuntime, mRuntime.deployment.base, 0,
                mRuntime.base.pipelineIO.specDecodePositionIds, baseKVCacheLengths, validCounts,
                mRuntime.base.pipelineIO.selectTokenIndices, selectTokenSize, nullptr, batchSize, verifySize,
                mRuntime.deployment.base.specVerifyDims(batchSize, verifySize), stream);
            check::check(
                mRuntime.base.pipelineIO.inputsEmbeds.reshape({selectTokenSize, mRuntime.deployment.base.hiddenSize}),
                "Tensor reshape failed");
            check::check(
                mRuntime.base.pipelineIO.specDecodePositionIds.reshape({selectTokenSize}), "Tensor reshape failed");
            check::check(mRuntime.base.pipelineIO.packedAttentionMask.reshape({selectTokenSize, packedMaskLen}),
                "Tensor reshape failed");
            if (mRuntime.preprocess.deepstack)
            {
                mRuntime.preprocess.deepstack->useZeroTarget(mRuntime.base.tensorMap);
            }

            // MTP: inline prepareBaseVerificationCapture
            mRuntime.base.cacheManager.getMambaCacheManager().reshapeIntermediateStates(batchSize, verifySize);
            auto const verifyDims = mRuntime.deployment.base.specVerifyDims(batchSize, verifySize);
            baseVerificationCaptureStatus &= mRuntime.base.captureGraph(verifyDims, stream);
        }
    }

    return draftProposalCaptureStatus && draftAcceptCaptureStatus && baseVerificationCaptureStatus;
}

bool MTPDecoder::hasSystemPromptKVCache(SystemPromptCacheKey const& key) const
{
    return mSystemPromptKVCacheDraft.find(key) != mSystemPromptKVCacheDraft.end();
}

void MTPDecoder::restoreSystemPromptKVCache(SystemPromptCacheKey const& key, int32_t residentSlot, cudaStream_t stream)
{
    check::check(mSystemPromptKVCacheDraft.count(key) > 0, "System prompt cache missing for draft model");
    auto& cacheMgrDraft = mDraftCacheManager;
    cacheMgrDraft.restoreKVCache(mSystemPromptKVCacheDraft[key].kvCacheLayers, residentSlot, stream);
}

bool MTPDecoder::runSystemPromptPrefill(DecodingInferenceContext& context)
{
    if (!runDraftModelPrefill(context))
    {
        return false;
    }
    return true;
}

void MTPDecoder::saveSystemPromptKVCache(SystemPromptCacheKey const& key, std::string const& prompt,
    std::vector<tokenizer::Rank> const& tokenizedPrompt, int32_t promptIdsLength, cudaStream_t stream)
{
    auto& cacheMgrDraft = mDraftCacheManager;
    constexpr int32_t CACHE_BATCH_IDX{0};

    SystemPromptKVCache savedKVCacheDraft;
    savedKVCacheDraft.systemPrompt = prompt;
    savedKVCacheDraft.tokenizedPrompt = tokenizedPrompt;
    savedKVCacheDraft.kvCacheLayers = cacheMgrDraft.captureKVCache(CACHE_BATCH_IDX, promptIdsLength, stream);
    mSystemPromptKVCacheDraft.insert({key, std::move(savedKVCacheDraft)});
}

namespace
{
//! Pinned host staging for the debug read-backs below; grows on demand and is released with the process.
template <typename T>
class PinnedHostBuffer
{
public:
    PinnedHostBuffer() = default;
    PinnedHostBuffer(PinnedHostBuffer const&) = delete;
    PinnedHostBuffer& operator=(PinnedHostBuffer const&) = delete;

    ~PinnedHostBuffer()
    {
        if (mData != nullptr)
        {
            static_cast<void>(cudaFreeHost(mData));
        }
    }

    T* reserve(size_t count)
    {
        if (count > mCapacity)
        {
            if (mData != nullptr)
            {
                CUDA_CHECK(cudaFreeHost(mData));
                mData = nullptr;
                mCapacity = 0;
            }
            CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&mData), count * sizeof(T)));
            mCapacity = count;
        }
        return mData;
    }

private:
    T* mData{nullptr};
    size_t mCapacity{0};
};

//! Debug check (EDGELLM_MTP_CHECK_CHAIN_COMMIT=1): in chain mode every accepted row must be the verified row of the same
//! index, because the packed-V path skips the KV commit copy that would otherwise move accepted rows into place.
void checkChainAcceptIsInPlace(
    Tensor const& acceptedIndices, Tensor const& acceptLength, int32_t batch, int32_t maxAcceptDepth, cudaStream_t stream)
{
    static PinnedHostBuffer<int32_t> sIndices;
    static PinnedHostBuffer<int32_t> sLengths;
    int32_t* indices = sIndices.reserve(static_cast<size_t>(batch) * maxAcceptDepth);
    int32_t* lengths = sLengths.reserve(static_cast<size_t>(batch));
    CUDA_CHECK(cudaMemcpyAsync(indices, acceptedIndices.dataPointer<int32_t>(),
        static_cast<size_t>(batch) * maxAcceptDepth * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(lengths, acceptLength.dataPointer<int32_t>(), static_cast<size_t>(batch) * sizeof(int32_t),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int32_t b = 0; b < batch; ++b)
    {
        ELLM_CHECK(lengths[b] >= 1 && lengths[b] <= maxAcceptDepth, "chain accept length out of range");
        for (int32_t i = 0; i < lengths[b]; ++i)
        {
            ELLM_CHECK(indices[b * maxAcceptDepth + i] == i,
                "MTP chain accepted a row that is not the verified row of the same index: the packed-V path would keep "
                "the wrong KV rows");
        }
    }
}

//! Calibration aid (EDGELLM_DUMP_DRAFT_KV_AMAX=<json path>): before the draft cache is reset for a new request, fold
//! the largest RoPE pair length of K and the largest magnitude of V of the finished request's cached rows into a
//! running maximum and write it as {"k_amax":[..],"v_amax":[..]}; INT8 draft-KV scales are amax * margin / 127. The last
//! request of a run is folded only at the next reset, so send one more request before reading the file.
//! Scans batch slot 0 of a full-capacity FP16 pool only (batch size 1 engines); anything else is reported and skipped.
//! EDGELLM_DUMP_DRAFT_KV_ROTARY_DIM overrides the rotary width (default headDim / 4, rotate-half pairing).
void foldDraftKvAmax(HybridCacheManager& cache, cudaStream_t stream)
{
    char const* path = std::getenv("EDGELLM_DUMP_DRAFT_KV_AMAX");
    if (path == nullptr || path[0] == '\0')
    {
        return;
    }
    static std::vector<float> sKAmax;
    static std::vector<float> sVAmax;
    static PinnedHostBuffer<__half> sStaging;
    static std::set<std::string> sReported;
    auto warnOnce = [&](std::string const& reason)
    {
        if (sReported.insert(reason).second)
        {
            LOG_WARNING("EDGELLM_DUMP_DRAFT_KV_AMAX: %s; no amax is recorded", reason.c_str());
        }
    };

    auto& kv = cache.getKVCacheManager();
    auto const& kvConfig = kv.getConfig();
    if (kvConfig.kvCacheType != nvinfer1::DataType::kHALF)
    {
        warnOnce("the draft KV cache is not FP16");
        return;
    }
    if (kvConfig.useBoundedSwaKVCache || kvConfig.maxBatchSize != 1)
    {
        warnOnce("only a full-capacity draft cache with batch size 1 is supported");
        return;
    }
    int32_t const numLayers = static_cast<int32_t>(kvConfig.layerConfigs.size());
    // Rotary width: one value for every layer, validated before anything is accumulated.
    int32_t rotaryOverride = 0;
    if (char const* rotEnv = std::getenv("EDGELLM_DUMP_DRAFT_KV_ROTARY_DIM"))
    {
        char* end = nullptr;
        long const value = std::strtol(rotEnv, &end, 10);
        if (end == rotEnv || *end != '\0' || value <= 0 || value > INT32_MAX)
        {
            warnOnce("EDGELLM_DUMP_DRAFT_KV_ROTARY_DIM is not a positive integer");
            return;
        }
        rotaryOverride = static_cast<int32_t>(value);
    }
    std::vector<int32_t> rotary(numLayers);
    for (int32_t layer = 0; layer < numLayers; ++layer)
    {
        int32_t const headDim = kvConfig.layerConfigs[layer].headDim;
        rotary[layer] = rotaryOverride > 0 ? rotaryOverride : headDim / 4;
        if (rotary[layer] > headDim || rotary[layer] % 2 != 0)
        {
            warnOnce("the rotary width must be even and within the head dimension");
            return;
        }
    }
    if (sKAmax.empty())
    {
        sKAmax.assign(numLayers, 0.F);
        sVAmax.assign(numLayers, 0.F);
    }
    int32_t length = 0;
    CUDA_CHECK(cudaMemcpyAsync(&length, cache.getKVCacheLengths().dataPointer<int32_t>(), sizeof(int32_t),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (length <= 0)
    {
        return;
    }
    for (int32_t layer = 0; layer < numLayers; ++layer)
    {
        auto const views = kv.getSeparateKVCache(layer);
        auto const& lc = kvConfig.layerConfigs[layer];
        // Slot 0 of the [maxBatch, capacity, H, D] view starts at its first byte and holds `capacity` rows.
        int64_t const rows = std::min<int64_t>(length, views.first.getShape()[1]);
        size_t const count = static_cast<size_t>(rows * lc.numKVHeads * lc.headDim);
        __half* host = sStaging.reserve(count);
        for (int32_t which = 0; which < 2; ++which)
        {
            Tensor const& view = which == 0 ? views.first : views.second;
            CUDA_CHECK(cudaMemcpyAsync(host, view.dataPointer<__half>(), count * sizeof(__half),
                cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            float amax = 0.F;
            if (which == 0)
            {
                int32_t const half = rotary[layer] / 2;
                for (int64_t row = 0; row < rows * lc.numKVHeads; ++row)
                {
                    __half const* k = host + row * lc.headDim;
                    for (int32_t i = 0; i < half; ++i)
                    {
                        float const a = __half2float(k[i]);
                        float const b = __half2float(k[i + half]);
                        amax = std::max(amax, std::sqrt(a * a + b * b));
                    }
                    for (int32_t i = rotary[layer]; i < lc.headDim; ++i)
                    {
                        amax = std::max(amax, std::fabs(__half2float(k[i])));
                    }
                }
            }
            else
            {
                for (size_t i = 0; i < count; ++i)
                {
                    amax = std::max(amax, std::fabs(__half2float(host[i])));
                }
            }
            float& slot = which == 0 ? sKAmax[layer] : sVAmax[layer];
            slot = std::max(slot, amax);
        }
    }
    FILE* out = std::fopen(path, "w");
    if (out == nullptr)
    {
        warnOnce("the output file cannot be opened");
        return;
    }
    std::fprintf(out, "{\"k_amax\": [");
    for (size_t i = 0; i < sKAmax.size(); ++i)
    {
        std::fprintf(out, "%s%.6f", i != 0 ? ", " : "", sKAmax[i]);
    }
    std::fprintf(out, "], \"v_amax\": [");
    for (size_t i = 0; i < sVAmax.size(); ++i)
    {
        std::fprintf(out, "%s%.6f", i != 0 ? ", " : "", sVAmax[i]);
    }
    std::fprintf(out, "], \"last_length\": %d}\n", length);
    std::fclose(out);
}
} // namespace

void MTPDecoder::resetForNewSequences(Tensor& reuseLengths, cudaStream_t stream)
{
    foldDraftKvAmax(mDraftCacheManager, stream);
    mDraftCacheManager.resetForNewSequences(reuseLengths, stream);
}

void MTPDecoder::onBatchEvict(std::vector<int32_t> const&, int32_t oldActiveBatch, int32_t newActiveBatch,
    Tensor& deviceBatchMapping, cudaStream_t stream)
{
    auto const baseHiddenShape = mRuntime.base.pipelineIO.baseHiddenStates.getShape();
    if (baseHiddenShape.getNumDims() == 2 && oldActiveBatch > 0 && baseHiddenShape[0] % oldActiveBatch == 0
        && newActiveBatch > 0)
    {
        int32_t const rowsPerSequence = static_cast<int32_t>(baseHiddenShape[0] / oldActiveBatch);
        int32_t const hiddenSize = static_cast<int32_t>(baseHiddenShape[1]);
        check::check(mRuntime.base.pipelineIO.baseHiddenStates.reshape({oldActiveBatch, rowsPerSequence, hiddenSize}),
            "Tensor reshape failed");
        kernel::compactTensorBatch(mRuntime.base.pipelineIO.baseHiddenStates, deviceBatchMapping,
            mRuntime.base.pipelineIO.baseHiddenStates, oldActiveBatch, newActiveBatch, stream);
        check::check(mRuntime.base.pipelineIO.baseHiddenStates.reshape({newActiveBatch * rowsPerSequence, hiddenSize}),
            "Tensor reshape failed");
    }
    else if (baseHiddenShape.getNumDims() == 3 && baseHiddenShape[0] == oldActiveBatch && newActiveBatch > 0)
    {
        kernel::compactTensorBatch(mRuntime.base.pipelineIO.baseHiddenStates, deviceBatchMapping,
            mRuntime.base.pipelineIO.baseHiddenStates, oldActiveBatch, newActiveBatch, stream);
        auto const dim1 = static_cast<int32_t>(mRuntime.base.pipelineIO.baseHiddenStates.getShape()[1]);
        auto const dim2 = static_cast<int32_t>(mRuntime.base.pipelineIO.baseHiddenStates.getShape()[2]);
        check::check(
            mRuntime.base.pipelineIO.baseHiddenStates.reshape({newActiveBatch, dim1, dim2}), "Tensor reshape failed");
    }

    if (mAcceptedTokenIds.getShape()[0] == oldActiveBatch && newActiveBatch > 0)
    {
        kernel::compactTensorBatch(
            mAcceptedTokenIds, deviceBatchMapping, mAcceptedTokenIds, oldActiveBatch, newActiveBatch, stream);
        auto const maxAcceptDepth = static_cast<int32_t>(mAcceptedTokenIds.getShape()[1]);
        check::check(mAcceptedTokenIds.reshape({newActiveBatch, maxAcceptDepth}), "Tensor reshape failed");
    }

    if (mAcceptLength.getShape()[0] == oldActiveBatch && newActiveBatch > 0)
    {
        kernel::compactTensorBatch(
            mAcceptLength, deviceBatchMapping, mAcceptLength, oldActiveBatch, newActiveBatch, stream);
        check::check(mAcceptLength.reshape({newActiveBatch}), "Tensor reshape failed");
    }
}

} // namespace rt
} // namespace trt_edgellm
