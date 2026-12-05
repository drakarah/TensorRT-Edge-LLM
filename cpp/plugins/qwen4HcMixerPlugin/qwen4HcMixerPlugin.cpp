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

#include "qwen4HcMixerPlugin.h"
#include "common/logger.h"
#include "kernels/qwen4/hcMixerKernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <exception>

using namespace nvinfer1;

namespace trt_edgellm::plugins
{
namespace
{
constexpr char const* kPLUGIN_NAME{"Qwen4HcMixerPlugin"};
constexpr char const* kPLUGIN_VERSION{"1"};
constexpr int32_t kNUM_INPUTS{4};
constexpr int64_t kLargeChunk{512};
constexpr size_t kCublasWorkspace{4U << 20};

size_t align256(size_t bytes)
{
    return (bytes + 255U) & ~static_cast<size_t>(255U);
}

int64_t leadingTokens(Dims const& d)
{
    int64_t tokens = 1;
    for (int32_t i = 0; i + 1 < d.nbDims; ++i)
    {
        tokens *= d.d[i];
    }
    return tokens;
}

bool fp16Linear(PluginTensorDesc const& desc)
{
    return desc.type == DataType::kHALF && desc.format == PluginFormat::kLINEAR;
}
} // namespace

REGISTER_TENSORRT_PLUGIN(Qwen4HcMixerPluginCreator);

Qwen4HcMixerPlugin::Qwen4HcMixerPlugin(
    std::string const& name, int32_t hc, int32_t hidden, int32_t rank, int32_t inject, float eps)
    : mLayerName(name)
    , mHc(hc)
    , mHidden(hidden)
    , mRank(rank)
    , mInject(inject ? 1 : 0)
    , mEps(eps)
{
    mFieldsToSerialize = {PluginField("hc", &mHc, PluginFieldType::kINT32, 1),
        PluginField("hidden", &mHidden, PluginFieldType::kINT32, 1),
        PluginField("rank", &mRank, PluginFieldType::kINT32, 1),
        PluginField("inject", &mInject, PluginFieldType::kINT32, 1),
        PluginField("eps", &mEps, PluginFieldType::kFLOAT32, 1)};
    mFields.nbFields = static_cast<int32_t>(mFieldsToSerialize.size());
    mFields.fields = mFieldsToSerialize.data();
}

Qwen4HcMixerPlugin::~Qwen4HcMixerPlugin()
{
    if (mCublas != nullptr)
    {
        cublasDestroy(mCublas);
    }
}

IPluginCapability* Qwen4HcMixerPlugin::getCapabilityInterface(PluginCapabilityType type) noexcept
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

IPluginV3* Qwen4HcMixerPlugin::clone() noexcept
{
    try
    {
        auto* plugin = new Qwen4HcMixerPlugin(mLayerName, mHc, mHidden, mRank, mInject, mEps);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (...)
    {
        return nullptr;
    }
}

char const* Qwen4HcMixerPlugin::getPluginName() const noexcept
{
    return kPLUGIN_NAME;
}

char const* Qwen4HcMixerPlugin::getPluginVersion() const noexcept
{
    return kPLUGIN_VERSION;
}

char const* Qwen4HcMixerPlugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void Qwen4HcMixerPlugin::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace != nullptr ? pluginNamespace : "";
}

int32_t Qwen4HcMixerPlugin::getNbOutputs() const noexcept
{
    return mInject ? 2 : 1;
}

int32_t Qwen4HcMixerPlugin::getOutputDataTypes(
    DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes, int32_t nbInputs) const noexcept
{
    if (outputTypes == nullptr || inputTypes == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != getNbOutputs())
    {
        return -1;
    }
    for (int32_t i = 0; i < nbInputs; ++i)
    {
        if (inputTypes[i] != DataType::kHALF)
        {
            return -1;
        }
    }
    for (int32_t i = 0; i < nbOutputs; ++i)
    {
        outputTypes[i] = DataType::kHALF;
    }
    return 0;
}

int32_t Qwen4HcMixerPlugin::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, DimsExprs const* /*shapeInputs*/,
    int32_t /*nbShapeInputs*/, DimsExprs* outputs, int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept
{
    if (inputs == nullptr || outputs == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != getNbOutputs()
        || inputs[0].nbDims < 2 || inputs[0].nbDims > 3)
    {
        return -1;
    }
    int32_t const rank = inputs[0].nbDims;
    outputs[0].nbDims = rank;
    for (int32_t i = 0; i + 1 < rank; ++i)
    {
        outputs[0].d[i] = inputs[0].d[i];
    }
    outputs[0].d[rank - 1] = exprBuilder.constant(mHidden);
    if (mInject)
    {
        outputs[1].nbDims = rank;
        for (int32_t i = 0; i + 1 < rank; ++i)
        {
            outputs[1].d[i] = inputs[0].d[i];
        }
        outputs[1].d[rank - 1] = exprBuilder.constant(mHc);
    }
    return 0;
}

bool Qwen4HcMixerPlugin::supportsFormatCombination(
    int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    if (inOut == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != getNbOutputs() || pos < 0
        || pos >= nbInputs + nbOutputs)
    {
        return false;
    }
    return inOut[pos].desc.type == DataType::kHALF && inOut[pos].desc.format == PluginFormat::kLINEAR;
}

bool Qwen4HcMixerPlugin::shapesValid(Dims const& x, Dims const& normWeight, Dims const& downInj, Dims const& upT) const
    noexcept
{
    int64_t const width = static_cast<int64_t>(mHc) * mHidden;
    bool const specialised = mHc == 4 && mHidden == 2048 && mRank == 256; // the fused kernels' shape
    return specialised && (x.nbDims == 2 || x.nbDims == 3) && x.d[x.nbDims - 1] == width && normWeight.nbDims == 1
        && normWeight.d[0] == width && downInj.nbDims == 2 && downInj.d[0] == downRows() && downInj.d[1] == width
        && upT.nbDims == 2 && upT.d[0] == mRank && upT.d[1] == width;
}

int32_t Qwen4HcMixerPlugin::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    if (in == nullptr || out == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != getNbOutputs())
    {
        LOG_ERROR("Qwen4HcMixerPlugin %s: expected 4 inputs and %d outputs", mLayerName.c_str(), getNbOutputs());
        return -1;
    }
    if (!shapesValid(in[0].max, in[1].max, in[2].max, in[3].max))
    {
        LOG_ERROR("Qwen4HcMixerPlugin %s: unsupported shapes (needs hc 4, hidden 2048, rank 256; x [.., 8192], "
                  "normWeight [8192], downInj [%d, 8192], upT [256, 8192])",
            mLayerName.c_str(), downRows());
        return -1;
    }
    return 0;
}

size_t Qwen4HcMixerPlugin::workspaceBytes(
    int64_t maxTokens, int32_t hc, int32_t hidden, int32_t rank, int32_t inject) noexcept
{
    int64_t const width = static_cast<int64_t>(hc) * hidden;
    int64_t const rows = rank + (inject ? hc : 0);
    int64_t const chunk = std::min<int64_t>(std::max<int64_t>(maxTokens, 1), kLargeChunk);
    size_t bytes = align256(static_cast<size_t>(maxTokens) * hc * sizeof(float));      // rs
    bytes += align256(static_cast<size_t>(std::max<int64_t>(chunk, kernel::kHcMixerSmallMaxTokens)) * rows
        * sizeof(float));                                                              // d
    {   // large-path buffers are always reserved (the small path can be disabled at runtime for debugging)
        bytes += align256(static_cast<size_t>(chunk) * width * sizeof(half));          // normed
        bytes += align256(static_cast<size_t>(chunk) * rank * sizeof(half));           // w1
        bytes += align256(static_cast<size_t>(chunk) * width * sizeof(float));         // up
        bytes += kCublasWorkspace;
    }
    return bytes;
}

size_t Qwen4HcMixerPlugin::getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
    DynamicPluginTensorDesc const* /*outputs*/, int32_t /*nbOutputs*/) const noexcept
{
    if (inputs == nullptr || nbInputs != kNUM_INPUTS)
    {
        return 0;
    }
    return workspaceBytes(leadingTokens(inputs[0].max), mHc, mHidden, mRank, mInject);
}

int32_t Qwen4HcMixerPlugin::enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
    void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    if (inputDesc == nullptr || outputDesc == nullptr || inputs == nullptr || outputs == nullptr)
    {
        return -1;
    }
    for (int32_t i = 0; i < kNUM_INPUTS; ++i)
    {
        if (inputs[i] == nullptr || !fp16Linear(inputDesc[i]))
        {
            LOG_ERROR("Qwen4HcMixerPlugin %s: input %d is null or not FP16 linear", mLayerName.c_str(), i);
            return -1;
        }
    }
    if (!shapesValid(inputDesc[0].dims, inputDesc[1].dims, inputDesc[2].dims, inputDesc[3].dims))
    {
        LOG_ERROR("Qwen4HcMixerPlugin %s: invalid runtime shapes", mLayerName.c_str());
        return -1;
    }
    int64_t const tokens = leadingTokens(inputDesc[0].dims);
    if (tokens == 0)
    {
        return 0;
    }
    auto const* x = static_cast<half const*>(inputs[0]);
    auto const* normWeight = static_cast<half const*>(inputs[1]);
    auto const* downInj = static_cast<half const*>(inputs[2]);
    auto const* upT = static_cast<half const*>(inputs[3]);
    auto* mixed = static_cast<half*>(outputs[0]);
    auto* inject = mInject ? static_cast<half*>(outputs[1]) : nullptr;

    int64_t const width = static_cast<int64_t>(mHc) * mHidden;
    int32_t const rows = downRows();
    auto* ws = static_cast<std::byte*>(workspace);
    auto* rs = reinterpret_cast<float*>(ws);
    ws += align256(static_cast<size_t>(tokens) * mHc * sizeof(float));
    int64_t const chunk = std::min<int64_t>(tokens, kLargeChunk);
    auto* d = reinterpret_cast<float*>(ws);
    ws += align256(static_cast<size_t>(std::max<int64_t>(chunk, kernel::kHcMixerSmallMaxTokens)) * rows * sizeof(float));

    kernel::HcMixerShape shape;
    shape.hc = mHc;
    shape.hidden = mHidden;
    shape.rank = mRank;
    shape.inject = mInject != 0;
    shape.eps = mEps;
    shape.tokens = static_cast<int32_t>(tokens);
    kernel::hcMixerRmsFactors(x, rs, shape, stream);

    // Debug: EDGELLM_QWEN4_HC_SMALL_MAX=N caps the fused small-batch path at N tokens (0 = always the cuBLAS path).
    static int32_t const smallMax = []() {
        char const* env = std::getenv("EDGELLM_QWEN4_HC_SMALL_MAX");
        int32_t v = env != nullptr ? std::atoi(env) : kernel::kHcMixerSmallMaxTokens;
        return std::min(std::max(v, 0), kernel::kHcMixerSmallMaxTokens);
    }();
    // Debug: EDGELLM_QWEN4_HC_SMALL_ONLY=",name1,name2," keeps the small path only for the listed layer names.
    static char const* const smallOnly = std::getenv("EDGELLM_QWEN4_HC_SMALL_ONLY");
    bool const smallAllowed
        = smallOnly == nullptr || std::string(smallOnly).find("," + mLayerName + ",") != std::string::npos;
    if (std::getenv("EDGELLM_QWEN4_HC_LOG") != nullptr)
    {
        LOG_INFO("Qwen4HcMixerPlugin %s: %ld tokens, %s path", mLayerName.c_str(), static_cast<long>(tokens),
            tokens <= smallMax && smallAllowed ? "small" : "cuBLAS");
    }
    if (tokens <= smallMax && smallAllowed)
    {
        kernel::hcMixerSmallDown(x, normWeight, rs, downInj, d, shape, stream);
        kernel::hcMixerSmallUp(x, normWeight, rs, d, upT, mixed, inject, shape, stream);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
    }

    auto* normed = reinterpret_cast<half*>(ws);
    ws += align256(static_cast<size_t>(chunk) * width * sizeof(half));
    auto* w1 = reinterpret_cast<half*>(ws);
    ws += align256(static_cast<size_t>(chunk) * mRank * sizeof(half));
    auto* up = reinterpret_cast<float*>(ws);
    ws += align256(static_cast<size_t>(chunk) * width * sizeof(float));
    void* cublasWs = ws;

    if (mCublas == nullptr && cublasCreate(&mCublas) != CUBLAS_STATUS_SUCCESS)
    {
        LOG_ERROR("Qwen4HcMixerPlugin %s: cublasCreate failed", mLayerName.c_str());
        mCublas = nullptr;
        return -1;
    }
    if (cublasSetStream(mCublas, stream) != CUBLAS_STATUS_SUCCESS
        || cublasSetWorkspace(mCublas, cublasWs, kCublasWorkspace) != CUBLAS_STATUS_SUCCESS)
    {
        return -1;
    }
    float const one = 1.0F;
    float const zero = 0.0F;
    for (int64_t start = 0; start < tokens; start += kLargeChunk)
    {
        int64_t const n = std::min<int64_t>(kLargeChunk, tokens - start);
        kernel::HcMixerShape cs = shape;
        cs.tokens = static_cast<int32_t>(n);
        half const* xc = x + start * width;
        float const* rsc = rs + start * mHc;
        kernel::hcMixerNormed(xc, normWeight, rsc, normed, cs, stream);
        // d^T [rows, n] (column-major) = downInj [rows, width] x normed^T [width, n]
        if (cublasGemmEx(mCublas, CUBLAS_OP_T, CUBLAS_OP_N, rows, static_cast<int32_t>(n), static_cast<int32_t>(width), &one,
                downInj, CUDA_R_16F, static_cast<int32_t>(width), normed, CUDA_R_16F, static_cast<int32_t>(width), &zero, d,
                CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
            != CUBLAS_STATUS_SUCCESS)
        {
            LOG_ERROR("Qwen4HcMixerPlugin %s: down GEMM failed", mLayerName.c_str());
            return -1;
        }
        kernel::hcMixerActivate(d, w1, inject != nullptr ? inject + start * mHc : nullptr, cs, stream);
        // up^T [width, n] (column-major) = upT^T [width, rank] x w1^T [rank, n]
        if (cublasGemmEx(mCublas, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int32_t>(width), static_cast<int32_t>(n), mRank,
                &one, upT, CUDA_R_16F, static_cast<int32_t>(width), w1, CUDA_R_16F, mRank, &zero, up, CUDA_R_32F,
                static_cast<int32_t>(width), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
            != CUBLAS_STATUS_SUCCESS)
        {
            LOG_ERROR("Qwen4HcMixerPlugin %s: up GEMM failed", mLayerName.c_str());
            return -1;
        }
        kernel::hcMixerGateMean(up, normed, mixed + start * mHidden, cs, stream);
    }
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

int32_t Qwen4HcMixerPlugin::onShapeChange(
    PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* /*out*/, int32_t nbOutputs) noexcept
{
    if (in == nullptr || nbInputs != kNUM_INPUTS || nbOutputs != getNbOutputs()
        || !shapesValid(in[0].dims, in[1].dims, in[2].dims, in[3].dims))
    {
        LOG_ERROR("Qwen4HcMixerPlugin %s: invalid shapes at runtime", mLayerName.c_str());
        return -1;
    }
    return 0;
}

IPluginV3* Qwen4HcMixerPlugin::attachToContext(IPluginResourceContext* /*context*/) noexcept
{
    auto* plugin = static_cast<Qwen4HcMixerPlugin*>(clone());
    // Create the cuBLAS handle now, outside any CUDA graph capture.
    if (plugin != nullptr && cublasCreate(&plugin->mCublas) != CUBLAS_STATUS_SUCCESS)
    {
        plugin->mCublas = nullptr;
    }
    return plugin;
}

PluginFieldCollection const* Qwen4HcMixerPlugin::getFieldsToSerialize() noexcept
{
    return &mFields;
}

Qwen4HcMixerPluginCreator::Qwen4HcMixerPluginCreator()
{
    mAttributes = {PluginField("hc", nullptr, PluginFieldType::kINT32, 1),
        PluginField("hidden", nullptr, PluginFieldType::kINT32, 1),
        PluginField("rank", nullptr, PluginFieldType::kINT32, 1),
        PluginField("inject", nullptr, PluginFieldType::kINT32, 1),
        PluginField("eps", nullptr, PluginFieldType::kFLOAT32, 1)};
    mFields.nbFields = static_cast<int32_t>(mAttributes.size());
    mFields.fields = mAttributes.data();
}

char const* Qwen4HcMixerPluginCreator::getPluginName() const noexcept
{
    return kPLUGIN_NAME;
}

char const* Qwen4HcMixerPluginCreator::getPluginVersion() const noexcept
{
    return kPLUGIN_VERSION;
}

PluginFieldCollection const* Qwen4HcMixerPluginCreator::getFieldNames() noexcept
{
    return &mFields;
}

char const* Qwen4HcMixerPluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void Qwen4HcMixerPluginCreator::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace != nullptr ? pluginNamespace : "";
}

IPluginV3* Qwen4HcMixerPluginCreator::createPlugin(
    char const* name, PluginFieldCollection const* fc, TensorRTPhase /*phase*/) noexcept
{
    if (name == nullptr || fc == nullptr)
    {
        return nullptr;
    }
    int32_t hc = 4, hidden = 2048, rank = 256, inject = 1;
    float eps = 1e-6F;
    for (int32_t i = 0; i < fc->nbFields; ++i)
    {
        PluginField const& f = fc->fields[i];
        if (f.data == nullptr)
        {
            continue;
        }
        if (std::strcmp(f.name, "hc") == 0)
        {
            hc = *static_cast<int32_t const*>(f.data);
        }
        else if (std::strcmp(f.name, "hidden") == 0)
        {
            hidden = *static_cast<int32_t const*>(f.data);
        }
        else if (std::strcmp(f.name, "rank") == 0)
        {
            rank = *static_cast<int32_t const*>(f.data);
        }
        else if (std::strcmp(f.name, "inject") == 0)
        {
            inject = *static_cast<int32_t const*>(f.data);
        }
        else if (std::strcmp(f.name, "eps") == 0)
        {
            eps = *static_cast<float const*>(f.data);
        }
    }
    try
    {
        auto* plugin = new Qwen4HcMixerPlugin(name, hc, hidden, rank, inject, eps);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& error)
    {
        LOG_ERROR("Qwen4HcMixerPluginCreator: creation failed: %s", error.what());
        return nullptr;
    }
}

} // namespace trt_edgellm::plugins
