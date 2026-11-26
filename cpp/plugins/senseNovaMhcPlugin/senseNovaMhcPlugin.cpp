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
#include "senseNovaMhcPlugin.h"
#include "common/logger.h"
#include "kernels/senseNovaMhc/senseNovaMhcKernels.h"

#include <cmath>
#include <cstdint>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>
#include <map>
#include <mutex>
#include <stdexcept>

using namespace nvinfer1;

namespace trt_edgellm::plugins
{
namespace
{
constexpr char const* kPluginName{"SenseNovaMhcPlugin"};
constexpr char const* kPluginVersion{"1"};
constexpr int32_t kModeRoute{0};
constexpr int32_t kModeMerge{1};
constexpr int32_t kModeTap{2};

bool linearType(PluginTensorDesc const& d, DataType type, int32_t rank)
{
    return d.type == type && d.format == PluginFormat::kLINEAR && d.dims.nbDims == rank;
}

//! Debug aid (EDGELLM_SN_DUMP_DIR=dir): writes the FP16 hidden states that enter (single-stream route) and leave (merge with leave) the looped block, one file per
//! event in execution order, so an engine can be compared with a reference layer boundary by layer boundary. Skipped while a CUDA graph is being captured.
void dumpHidden(char const* kind, void const* device, int64_t tokens, int32_t hidden, cudaStream_t stream, int32_t tag = -1)
{
    static char const* const dir = std::getenv("EDGELLM_SN_DUMP_DIR");
    static std::atomic<int32_t> counter{0};
    if (dir == nullptr)
    {
        return;
    }
    cudaStreamCaptureStatus status{};
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone)
    {
        return;
    }
    std::vector<uint16_t> host(static_cast<size_t>(tokens) * hidden);
    cudaStreamSynchronize(stream);
    if (cudaMemcpy(host.data(), device, host.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess)
    {
        return;
    }
    std::string const path = std::string(dir) + "/ev" + std::to_string(counter++) + "_" + kind + (tag >= 0 ? std::to_string(tag) : std::string()) + "_t" + std::to_string(tokens) + ".bin";
    if (FILE* f = std::fopen(path.c_str(), "wb"))
    {
        std::fwrite(host.data(), sizeof(uint16_t), host.size(), f);
        std::fclose(f);
    }
}
} // namespace

REGISTER_TENSORRT_PLUGIN(SenseNovaMhcPluginCreator);

SenseNovaMhcPlugin::SenseNovaMhcPlugin(std::string const& name, int32_t mode, int32_t hidden, int32_t iterations, int32_t singleStream, int32_t leave,
    float preScale, float eps, int32_t tag)
    : mLayerName(name)
    , mMode(mode)
    , mHidden(hidden)
    , mIterations(iterations)
    , mSingleStream(singleStream)
    , mLeave(leave)
    , mPreScale(preScale)
    , mEps(eps)
    , mTag(tag)
{
    if ((mode != kModeRoute && mode != kModeMerge && mode != kModeTap) || hidden <= 0 || hidden > kernel::kSenseNovaMhcMaxHidden || hidden % 8 != 0 || iterations < 1)
    {
        throw std::invalid_argument("SenseNovaMhcPlugin: mode 0 or 1, hidden a multiple of 8 in [8, 8192], iterations >= 1");
    }
    if (!std::isfinite(eps) || eps <= 0.F || !std::isfinite(preScale) || preScale <= 0.F)
    {
        throw std::invalid_argument("SenseNovaMhcPlugin: eps and preScale must be finite and positive");
    }
}

int32_t SenseNovaMhcPlugin::numInputs() const noexcept
{
    return mMode == kModeTap ? 1 : 4;
}

int32_t SenseNovaMhcPlugin::numOutputs() const noexcept
{
    return mMode == kModeRoute ? 3 : 1;
}

IPluginCapability* SenseNovaMhcPlugin::getCapabilityInterface(PluginCapabilityType type) noexcept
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

IPluginV3* SenseNovaMhcPlugin::clone() noexcept
{
    try
    {
        auto* plugin = new SenseNovaMhcPlugin(mLayerName, mMode, mHidden, mIterations, mSingleStream, mLeave, mPreScale, mEps, mTag);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (...)
    {
        return nullptr;
    }
}

char const* SenseNovaMhcPlugin::getPluginName() const noexcept
{
    return kPluginName;
}

char const* SenseNovaMhcPlugin::getPluginVersion() const noexcept
{
    return kPluginVersion;
}

char const* SenseNovaMhcPlugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void SenseNovaMhcPlugin::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace != nullptr ? pluginNamespace : "";
}

int32_t SenseNovaMhcPlugin::getNbOutputs() const noexcept
{
    return numOutputs();
}

int32_t SenseNovaMhcPlugin::getOutputDataTypes(
    DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes, int32_t nbInputs) const noexcept
{
    if (outputTypes == nullptr || inputTypes == nullptr || nbOutputs != numOutputs() || nbInputs != numInputs())
    {
        return -1;
    }
    if (mMode == kModeTap)
    {
        outputTypes[0] = DataType::kHALF;
    }
    else if (mMode == kModeRoute)
    {
        outputTypes[0] = DataType::kHALF;
        outputTypes[1] = DataType::kFLOAT;
        outputTypes[2] = DataType::kFLOAT;
    }
    else
    {
        outputTypes[0] = mLeave ? DataType::kHALF : DataType::kFLOAT;
    }
    return 0;
}

int32_t SenseNovaMhcPlugin::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, DimsExprs const* /* shapeInputs */,
    int32_t /* nbShapeInputs */, DimsExprs* outputs, int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept
{
    if (inputs == nullptr || outputs == nullptr || nbInputs != numInputs() || nbOutputs != numOutputs() || inputs[0].nbDims != 2)
    {
        return -1;
    }
    auto shape2 = [&](int32_t index, int32_t cols) {
        outputs[index].nbDims = 2;
        outputs[index].d[0] = inputs[0].d[0];
        outputs[index].d[1] = exprBuilder.constant(cols);
    };
    if (mMode == kModeTap)
    {
        shape2(0, mHidden);
    }
    else if (mMode == kModeRoute)
    {
        shape2(0, mHidden);
        shape2(1, 2);
        shape2(2, 4);
    }
    else
    {
        shape2(0, mLeave ? mHidden : 2 * mHidden);
    }
    return 0;
}

bool SenseNovaMhcPlugin::supportsFormatCombination(
    int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    if (inOut == nullptr || nbInputs != numInputs() || nbOutputs != numOutputs() || pos < 0 || pos >= nbInputs + nbOutputs)
    {
        return false;
    }
    PluginTensorDesc const& d = inOut[pos].desc;
    if (mMode == kModeTap)
    {
        return linearType(d, DataType::kHALF, 2);
    }
    if (pos == 0)
    {
        return linearType(d, mSingleStream ? DataType::kHALF : DataType::kFLOAT, 2);
    }
    if (mMode == kModeRoute)
    {
        if (pos < 4)
        {
            return linearType(d, DataType::kFLOAT, pos == 1 ? 2 : 1);
        }
        return linearType(d, pos == 4 ? DataType::kHALF : DataType::kFLOAT, 2);
    }
    if (pos == 1)
    {
        return linearType(d, DataType::kHALF, 2);
    }
    if (pos < 4)
    {
        return linearType(d, DataType::kFLOAT, 2);
    }
    return linearType(d, mLeave ? DataType::kHALF : DataType::kFLOAT, 2);
}

int32_t SenseNovaMhcPlugin::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    if (in == nullptr || out == nullptr || nbInputs != numInputs() || nbOutputs != numOutputs())
    {
        LOG_ERROR("SenseNovaMhcPlugin: unexpected input or output count");
        return -1;
    }
    if (mMode == kModeTap)
    {
        return in[0].desc.dims.d[1] == mHidden ? 0 : -1;
    }
    int32_t const residualCols = mSingleStream ? mHidden : 2 * mHidden;
    bool ok = in[0].desc.dims.d[1] == residualCols;
    if (mMode == kModeRoute)
    {
        ok = ok && in[1].desc.dims.d[0] == 8 && in[1].desc.dims.d[1] == 2 * mHidden && in[2].desc.dims.d[0] == 8 && in[3].desc.dims.d[0] == mHidden;
    }
    else
    {
        ok = ok && in[1].desc.dims.d[1] == mHidden && in[2].desc.dims.d[1] == 2 && in[3].desc.dims.d[1] == 4;
    }
    if (!ok)
    {
        LOG_ERROR("SenseNovaMhcPlugin: tensor shapes do not match the hidden size");
        return -1;
    }
    return 0;
}

size_t SenseNovaMhcPlugin::getWorkspaceSize(DynamicPluginTensorDesc const* /* inputs */, int32_t /* nbInputs */,
    DynamicPluginTensorDesc const* /* outputs */, int32_t /* nbOutputs */) const noexcept
{
    return 0;
}

int32_t SenseNovaMhcPlugin::enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* /* outputDesc */, void const* const* inputs,
    void* const* outputs, void* /* workspace */, cudaStream_t stream) noexcept
{
    if (inputDesc == nullptr || inputs == nullptr || outputs == nullptr)
    {
        LOG_ERROR("SenseNovaMhcPlugin: null descriptors or buffers");
        return -1;
    }
    for (int32_t i = 0; i < numInputs(); ++i)
    {
        if (inputs[i] == nullptr)
        {
            LOG_ERROR("SenseNovaMhcPlugin: null input buffer %d", i);
            return -1;
        }
    }
    for (int32_t i = 0; i < numOutputs(); ++i)
    {
        if (outputs[i] == nullptr)
        {
            LOG_ERROR("SenseNovaMhcPlugin: null output buffer %d", i);
            return -1;
        }
    }
    int64_t const tokens = inputDesc[0].dims.d[0];
    if (mMode == kModeTap)
    {
        dumpHidden("tap", inputs[0], tokens, mHidden, stream, mTag);
        cudaMemcpyAsync(outputs[0], inputs[0], static_cast<size_t>(tokens) * mHidden * sizeof(__half), cudaMemcpyDeviceToDevice, stream);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if (mMode == kModeRoute && mSingleStream)
    {
        dumpHidden("enter", inputs[0], tokens, mHidden, stream);
    }
    if (mMode == kModeRoute)
    {
        kernel::launchSenseNovaMhcRoute(inputs[0], mSingleStream != 0, static_cast<float const*>(inputs[1]), static_cast<float const*>(inputs[2]),
            static_cast<float const*>(inputs[3]), static_cast<__half*>(outputs[0]), static_cast<float*>(outputs[1]), static_cast<float*>(outputs[2]), tokens,
            mHidden, mIterations, mPreScale, mEps, stream);
    }
    else
    {
        kernel::launchSenseNovaMhcMerge(inputs[0], mSingleStream != 0, static_cast<__half const*>(inputs[1]), static_cast<float const*>(inputs[2]),
            static_cast<float const*>(inputs[3]), outputs[0], mLeave != 0, tokens, mHidden, stream);
        if (mLeave)
        {
            dumpHidden("leave", outputs[0], tokens, mHidden, stream);
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int32_t SenseNovaMhcPlugin::onShapeChange(
    PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    return (in != nullptr && out != nullptr && nbInputs == numInputs() && nbOutputs == numOutputs()) ? 0 : -1;
}

IPluginV3* SenseNovaMhcPlugin::attachToContext(IPluginResourceContext* /* context */) noexcept
{
    return clone();
}

PluginFieldCollection const* SenseNovaMhcPlugin::getFieldsToSerialize() noexcept
{
    mData.clear();
    mData.emplace_back("mode", &mMode, PluginFieldType::kINT32, 1);
    mData.emplace_back("hidden", &mHidden, PluginFieldType::kINT32, 1);
    mData.emplace_back("iterations", &mIterations, PluginFieldType::kINT32, 1);
    mData.emplace_back("singleStream", &mSingleStream, PluginFieldType::kINT32, 1);
    mData.emplace_back("leave", &mLeave, PluginFieldType::kINT32, 1);
    mData.emplace_back("preScale", &mPreScale, PluginFieldType::kFLOAT32, 1);
    mData.emplace_back("eps", &mEps, PluginFieldType::kFLOAT32, 1);
    mData.emplace_back("tag", &mTag, PluginFieldType::kINT32, 1);
    mFields.nbFields = static_cast<int32_t>(mData.size());
    mFields.fields = mData.data();
    return &mFields;
}

std::vector<PluginField> SenseNovaMhcPluginCreator::mAttributes;

SenseNovaMhcPluginCreator::SenseNovaMhcPluginCreator()
{
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    mAttributes.clear();
    for (char const* name : {"mode", "hidden", "iterations", "singleStream", "leave", "tag"})
    {
        mAttributes.emplace_back(name, nullptr, PluginFieldType::kINT32, 1);
    }
    for (char const* name : {"preScale", "eps"})
    {
        mAttributes.emplace_back(name, nullptr, PluginFieldType::kFLOAT32, 1);
    }
    mFields.nbFields = static_cast<int32_t>(mAttributes.size());
    mFields.fields = mAttributes.data();
}

char const* SenseNovaMhcPluginCreator::getPluginName() const noexcept
{
    return kPluginName;
}

char const* SenseNovaMhcPluginCreator::getPluginVersion() const noexcept
{
    return kPluginVersion;
}

PluginFieldCollection const* SenseNovaMhcPluginCreator::getFieldNames() noexcept
{
    return &mFields;
}

char const* SenseNovaMhcPluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void SenseNovaMhcPluginCreator::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace != nullptr ? pluginNamespace : "";
}

IPluginV3* SenseNovaMhcPluginCreator::createPlugin(
    char const* name, PluginFieldCollection const* fc, TensorRTPhase /* phase */) noexcept
{
    if (name == nullptr || fc == nullptr || (fc->nbFields > 0 && fc->fields == nullptr))
    {
        LOG_ERROR("SenseNovaMhcPluginCreator: invalid arguments");
        return nullptr;
    }
    try
    {
        std::map<std::string, PluginField const*> byName;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (field.name == nullptr || field.data == nullptr || field.length != 1 || !byName.emplace(field.name, &field).second)
            {
                throw std::invalid_argument("SenseNovaMhcPlugin: attributes must be unique named scalars");
            }
        }
        if (byName.size() != 8)
        {
            throw std::invalid_argument("SenseNovaMhcPlugin: unknown or missing attributes");
        }
        auto intField = [&](char const* key) {
            auto it = byName.find(key);
            if (it == byName.end() || it->second->type != PluginFieldType::kINT32)
            {
                throw std::invalid_argument(std::string("SenseNovaMhcPlugin: missing INT32 attribute ") + key);
            }
            return *static_cast<int32_t const*>(it->second->data);
        };
        auto floatField = [&](char const* key) {
            auto it = byName.find(key);
            if (it == byName.end() || it->second->type != PluginFieldType::kFLOAT32)
            {
                throw std::invalid_argument(std::string("SenseNovaMhcPlugin: missing FLOAT32 attribute ") + key);
            }
            return *static_cast<float const*>(it->second->data);
        };
        auto* plugin = new SenseNovaMhcPlugin(name, intField("mode"), intField("hidden"), intField("iterations"), intField("singleStream"),
            intField("leave"), floatField("preScale"), floatField("eps"), intField("tag"));
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& error)
    {
        LOG_ERROR("SenseNovaMhcPluginCreator: creation failed: %s", error.what());
        return nullptr;
    }
}

} // namespace trt_edgellm::plugins
