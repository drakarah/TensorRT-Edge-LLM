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

#include <NvInferRuntime.h>
#include <cublas_v2.h>

#include <string>
#include <vector>

namespace trt_edgellm::plugins
{

//! Qwen4 hyper-connection mixer (``Qwen4MoeTextGatedResidual``) as one plugin.
//!
//! Inputs:  x [T, hc*hidden] (or [B, S, hc*hidden]) FP16, normWeight [hc*hidden] FP16 (1 + w, folded at export),
//!          downInj [rank (+ hc with inject), hc*hidden] FP16, upT [rank, hc*hidden] FP16 (the up weight transposed).
//! Outputs: mixed [T, hidden] FP16, and with inject: injection [T, hc] FP16.
//! Attributes: hc, hidden, rank, inject (0/1), eps, weight_bits (16 default; 8 = INT8 weights: inputs become
//!          x, normWeight, downInj INT8, downScale FP16 [rows], upT INT8, upScale FP16 [hc*hidden]).
//! Up to kHcMixerSmallMaxTokens tokens the fused small-batch kernels run (each weight read once for all tokens; decode and
//! speculative verify); above, the two GEMMs run on cuBLAS in chunks of 512 tokens with small elementwise kernels.
class Qwen4HcMixerPlugin : public nvinfer1::IPluginV3,
                           public nvinfer1::IPluginV3OneCore,
                           public nvinfer1::IPluginV3OneBuild,
                           public nvinfer1::IPluginV3OneRuntime
{
public:
    Qwen4HcMixerPlugin(std::string const& name, int32_t hc, int32_t hidden, int32_t rank, int32_t inject, float eps,
        int32_t weightBits = 16);
    ~Qwen4HcMixerPlugin() override;
    Qwen4HcMixerPlugin(Qwen4HcMixerPlugin const&) = delete;
    Qwen4HcMixerPlugin& operator=(Qwen4HcMixerPlugin const&) = delete;

    nvinfer1::IPluginCapability* getCapabilityInterface(nvinfer1::PluginCapabilityType type) noexcept override;
    nvinfer1::IPluginV3* clone() noexcept override;

    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    char const* getPluginNamespace() const noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept;

    int32_t getNbOutputs() const noexcept override;
    int32_t getOutputDataTypes(nvinfer1::DataType* outputTypes, int32_t nbOutputs, nvinfer1::DataType const* inputTypes,
        int32_t nbInputs) const noexcept override;
    int32_t getOutputShapes(nvinfer1::DimsExprs const* inputs, int32_t nbInputs, nvinfer1::DimsExprs const* shapeInputs,
        int32_t nbShapeInputs, nvinfer1::DimsExprs* outputs, int32_t nbOutputs,
        nvinfer1::IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, nvinfer1::DynamicPluginTensorDesc const* inOut, int32_t nbInputs,
        int32_t nbOutputs) noexcept override;
    int32_t configurePlugin(nvinfer1::DynamicPluginTensorDesc const* in, int32_t nbInputs,
        nvinfer1::DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override;
    size_t getWorkspaceSize(nvinfer1::DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
        nvinfer1::DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept override;

    int32_t enqueue(nvinfer1::PluginTensorDesc const* inputDesc, nvinfer1::PluginTensorDesc const* outputDesc,
        void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override;
    int32_t onShapeChange(nvinfer1::PluginTensorDesc const* in, int32_t nbInputs, nvinfer1::PluginTensorDesc const* out,
        int32_t nbOutputs) noexcept override;
    nvinfer1::IPluginV3* attachToContext(nvinfer1::IPluginResourceContext* context) noexcept override;
    nvinfer1::PluginFieldCollection const* getFieldsToSerialize() noexcept override;

    //! Workspace bytes for `maxTokens` tokens (also used by the unit test).
    static size_t workspaceBytes(
        int64_t maxTokens, int32_t hc, int32_t hidden, int32_t rank, int32_t inject, int32_t weightBits = 16) noexcept;

private:
    bool shapesValid(nvinfer1::Dims const& x, nvinfer1::Dims const& normWeight, nvinfer1::Dims const& downInj,
        nvinfer1::Dims const& upT) const noexcept;
    int32_t nbInputsExpected() const noexcept
    {
        return mWeightBits == 8 ? 6 : 4;
    }
    int32_t upIndex() const noexcept
    {
        return mWeightBits == 8 ? 4 : 3;
    }
    nvinfer1::DataType inputType(int32_t i) const noexcept;
    bool scalesValid(nvinfer1::Dims const* in) const noexcept;
    bool allShapesValid(nvinfer1::DynamicPluginTensorDesc const* in, bool useMax) const noexcept;
    bool allShapesValidRt(nvinfer1::PluginTensorDesc const* in) const noexcept;
    int32_t downRows() const noexcept
    {
        return mRank + (mInject ? mHc : 0);
    }

    std::string mLayerName;
    std::string mNamespace;
    int32_t mHc{4};
    int32_t mHidden{2048};
    int32_t mRank{256};
    int32_t mInject{1};
    float mEps{1e-6F};
    int32_t mWeightBits{16}; //!< 16: FP16 weights; 8: per-row INT8 weights with FP16 scales (6 inputs)
    cublasHandle_t mCublas{nullptr};
    std::vector<nvinfer1::PluginField> mFieldsToSerialize;
    nvinfer1::PluginFieldCollection mFields{};
};

class Qwen4HcMixerPluginCreator : public nvinfer1::IPluginCreatorV3One
{
public:
    Qwen4HcMixerPluginCreator();

    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    nvinfer1::PluginFieldCollection const* getFieldNames() noexcept override;
    char const* getPluginNamespace() const noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept;
    nvinfer1::IPluginV3* createPlugin(
        char const* name, nvinfer1::PluginFieldCollection const* fc, nvinfer1::TensorRTPhase phase) noexcept override;

private:
    std::vector<nvinfer1::PluginField> mAttributes;
    nvinfer1::PluginFieldCollection mFields{};
    std::string mNamespace;
};

} // namespace trt_edgellm::plugins
