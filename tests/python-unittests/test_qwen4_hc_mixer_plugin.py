# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Qwen4HcMixerPlugin against the FP32 reference (``_qwen4_hc_mixer_eager``) and the module path.

* Token counts 1, 2, 7, 8 (fused small-batch kernels) and 9, 513, 1100 (cuBLAS path, one and several 512-token chunks),
  with and without the injection output.
* Residual streams at |x| ~ 60 (the final hidden state reaches |h| ~ 65), one all-zero stream (RMSNorm eps must keep it
  finite) and a poisoned output buffer (every output element must be written).
* The eager op equals the existing module path of ``Qwen4HyperMixer`` (no plugin) up to FP16 rounding.
Run: LLM_SDK_DIR=<repo> python3 -m pytest tests/python-unittests/test_qwen4_hc_mixer_plugin.py -v
"""

from __future__ import annotations

import pytest
from test_plugin_base import (DEPENDENCIES_AVAILABLE, IMPORT_ERROR, PluginRunner, pf_float32, pf_int32)

if DEPENDENCIES_AVAILABLE:
    import tensorrt as trt
    import torch

pytestmark = pytest.mark.skipif(not DEPENDENCIES_AVAILABLE, reason=f"TensorRT/torch CUDA not available: {IMPORT_ERROR}")

HC, H, R = 4, 2048, 256
W = HC * H
EPS = 1e-6


def _weights(inject: bool, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    rows = R + (HC if inject else 0)
    norm_w = (1.0 + 0.2 * torch.randn(W, generator=g)).half()
    down = (0.02 * torch.randn(rows, W, generator=g)).half()
    up_t = (0.05 * torch.randn(R, W, generator=g)).half()
    return norm_w.cuda(), down.cuda(), up_t.cuda()


def _inputs(tokens: int, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    x = (60.0 * torch.randn(tokens, W, generator=g)).half()
    x[-1, H:2 * H] = 0.0  # one all-zero stream
    return x.cuda()


def _build(inject: bool, max_tokens: int):
    norm_w, down, up_t = _weights(inject)
    runner = PluginRunner()
    outputs = ["mixed", "injection"] if inject else ["mixed"]
    runner.build(input_specs=[("x", trt.float16, (-1, W))],
                 output_names=outputs,
                 plugin_name="Qwen4HcMixerPlugin",
                 plugin_version="1",
                 plugin_fields=[pf_int32("hc", HC), pf_int32("hidden", H), pf_int32("rank", R),
                                pf_int32("inject", int(inject)), pf_float32("eps", EPS)],
                 profiles={"x": ((1, W), (8, W), (max_tokens, W))},
                 constant_specs=[("norm_weight", trt.float16, (W, ), norm_w.cpu()),
                                 ("down_inj", trt.float16, tuple(down.shape), down.cpu()),
                                 ("up_t", trt.float16, (R, W), up_t.cpu())],
                 plugin_input_order=["x", "norm_weight", "down_inj", "up_t"])
    return runner, (norm_w, down, up_t)


@pytest.mark.parametrize("inject", [True, False])
def test_plugin_matches_reference(inject):
    from tensorrt_edgellm.models.ops import _qwen4_hc_mixer_eager
    runner, (norm_w, down, up_t) = _build(inject, max_tokens=1100)
    for tokens in (1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 513, 1100):
        x = _inputs(tokens, seed=tokens)
        mixed = torch.full((tokens, H), float("nan"), dtype=torch.float16, device="cuda")  # poisoned
        tensors = {"x": x, "mixed": mixed}
        if inject:
            tensors["injection"] = torch.full((tokens, HC), float("nan"), dtype=torch.float16, device="cuda")
        runner.execute(tensors)
        ref_mixed, ref_inj = _qwen4_hc_mixer_eager(x, norm_w, down, up_t, HC, H, R, int(inject), EPS)
        assert torch.isfinite(mixed).all(), f"T={tokens}: non-finite or unwritten mixed output"
        err = (mixed.float() - ref_mixed.float()).abs().max().item()
        assert err < 4e-3 * max(1.0, ref_mixed.float().abs().max().item()), f"T={tokens}: max|err| {err}"
        if inject:
            inj = tensors["injection"]
            assert torch.isfinite(inj).all(), f"T={tokens}: non-finite or unwritten injection"
            assert (inj.float() - ref_inj.float()).abs().max().item() < 4e-3, f"T={tokens}: injection mismatch"


def test_eager_op_matches_module_path():
    """The plugin's math (eager op) equals Qwen4HyperMixer's ONNX-op path (separate norm, linears, gates)."""
    from tensorrt_edgellm.config import ModelConfig
    from tensorrt_edgellm.models.qwen4.modeling_qwen4 import Qwen4HyperMixer
    cfg = ModelConfig(model_type="qwen4_moe_text", hidden_size=H, num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=1, intermediate_size=128, head_dim=32, rms_norm_eps=EPS, vocab_size=100,
                      rope_theta=1e7, max_position_embeddings=128, default_attention_scale=1.0,
                      qwen4_cfg={"hc_count": HC, "hc_lowrank": R})
    torch.manual_seed(3)
    m = Qwen4HyperMixer(cfg, "mix", True).cuda()
    with torch.no_grad():
        m.hc_norm.weight.copy_((0.2 * torch.randn(W)).half())
        for lin in (m.input_mix_weight_down, m.input_mix_weight_up, m.block_inject_weight):
            lin.weight.copy_((0.03 * torch.randn_like(lin.weight.float())).half())
    x = _inputs(5, seed=9)
    with torch.no_grad():
        ref_mixed, ref_inj = m(x)
        m.prepare_plugin()
        got_mixed, got_inj = m(x)
    assert torch.isfinite(got_mixed).all() and torch.isfinite(got_inj).all()
    torch.testing.assert_close(got_mixed.float(), ref_mixed.float(), rtol=2e-2, atol=1e-2)
    torch.testing.assert_close(got_inj.float(), ref_inj.float(), rtol=1e-2, atol=5e-3)
