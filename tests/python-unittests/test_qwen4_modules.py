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
"""Qwen4 export modules against the transformers reference (``modeling_qwen4_moe``).

* ``Qwen4HyperMixer`` (mix + combine) against ``Qwen4MoeTextGatedResidual``, including large-magnitude residual
  streams (the final hidden state reaches |h| ~ 65) and an all-zero stream (RMSNorm with eps must stay finite).
* The PLE layer's gate / value / norm path (everything except the conv, which is a plugin covered by
  ``test_causal_conv1d_plugin.py``) against ``Qwen4MoeTextPLELayer`` with the conv replaced by its reference,
  including exactly-zero gates (``sign(0)``) and huge dot products.
* The expanded width-10 PLE kernel against ``torch.nn.functional.conv1d(..., dilation=3)``.
The transformers comparison is skipped when the installed transformers has no ``qwen4_moe`` (use
``PYTHONPATH=<transformers main>``); the kernel-expansion test always runs.
"""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn.functional as F

try:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as HF
except ImportError:  # pragma: no cover
    HF = None

from tensorrt_edgellm.config import ModelConfig
from tensorrt_edgellm.models.qwen4.modeling_qwen4 import (Qwen4HyperMixer,
                                                          Qwen4PLE)

H, HC, LR = 64, 4, 16
EPS = 1e-6


def _cfg() -> ModelConfig:
    return ModelConfig(model_type="qwen4_moe_text",
                       hidden_size=H,
                       num_hidden_layers=1,
                       num_attention_heads=2,
                       num_key_value_heads=1,
                       intermediate_size=128,
                       head_dim=32,
                       rms_norm_eps=EPS,
                       vocab_size=100,
                       rope_theta=1e7,
                       max_position_embeddings=128,
                       default_attention_scale=1.0,
                       qwen4_cfg={
                           "hc_count": HC,
                           "hc_lowrank": LR,
                           "ple_embed_dim": H,
                           "ple_conv_kernel_size": 4,
                           "ngram_size": 3,
                       })


def _hf_cfg():
    return types.SimpleNamespace(hc_count=HC,
                                 hidden_size=H,
                                 hc_lowrank=LR,
                                 rms_norm_eps=EPS,
                                 ple_embed_dim=H,
                                 ple_conv_kernel_size=4,
                                 ngram_size=3,
                                 heads_per_ngram=8,
                                 vocab_size=100,
                                 ngram_vocab_size_base=1000,
                                 seed=1,
                                 eos_token_id=0,
                                 make_ngram_vocab_size_divisible_by=512)


def _copy(dst_linear, src_linear):
    """Copy a reference weight into our FP16 linear (the engine runs these projections in fp16)."""
    dst_linear.weight = torch.nn.Parameter(src_linear.weight.detach().to(
        torch.float16).clone(),
                                           requires_grad=False)


def _fp32(module):
    for p in module.parameters():
        p.data = p.data.float()
    for name, b in module.named_buffers():
        if b.is_floating_point():
            b.data = b.data.float()
    return module


needs_hf = pytest.mark.skipif(HF is None,
                              reason="transformers without qwen4_moe")


@needs_hf
@pytest.mark.parametrize("scale", [1.0, 60.0])
def test_hyper_mixer_matches_transformers(scale):
    torch.manual_seed(0)
    ref = HF.Qwen4MoeTextGatedResidual(_hf_cfg()).float()
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0, 0.2)
    ours = Qwen4HyperMixer(_cfg(), "mix", True)
    ours.hc_norm.weight = torch.nn.Parameter(ref.hc_norm.weight.detach().half().clone(), requires_grad=False)
    _copy(ours.input_mix_weight_down, ref.input_mix_weight_down)
    _copy(ours.input_mix_weight_up, ref.input_mix_weight_up)
    _copy(ours.block_inject_weight, ref.block_inject_weight)
    x = torch.randn(7, HC * H) * scale
    x[3, H:2 * H] = 0.0  # one all-zero stream
    x = x.half().float()  # same input on both sides
    mixed_ref, hyper_ref, inj_ref = ref(x)
    mixed, inj = ours(x.half())
    assert torch.isfinite(mixed).all() and torch.isfinite(inj).all()
    torch.testing.assert_close(mixed.float(), mixed_ref, rtol=2e-2, atol=1e-2)
    torch.testing.assert_close(inj.float(), inj_ref, rtol=1e-2, atol=5e-3)
    out = torch.randn(7, H).half().float()
    combined_ref = hyper_ref + (out.unsqueeze(-2) * inj_ref.unsqueeze(-1)).flatten(-2)
    torch.testing.assert_close(ours.combine(x.half(), out.half(), inj).float(), combined_ref, rtol=1e-2, atol=5e-2)


@needs_hf
def test_final_mixer_without_injection():
    ours = Qwen4HyperMixer(_cfg(), "final", False)
    assert ours.block_inject_weight is None
    mixed, inj = ours(torch.randn(3, HC * H).half())
    assert inj is None and mixed.shape == (3, H)


@needs_hf
@pytest.mark.parametrize("zero_gate", [False, True])
def test_ple_gate_path_matches_transformers(zero_gate):
    """Everything of the PLE layer except the conv; the conv is replaced by the same reference on both sides."""
    torch.manual_seed(1)
    ref = HF.Qwen4MoeTextPLELayer(_hf_cfg(), layer_idx=1, ple_layer_index=0).float()
    with torch.no_grad():
        for n, p in ref.named_parameters():
            if "ngram_embedding" not in n:
                p.normal_(0, 0.2)
    ours = Qwen4PLE(_cfg(), "ple")
    _copy(ours.key_proj, ref.key_proj)
    _copy(ours.value_proj, ref.value_proj)
    for name in ("norm_key", "norm_query", "norm_conv"):
        getattr(ours, name).weight = torch.nn.Parameter(getattr(ref, name).weight.detach().half().clone(),
                                                        requires_grad=False)
    T = 6
    emb = torch.randn(T, H).half().float()
    hidden = (torch.randn(T, HC * H) * 3).half().float()
    if zero_gate:
        ours.key_proj.weight.data.zero_()  # key = norm(0) = 0 -> gate exactly 0 -> sign(0)
        with torch.no_grad():
            ref.key_proj.weight.zero_()

    # Reference: transformers forward with the embedding and conv bypassed.
    key = ref.norm_key(ref.key_proj(emb)).unflatten(-1, (HC, H))
    value = ref.value_proj(emb)
    query = ref.norm_query(hidden).unflatten(-1, (HC, H))
    gate = (key * query).sum(-1, keepdim=True) / H**0.5
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gv = (torch.sigmoid(gate) * value.unsqueeze(-2))
    gvn_ref = ref.norm_conv(gv.flatten(-2))
    gv_ref = gv.flatten(-2)

    # Ours, with the conv plugin call intercepted (identity conv) to compare the pre-conv tensors.
    import tensorrt_edgellm.models.qwen4.modeling_qwen4 as mq
    captured = {}

    def fake_conv(x, w, b, state, *a, **k):
        captured["x"] = x
        return torch.zeros_like(x), state, None

    orig = mq.causal_conv1d
    mq.causal_conv1d = fake_conv
    try:
        out, _ = ours.forward_ragged(hidden.half(), emb.half(), torch.zeros(1, HC * H, 10).half(), ours.expanded_conv_weight(),
                                     query_lengths=None, query_start_offsets=None, state_indices=None,
                                     execution_phase_marker=None, context_sequence_count_carrier=None)
    finally:
        mq.causal_conv1d = orig
    assert torch.isfinite(out).all()
    torch.testing.assert_close(captured["x"].float(), gvn_ref, rtol=2e-2, atol=2e-2)
    # silu(0) = 0, so the output is exactly the gated value.
    torch.testing.assert_close(out.float(), gv_ref, rtol=2e-2, atol=1e-2)
    if zero_gate:
        torch.testing.assert_close(out.float(), (0.5 * value.unsqueeze(-2)).expand(T, HC, H).flatten(-2),
                                   rtol=2e-2, atol=1e-2)


def test_expanded_ple_kernel_equals_dilated_conv():
    torch.manual_seed(2)
    ple = Qwen4PLE(_cfg(), "ple")
    ple.conv1d.weight = torch.randn(HC * H, 1, 4)
    w10 = ple.expanded_conv_weight()
    assert w10.shape == (HC * H, 1, 10)
    x = torch.randn(1, HC * H, 25)
    ref = F.conv1d(F.pad(x, (9, 0)), ple.conv1d.weight, dilation=3, groups=HC * H)
    got = F.conv1d(F.pad(x, (9, 0)), w10, groups=HC * H)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_gdn_output_gate_is_sigmoid_for_qwen4_and_silu_by_default():
    """Qwen4's gated GDN norm uses output_gate_type (sigmoid); the Qwen3.5 default stays SiLU (regression: the
    Qwen3.5 SiLU gate in a Qwen4 engine cost 0.25-0.38 nats of top-20 log-prob after one layer)."""
    from tensorrt_edgellm.config import GdnConfig
    from tensorrt_edgellm.models.qwen3_5.modeling_qwen3_5_text import GdnMixer
    from tensorrt_edgellm.models.qwen4.modeling_qwen4 import Qwen4DecoderLayer
    cfg = _cfg()
    cfg.qwen4_cfg.update({"output_gate_type": "sigmoid", "hidden_act": "silu"})
    gc = GdnConfig(num_key_heads=2, num_value_heads=4, key_head_dim=16, value_head_dim=16, conv_kernel=4)
    z = torch.linspace(-4, 4, 9)
    assert torch.allclose(GdnMixer(cfg, gc, "x")._output_gate(z), F.silu(z))
    layer = Qwen4DecoderLayer(cfg, gc, 0, "gdn", has_ple=False)
    assert layer.linear_attn.output_gate_act == "sigmoid"
    assert torch.allclose(layer.linear_attn._output_gate(z), torch.sigmoid(z))


def test_mtp_input_fusion_matches_sglang_formula():
    """Qwen4 MTP input fusion vs SGLang Qwen4ExpForCausalLMMTP._fuse_residual_linear_shared: e = fc_embedding(gnorm(emb))
    broadcast over the streams, plus fc_hidden applied per stream to gnorm_{4H}(hidden) (one norm over all 4 streams)."""
    from tensorrt_edgellm.models.qwen4.modeling_qwen4_mtp import Qwen4MtpDraftModel
    cfg = _cfg()
    cfg.qwen4_cfg.update({"indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 16})
    torch.manual_seed(5)
    m = Qwen4MtpDraftModel.__new__(Qwen4MtpDraftModel)
    torch.nn.Module.__init__(m)
    from tensorrt_edgellm.models.qwen4.modeling_qwen4_mtp import GemmaRMSNorm
    m.hc = HC
    m.pre_fc_norm_embedding = GemmaRMSNorm(H, EPS)
    m.pre_fc_norm_hidden = GemmaRMSNorm(HC * H, EPS)
    m.fc_embedding = torch.nn.Linear(H, H, bias=False)
    m.fc_hidden = torch.nn.Linear(H, H, bias=False)
    with torch.no_grad():
        m.pre_fc_norm_embedding.weight.copy_(0.1 * torch.randn(H))
        m.pre_fc_norm_hidden.weight.copy_(0.1 * torch.randn(HC * H))
    m = m.float()
    T = 5
    emb = torch.randn(T, H)
    hidden = 30 * torch.randn(T, HC * H)
    hidden[2] = 0.0  # all-zero residual row: the norm must stay finite
    got = m.fuse_inputs(emb, hidden)

    def gnorm(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * (1 + w)
    e = m.fc_embedding(gnorm(emb, m.pre_fc_norm_embedding.weight))
    h = gnorm(hidden, m.pre_fc_norm_hidden.weight).view(T, HC, H)
    ref = (e.unsqueeze(-2) + m.fc_hidden(h)).view(T, HC * H)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)
