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
"""
Qwen4-35B-A3B (``qwen4_moe_text``): Qwen3.5-MoE hybrid stack plus hyper-connections and the n-gram PLE.

Semantics follow transformers ``modeling_qwen4_moe.py`` (``Qwen4MoeTextGatedResidual``, ``Qwen4MoeTextPLELayer``,
``Qwen4MoeTextDecoderLayer``, ``Qwen4MoeTextModel``):

* Residual = ``hc_count`` (4) parallel streams, token-major ``[T, 4 * H]`` (stream-major inside a token), initialised as
  4 copies of the token embedding.
* Before every mixer and every MoE block a hyper-connection mixer (``GatedResidual``): grouped RMSNorm (1 + w) over each
  stream, ``down`` (4H -> 256) / 4, SiLU, ``up`` (256 -> 4H), sigmoid gate times the normed streams, mean over the 4
  streams = block input; injection weights ``2 * sigmoid(inject(normed) / 4)`` [T, 4]; after the block every stream adds
  ``block_out * inject``. There are no per-layer RMSNorms; the final norm is a mixer without injection.
* Layer index 1 (config ``ple_layer_ids`` is 1-based) adds the n-gram PLE output to the residual before its attention
  mixer. The hashed n-gram rows (16 heads x 128 dims = 2048 per token) are gathered by the RUNTIME from the FP8 table on
  disk and arrive as the engine input ``ngram_embeds`` [T, 2048]; the graph applies key/value projections, the
  per-stream gate, the norm and the depthwise causal conv (kernel 4, dilation 3, SiLU) whose state is one extra
  conv-state slot (``conv_state_{Ng}``) of the hybrid cache.
* Conv states: the hybrid cache has one conv width for every state layer, so all conv states are width 10: the GDN
  convs are zero-padded on the left (taps 0..5 zero) and the PLE conv's dilated kernel is expanded to taps 0, 3, 6, 9.
* Sparse attention (QSA) layers run as dense gated attention in this first version (exact while the context is at most
  ``indexer_budget`` = 2048 tokens: QSA keeps every block below that). The indexer weights are loaded but unused.

Checkpoint: a flat ``qwen4_moe_text`` directory with GPTQ INT4 experts / dense projections and FP16 everything else
(assembled by ``tools/qwen4/assemble_ckpt.py`` in the notes repo).
"""

import itertools
import logging
import os
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import LAYER_GDN, GdnConfig, ModelConfig
from ..default.modeling_default import OnnxSpec
from ..linear import make_linear
from ..ops import causal_conv1d, causal_conv1d_with_intermediate
from ..qwen3_5.modeling_qwen3_5_text import (GatedAttention, GdnMixer,
                                             Qwen3_5CausalLM)
from ..qwen3_moe.modeling_qwen3_moe import Qwen3SparseMoeBlock

__all__ = ["Qwen4CausalLM", "QWEN4_CONV_WIDTH"]

logger = logging.getLogger(__name__)

#: Parity debugging only (export time): QWEN4_DEBUG_ZERO=mlp,mixer replaces those block outputs with zeros.
_DEBUG_ZERO = set(filter(None, os.environ.get("QWEN4_DEBUG_ZERO", "").split(",")))

#: Uniform conv-state width of the hybrid cache for Qwen4 (PLE conv: (4 - 1) * 3 + 1 = 10 taps).
QWEN4_CONV_WIDTH = 10


def _grouped_rms_norm(x: torch.Tensor, weight: torch.Tensor, groups: int,
                      eps: float) -> torch.Tensor:
    """RMSNorm over each of ``groups`` equal slices of the last dim, scale (1 + w); fp32 math, input dtype out."""
    shape = x.shape
    xf = x.float().reshape(*shape[:-1], groups, shape[-1] // groups)
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    # Scale in the input dtype (as Qwen3_5RMSNorm): the exporter stores the folded (1 + w) constant as FP16, and a
    # strongly typed TensorRT network rejects an FP32 x FP16 multiply.
    return xf.reshape(shape).to(x.dtype) * (1.0 + weight.to(x.dtype))


class Qwen4GroupedRMSNorm(nn.Module):
    """(1 + w) RMSNorm applied per group of ``group_size`` features (weight over all features)."""

    def __init__(self, size: int, group_size: int, eps: float) -> None:
        super().__init__()
        self.groups = size // group_size
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(size, dtype=torch.float16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _grouped_rms_norm(x, self.weight, self.groups, self.eps)


class Qwen4HyperMixer(nn.Module):
    """``Qwen4MoeTextGatedResidual``: 4-stream mix in, injection weights out."""

    def __init__(self, config: ModelConfig, prefix: str,
                 use_combine: bool) -> None:
        super().__init__()
        q = config.qwen4_cfg
        self.hc = q["hc_count"]
        self.hidden = config.hidden_size
        hc_hidden = self.hc * self.hidden
        self.hc_norm = Qwen4GroupedRMSNorm(hc_hidden, self.hidden,
                                           config.rms_norm_eps)
        self.input_mix_weight_down = make_linear(
            config,
            hc_hidden,
            q["hc_lowrank"],
            module_name=f"{prefix}.input_mix_weight_down")
        self.input_mix_weight_up = make_linear(
            config,
            q["hc_lowrank"],
            hc_hidden,
            module_name=f"{prefix}.input_mix_weight_up")
        self.block_inject_weight = (make_linear(
            config,
            hc_hidden,
            self.hc,
            module_name=f"{prefix}.block_inject_weight")
                                    if use_combine else None)

    def prepare_plugin(self) -> None:
        """Build the Qwen4HcMixerPlugin operands after the weights are loaded: (1 + w) norm weight, the down and inject
        weights stacked into one [rank (+ hc), 4H] matrix, the up weight transposed to [rank, 4H] (FP16)."""
        w_down = self.input_mix_weight_down.weight.detach().to(torch.float16)
        if self.block_inject_weight is not None:
            w_down = torch.cat([w_down, self.block_inject_weight.weight.detach().to(torch.float16)], dim=0)
        self.register_buffer("plugin_norm_weight",
                             (1.0 + self.hc_norm.weight.detach().float()).to(torch.float16), persistent=False)
        self.register_buffer("plugin_down_inj", w_down.contiguous(), persistent=False)
        self.register_buffer("plugin_up_t",
                             self.input_mix_weight_up.weight.detach().to(torch.float16).t().contiguous(),
                             persistent=False)
        self.use_plugin = True
        # The plugin operands are copies: drop the original linears (~0.7 GB for 81 mixers; the full-model ONNX export
        # was OOM-killed at 29.7 GB RSS on the 30 GB Orin with them kept).
        self.has_inject = self.block_inject_weight is not None
        self.input_mix_weight_down = None
        self.input_mix_weight_up = None
        self.block_inject_weight = None

    def forward(self, x: torch.Tensor):
        """x [T, 4H] -> (mixed [T, H], injection [T, 4] or None)."""
        if getattr(self, "use_plugin", False):
            from ..ops import qwen4_hc_mixer, qwen4_hc_mixer_final
            eps = float(self.hc_norm.eps)
            if not self.has_inject:
                return qwen4_hc_mixer_final(x, self.plugin_norm_weight, self.plugin_down_inj, self.plugin_up_t,
                                            self.hc, self.hidden, self.plugin_up_t.shape[0], eps), None
            return qwen4_hc_mixer(x, self.plugin_norm_weight, self.plugin_down_inj, self.plugin_up_t, self.hc,
                                  self.hidden, self.plugin_up_t.shape[0], eps)
        normed = self.hc_norm(x)
        w = F.silu(self.input_mix_weight_down(normed) * (1.0 / self.hc))
        w = torch.sigmoid(self.input_mix_weight_up(w))
        mixed = (w * normed).unflatten(-1, (self.hc, self.hidden)).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed, None
        inj = 2.0 * torch.sigmoid(
            self.block_inject_weight(normed) * (1.0 / self.hc))
        return mixed, inj

    def combine(self, x: torch.Tensor, block_out: torch.Tensor,
                inj: torch.Tensor) -> torch.Tensor:
        """x [T, 4H] + block_out [T, H] * inj [T, 4] per stream."""
        add = block_out.unsqueeze(-2) * inj.unsqueeze(-1).to(block_out.dtype)
        return x + add.flatten(-2)


class Qwen4PleConvWeight(nn.Module):
    """Holds the PLE depthwise conv weight under the checkpoint key ``ple.conv1d.weight`` ([4H, 1, 4])."""

    def __init__(self, channels: int, kernel: int) -> None:
        super().__init__()
        self.register_buffer(
            "weight", torch.zeros(channels, 1, kernel, dtype=torch.float16))


class Qwen4PLE(nn.Module):
    """``Qwen4MoeTextPLELayer`` without the table: inputs are the gathered n-gram rows [T, ple_embed_dim]."""

    def __init__(self, config: ModelConfig, prefix: str) -> None:
        super().__init__()
        q = config.qwen4_cfg
        self.hc = q["hc_count"]
        self.hidden = config.hidden_size
        hc_hidden = self.hc * self.hidden
        ple_dim = q["ple_embed_dim"]
        self.kernel = q["ple_conv_kernel_size"]
        self.dilation = q["ngram_size"]
        self.key_proj = make_linear(config,
                                    ple_dim,
                                    hc_hidden,
                                    module_name=f"{prefix}.key_proj")
        self.value_proj = make_linear(config,
                                      ple_dim,
                                      self.hidden,
                                      module_name=f"{prefix}.value_proj")
        eps = config.rms_norm_eps
        self.norm_key = Qwen4GroupedRMSNorm(hc_hidden, self.hidden, eps)
        self.norm_query = Qwen4GroupedRMSNorm(hc_hidden, self.hidden, eps)
        self.norm_conv = Qwen4GroupedRMSNorm(hc_hidden, self.hidden, eps)
        self.conv1d = Qwen4PleConvWeight(hc_hidden, self.kernel)
        self.register_buffer("conv_bias",
                             torch.zeros(hc_hidden, dtype=torch.float16),
                             persistent=False)

    def expanded_conv_weight(self) -> torch.Tensor:
        """Dilated kernel [C,1,K] -> undilated [C,1,(K-1)*d+1] with the taps at 0, d, 2d, ..."""
        w = self.conv1d.weight
        width = (self.kernel - 1) * self.dilation + 1
        out = torch.zeros(w.shape[0],
                          1,
                          width,
                          dtype=w.dtype,
                          device=w.device)
        out[:, :, ::self.dilation] = w
        return out

    def forward_ragged(self, hidden: torch.Tensor, emb: torch.Tensor,
                       conv_state: torch.Tensor, conv_weight: torch.Tensor,
                       **kw) -> Tuple[torch.Tensor, torch.Tensor]:
        T = hidden.shape[0]
        key = self.norm_key(self.key_proj(emb)).reshape(
            T, self.hc, self.hidden)
        value = self.value_proj(emb)
        query = self.norm_query(hidden).reshape(T, self.hc, self.hidden)
        gate = (key.float() * query.float()).sum(dim=-1) * (self.hidden**-0.5)
        gate = torch.sqrt(gate.abs().clamp_min(1e-6)) * torch.sign(gate)
        gated = (torch.sigmoid(gate).to(value.dtype).unsqueeze(-1) *
                 value.unsqueeze(-2)).reshape(T, self.hc * self.hidden)
        gated_normed = self.norm_conv(gated)
        if kw.get("collect_intermediate_states"):
            conv_out, conv_state_out, intermediate = causal_conv1d_with_intermediate(
                gated_normed, conv_weight, self.conv_bias, conv_state, kw["query_lengths"], kw["query_start_offsets"],
                kw["state_indices"], stride=1, padding=conv_weight.shape[-1] - 1, dilation=1,
                groups=self.hc * self.hidden, execution_phase_marker=kw["execution_phase_marker"],
                context_sequence_count_carrier=kw["context_sequence_count_carrier"],
                tree_parent_ids=kw.get("tree_parent_ids"), tree_depths=kw.get("tree_depths"),
                use_ddtree_state=kw.get("tree_parent_ids") is not None)
            self._last_intermediate_conv = intermediate
            return gated + F.silu(conv_out), conv_state_out
        conv_out, conv_state_out, _ = causal_conv1d(
            gated_normed,
            conv_weight,
            self.conv_bias,
            conv_state,
            kw["query_lengths"],
            stride=1,
            padding=conv_weight.shape[-1] - 1,
            dilation=1,
            groups=self.hc * self.hidden,
            query_start_offsets=kw["query_start_offsets"],
            state_indices=kw["state_indices"],
            execution_phase_marker=kw["execution_phase_marker"],
            context_sequence_count_carrier=kw[
                "context_sequence_count_carrier"])
        return gated + F.silu(conv_out), conv_state_out


class Qwen4IndexerHolder(nn.Module):
    """Loads ``self_attn.indexer.*`` (unused by the dense-attention version)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        q = config.qwen4_cfg
        width = (q["indexer_n_heads"] + q["indexer_kv_heads"]) * q["indexer_head_dim"]
        self.index_qk_proj = nn.Module()
        self.index_qk_proj.register_buffer(
            "weight",
            torch.zeros(width, config.hidden_size, dtype=torch.float16))
        self.q_layernorm = nn.Module()
        self.q_layernorm.register_buffer(
            "weight",
            torch.zeros(q["indexer_head_dim"], dtype=torch.float16))
        self.k_layernorm = nn.Module()
        self.k_layernorm.register_buffer(
            "weight",
            torch.zeros(q["indexer_head_dim"], dtype=torch.float16))


class Qwen4DecoderLayer(nn.Module):

    def __init__(self, config: ModelConfig, gc: GdnConfig, layer_idx: int,
                 layer_type: str, has_ple: bool) -> None:
        super().__init__()
        self.layer_type = layer_type
        p = f"layers.{layer_idx}"
        self.attn_hyper_connection = Qwen4HyperMixer(
            config, f"{p}.attn_hyper_connection", True)
        self.mlp_hyper_connection = Qwen4HyperMixer(
            config, f"{p}.mlp_hyper_connection", True)
        if layer_type == LAYER_GDN:
            self.linear_attn = GdnMixer(config, gc, f"{p}.linear_attn")
            # Qwen4: gated output norm uses output_gate_type (sigmoid), not SiLU (transformers
            # Qwen4MoeTextRMSNormGated(activation=config.output_gate_type or config.hidden_act)).
            q = config.qwen4_cfg
            self.linear_attn.output_gate_act = q.get("output_gate_type") or q.get("hidden_act", "silu")
        else:
            self.self_attn = GatedAttention(config, layer_idx)
            self.self_attn.indexer = Qwen4IndexerHolder(config)
        self.mlp = Qwen3SparseMoeBlock(config, module_prefix=f"{p}.mlp")
        self.ple = Qwen4PLE(config, f"{p}.ple") if has_ple else None

    def forward_ragged(self, hidden: torch.Tensor, **kw):
        ple_conv_out = None
        if self.ple is not None:
            add, ple_conv_out = self.ple.forward_ragged(
                hidden, kw["ngram_embeds"], kw["ple_conv_state"],
                kw["ple_conv_weight"], **kw)
            hidden = hidden + add
        mixed, inj = self.attn_hyper_connection(hidden)
        if self.layer_type == LAYER_GDN:
            (out, conv_out, rec_out, int_conv,
             int_rec) = self.linear_attn.forward_ragged(
                 mixed, kw["conv_state"], kw["recurrent_state"],
                 kw["query_start_offsets"], kw["query_lengths"],
                 kw["state_indices"], kw["execution_phase_marker"],
                 kw["context_sequence_count_carrier"],
                 tree_parent_ids=kw.get("tree_parent_ids"), tree_depths=kw.get("tree_depths"),
                 use_intermediate_state=bool(kw.get("collect_intermediate_states")))
            state = (conv_out, rec_out, int_conv, int_rec)
        else:
            out, present_kv = self.self_attn.forward_ragged(
                mixed, kw["past_key_value"], kw["rope_rotary_cos_sin"],
                kw["positions"], kw["query_start_offsets"],
                kw["query_lengths"], kw["past_lengths"],
                kw["attention_sequence_lengths"], kw["state_indices"],
                kw["execution_phase_marker"],
                kw["context_sequence_count_carrier"], kw["kv_page_table"],
                kw.get("skip_softmax_scale"),
                attention_position_ids=kw.get("attention_position_ids"),
                packed_attention_mask=kw.get("packed_attention_mask"),
                tree_parent_ids=kw.get("tree_parent_ids"),
                tree_depths=kw.get("tree_depths"),
                valid_tree_counts=kw.get("valid_tree_counts"))
            state = (present_kv, )
        out = out.reshape(hidden.shape[0], -1)
        if "mixer" in _DEBUG_ZERO:
            out = out * 0.0
        hidden = self.attn_hyper_connection.combine(hidden, out, inj)
        mixed, inj = self.mlp_hyper_connection(hidden)
        mlp_out = self.mlp(mixed)
        if "mlp" in _DEBUG_ZERO:
            mlp_out = mlp_out * 0.0
        hidden = self.mlp_hyper_connection.combine(hidden, mlp_out, inj)
        return hidden, state, ple_conv_out


class Qwen4Backbone(nn.Module):

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        gc = config.gdn_cfg
        assert gc is not None, "Qwen4 requires gdn_cfg"
        ple_layers = {i - 1 for i in config.qwen4_cfg["ple_layer_ids"]}
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            Qwen4DecoderLayer(config, gc, i, lt, i in ple_layers)
            for i, lt in enumerate(config.layer_types)
        ])
        self.hyper_connection_mixer = Qwen4HyperMixer(
            config, "hyper_connection_mixer", False)
        self.layer_types = config.layer_types
        self.hc = config.qwen4_cfg["hc_count"]


class Qwen4CausalLM(Qwen3_5CausalLM):
    """Qwen4 MoE causal LM (token-major ragged ABI of the Qwen3.5 hybrid family plus two inputs)."""

    def __init__(self, config: ModelConfig) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.model = Qwen4Backbone(config)
        self.lm_head = make_linear(config,
                                   config.hidden_size,
                                   config.vocab_size,
                                   bias=False,
                                   module_name="lm_head")
        self._conv_width_finalized = False

    # ------------------------------------------------------------------
    def materialize_checkpoint_defaults(self, device: str) -> None:
        super().materialize_checkpoint_defaults(device)

    def post_load_finalize(self) -> None:
        """Pad every GDN conv to the uniform width (zeros on the left) and build the expanded PLE kernel."""
        if self._conv_width_finalized:
            return
        if os.environ.get("QWEN4_DEBUG_NOPAD") == "1" and not any(l.ple is not None for l in self.model.layers):
            self._conv_width_finalized = True  # parity debugging: keep the native GDN conv width
            return
        gc = self.config.gdn_cfg
        for layer in self.model.layers:
            mixer = getattr(layer, "linear_attn", None)
            if mixer is not None:
                w = mixer.conv1d.weight
                pad = QWEN4_CONV_WIDTH - w.shape[-1]
                assert pad >= 0
                mixer.conv1d.weight = F.pad(w.to(torch.float16), (pad, 0))
                mixer.conv1d.bias = mixer.conv1d.bias.to(torch.float16)
                mixer.conv_kernel = QWEN4_CONV_WIDTH
            if layer.ple is not None:
                self.register_buffer("ple_conv_weight",
                                     layer.ple.expanded_conv_weight(),
                                     persistent=False)
                layer.ple.conv_bias = torch.zeros_like(
                    layer.ple.conv_bias, device=self.ple_conv_weight.device)
        gc.conv_kernel = QWEN4_CONV_WIDTH
        # Hyper-connection mixers as one plugin each (EDGELLM_QWEN4_HC_PLUGIN=1; default off until engine parity is shown).
        if os.environ.get("EDGELLM_QWEN4_HC_PLUGIN") == "1":
            for module in self.modules():
                if isinstance(module, Qwen4HyperMixer):
                    module.prepare_plugin()
        self._conv_width_finalized = True

    # ------------------------------------------------------------------
    def forward_ragged(self, inputs_embeds, past_key_values,
                       rope_rotary_cos_sin, positions, query_start_offsets,
                       query_lengths, past_lengths, attention_sequence_lengths,
                       state_indices, execution_phase_marker,
                       context_sequence_count_carrier, kv_page_table,
                       logits_indices, conv_states, recurrent_states,
                       skip_softmax_scale, ngram_embeds, ple_conv_state,
                       attention_position_ids=None, packed_attention_mask=None,
                       tree_parent_ids=None, tree_depths=None, valid_tree_counts=None):
        """Plain engine: (logits, kv, conv, rec, ple_conv). MTP base (config.mtp_base): additionally the 4-wide residual of
        every token before the final mixer (the MTP head's input) and the per-token intermediate conv/recurrent states of
        the GDN layers and the PLE conv (speculative verify rollback)."""
        from ..qwen3_5.modeling_qwen3_5_text import _is_mtp_base_export
        spec = _is_mtp_base_export(self.config)
        common = dict(
            rope_rotary_cos_sin=rope_rotary_cos_sin,
            positions=positions,
            query_start_offsets=query_start_offsets,
            query_lengths=query_lengths,
            past_lengths=past_lengths,
            attention_sequence_lengths=attention_sequence_lengths,
            state_indices=state_indices,
            execution_phase_marker=execution_phase_marker,
            context_sequence_count_carrier=context_sequence_count_carrier,
            kv_page_table=kv_page_table,
            skip_softmax_scale=skip_softmax_scale,
            ngram_embeds=ngram_embeds,
            ple_conv_state=ple_conv_state,
            ple_conv_weight=getattr(self, "ple_conv_weight", None),
            attention_position_ids=attention_position_ids,
            packed_attention_mask=packed_attention_mask,
            tree_parent_ids=tree_parent_ids,
            tree_depths=tree_depths,
            valid_tree_counts=valid_tree_counts,
            collect_intermediate_states=spec,
        )
        int_conv: List[torch.Tensor] = []
        int_rec: List[torch.Tensor] = []
        hidden = inputs_embeds.repeat(1, self.model.hc)
        present_kv: List[torch.Tensor] = []
        present_conv: List[torch.Tensor] = []
        present_rec: List[torch.Tensor] = []
        ple_conv_out = None
        a_idx = 0
        g_idx = 0
        for layer, lt in zip(self.model.layers, self.model.layer_types):
            if lt == LAYER_GDN:
                hidden, (c, r, ic, ir), p = layer.forward_ragged(
                    hidden,
                    conv_state=conv_states[g_idx],
                    recurrent_state=recurrent_states[g_idx],
                    **common)
                present_conv.append(c)
                present_rec.append(r)
                int_conv.append(ic)
                int_rec.append(ir)
                g_idx += 1
            else:
                hidden, (kv, ), p = layer.forward_ragged(
                    hidden, past_key_value=past_key_values[a_idx], **common)
                present_kv.append(kv)
                a_idx += 1
            if p is not None:
                ple_conv_out = p
        selected = torch.index_select(hidden, 0, logits_indices)
        mixed, _ = self.model.hyper_connection_mixer(selected)
        logits = self.lm_head(mixed).to(torch.float32)
        if not spec:
            return logits, present_kv, present_conv, present_rec, ple_conv_out
        ple_layer = next(l for l in self.model.layers if l.ple is not None)
        int_conv.append(ple_layer.ple._last_intermediate_conv)  # conv-only slot Ng comes after the GDN layers
        return logits, hidden, present_kv, present_conv, present_rec, ple_conv_out, int_conv, int_rec

    # ------------------------------------------------------------------
    @staticmethod
    def should_skip_checkpoint_key(key: str) -> bool:
        """With EDGELLM_STREAM_INT4_MOE=1 the routed experts never enter the torch model (streamed at export)."""
        from ...checkpoint import int4_moe_stream
        return int4_moe_stream.stream_requested() and int4_moe_stream.EXPERT_KEY.search(key) is not None

    def externalize_streamed_weights(self, onnx_path: str, model_dir: str) -> list:
        """Post-ONNX hook: rewire the INT4 MoE placeholders and stream the experts into the sidecar."""
        from ...checkpoint import int4_moe_stream
        if not int4_moe_stream.stream_requested():
            return []
        return int4_moe_stream.externalize_int4_moe_streamed(
            onnx_path, model_dir, "model.language_model.", self.config.quant.group_size,
            self.config.quant.gptq_zero_point_offset)

    def has_ple(self) -> bool:
        return any(layer.ple is not None for layer in self.model.layers)

    def onnx_export_spec(self) -> OnnxSpec:
        self.post_load_finalize()
        base = self._token_major_onnx_export_spec()
        if not self.has_ple():
            # Truncated models (parity tests) without the PLE layer: plain hybrid ABI.
            Na, Ng = self.config.num_attn_layers, self.config.num_gdn_layers
            wrapped = _make_qwen4_wrapper(self, Na, Ng, with_ple=False)
            wrapped.eval()
            return OnnxSpec(wrapped=wrapped,
                            args=tuple(base.args),
                            input_names=list(base.input_names),
                            output_names=list(base.output_names),
                            dynamic_shapes=list(base.dynamic_shapes))
        config = self.config
        Na = config.num_attn_layers
        Ng = config.num_gdn_layers
        device = next(itertools.chain(self.parameters(),
                                      self.buffers())).device
        tokens = base.args[0].shape[0]
        ngram_embeds = torch.zeros(tokens,
                                   config.qwen4_cfg["ple_embed_dim"],
                                   dtype=torch.float16,
                                   device=device)
        ple_conv_state = torch.zeros(4,
                                     config.qwen4_cfg["hc_count"] * config.hidden_size,
                                     QWEN4_CONV_WIDTH,
                                     dtype=self.CONV_STATE_DTYPE,
                                     device=device)
        args = tuple(base.args) + (ngram_embeds, ple_conv_state)
        input_names = list(base.input_names) + [
            "ngram_embeds", f"conv_state_{Ng}"
        ]
        output_names = list(base.output_names)
        # present_conv_state_{Ng} sits after the GDN conv states.
        insert_at = output_names.index(f"present_conv_state_{Ng - 1}") + 1
        output_names.insert(insert_at, f"present_conv_state_{Ng}")
        from ..qwen3_5.modeling_qwen3_5_text import _is_mtp_base_export
        spec = _is_mtp_base_export(config)
        if spec:  # the PLE conv's per-token intermediate state follows the GDN ones
            at = output_names.index(f"intermediate_conv_state_{Ng - 1}") + 1
            output_names.insert(at, f"intermediate_conv_state_{Ng}")
        dyn = list(base.dynamic_shapes)
        conv0 = base.input_names.index("conv_state_0")
        dyn.append({0: dyn[0][0]})  # ngram_embeds: physical tokens
        dyn.append({0: dyn[conv0][0]})  # same state_pool dim as the GDN states
        tree_inputs = [n for n in ("attention_position_ids", "packed_attention_mask", "tree_parent_ids",
                                   "tree_depths", "valid_tree_counts") if n in base.input_names]
        wrapped = _make_qwen4_wrapper(self, Na, Ng, spec=spec, tree_inputs=tree_inputs)
        wrapped.eval()
        return OnnxSpec(wrapped=wrapped,
                        args=args,
                        input_names=input_names,
                        output_names=output_names,
                        dynamic_shapes=dyn)


def _make_qwen4_wrapper(model: nn.Module, Na: int, Ng: int, with_ple: bool = True, spec: bool = False,
                        tree_inputs: "List[str] | None" = None) -> nn.Module:
    tree_inputs = list(tree_inputs or [])
    params = (["inputs_embeds"] + [f"past_key_values_{i}" for i in range(Na)] +
              [
                  "rope_rotary_cos_sin", "positions", "query_start_offsets",
                  "query_lengths", "past_lengths",
                  "attention_sequence_lengths", "state_indices",
                  "execution_phase_marker", "context_sequence_count_carrier",
                  "kv_page_table", "logits_indices"
              ] + [f"conv_state_{i}" for i in range(Ng)] +
              [f"recurrent_state_{i}" for i in range(Ng)] + ["skip_softmax_scale"] + tree_inputs +
              (["ngram_embeds", "ple_conv_state"] if with_ple else []))
    if spec:
        assert with_ple, "MTP base export needs the PLE layer"
        tree_kw = "".join(f", {n}={n}" for n in tree_inputs)
        kv = "({},)".format(", ".join(f"past_key_values_{i}" for i in range(Na))) if Na else "()"
        cs = "({},)".format(", ".join(f"conv_state_{i}" for i in range(Ng)))
        rs = "({},)".format(", ".join(f"recurrent_state_{i}" for i in range(Ng)))
        body = (
            f"    logits, hidden, pkv, pconv, prec, pple, iconv, irec = self._model.forward_ragged(\n"
            f"        inputs_embeds, {kv}, rope_rotary_cos_sin, positions, query_start_offsets, query_lengths,\n"
            f"        past_lengths, attention_sequence_lengths, state_indices, execution_phase_marker,\n"
            f"        context_sequence_count_carrier, kv_page_table, logits_indices, {cs}, {rs},\n"
            f"        skip_softmax_scale, ngram_embeds, ple_conv_state{tree_kw})\n"
            f"    return ((logits, hidden) + tuple(pkv) + tuple(pconv) + (pple,) + tuple(prec)\n"
            f"            + tuple(iconv) + tuple(irec))\n")
        src = "def _forward(self, {}):\n{}".format(", ".join(params), body)
        globs: dict = {}
        exec(src, globs)  # noqa: S102

        class _SpecWrapper(nn.Module):

            def __init__(self, m: nn.Module) -> None:
                super().__init__()
                self._model = m

        _SpecWrapper.forward = globs["_forward"]
        return _SpecWrapper(model)
    kv = "({},)".format(", ".join(f"past_key_values_{i}"
                                  for i in range(Na))) if Na else "()"
    cs = "({},)".format(", ".join(f"conv_state_{i}" for i in range(Ng)))
    rs = "({},)".format(", ".join(f"recurrent_state_{i}" for i in range(Ng)))
    body = (
        f"    logits, pkv, pconv, prec, pple = self._model.forward_ragged(\n"
        f"        inputs_embeds, {kv}, rope_rotary_cos_sin, positions, query_start_offsets, query_lengths,\n"
        f"        past_lengths, attention_sequence_lengths, state_indices, execution_phase_marker,\n"
        f"        context_sequence_count_carrier, kv_page_table, logits_indices, {cs}, {rs},\n"
        f"        skip_softmax_scale, {'ngram_embeds, ple_conv_state' if with_ple else 'None, None'})\n"
        f"    return (logits,) + tuple(pkv) + tuple(pconv) + {'(pple,) + ' if with_ple else ''}tuple(prec)\n"
    )
    src = "def _forward(self, {}):\n{}".format(", ".join(params), body)
    globs: dict = {}
    exec(src, globs)  # noqa: S102

    class _Wrapper(nn.Module):

        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self._model = m

    _Wrapper.forward = globs["_forward"]
    return _Wrapper(model)
