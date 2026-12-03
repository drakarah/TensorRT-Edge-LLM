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
"""MiniCPM5-15B-A2.5B (``openbmb/MiniCPM5-15B-A2.5B``) text decoder.

Architecture (HF ``modeling_minicpm5_moe.py``, llama.cpp ``minicpm5-moe.cpp``):

* 28 layers, hidden 2048, 32 query heads, 2 KV heads, head_dim 128, plain RoPE (theta 5e6) on every layer,
  no QK norm, no sinks, no sliding window.
* Gated attention: ``q_proj`` packs query and gate per head (``[heads, 2 * head_dim]``, query first);
  ``o_proj(attn * sigmoid(gate))`` (same layout as Qwen3.5's full-attention layers, without the norms).
* Layer 0 is a dense SwiGLU MLP (intermediate 8192); layers 1-27 are sparse: 160 routed experts (intermediate 512,
  top-16) plus one always-on shared expert (intermediate 512).
* Routing: ``sigmoid(logit)``; experts are selected by ``sigmoid + e_score_correction_bias``, the weights are the
  unbiased sigmoid scores of the selected experts, renormalised to sum to one and multiplied by 3.66.

Weights come from the MLX-affine layout written by ``tools/minicpm5/awq_to_mlx.py`` (AWQ g128 regrouped to g64, a
lossless duplication of scales and biases), so the Flint dense plugin, expert repack and sidecar streaming are reused.
Checkpoint keys: ``model.layers.N.self_attn.{q,k,v,o}_proj.*``, ``mlp.gate.{weight,e_score_correction_bias}``,
``mlp.switch_mlp.*`` (stacked experts, streamed to the sidecar), ``mlp.shared_expert.*``.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import torch
import torch.nn as nn

from ...config import ModelConfig
from ..default.modeling_default import (MLP, CausalLM, OnnxSpec, RMSNorm,
                                        _concat_hidden_in_provider_order)
from ..flint.modeling_flint import (ACT_SCALE_LOG2, FlintForCausalLM,
                                    FlintSparseMoeBlock)
from ..int8_kv_cache import int8_kv_qkv_scales
from ..linear import is_int4_linear, make_linear
from ..ops import (attention_plugin, int4_moe_affine_biased_plugin,
                   qkv_concat)
from ..qwen3_moe.modeling_qwen3_moe import (Qwen3MoeCausalLM,
                                            Qwen3MoeTransformer)

logger = logging.getLogger(__name__)

__all__ = [
    "MiniCPM5Attention",
    "MiniCPM5SparseMoeBlock",
    "MiniCPM5DecoderLayer",
    "MiniCPM5Transformer",
    "MiniCPM5ForCausalLM",
]


def _is_moe_layer(config: ModelConfig, layer_idx: int) -> bool:
    return (layer_idx not in config.mlp_only_layers
            and config.num_experts > 0)


class MiniCPM5Attention(nn.Module):
    """GQA attention with a sigmoid output gate packed into ``q_proj``."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.attention_scale = config.attention_scaling
        self.enable_fp8_kv_cache = config.quant.kv_cache_quant == "fp8"
        self.enable_int8_kv_cache = config.quant.kv_cache_quant == "int8"
        if self.enable_int8_kv_cache:
            self._qkv_scales_float = int8_kv_qkv_scales(layer_idx)
        self.sliding_window_size = -1
        self.skip_softmax_scale_factor = config.skip_softmax_scale_factor
        prefix = f"layers.{layer_idx}.self_attn"
        hidden = config.hidden_size
        self.q_proj = make_linear(config,
                                  hidden,
                                  self.num_heads * self.head_dim * 2,
                                  bias=config.attention_bias,
                                  module_name=f"{prefix}.q_proj")
        self.k_proj = make_linear(config,
                                  hidden,
                                  self.num_kv_heads * self.head_dim,
                                  bias=config.attention_bias,
                                  module_name=f"{prefix}.k_proj")
        self.v_proj = make_linear(config,
                                  hidden,
                                  self.num_kv_heads * self.head_dim,
                                  bias=config.attention_bias,
                                  module_name=f"{prefix}.v_proj")
        self.o_proj = make_linear(config,
                                  self.num_heads * self.head_dim,
                                  hidden,
                                  module_name=f"{prefix}.o_proj")
        self._uses_qkv_concat = any(
            is_int4_linear(p) for p in (self.q_proj, self.k_proj, self.v_proj))
        if self.enable_fp8_kv_cache:
            self.q_proj.register_buffer("q_scale", torch.ones(1))
            self.k_proj.register_buffer("k_scale", torch.ones(1))
            self.v_proj.register_buffer("v_scale", torch.ones(1))

    def forward_ragged(
        self,
        hidden_states: torch.Tensor,
        past_key_value: torch.Tensor,
        rope_rotary_cos_sin: torch.Tensor,
        positions: torch.Tensor,
        query_start_offsets: torch.Tensor,
        query_lengths: torch.Tensor,
        past_lengths: torch.Tensor,
        attention_sequence_lengths: torch.Tensor,
        state_indices: torch.Tensor,
        execution_phase_marker: torch.Tensor,
        context_sequence_count_carrier: torch.Tensor,
        kv_page_table: torch.Tensor,
        skip_softmax_scale: "torch.Tensor | None" = None,
        attention_position_ids: "torch.Tensor | None" = None,
        packed_attention_mask: "torch.Tensor | None" = None,
        tree_parent_ids: "torch.Tensor | None" = None,
        tree_depths: "torch.Tensor | None" = None,
        valid_tree_counts: "torch.Tensor | None" = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del positions, state_indices, tree_parent_ids, tree_depths
        del valid_tree_counts
        num_tokens = hidden_states.shape[0]
        q_output = self.q_proj(hidden_states).reshape(num_tokens,
                                                      self.num_heads,
                                                      self.head_dim * 2)
        query_states, gate_states = q_output.chunk(2, dim=-1)
        query_states = query_states.reshape(num_tokens,
                                            self.num_heads * self.head_dim)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        qkv = (qkv_concat(query_states, key_states, value_states)
               if self._uses_qkv_concat else torch.cat(
                   [query_states, key_states, value_states], dim=-1))
        attn_output, present_key_value = attention_plugin(
            qkv,
            past_key_value,
            query_lengths,
            rope_rotary_cos_sin,
            past_lengths,
            kv_page_table,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            sliding_window_size=self.sliding_window_size,
            enable_tree_attention=packed_attention_mask is not None,
            enable_fp8_kv_cache=self.enable_fp8_kv_cache,
            attention_scale=self.attention_scale,
            enable_context_mask_selector=False,
            enable_vision_block_attention=False,
            skip_softmax_scale_factor=self.skip_softmax_scale_factor,
            qkv_scales=getattr(self, "_qkv_scales_float", [1.0, 1.0, 1.0]),
            enable_int8_kv_cache=int(self.enable_int8_kv_cache),
            query_start_offsets=query_start_offsets,
            attention_sequence_lengths=attention_sequence_lengths,
            execution_phase_marker=execution_phase_marker,
            context_sequence_count_carrier=context_sequence_count_carrier,
            attention_pos_id=attention_position_ids,
            attention_mask=packed_attention_mask,
            skip_softmax_scale=(skip_softmax_scale
                                if self.skip_softmax_scale_factor > 0.0 else
                                None))
        attn_output = attn_output.reshape(num_tokens, self.num_heads,
                                          self.head_dim)
        attn_output = attn_output * torch.sigmoid(gate_states)
        return self.o_proj(
            attn_output.reshape(num_tokens, self.num_heads *
                                self.head_dim)), present_key_value


class MiniCPM5SparseMoeBlock(FlintSparseMoeBlock):
    """Flint's block plus the DeepSeek-style expert-selection bias (``mlp.gate.e_score_correction_bias``)."""

    def __init__(self, config: ModelConfig, module_prefix: str) -> None:
        super().__init__(config, module_prefix)
        self.gate.register_buffer(
            "e_score_correction_bias",
            torch.zeros(config.num_experts, dtype=torch.float32))

    def _routed_experts(self, router_logits: torch.Tensor,
                        hidden_flat: torch.Tensor) -> torch.Tensor:
        return int4_moe_affine_biased_plugin(
            router_logits,
            hidden_flat,
            self.expert_gate_up_qweights,
            self.expert_gate_up_scales,
            self.expert_gate_up_bias_prime,
            self.expert_down_qweights,
            self.expert_down_scales,
            self.expert_down_bias_prime,
            self.gate.e_score_correction_bias,
            num_experts=self.num_experts,
            top_k=self.top_k,
            hidden_size=self.hidden_size,
            moe_inter_size=self.moe_intermediate_size,
            activation_type=0,
            quantization_group_size=max(self.group_size, 1),
            act_scale_log2=ACT_SCALE_LOG2,
            norm_topk_prob=int(bool(self.norm_topk_prob)),
            routed_scaling_factor=self.routed_scaling_factor)


class MiniCPM5DecoderLayer(nn.Module):
    """Pre-norm layer: gated attention, then dense MLP (layer 0) or sparse MoE."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = MiniCPM5Attention(config, layer_idx)
        if _is_moe_layer(config, layer_idx):
            self.mlp = MiniCPM5SparseMoeBlock(
                config, module_prefix=f"layers.{layer_idx}.mlp")
        else:
            self.mlp = MLP(config, layer_idx=layer_idx)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                config.rms_norm_eps)

    def forward_ragged(self, hidden_states: torch.Tensor,
                       **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_states
        attn_output, present_key_value = self.self_attn.forward_ragged(
            self.input_layernorm(hidden_states), **kwargs)
        hidden_states = residual + attn_output
        residual = hidden_states
        hidden_states = residual + self.mlp(
            self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value


class MiniCPM5Transformer(Qwen3MoeTransformer):
    """Qwen3-MoE transformer shell (``forward_ragged``) with MiniCPM5 layers."""

    def __init__(self, config: ModelConfig) -> None:
        # Skip Qwen3MoeTransformer.__init__: it would build Qwen3 MoE layers.
        nn.Module.__init__(self)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            MiniCPM5DecoderLayer(config, layer_idx=i)
            for i in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.accept_hidden_layer = -1
        self.last_pre_norm_hidden_states = None
        self.emitted_hidden_states = None

    def forward_ragged(self,
                       inputs_embeds: torch.Tensor,
                       past_key_values: Tuple[torch.Tensor, ...],
                       deepstack_embeds: Tuple[torch.Tensor, ...] = (),
                       dflash_target_layer_ids: "List[int] | None" = None,
                       **kwargs) -> Tuple[torch.Tensor, Tuple]:
        """Decoder stack; the output of every layer in ``dflash_target_layer_ids`` (post-layer, pre-norm) is kept and
        concatenated in provider order into ``self.target_hidden_concat`` for DFlash / DSpark drafters."""
        hidden_states = inputs_embeds
        present: List[torch.Tensor] = []
        targets = set(dflash_target_layer_ids or [])
        by_layer: dict = {}
        for i, layer in enumerate(self.layers):
            hidden_states, kv = layer.forward_ragged(
                hidden_states, past_key_value=past_key_values[i], **kwargs)
            present.append(kv)
            if i in targets:
                by_layer[i] = hidden_states
            if i < len(deepstack_embeds):
                hidden_states = hidden_states + deepstack_embeds[i]
        self.target_hidden_concat = _concat_hidden_in_provider_order(
            by_layer, dflash_target_layer_ids)
        self.last_pre_norm_hidden_states = hidden_states
        return self.norm(hidden_states), tuple(present)


class MiniCPM5ForCausalLM(Qwen3MoeCausalLM):
    """MiniCPM5 causal LM (token-major ragged ABI of the Qwen3 MoE model)."""

    @staticmethod
    def should_skip_checkpoint_key(key: str) -> bool:
        """Routed experts are streamed into the sidecar at export, never loaded."""
        return ".mlp.switch_mlp." in key

    def externalize_streamed_weights(self, onnx_path: str,
                                     model_dir: str) -> list:
        """Post-ONNX hook: rewire expert placeholders and stream the sidecar."""
        return FlintForCausalLM.externalize_streamed_weights(
            self, onnx_path, model_dir)

    def _target_hidden_layer_ids(self) -> "List[int] | None":
        for enabled_name, layer_ids_name in (("dflash_base",
                                              "dflash_target_layer_ids"),
                                             ("jetspec_base",
                                              "jetspec_target_layer_ids"),
                                             ("dspark_base",
                                              "dspark_target_layer_ids")):
            if getattr(self.config, enabled_name, False):
                return getattr(self.config, layer_ids_name, None)
        return None

    def onnx_export_spec(self) -> OnnxSpec:
        """Token-major export; a DFlash / JetSpec / DSpark / EAGLE base gets the tree-attention inputs and the extra
        ``hidden_states`` output, as in the default CausalLM (the Qwen3-MoE spec does not)."""
        config = self.config
        target_hidden_base = any(
            getattr(config, name, False)
            for name in ("dflash_base", "jetspec_base", "dspark_base"))
        tree_attention = bool(config.eagle_base or target_hidden_base)
        return CausalLM._token_major_onnx_export_spec(
            self, tree_attention=tree_attention)

    def forward_ragged(self, *args, **kwargs) -> Tuple:
        """Qwen3-MoE ragged forward; for a DFlash / JetSpec / DSpark base the second output is the concatenation of the
        target layers' hidden states (all tokens, not gathered), which the runtime hands to the draft engine."""
        ids = self._target_hidden_layer_ids()
        logits, _, present = super().forward_ragged(
            *args, dflash_target_layer_ids=ids, **kwargs)
        target_hidden = getattr(self.model, "target_hidden_concat", None)
        emitted = (target_hidden.reshape(-1, target_hidden.shape[-1])
                   if target_hidden is not None else None)
        return logits, emitted, present

    def __init__(self, config: ModelConfig) -> None:
        # Skip Qwen3MoeCausalLM.__init__: it would build a Qwen3 MoE stack.
        nn.Module.__init__(self)
        self.config = config
        self.model = MiniCPM5Transformer(config)
        self.lm_head = make_linear(config,
                                   config.hidden_size,
                                   config.vocab_size,
                                   bias=False,
                                   module_name="lm_head")
