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
"""Qwen4 MTP draft model (one attention + MoE layer with hyper-connection mixers).

Input fusion (SGLang ``Qwen4ExpForCausalLMMTP._fuse_residual_linear_shared``), per token:
    e = fc_embedding(gemma_norm(embed(token)))                       [H]
    h = gemma_norm_{4H}(base_residual + draft_residual)                [4H]   (one norm over all 4 streams)
    x[s] = e + fc_hidden(h[s])     for each of the 4 streams           [4H]
then the decoder layer (mixer -> attention -> combine -> mixer -> MoE -> combine), and for the selected rows the
``mtp.hyper_connection_mixer`` (no injection) and the shared LM head. The draft's own 4-wide residual of the selected rows
is the ``hidden_states`` output that feeds the next draft step; the base engine emits its 4-wide residual before the final
mixer. The MTP layer's QSA indexer is unused (dense attention, exact below 2,048 tokens of context, as in the base).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import ModelConfig
from ..linear import make_linear
from ..qwen3_5.modeling_qwen3_5_mtp import (Qwen3_5MtpDraftModel,
                                            _make_flat_wrapper_qwen3_5_mtp_ragged)
from .modeling_qwen4 import Qwen4DecoderLayer, Qwen4HyperMixer

__all__ = ["Qwen4MtpDraftModel"]


class GemmaRMSNorm(nn.Module):
    """x * rsqrt(mean(x^2) + eps) * (1 + w), statistics in FP32."""

    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(size, dtype=torch.float16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * (1.0 + self.weight.to(x.dtype))


class Qwen4MtpDraftModel(Qwen3_5MtpDraftModel):
    """Qwen4 MTP draft: ragged ABI of the Qwen3.5 MTP draft, with 4H-wide hidden-state inputs and output."""

    def __init__(self, config: ModelConfig) -> None:
        nn.Module.__init__(self)
        self.config = config
        H = config.hidden_size
        self.hc = config.qwen4_cfg["hc_count"]
        self.pre_fc_norm_embedding = GemmaRMSNorm(H, config.rms_norm_eps)
        self.pre_fc_norm_hidden = GemmaRMSNorm(self.hc * H, config.rms_norm_eps)
        self.fc_embedding = make_linear(config, H, H, bias=False, module_name="fc_embedding")
        self.fc_hidden = make_linear(config, H, H, bias=False, module_name="fc_hidden")
        self.layers = nn.ModuleList([Qwen4DecoderLayer(config, config.gdn_cfg, 0, "attention", has_ple=False)])
        self.hyper_connection_mixer = Qwen4HyperMixer(config, "hyper_connection_mixer", False)
        self.lm_head = make_linear(config, H, config.vocab_size, bias=False, module_name="lm_head")

    def post_load_finalize(self) -> None:
        import os
        if os.environ.get("EDGELLM_QWEN4_HC_PLUGIN") == "1":
            for module in self.modules():
                if isinstance(module, Qwen4HyperMixer):
                    module.prepare_plugin()

    @staticmethod
    def should_skip_checkpoint_key(key: str) -> bool:
        """With EDGELLM_STREAM_INT4_MOE=1 the MTP layer's routed experts are streamed at export, never loaded."""
        from ...checkpoint import int4_moe_stream
        return int4_moe_stream.stream_requested() and int4_moe_stream.EXPERT_KEY.search(key) is not None

    def externalize_streamed_weights(self, onnx_path: str, model_dir: str) -> list:
        from ...checkpoint import int4_moe_stream
        if not int4_moe_stream.stream_requested():
            return []
        return int4_moe_stream.externalize_int4_moe_streamed(
            onnx_path, model_dir, "mtp.", self.config.quant.group_size, self.config.quant.gptq_zero_point_offset)

    def fuse_inputs(self, inputs_embeds: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        T, H = inputs_embeds.shape
        e = self.fc_embedding(self.pre_fc_norm_embedding(inputs_embeds))
        h = self.pre_fc_norm_hidden(hidden).reshape(T, self.hc, H)
        return (e.unsqueeze(1) + self.fc_hidden(h)).reshape(T, self.hc * H)

    def forward_ragged(self, inputs_embeds, past_key_values, rope_rotary_cos_sin, positions, query_start_offsets,
                       query_lengths, past_lengths, attention_sequence_lengths, state_indices, execution_phase_marker,
                       context_sequence_count_carrier, kv_page_table, logits_indices, hidden_states_input,
                       hidden_states_from_draft, attention_position_ids, packed_attention_mask, tree_parent_ids,
                       tree_depths, valid_tree_counts):
        hidden = self.fuse_inputs(inputs_embeds, hidden_states_input + hidden_states_from_draft)
        kw = dict(past_key_value=past_key_values[0], rope_rotary_cos_sin=rope_rotary_cos_sin, positions=positions,
                  query_start_offsets=query_start_offsets, query_lengths=query_lengths, past_lengths=past_lengths,
                  attention_sequence_lengths=attention_sequence_lengths, state_indices=state_indices,
                  execution_phase_marker=execution_phase_marker,
                  context_sequence_count_carrier=context_sequence_count_carrier, kv_page_table=kv_page_table,
                  attention_position_ids=attention_position_ids, packed_attention_mask=packed_attention_mask,
                  tree_parent_ids=tree_parent_ids, tree_depths=tree_depths, valid_tree_counts=valid_tree_counts)
        hidden, state, _ = self.layers[0].forward_ragged(hidden, **kw)
        selected = torch.index_select(hidden, 0, logits_indices)
        mixed, _ = self.hyper_connection_mixer(selected)
        logits = F.log_softmax(self.lm_head(mixed).to(torch.float32), dim=-1)
        return logits, selected, (state[0], )

    def onnx_export_spec(self):
        spec = self._ragged_onnx_export_spec()
        # 4H-wide hidden-state inputs (base residual before the final mixer, and the draft's own residual).
        args = list(spec.args)
        n_layers = len(self.layers)
        base_idx = 1 + n_layers + 11  # inputs_embeds, KV per layer, 11 metadata inputs, then hidden_states_input
        width = self.hc * self.config.hidden_size
        args[base_idx] = torch.zeros(args[base_idx].shape[0], width, dtype=args[base_idx].dtype,
                                     device=args[base_idx].device)
        args[base_idx + 1] = torch.zeros_like(args[base_idx])
        wrapped = _make_flat_wrapper_qwen3_5_mtp_ragged(self, n_layers)
        wrapped.eval()
        return type(spec)(wrapped, tuple(args), spec.input_names, spec.output_names, spec.dynamic_shapes)
