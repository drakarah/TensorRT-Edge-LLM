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
"""SenseNova-Loop checkpoint-direct graph.

Qwen3.5 hybrid layers (three Gated DeltaNet layers, then one gated full-attention layer) with the middle block [start, end) executed ``eval_count`` times
with shared weights, and two-stream manifold-constrained hyper-connections (mHC) inside that block. Every visit owns one KV or recurrent-state slot.

mHC layer (the router, the merge and the layer norm that follows the router are plugin work; attention, Gated DeltaNet and the MLP are the Qwen3.5 ops):
  normed, post, mix = route(streams)            # branch = sum_s pre_s * stream_s, RMS norm with the layer norm weight, FP16
  streams = mix @ streams + post (x) mixer(normed)
  normed, post, mix = route(streams)
  streams = mix @ streams + post (x) mlp(normed)
The first mHC layer of a pass reads the single FP16 hidden state as both streams; the last one writes the stream mean back as one FP16 hidden state.
"""

import logging
import os

import numpy as np
import tensorrt as trt

from ...core import config
from ...ops import Linear, NetworkModule, RaggedDecoderInputs, RMSNorm
from ...ops import functional as F
from .configuration import visit_order
from ..qwen3_5.modeling_qwen3_5_text import (Qwen3_5DecoderLayer,
                                             Qwen3_5ForCausalLM)

LOGGER = logging.getLogger("builder.sensenova_loop")


class SenseNovaLoopLayer(Qwen3_5DecoderLayer):
    """One physical layer; ``mhc`` selects the two-stream form."""

    def __init__(self, ctx, prefix: str, layer_type: str, layer_index: int,
                 mhc: dict) -> None:
        super().__init__(ctx, prefix, layer_type, layer_index)
        self.layer_index = layer_index
        self.mhc = None
        if mhc is not None and int(mhc["start"]) <= layer_index < int(mhc["end"]):
            self.mhc = mhc
            self.is_first = layer_index == int(mhc["start"])
            self.is_last = layer_index == int(mhc["end"]) - 1
            w = ctx.weights
            self.router = {}
            for name, norm in (("mhc_attn", "input_layernorm"),
                               ("mhc_ffn", "post_attention_layernorm")):
                self.router[name] = (
                    w.f32(self.key(f"{name}.weight")),
                    w.f32(self.key(f"{name}.bias")),
                    w.f32(self.key(f"{norm}.weight")) + np.float32(1.0))

    def _route(self, name, streams, single):
        weight, bias, norm = self.router[name]
        hidden = int(self.cfg.hidden_size)
        return F.sensenova_mhc_route(
            streams, single, F.constant(np.ascontiguousarray(weight, np.float32), f"{name}_weight"),
            F.constant(np.ascontiguousarray(bias, np.float32), f"{name}_bias"),
            F.constant(np.ascontiguousarray(norm, np.float32), f"{name}_norm"),
            hidden, int(self.mhc["iterations"]), float(self.mhc.get("pre_scale", 1.0)),
            float(self.cfg.rms_norm_eps))

    def _forward_tapped(self, hidden_states, ragged, past_key_value, rope, conv_state, recurrent_state, attention_mask, attention_pos_id, tree_parent_ids,
                        tree_depths, valid_tree_counts, collect_intermediate):
        """Debug (EDGELLM_SN_TAPS=1): the plain Qwen3.5 layer with taps on the norm output (200+i), the mixer output (210+i), the MLP input (220+i) and output (230+i)."""
        hidden = int(self.cfg.hidden_size)
        i = self.layer_index
        normalized = F.sensenova_tap(self.input_norm(hidden_states), hidden, 200 + i)
        if self.layer_type == config.LAYER_GDN:
            states = self.mixer(normalized, conv_state, recurrent_state, ragged, tree_parent_ids, tree_depths, collect_intermediate)
            mixed = states[0]
            present = (states[1], states[2], *states[3:])
        else:
            mixed, present = self.mixer(normalized, past_key_value, rope, ragged, attention_mask, attention_pos_id, tree_parent_ids, tree_depths,
                                        valid_tree_counts)
        mixed = F.sensenova_tap(mixed, hidden, 210 + i)
        hidden_states = hidden_states + mixed
        post_normalized = F.sensenova_tap(self.post_norm(hidden_states), hidden, 220 + i)
        feed_forward = F.sensenova_tap(self.mlp(post_normalized), hidden, 230 + i)
        return hidden_states + feed_forward, present

    def forward(self, hidden_states, ragged, past_key_value=None, rope=None, conv_state=None, recurrent_state=None, attention_mask=None,
                attention_pos_id=None, tree_parent_ids=None, tree_depths=None, valid_tree_counts=None, collect_intermediate=False):
        if self.mhc is None and os.environ.get("EDGELLM_SN_TAPS") == "1" and self.layer_index < 4:
            return self._forward_tapped(hidden_states, ragged, past_key_value, rope, conv_state, recurrent_state, attention_mask, attention_pos_id,
                                        tree_parent_ids, tree_depths, valid_tree_counts, collect_intermediate)
        if self.mhc is None:
            return super().forward(hidden_states, ragged, past_key_value, rope, conv_state, recurrent_state, attention_mask, attention_pos_id,
                                   tree_parent_ids, tree_depths, valid_tree_counts, collect_intermediate)
        hidden = int(self.cfg.hidden_size)
        # the streams enter as one FP16 hidden row on the first layer of a pass, and leave as one on the last
        normed, post, mix = self._route("mhc_attn", hidden_states, self.is_first)
        if self.layer_type == config.LAYER_GDN:
            states = self.mixer(normed, conv_state, recurrent_state, ragged, tree_parent_ids, tree_depths, collect_intermediate)
            mixed = states[0]
            present = (states[1], states[2], *states[3:])
        else:
            mixed, present = self.mixer(normed, past_key_value, rope, ragged, attention_mask, attention_pos_id, tree_parent_ids, tree_depths,
                                        valid_tree_counts)
        streams = F.sensenova_mhc_merge(hidden_states, self.is_first, mixed, post, mix, hidden, False)
        normed, post, mix = self._route("mhc_ffn", streams, False)
        out = F.sensenova_mhc_merge(streams, False, self.mlp(normed), post, mix, hidden, self.is_last)
        return out, present


class SenseNovaLoopForCausalLM(Qwen3_5ForCausalLM):
    """Qwen3.5 network with the loop's visit order; the engine I/O contract is the Qwen3.5 one over the expanded layer list."""

    def __init__(self, ctx) -> None:
        NetworkModule.__init__(self, ctx)  # not the Qwen3.5 constructor: it would build one layer per visit with visit-numbered weight names
        self.qwen35 = True
        text = ctx.cfg.raw_component  # the checkpoint's own text config (physical layers); the root holds the loop and mHC settings
        mhc = ctx.cfg.raw_root["mhc"]
        order = visit_order(text, ctx.cfg.raw_root["loop_settings"])
        physical_types = [None] * len(text["layer_types"])  # the normalised layer type of each physical layer, read off its first visit
        for visit, index in enumerate(order):
            if physical_types[index] is None:
                physical_types[index] = ctx.cfg.layer_types[visit]
        # one layer object per physical layer; a visit calls it with its own state slot
        self.physical = [
            SenseNovaLoopLayer(ctx, f"model.layers.{index}", layer_type, index, mhc) if layer_type is not None else None
            for index, layer_type in enumerate(physical_types)
        ]
        self.order = order
        self.layers = [self.physical[index] for index in order]
        for layer in self.layers:
            layer.next_input_norm = None
        self.norm = RMSNorm(ctx, "model.norm", ctx.cfg.rms_norm_eps, unit_offset=True)
        self.lm_head = Linear(ctx, ctx.weights.causal_lm_head_prefix())

    def forward(self, **io):
        outputs = {}
        hidden_states = io["inputs_embeds"]
        ragged = RaggedDecoderInputs.from_dict(io)
        present_kv, present_conv, present_recurrent = [], [], []
        intermediate_conv, intermediate_recurrent, all_hidden_states = [], [], []
        attention_index = state_index = 0
        taps = os.environ.get("EDGELLM_SN_TAPS") == "1"
        if taps:
            hidden_states = F.sensenova_tap(hidden_states, int(self.cfg.hidden_size), 100)  # the embedding output
        for visit, (layer, layer_type) in enumerate(zip(self.layers, self.cfg.layer_types)):
            LOGGER.info("building visit %d/%d (layer %d)", visit + 1, len(self.layers), self.order[visit])
            if layer_type == config.LAYER_GDN:
                hidden_states, states = layer(
                    hidden_states, ragged, conv_state=io["conv_states"][state_index], recurrent_state=io["recurrent_states"][state_index],
                    tree_parent_ids=io["tree_parent_ids"], tree_depths=io["tree_depths"], valid_tree_counts=io["valid_tree_counts"],
                    collect_intermediate=self.cfg.engine_role == "base")
                present_conv.append(states[0])
                present_recurrent.append(states[1])
                if len(states) > 2 and states[2] is not None:
                    intermediate_conv.append(states[2])
                if len(states) > 3 and states[3] is not None:
                    intermediate_recurrent.append(states[3])
                state_index += 1
            elif layer_type == config.LAYER_ATTN:
                hidden_states, present = layer(
                    hidden_states, ragged, io["past_key_values"][attention_index], io["rope"], attention_mask=io["attention_mask"],
                    attention_pos_id=io["attention_pos_id"], tree_parent_ids=io["tree_parent_ids"], tree_depths=io["tree_depths"],
                    valid_tree_counts=io["valid_tree_counts"])
                present_kv.append(present)
                attention_index += 1
            else:
                raise ValueError(f"unsupported layer type {layer_type!r}")
            if taps and self.layers[visit].mhc is None and visit < 8:
                hidden_states = F.sensenova_tap(hidden_states, int(self.cfg.hidden_size), visit)  # output of visit `visit`
            all_hidden_states.append(hidden_states)
        hidden_states = self.norm(hidden_states)
        all_hidden_states.append(hidden_states)  # index = number of visits: the final normalized hidden state (the DFlash2 drafter's fifth input)
        selected = F.gather_token_rows(hidden_states, ragged.logits_indices)
        outputs["logits"] = F.cast(self.lm_head(selected), trt.float32)
        if self.cfg.engine_role == "base":
            outputs["hidden_states"] = F.hidden_state_feedback(hidden_states, all_hidden_states, self.cfg, allow_eagle3=False)
        for name, tensors in (("present_key_values", present_kv), ("present_conv_state", present_conv), ("present_recurrent_state", present_recurrent),
                              ("intermediate_conv_state", intermediate_conv), ("intermediate_recurrent_state", intermediate_recurrent)):
            for index, tensor in enumerate(tensors):
                outputs[f"{name}_{index}"] = tensor
        return outputs
