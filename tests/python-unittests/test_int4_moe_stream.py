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
"""Streamed INT4 MoE export helpers: placeholder round trip, shapes, and the streamed repack against the in-memory
GPTQ -> Marlin path on a random GPTQ layer (bit-identical tensors)."""

import types

import numpy as np
import pytest
import torch

from tensorrt_edgellm.checkpoint import int4_moe_stream as S


@pytest.mark.parametrize("layer", [0, 1, 39, 127, 128, 300])
@pytest.mark.parametrize("slot", [0, 1, 2, 3])
def test_placeholder_round_trip(layer, slot):
    t = S.placeholder(layer, slot)
    assert t.numel() == 4
    assert S.decode_placeholder(t.numpy()) == (layer, slot)


def test_ordinary_small_tensors_are_not_placeholders():
    assert S.decode_placeholder(np.zeros(4, np.int8)) is None
    assert S.decode_placeholder(np.ones(4, np.float16)) is None
    assert S.decode_placeholder(np.zeros(5, np.int8)) is None


def test_expert_key_pattern():
    assert S.EXPERT_KEY.search("model.language_model.layers.3.mlp.experts.17.gate_proj.qweight")
    assert S.EXPERT_KEY.search("layers.0.mlp.experts.0.down_proj.scales")
    assert not S.EXPERT_KEY.search("model.language_model.layers.3.mlp.shared_expert.gate_proj.qweight")
    assert not S.EXPERT_KEY.search("model.language_model.layers.3.mlp.gate.weight")


def _gptq_tensors(n_out, n_in, group, gen):
    q = torch.randint(0, 16, (n_in, n_out), generator=gen, dtype=torch.int32)
    packed = torch.zeros(n_in // 8, n_out, dtype=torch.int32)
    for j in range(8):
        packed |= (q[j::8] & 0xF) << (4 * j)
    scales = (torch.rand(n_in // group, n_out, generator=gen) * 0.01 + 1e-4).half()
    qzeros = torch.full((n_in // group, n_out // 8), 0x88888888 - (1 << 32), dtype=torch.int32)
    return packed, scales, qzeros


def test_streamed_repack_equals_in_memory_path():
    from tensorrt_edgellm.checkpoint.repacking import _extract_gptq_for_marlin, pack_int4_awq_marlin
    E, H, I, G = 4, 256, 128, 128
    gen = torch.Generator().manual_seed(0)
    store = {}
    for e in range(E):
        for name, (o, i) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
            qw, sc, qz = _gptq_tensors(o, i, G, gen)
            base = f"layers.5.mlp.experts.{e}.{name}."
            store[base + "qweight"], store[base + "scales"], store[base + "qzeros"] = qw, sc, qz
    got = S.repack_layer(store.__getitem__, "layers.5.mlp.", E, G, 0, torch.device("cpu"))
    # in-memory path (as Qwen3SparseMoeBlock._prepare_moe_weights)
    def ext(e, name):
        b = f"layers.5.mlp.experts.{e}.{name}."
        return _extract_gptq_for_marlin(types.SimpleNamespace(qweight=store[b + "qweight"], qzeros=store[b + "qzeros"],
                                                              scales=store[b + "scales"]), G, 0)
    gu = [torch.cat([ext(e, "gate_proj")[0], ext(e, "up_proj")[0]]) for e in range(E)]
    gs = [torch.cat([ext(e, "gate_proj")[1], ext(e, "up_proj")[1]]) for e in range(E)]
    ref_gu = pack_int4_awq_marlin(torch.stack(gu), torch.stack(gs), G)
    ref_dn = pack_int4_awq_marlin(torch.stack([ext(e, "down_proj")[0] for e in range(E)]),
                                  torch.stack([ext(e, "down_proj")[1] for e in range(E)]), G)
    assert torch.equal(got[0], ref_gu[0].view(torch.int8)) and torch.equal(got[1], ref_gu[1])
    assert torch.equal(got[2], ref_dn[0].view(torch.int8)) and torch.equal(got[3], ref_dn[1])
    shapes = S.slot_shapes(E, H, I, G)
    assert [tuple(t.shape) for t in got] == [s for _, s in shapes]
