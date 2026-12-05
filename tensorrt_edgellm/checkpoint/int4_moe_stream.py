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
"""Streamed export of GPTQ INT4 routed experts for ``Int4MoePlugin`` (the Qwen3-MoE block).

Without streaming, every expert is loaded into the torch model, Marlin-packed in RAM and traced into the ONNX graph
before ``--externalize-weights int4_moe`` moves the qweights out again: for a 35B MoE (16 GB of experts) the export
needs about 30 GB of RAM and was OOM-killed on a 30 GB Jetson. With streaming (the pattern of ``flint_moe.py``):

1. the MoE block registers tiny *placeholder* tensors for its four weight inputs, each encoding ``(layer, slot)``;
   the expert keys are never loaded (``should_skip_checkpoint_key``);
2. after the ONNX export :func:`externalize_int4_moe_streamed` turns every placeholder into a static-shape graph input
   ``int4_moe.layers.{L}.{slot}`` and
3. streams the real tensors, one layer at a time, from the checkpoint through the same extraction and Marlin pack as
   the in-memory path (``_extract_gptq_for_marlin`` + ``pack_int4_awq_marlin``) into a safetensors sidecar that the
   runtime binds to those inputs by name (``external_weight_files``).

Slots: 0 ``fc_gate_up_qweights`` int8 [E, K/16, 8 * 2I], 1 ``fc_gate_up_scales`` fp16 [E, H/G, 2I],
2 ``fc_down_qweights`` int8 [E, I/16, 8 * H], 3 ``fc_down_scales`` fp16 [E, I/G, H]
(H hidden, I moe_intermediate_size, G group size; Marlin int32 tiles viewed as int8).
"""

from __future__ import annotations

import json
import logging
import os
import re
import types
from typing import Dict, List, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

SLOTS = ("fc_gate_up_qweights", "fc_gate_up_scales", "fc_down_qweights", "fc_down_scales")
_Q_SLOTS = (0, 2)
INPUT_PREFIX = "int4_moe"
PLUGIN_OP = "Int4MoePlugin"
_MAGIC = 91
EXPERT_KEY = re.compile(r"(^|\.)layers\.(\d+)\.mlp\.experts\.\d+\.")


def stream_requested() -> bool:
    return os.environ.get("EDGELLM_STREAM_INT4_MOE") == "1"


def checkpoint_layer_prefix(model_dir: str) -> str:
    """Key prefix of the decoder layers in the checkpoint (e.g. ``model.language_model.`` or ``model.``)."""
    from .loader import _build_shard_map
    for key in _build_shard_map(model_dir):
        match = EXPERT_KEY.search(key)
        if match is not None and not key.startswith("mtp.") and ".mtp." not in key:
            return key[:match.start() + (1 if match.group(1) else 0)]
    raise KeyError(f"no routed expert keys in {model_dir}")


def external_input_name(layer: int, slot: int) -> str:
    return f"{INPUT_PREFIX}.layers.{layer}.{SLOTS[slot]}"


def placeholder(layer: int, slot: int) -> torch.Tensor:
    """Tiny tensor unique per (layer, slot) so the ONNX optimiser cannot merge or fold them."""
    if slot in _Q_SLOTS:
        return torch.tensor([layer & 127, layer >> 7, slot, _MAGIC], dtype=torch.int8)
    return torch.tensor([layer, slot, _MAGIC, 0], dtype=torch.float16)


def decode_placeholder(array: np.ndarray) -> "Tuple[int, int] | None":
    a = np.asarray(array).reshape(-1)
    if a.size != 4:
        return None
    if a.dtype == np.int8 and int(a[3]) == _MAGIC and int(a[2]) in _Q_SLOTS:
        return int(a[0]) + (int(a[1]) << 7), int(a[2])
    if a.dtype == np.float16 and int(a[2]) == _MAGIC and int(a[1]) not in _Q_SLOTS:
        return int(a[0]), int(a[1])
    return None


def slot_shapes(num_experts: int, hidden: int, inter: int, group: int):
    return [("I8", (num_experts, hidden // 16, 8 * 2 * inter)), ("F16", (num_experts, hidden // group, 2 * inter)),
            ("I8", (num_experts, inter // 16, 8 * hidden)), ("F16", (num_experts, inter // group, hidden))]


def _attr_int(node, name):
    for a in node.attribute:
        if a.name == name:
            return int(a.i)
    raise KeyError(name)


def repack_layer(get, prefix: str, num_experts: int, group: int, zero_point_offset: int,
                 device) -> List[torch.Tensor]:
    """The four plugin tensors of one layer from the GPTQ checkpoint tensors under ``prefix`` (``...layers.L.mlp.``)."""
    from .repacking import _extract_gptq_for_marlin, pack_int4_awq_marlin

    def proj(e, name):
        base = f"{prefix}experts.{e}.{name}."
        qzeros = None
        try:
            qzeros = get(base + "qzeros").to(device)
        except KeyError:
            pass
        ns = types.SimpleNamespace(qweight=get(base + "qweight").to(device), qzeros=qzeros,
                                   scales=get(base + "scales").to(device))
        return _extract_gptq_for_marlin(ns, group, zero_point_offset)

    gu_w, gu_s, dn_w, dn_s = [], [], [], []
    for e in range(num_experts):
        gw, gs = proj(e, "gate_proj")
        uw, us = proj(e, "up_proj")
        gu_w.append(torch.cat([gw, uw], 0))
        gu_s.append(torch.cat([gs, us], 0))
        dw, ds = proj(e, "down_proj")
        dn_w.append(dw)
        dn_s.append(ds)
    gu_mw, gu_ms = pack_int4_awq_marlin(torch.stack(gu_w), torch.stack(gu_s), group)
    dn_mw, dn_ms = pack_int4_awq_marlin(torch.stack(dn_w), torch.stack(dn_s), group)
    return [gu_mw.view(torch.int8).contiguous(), gu_ms.contiguous(), dn_mw.view(torch.int8).contiguous(),
            dn_ms.contiguous()]


def externalize_int4_moe_streamed(onnx_path: str, model_dir: str, key_prefix: str, group: int,
                                  zero_point_offset: int,
                                  sidecar_name: str = "external_int4_moe_weights.safetensors",
                                  device: str = "cuda") -> List[dict]:
    """Rewire the Int4MoePlugin placeholders to graph inputs and stream the sidecar; returns manifest entries.

    ``key_prefix`` is the checkpoint prefix of the decoder layers (e.g. ``model.language_model.``)."""
    import onnx
    from onnx import TensorProto, external_data_helper, helper, numpy_helper

    model = onnx.load(onnx_path, load_external_data=False)
    base_dir = os.path.dirname(os.path.abspath(onnx_path))
    inits = {i.name: i for i in model.graph.initializer}
    nodes = [n for n in model.graph.node if n.op_type == PLUGIN_OP]
    if not nodes:
        return []
    dims = None
    wiring: Dict[Tuple[int, int], str] = {}
    for node in nodes:
        d = (_attr_int(node, "num_experts"), _attr_int(node, "hidden_size"), _attr_int(node, "moe_inter_size"))
        if dims is None:
            dims = d
        if d != dims:
            raise RuntimeError("all streamed INT4 MoE layers must share one geometry")
        layer = None
        for idx, name in enumerate(node.input):
            init = inits.get(name)
            if init is None:
                continue
            if init.external_data:
                external_data_helper.load_external_data_for_tensor(init, base_dir)
            found = decode_placeholder(numpy_helper.to_array(init))
            if found is None:
                continue
            if layer is None:
                layer = found[0]
            if found[0] != layer:
                raise RuntimeError(f"{PLUGIN_OP} node mixes placeholders of layers {layer} and {found[0]}")
            wiring[(layer, found[1])] = external_input_name(layer, found[1])
            node.input[idx] = wiring[(layer, found[1])]
        if layer is None or any((layer, s) not in wiring for s in range(4)):
            raise RuntimeError(f"{PLUGIN_OP} node {node.name}: expected four streamed weight placeholders")
    num_experts, hidden, inter = dims
    shapes = slot_shapes(num_experts, hidden, inter, group)
    elem = {"I8": TensorProto.INT8, "F16": TensorProto.FLOAT16}
    layers = sorted({l for l, _ in wiring})
    used = {i for n in model.graph.node for i in n.input}
    keep = [i for i in model.graph.initializer if i.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep)
    existing = {i.name for i in model.graph.input}
    for layer in layers:
        for slot in range(4):
            name = wiring[(layer, slot)]
            if name not in existing:
                dt, shape = shapes[slot]
                model.graph.input.append(helper.make_tensor_value_info(name, elem[dt], list(shape)))
    onnx.save_model(model, onnx_path)
    path = os.path.join(base_dir, sidecar_name)
    reuse = os.environ.get("EDGELLM_INT4_MOE_SIDECAR_REUSE")
    if not (reuse and reuse_sidecar(reuse, path, model_dir, key_prefix, layers, dims, group, zero_point_offset,
                                    device)):
        write_sidecar(path, model_dir, key_prefix, layers, dims, group, zero_point_offset, device)
    return [{"file": sidecar_name, "kind": "int4_moe_weights",
             "tensors": [wiring[(l, s)] for l in layers for s in range(4)]}]


def _sidecar_header(layers: List[int], dims, group: int):
    num_experts, hidden, inter = dims
    shapes = slot_shapes(num_experts, hidden, inter, group)
    itemsize = {"I8": 1, "F16": 2}
    header, offset = {}, 0
    for layer in layers:
        for slot in range(4):
            dt, shape = shapes[slot]
            nbytes = int(np.prod(shape)) * itemsize[dt]
            header[external_input_name(layer, slot)] = {"dtype": dt, "shape": list(shape),
                                                        "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
    return header


def reuse_sidecar(src: str, path: str, model_dir: str, key_prefix: str, layers: List[int], dims, group: int,
                  zero_point_offset: int, device: str = "cuda") -> bool:
    """Hard-link an existing sidecar (``EDGELLM_INT4_MOE_SIDECAR_REUSE``) instead of writing it again.

    Accepted only if its header equals the one this export would write and the first and last layers are byte-identical
    to a fresh repack from ``model_dir``; otherwise returns False and the caller writes the sidecar."""
    from safetensors import safe_open

    from .loader import _build_shard_map

    if not os.path.isfile(src):
        logger.warning("sidecar reuse: %s does not exist; writing a new sidecar", src)
        return False
    with open(src, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    if header != _sidecar_header(layers, dims, group):
        logger.warning("sidecar reuse: %s header differs from this export; writing a new sidecar", src)
        return False
    shard_map = _build_shard_map(model_dir)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    with safe_open(src, framework="pt", device="cpu") as existing:
        for layer in sorted({layers[0], layers[-1]}):
            handles: Dict[str, object] = {}

            def get(key: str) -> torch.Tensor:
                shard = shard_map[key]
                if shard not in handles:
                    handles[shard] = safe_open(shard, framework="pt", device="cpu")
                return handles[shard].get_tensor(key)

            fresh = repack_layer(get, f"{key_prefix}layers.{layer}.mlp.", dims[0], group, zero_point_offset, dev)
            for slot, t in enumerate(fresh):
                if not torch.equal(existing.get_tensor(external_input_name(layer, slot)), t.cpu()):
                    logger.warning("sidecar reuse: layer %d slot %s differs from a fresh repack; writing a new sidecar",
                                   layer, SLOTS[slot])
                    return False
    if os.path.lexists(path):
        os.remove(path)
    os.link(src, path)
    logger.info("sidecar reuse: hard-linked %s (header and layers %d, %d verified)", src, layers[0], layers[-1])
    return True


def write_sidecar(path: str, model_dir: str, key_prefix: str, layers: List[int], dims, group: int,
                  zero_point_offset: int, device: str = "cuda") -> None:
    """Write the safetensors sidecar layer by layer (peak about one layer of experts in host RAM)."""
    import time

    from safetensors import safe_open

    from .loader import _build_shard_map

    num_experts, hidden, inter = dims
    shapes = slot_shapes(num_experts, hidden, inter, group)
    itemsize = {"I8": 1, "F16": 2}
    header, offset = {}, 0
    for layer in layers:
        for slot in range(4):
            dt, shape = shapes[slot]
            nbytes = int(np.prod(shape)) * itemsize[dt]
            header[external_input_name(layer, slot)] = {"dtype": dt, "shape": list(shape),
                                                        "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    shard_map = _build_shard_map(model_dir)
    handles: Dict[str, object] = {}

    def get(key: str) -> torch.Tensor:
        shard = shard_map[key]
        if shard not in handles:
            handles[shard] = safe_open(shard, framework="pt", device="cpu")
        return handles[shard].get_tensor(key)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    if os.path.lexists(path):
        os.remove(path)  # a new inode: an engine may hard-link the previous file
    with open(path, "wb") as f:
        f.write(len(hb).to_bytes(8, "little"))
        f.write(hb)
        for n, layer in enumerate(layers):
            tensors = repack_layer(get, f"{key_prefix}layers.{layer}.mlp.", num_experts, group, zero_point_offset, dev)
            for slot, t in enumerate(tensors):
                dt, shape = shapes[slot]
                if tuple(t.shape) != shape:
                    raise RuntimeError(f"layer {layer} slot {SLOTS[slot]}: shape {tuple(t.shape)} != {shape}")
                if dt == "F16" and not torch.isfinite(t).all():
                    raise RuntimeError(f"layer {layer} slot {SLOTS[slot]}: non-finite scales")
                f.write(memoryview(t.cpu().contiguous().numpy()).cast("B"))
            del tensors
            handles.clear()  # resident checkpoint pages count as RSS
            f.flush()
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            if n % 8 == 0:
                logger.info("streamed int4 moe sidecar: layer %d (%d/%d) %.0fs", layer, n + 1, len(layers),
                            time.time() - t0)
    logger.info("streamed int4 moe sidecar written: %s (%.2f GB)", path, os.path.getsize(path) / 1e9)
