# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 26B-A4B (BF16 QAT checkpoint): routed experts to a GPTQ-format INT4 checkpoint, everything else unchanged.

The fused expert tensors ``experts.gate_up_proj`` [E, 2I, H] and ``experts.down_proj`` [E, H, I] become per-expert
``experts.<e>.{gate,up,down}_proj.{qweight,scales,qzeros}`` (AutoGPTQ layout: qweight int32 [K/8, N], scales fp16 [K/g, N],
qzeros int32 [K/g, N/8], symmetric, zero point 8) with round-to-nearest group quantisation (group 64: 704 does not divide by 128).
The router's ``per_expert_scale`` multiplies the selected experts' outputs after the top-k renormalisation; the plugin has no such
input, so it is folded into ``down_proj`` before quantisation (exact) and the tensor is reset to ones.
Attention, the dense MLP, the router, norms and the embedding stay bf16. The vision and audio towers are dropped (text only).

Usage::

    python3 scripts/quantize_gemma4_moe.py SRC_DIR DST_DIR [--group-size 64]

then build with ``tensorrt_edgellm.builder.cli --model-dir DST_DIR`` (the experts are read from the checkpoint at run time).
"""
import argparse
import json
import os
import shutil

import torch
from safetensors.torch import save_file

_ZERO_NIBBLES = -2004318072  # 0x88888888: eight zero points of 8


def _quantize(weight: torch.Tensor, group: int):
    """Symmetric RTN: weight [N, K] -> (nibbles uint8 [N, K], scales fp16 [N, K/g])."""
    n, k = weight.shape
    grouped = weight.float().reshape(n, k // group, group)
    scale = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10) / 7.0
    nibbles = ((grouped / scale).round().clamp(-8, 7) + 8).to(torch.uint8)
    return nibbles.reshape(n, k), scale.squeeze(-1).half()


def _pack(nibbles: torch.Tensor, scales: torch.Tensor, group: int):
    """AutoGPTQ layout from ([N, K] nibbles, [N, K/g] scales)."""
    n, k = nibbles.shape
    cols = nibbles.t().contiguous().reshape(k // 8, 8, n).to(torch.int64)
    packed = torch.zeros((k // 8, n), dtype=torch.int64, device=nibbles.device)
    for j in range(8):
        packed |= cols[:, j, :] << (4 * j)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    zeros = torch.full((k // group, n // 8), _ZERO_NIBBLES, dtype=torch.int32, device=nibbles.device)
    return packed.cpu(), scales.t().contiguous().cpu(), zeros.cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--shard-gb", type=float, default=4.0)
    args = parser.parse_args()
    group = args.group_size
    os.makedirs(args.dst, exist_ok=True)
    index = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))["weight_map"]
    config = json.load(open(os.path.join(args.src, "config.json")))
    text = config.get("text_config", config)
    layers = text["num_hidden_layers"]
    experts = text["num_experts"]
    headers = {}
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

    def tensor(name: str) -> torch.Tensor:
        # Read the tensor's byte range directly: a 50 GB shard cannot be mmap'ed on a 32 GB board.
        shard = index[name]
        path = os.path.join(args.src, shard)
        if shard not in headers:
            with open(path, "rb") as handle:
                size = int.from_bytes(handle.read(8), "little")
                headers[shard] = (json.loads(handle.read(size)), 8 + size)
        header, base = headers[shard]
        entry = header[name]
        start, end = entry["data_offsets"]
        buffer = torch.empty(end - start, dtype=torch.uint8)
        with open(path, "rb") as handle:
            handle.seek(base + start)
            handle.readinto(memoryview(buffer.numpy()))
        return buffer.view(dtypes[entry["dtype"]]).reshape(entry["shape"])

    out_map, shard_tensors, shard_bytes, shard_id = {}, {}, 0, 0

    def flush(force: bool = False) -> None:
        nonlocal shard_tensors, shard_bytes, shard_id
        if shard_tensors and (force or shard_bytes >= args.shard_gb * 2**30):
            name = f"model-{shard_id:05d}.safetensors"
            save_file(shard_tensors, os.path.join(args.dst, name), metadata={"format": "pt"})
            out_map.update({key: name for key in shard_tensors})
            print(f"wrote {name} ({shard_bytes / 2**30:.1f} GiB)", flush=True)
            shard_tensors, shard_bytes, shard_id = {}, 0, shard_id + 1

    def put(name: str, value: torch.Tensor) -> None:
        nonlocal shard_bytes
        shard_tensors[name] = value.contiguous()
        shard_bytes += value.numel() * value.element_size()

    expert_names = {f"model.language_model.layers.{i}.experts.{p}" for i in range(layers)
                    for p in ("gate_up_proj", "down_proj")}
    scale_names = {f"model.language_model.layers.{i}.router.per_expert_scale" for i in range(layers)}
    for name in sorted(index):
        if "vision" in name or "audio" in name or name in expert_names or name in scale_names:
            continue
        put(name, tensor(name))
        flush()
    for layer in range(layers):
        prefix = f"model.language_model.layers.{layer}"
        gate_up = tensor(f"{prefix}.experts.gate_up_proj").cuda()
        down = tensor(f"{prefix}.experts.down_proj").cuda()
        scale = tensor(f"{prefix}.router.per_expert_scale")
        put(f"{prefix}.router.per_expert_scale", torch.ones_like(scale))
        inter = gate_up.shape[1] // 2
        for e in range(experts):
            gate, up = gate_up[e, :inter], gate_up[e, inter:]
            folded = down[e].float() * scale[e].float().cuda()
            for proj, weight in (("gate_proj", gate), ("up_proj", up), ("down_proj", folded)):
                nibbles, scales = _quantize(weight, group)
                qweight, scales_t, zeros = _pack(nibbles, scales, group)
                base = f"{prefix}.experts.{e}.{proj}"
                put(f"{base}.qweight", qweight)
                put(f"{base}.scales", scales_t)
                put(f"{base}.qzeros", zeros)
        del gate_up, down
        torch.cuda.empty_cache()
        flush()
        print(f"layer {layer + 1}/{layers}", flush=True)
    flush(force=True)
    json.dump({"metadata": {}, "weight_map": out_map}, open(os.path.join(args.dst, "model.safetensors.index.json"), "w"), indent=1)
    config["quantization_config"] = {"quant_method": "gptq", "bits": 4, "group_size": group, "sym": True, "desc_act": False}
    json.dump(config, open(os.path.join(args.dst, "config.json"), "w"), indent=2)
    for name in os.listdir(args.src):
        path = os.path.join(args.src, name)
        if os.path.isfile(path) and not name.endswith(".safetensors") and name not in ("config.json", "model.safetensors.index.json") \
                and not name.startswith("."):
            shutil.copy(path, os.path.join(args.dst, name))
    print("done", flush=True)


if __name__ == "__main__":
    main()
