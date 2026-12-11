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
"""Checkpoint-backed dense projection shared by model families."""

import os
from dataclasses import replace
from typing import Optional, Sequence

import numpy as np
import tensorrt as trt

from ..core import quantization, weight_policy
from ..core.weights import LinearWeights
from ..weight_packing import int4 as int4_pack
from . import functional as F
from .module import BuildContext, Module


class Linear(Module):
    """Apply one checkpoint linear with optional decoder TP and LoRA.

    Decoder modules use tensor parallelism by default. Encoder and action
    modules set ``tensor_parallel=False`` and use the same projection without
    decoder-specific weight sharding or collectives.
    """

    _ROW_PARALLEL = frozenset(("o_proj", "down_proj", "out_proj"))
    _COLUMN_PARALLEL = frozenset((
        "q_proj",
        "k_proj",
        "v_proj",
        "qkv_proj",
        "gate_proj",
        "up_proj",
        "gate_up_proj",
        "in_proj",
        "in_proj_qkv",
        "in_proj_qkvz",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "in_proj_ba",
    ))

    def __init__(
        self,
        ctx: BuildContext,
        prefix: str,
        rank: Optional[int] = None,
        *,
        tensor_parallel: bool = True,
        tp_mode: Optional[str] = None,
        tp_output_segments: Sequence[int] = ()
    ) -> None:
        super().__init__(ctx, prefix)
        self.rank = rank
        self.tensor_parallel = tensor_parallel
        self.explicit_tp_mode = tp_mode
        self.tp_output_segments = tuple(
            int(size) for size in tp_output_segments)

    def plain_descriptor(self):
        """Weights of this linear when it lowers to one plain projection (no tensor parallelism, adapter or LoRA), else None.

        Lets a caller fuse the projection with its input expression (GatedMLP's fused SiLU product).
        """
        if self.has_adapter() or self._uses_lora() or self.cfg.tp_size > 1:
            return None
        return self.weight_descriptor()

    def forward(self,
                hidden_states,
                rank: Optional[int] = None,
                out_dtype=None):
        """Project ``hidden_states``; ``out_dtype`` selects the output type.

        Every precision returns ``out_dtype``. A projection whose result is
        final writes it directly when its kernel can (packed Q8_0); otherwise
        the FP16 result is cast after any adapter, LoRA or all-reduce.
        """
        rank = (self.rank if self.rank is not None else
                hidden_states.ndim) if rank is None else rank
        tp_mode = self._tp_mode()
        final = not (self.has_adapter() or
                     (self.tensor_parallel and tp_mode == "row"
                      and self.cfg.tp_size > 1))
        output = self._project(hidden_states, rank, tp_mode,
                               out_dtype if final else None)
        if out_dtype is not None and output.dtype != out_dtype:
            output = F.cast(output, out_dtype)
        return output

    def _project(self, hidden_states, rank: int, tp_mode: str, out_dtype):
        quant_type = self.quant_type()
        if (quant_type == quantization.QUANT_FP16 and self._q8_0_enabled() and self.cfg.tp_size == 1
                and not self.has_adapter() and not self._uses_lora()):
            q8 = self._q8_0_linear(hidden_states, rank, out_dtype)
            if q8 is not None:
                return q8
        if (quant_type == quantization.QUANT_NVFP4_A16
                or self.weights.uses_w4a16_fallback(quant_type)):
            full_descriptor = self._full_descriptor(quant_type, False)
            descriptor = full_descriptor
            if self.tensor_parallel:
                descriptor = self.weights.shard_linear(full_descriptor,
                                                       tp_mode,
                                                       self.cfg.tp_size,
                                                       self.cfg.tp_rank,
                                                       self.tp_output_segments)
            if descriptor.quant_type != quantization.QUANT_NVFP4_A16:
                raise ValueError(f"{self.prefix}: W4A16 fallback produced "
                                 f"{descriptor.quant_type!r}")
            output = F.nvfp4_a16_linear_from_weights(hidden_states,
                                                     descriptor,
                                                     rank,
                                                     self.ctx.options.sm110,
                                                     name=self.prefix)
            output = self._apply_static_adapter(hidden_states, output, tp_mode,
                                                rank)
            if self.tensor_parallel and self._uses_lora():
                output = F.dynamic_lora(hidden_states, output, self.prefix,
                                        descriptor.in_features,
                                        descriptor.out_features)
            if tp_mode == "row" and self.cfg.tp_size > 1:
                output = F.all_reduce(output, self.cfg.tp_size)
            return output
        if not self.tensor_parallel:
            output = F.linear_from_weights(hidden_states,
                                           self.weight_descriptor(),
                                           rank,
                                           name=self.prefix,
                                           out_dtype=out_dtype)
            return self._apply_static_adapter(hidden_states, output,
                                              "replicated", rank)
        use_fused_nvfp4_tp = (tp_mode == "row" and self.cfg.tp_size > 1
                              and quant_type == "nvfp4"
                              and not self.has_adapter() and
                              (not self.ctx.options.sm12x
                               or self.ctx.options.sm12x_nvfp4_gemm_allreduce))
        if (quant_type == quantization.QUANT_FP8 and self._fp8_gemv_enabled() and rank == 2 and self.cfg.tp_size == 1
                and not self.has_adapter() and not self._uses_lora()):
            fp8 = self._fp8_gemv(hidden_states)
            if fp8 is not None:
                return fp8
        if (quant_type == quantization.QUANT_FP16 and self._int4_gemv_enabled() and rank == 2 and self.cfg.tp_size == 1
                and not self.has_adapter() and not self._uses_lora()):
            int4 = self._int4_gemv(hidden_states, rank)
            if int4 is not None:
                return int4
        if (quant_type == quantization.QUANT_FP16 and self._int8_gemv_enabled() and rank == 2 and self.cfg.tp_size == 1
                and not self.has_adapter() and not self._uses_lora()):
            int8 = self._int8_gemv(hidden_states)
            if int8 is not None:
                return int8
        full_descriptor = self._full_descriptor(quant_type, use_fused_nvfp4_tp)
        descriptor = self.weights.shard_linear(full_descriptor, tp_mode,
                                               self.cfg.tp_size,
                                               self.cfg.tp_rank,
                                               self.tp_output_segments)
        if use_fused_nvfp4_tp:
            sharded_weights = replace(descriptor, bias=None, bias_recipe=None)
            return F.fused_nvfp4_gemm_all_reduce(
                hidden_states,
                sharded_weights,
                full_descriptor.bias,
                self.cfg.tp_size,
                rank,
                name=self.prefix,
                bias_recipe=full_descriptor.bias_recipe,
                # Qualified SM12x kernels consume raw FP8 block scales and
                # apply their FP32 global scales in the GEMM epilogue.
                raw_activation_scale=self.ctx.options.
                sm12x_nvfp4_gemm_allreduce)
        output = F.linear_from_weights(hidden_states,
                                       descriptor,
                                       rank,
                                       name=self.prefix,
                                       out_dtype=out_dtype)
        output = self._apply_static_adapter(hidden_states, output, tp_mode,
                                            rank)
        if self._uses_lora():
            output = F.dynamic_lora(hidden_states, output, self.prefix,
                                    descriptor.in_features,
                                    descriptor.out_features)
        if tp_mode == "row" and self.cfg.tp_size > 1:
            output = F.all_reduce(output, self.cfg.tp_size)
        return output

    def _fp8_gemv_enabled(self) -> bool:
        """EDGELLM_FP8_GEMV at build: "attn" runs the FP8 projections whose name contains "attn" on the FP8-weight / FP16-activation plugin (decode GEMV at
        memory bandwidth, tensor-core GEMM for prefill) instead of TensorRT's FP8 matmul; "all" takes every FP8 linear (the LM head already runs at bandwidth)."""
        mode = os.environ.get("EDGELLM_FP8_GEMV", "")
        return mode == "all" or (mode == "attn" and "attn" in self.prefix)

    def _q8_0_enabled(self) -> bool:
        """EDGELLM_Q8_0_PROJ at build: comma-separated name fragments; an FP16-checkpoint projection whose name contains one runs as llama.cpp Q8_0
        (blocks of 32, FP16 scale) on Q8_0LinearPlugin, activations quantized to Q8_1. Qwen4: "key_proj,value_proj,index_qk_proj" (PLE and QSA indexer, -0.22 ms
        per token); the router as Q8_0 is slower."""
        return any(x and x in self.prefix for x in os.environ.get("EDGELLM_Q8_0_PROJ", "").split(","))

    def q8_0_blocks(self):
        """Q8_0 packing of this FP16 checkpoint projection: int8 [N, K/32, 34] (FP16 scale bytes then 32 values per block) or None when it cannot take it."""
        descriptor = self.weights.linear(self.prefix, quantization.QUANT_FP16)
        weight = descriptor.weight
        if (descriptor.bias is not None or not isinstance(weight, np.ndarray) or weight.ndim != 2 or weight.dtype.kind not in "fV"
                or weight.shape[1] % 32 != 0):
            print(f"Q8_0: {self.prefix} stays FP16 (bias {descriptor.bias is not None}, weight {type(weight).__name__} "
                  f"{getattr(weight, 'dtype', None)} {getattr(weight, 'shape', None)})", flush=True)
            return None
        n, k = weight.shape
        print(f"Q8_0: {self.prefix} {weight.shape} -> q8_0", flush=True)
        blocks = np.empty((n, k // 32, 34), np.int8)
        for start in range(0, n, 4096):
            block = weight[start:start + 4096].astype(np.float32).reshape(-1, k // 32, 32)
            scale = (np.abs(block).max(axis=2, keepdims=True) / 127.0).astype(np.float16)
            safe = np.where(scale == 0, 1.0, scale.astype(np.float32))
            q = np.clip(np.rint(block / safe), -127, 127).astype(np.int8)
            blocks[start:start + 4096, :, :2] = scale.view(np.int8).reshape(-1, k // 32, 2)
            blocks[start:start + 4096, :, 2:] = q
        return blocks

    def _q8_0_linear(self, hidden_states, rank, out_dtype):
        blocks = self.q8_0_blocks()
        if blocks is None:
            return None
        n, blocks_k, _ = blocks.shape
        weights = LinearWeights(quantization.QUANT_Q8_0, blocks, None, logical_out_features=n, logical_in_features=blocks_k * 32)
        return F.linear_from_weights(hidden_states, weights, rank, name=self.prefix, out_dtype=out_dtype)

    def fused_pair(self, other: "Linear", hidden_states, rank: Optional[int] = None):
        """Two projections of the same input as one INT4 GEMM (see fused_group); returns (self(x), other(x)) or None."""
        return self.fused_group([other], hidden_states, rank)

    def fused_group(self, others, hidden_states, rank: Optional[int] = None):
        """Sliced outputs of :meth:`fused_group_raw`: the tuple (self(x), others[0](x), ...) or None."""
        raw = self.fused_group_raw(others, hidden_states, rank)
        if raw is None:
            return None
        out, widths, rank = raw
        pieces, offset = [], 0
        for width in widths:
            pieces.append(out.slice_last_dim(offset, width, rank))
            offset += width
        return tuple(pieces)

    def fused_group_raw(self, others, hidden_states, rank: Optional[int] = None):
        """EDGELLM_FUSE_PAIRS=1 at build: INT4 projections of the same input run as one Int4GroupwiseGemmPluginV2 of the summed width, split afterwards.

        The V2 fragment layout puts the 128-wide N block outermost, so weights with N a multiple of 128 stacked along rows are the packing of the
        concatenated matrix, and the [K/group, N] scales concatenate along N. Returns the tuple (self(x), others[0](x), ...) or None when the group
        cannot be fused (the caller then projects them separately). Qwen4: shared expert gate+up and attention k+v, -0.26 ms per token."""
        members = [self] + list(others)
        if os.environ.get("EDGELLM_FUSE_PAIRS", "0") != "1" or self.cfg.tp_size > 1:
            return None
        rank = (self.rank if self.rank is not None else hidden_states.ndim) if rank is None else rank
        qt = self.quant_type()
        if os.environ.get("EDGELLM_FUSE_PAIRS_DEBUG"):
            print(f"FUSE_PAIRS?: {[m.prefix for m in members]} qt={[m.quant_type() for m in members]} ver={self.weights.int4_gemm_plugin_version}", flush=True)
        if (any(m.quant_type() != qt for m in members) or qt not in (quantization.QUANT_INT4_GPTQ, quantization.QUANT_INT4_AWQ)
                or self.weights.int4_gemm_plugin_version != 2
                or any(m.has_adapter() or m._uses_lora() for m in members)):
            return None
        ds = [m.weights.linear(m.prefix, qt) for m in members]
        for d in ds:
            if (d.bias is not None or d.zero_correction is not None or d.pre_quant_scale is not None
                    or d.affine_bias is not None or not isinstance(d.weight, np.ndarray) or not isinstance(d.weight_scale, np.ndarray)
                    or d.out_features % 128 != 0):
                return None
        a = ds[0]
        for d in ds[1:]:
            if (a.in_features != d.in_features or a.group_size != d.group_size or a.weight.shape[1:] != d.weight.shape[1:]
                    or a.weight_scale.ndim != 2 or a.weight_scale.shape[0] != d.weight_scale.shape[0]):
                return None
        pa = a.activation_permutation
        for d in ds[1:]:
            pb = d.activation_permutation
            if (pa is None) != (pb is None) or (pa is not None and not (isinstance(pa, np.ndarray) and isinstance(pb, np.ndarray)
                                                                        and np.array_equal(pa, pb))):
                return None  # same input, so GPTQ act-order normally gives all the same permutation; otherwise they cannot share one gather
        widths = [d.out_features for d in ds]
        print(f"FUSE_PAIRS: {' + '.join(m.prefix for m in members)} -> one GEMM of N={sum(widths)}", flush=True)
        fused = LinearWeights(qt, np.concatenate([d.weight for d in ds], axis=0), None,
                              weight_scale=np.concatenate([d.weight_scale for d in ds], axis=1), group_size=a.group_size,
                              activation_permutation=pa,
                              logical_out_features=sum(widths), logical_in_features=a.in_features)
        out = F.linear_from_weights(hidden_states, fused, rank, name="+".join([self.prefix] + [m.prefix.rsplit(".", 1)[-1] for m in others]))
        return out, widths, rank

    def _int8_gemv_enabled(self) -> bool:
        """EDGELLM_INT8_GEMV at build: FP16-checkpoint projections run as INT8 weight-only (per-row scale, round-to-nearest) on the FP8-linear plugin's
        INT8 path. "attn" takes the projections whose name contains "attn", "attn+head" also the LM head ("unembed"), "all" every projection."""
        mode = os.environ.get("EDGELLM_INT8_GEMV", "")
        if mode == "all":
            return True
        if mode in ("attn", "attn+head") and "attn" in self.prefix:
            return True
        return mode == "attn+head" and "unembed" in self.prefix

    def _int4_gemv_enabled(self) -> bool:
        """EDGELLM_INT4_GEMV at build: like EDGELLM_INT8_GEMV but INT4 (group EDGELLM_INT4_GROUP, default 32, symmetric round-to-nearest with a
        small clip search, or GPTQ tensors from EDGELLM_INT4_GPTQ_DIR) on the INT4 groupwise plugin of the build's --int4-gemm-plugin-version (1: legacy AWQ GEMV,
        group 128 only; 2, the builder default: CuTe DSL GEMV and GEMM). Takes precedence over INT8 for the
        layers it selects, so "attn" with EDGELLM_INT8_GEMV=attn+head gives INT4 projections and an INT8 head."""
        mode = os.environ.get("EDGELLM_INT4_GEMV", "")
        if any(x and x in self.prefix for x in os.environ.get("EDGELLM_INT4_EXCLUDE", "").split(",")):
            return False
        if mode == "all":
            return True
        if mode in ("attn", "attn+head") and "attn" in self.prefix:
            return True
        return mode == "attn+head" and "unembed" in self.prefix

    def _int4_gemv(self, hidden_states, rank):
        descriptor = self.weights.linear(self.prefix, quantization.QUANT_FP16)
        weight = descriptor.weight
        group = int(os.environ.get("EDGELLM_INT4_GROUP", "32"))
        if (descriptor.bias is not None or not isinstance(weight, np.ndarray) or weight.ndim != 2 or weight.dtype.kind not in "fV"
                or weight.shape[0] % 4 != 0 or weight.shape[1] % 64 != 0 or weight.shape[1] % group != 0):
            print(f"INT4 GEMV: {self.prefix} stays FP16/INT8 (bias {descriptor.bias is not None}, weight {type(weight).__name__} "
                  f"{getattr(weight, 'dtype', None)} {getattr(weight, 'shape', None)})", flush=True)
            return None
        n, k = weight.shape
        print(f"INT4 GEMV: {self.prefix} {weight.shape} -> int4 g{group}", flush=True)
        gptq_dir = os.environ.get("EDGELLM_INT4_GPTQ_DIR", "")
        if gptq_dir:  # GPTQ result of gptq_dense.py: nibbles [N, K] (value + 8) and fp16 scales [K / group, N]
            blob = np.load(os.path.join(gptq_dir, self.prefix + ".npz"))
            nibbles, scales = blob["nibbles"], blob["scales"].astype(np.float16)
            if nibbles.shape != (n, k) or scales.shape != (k // group, n):
                raise ValueError(f"{self.prefix}: GPTQ tensors {nibbles.shape} / {scales.shape} do not match {(n, k)} group {group}")
            packed = int4_pack._pack_for_gemm(nibbles, self.weights.int4_gemm_plugin_version)
            weights = LinearWeights(quantization.QUANT_INT4_GPTQ, packed, None, weight_scale=scales, group_size=group,
                                    logical_out_features=n, logical_in_features=k)
            return F.linear_from_weights(hidden_states, weights, rank, name=self.prefix)
        nibbles = np.empty((n, k), np.uint8)
        scales = np.empty((k // group, n), np.float16)
        ratios = (1.0, 0.92, 0.85, 0.78)  # clip search: the scale is amax / (7.5 / ratio...) per group, best MSE wins
        step = max(1, 4096 * 2304 // k)
        for start in range(0, n, step):
            block = weight[start:start + step].astype(np.float32).reshape(-1, k // group, group)
            amax = np.maximum(np.abs(block).max(axis=2, keepdims=True), 1e-8)
            best_err = None
            for ratio in ratios:
                scale = (amax * ratio / 7.5).astype(np.float16).astype(np.float32)
                q = np.clip(np.rint(block / scale), -8, 7)
                err = ((q * scale - block) ** 2).sum(axis=2, keepdims=True)
                if best_err is None:
                    best_err, best_q, best_s = err, q, scale
                else:
                    better = err < best_err
                    best_err = np.where(better, err, best_err)
                    best_q = np.where(better, q, best_q)
                    best_s = np.where(better, scale, best_s)
            nibbles[start:start + step] = (best_q + 8).astype(np.uint8).reshape(-1, k)
            scales[:, start:start + step] = best_s[:, :, 0].T.astype(np.float16)
        packed = int4_pack._pack_for_gemm(nibbles, self.weights.int4_gemm_plugin_version)
        weights = LinearWeights(quantization.QUANT_INT4_GPTQ, packed, None, weight_scale=scales, group_size=group,
                                logical_out_features=n, logical_in_features=k)
        return F.linear_from_weights(hidden_states, weights, rank, name=self.prefix)

    def int8_rows(self):
        """Per-row INT8 quantisation of this FP16 checkpoint projection: (int8 [N, K], float32 scale [N]) or None when it cannot take the INT8 path."""
        # the FP16 path externalizes dense weights (metadata only); INT8 needs the values to quantize, and bakes the result into the engine
        descriptor = self.weights.linear(self.prefix, quantization.QUANT_FP16)
        weight = descriptor.weight
        if (descriptor.bias is not None or not isinstance(weight, np.ndarray) or weight.ndim != 2 or weight.dtype.kind not in "fV"
                or weight.shape[0] % 8 != 0 or weight.shape[1] % 32 != 0):
            print(f"INT8 GEMV: {self.prefix} stays FP16 (bias {descriptor.bias is not None}, weight {type(weight).__name__} "
                  f"{getattr(weight, 'dtype', None)} {getattr(weight, 'shape', None)})", flush=True)
            return None
        print(f"INT8 GEMV: {self.prefix} {weight.shape} -> int8 per-row", flush=True)
        n, k = weight.shape
        quantized = np.empty((n, k), np.int8)
        scale = np.empty((n, ), np.float32)
        for start in range(0, n, 8192):  # row chunks keep the float32 temporary small (the LM head is 201,024 x 2,304)
            block = weight[start:start + 8192].astype(np.float32)
            amax = np.maximum(np.abs(block).max(axis=1), 1e-8)
            scale[start:start + 8192] = amax / 127.0
            quantized[start:start + 8192] = np.clip(np.rint(block / scale[start:start + 8192, None]), -127, 127).astype(np.int8)
        return quantized, scale

    def _int8_gemv(self, hidden_states):
        rows = self.int8_rows()
        if rows is None:
            return None
        # EDGELLM_INT8_MMA=1 at build: tensor-core kernels over mma-ordered bytes (any token count; verify steps of 3-8 tokens and prefill gain most)
        mma = os.environ.get("EDGELLM_INT8_MMA") == "1" and rows[0].shape[1] % 64 == 0
        return F.int8_linear(hidden_states, rows[0], rows[1], name=self.prefix, mma=mma)

    def _fp8_gemv(self, hidden_states):
        descriptor = self.weight_descriptor()
        weight = descriptor.weight
        if (descriptor.bias is not None or not isinstance(weight, np.ndarray) or weight.dtype != np.uint8 or weight.ndim != 2
                or descriptor.weight_scale is None or weight.shape[0] % 8 != 0 or weight.shape[1] % 32 != 0):
            return None
        return F.fp8_linear(hidden_states, weight, descriptor.weight_scale, name=self.prefix)

    def forward_f32(self, hidden_states, rank: Optional[int] = None):
        """Apply an FP16 checkpoint projection with FP32 accumulation."""
        if self.has_adapter():
            raise ValueError(
                f"{self.prefix}: FP32 projection does not support adapters")
        rank = (self.rank if self.rank is not None else
                hidden_states.ndim) if rank is None else rank
        output = F.linear_f32_from_weights(hidden_states,
                                           self.weight_descriptor(),
                                           self.prefix, rank)
        if self._tp_mode() == "row" and self.cfg.tp_size > 1:
            output = F.all_reduce(output, self.cfg.tp_size)
        return output

    def quant_type(self) -> str:
        """Return the compiled precision selected for this projection."""
        mode = self.ctx.options.dense_quant
        if mode == "fp16":
            return "fp16"
        if (mode == "nvfp4-qdq" and self.weights.is_nvfp4(self.prefix)
                and self.weights.nvfp4_quantizes_activations(self.prefix)):
            return "nvfp4"
        return self.weights.module_quant_type(
            self.prefix,
            tie_word_embeddings=bool(
                getattr(self.cfg, "tie_word_embeddings", False)))

    def weight_descriptor(self):
        """Load and tensor-parallel shard the base projection weights."""
        descriptor = self._full_descriptor(self.quant_type(), False)
        if not self.tensor_parallel:
            return descriptor
        tp_mode = self._tp_mode()
        return self.weights.shard_linear(descriptor, tp_mode, self.cfg.tp_size,
                                         self.cfg.tp_rank,
                                         self.tp_output_segments)

    def _full_descriptor(self, quant_type: str, use_fused_nvfp4_tp: bool):
        tp_size = int(getattr(self.cfg, "tp_size", 1))
        # Runtime checkpoint recipes describe one contiguous TP shard, so
        # segmented GDN Q/K/V projections remain engine constants.
        if self.tp_output_segments and tp_size > 1:
            return self.weights.linear(self.prefix, quant_type)
        external_kind = (weight_policy.EXTERNAL_WEIGHT_NVFP4_A16
                         if quant_type == quantization.QUANT_NVFP4_A16
                         and tp_size == 1 and not self.ctx.options.sm110 else
                         weight_policy.EXTERNAL_WEIGHT_NVFP4_TP
                         if use_fused_nvfp4_tp else "")
        return self.weights.linear_descriptor(
            self.prefix,
            quant_type,
            external_kind=external_kind,
        )

    def has_adapter(self) -> bool:
        """Whether this projection needs model or runtime LoRA handling."""
        return (self.weights.linear_adapter(self.prefix) is not None
                or self._uses_lora())

    def _apply_static_adapter(self, hidden_states, output, tp_mode: str,
                              rank: int):
        adapter = self.weights.linear_adapter(self.prefix)
        if adapter is None:
            return output
        adapter_a, adapter_b, scale = adapter
        if self.tensor_parallel and self.cfg.tp_size > 1:
            if tp_mode == "column":
                adapter_b = np.split(adapter_b, self.cfg.tp_size,
                                     axis=0)[self.cfg.tp_rank]
            elif tp_mode == "row":
                adapter_a = np.split(adapter_a, self.cfg.tp_size,
                                     axis=1)[self.cfg.tp_rank]
        low_rank = F.linear_f32(hidden_states,
                                np.ascontiguousarray(adapter_a),
                                rank=rank)
        residual = F.linear_f32(low_rank,
                                np.ascontiguousarray(adapter_b),
                                rank=rank)
        promoted = output.cast(trt.float32) + residual * np.float32(scale)
        return promoted.cast(output.dtype)

    def _tp_mode(self) -> str:
        if not self.tensor_parallel:
            return "replicated"
        if self.explicit_tp_mode is not None:
            return self.explicit_tp_mode
        if self.cfg.tp_size == 1:
            return "replicated"
        suffix = self.prefix.rsplit(".", 1)[-1]
        if suffix in self._ROW_PARALLEL:
            return "row"
        if suffix in self._COLUMN_PARALLEL:
            return "column"
        return "replicated"

    def _uses_lora(self) -> bool:
        return (self.ctx.options.max_lora_rank > 0
                and self.prefix not in ("lm_head", "model.embed_tokens")
                and not self.prefix.endswith("embed_tokens"))


class DynamicLinear(Module):
    """Apply a runtime-provided output matrix instead of checkpoint weights."""

    def __init__(self, ctx: BuildContext, in_features: int) -> None:
        super().__init__(ctx)
        self.in_features = in_features

    def forward(self, hidden_states, weight):
        if hidden_states.rank < 2:
            raise ValueError(
                "DynamicLinear input must have at least two dimensions")
        weight_shape = ((1, ) * (hidden_states.rank - 2) +
                        (-1, self.in_features))
        weight = weight.reshape(weight_shape)
        return hidden_states.matmul(weight,
                                    rhs_op=trt.MatrixOperation.TRANSPOSE)
