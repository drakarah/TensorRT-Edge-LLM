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
"""Recurrent and stateful sequence operations."""

from typing import List, Optional, Tuple, Union

from ..ragged import RaggedDecoderInputs
from ..tensor import Tensor
from ._operation import operation


def causal_conv1d(
    hidden_states: Tensor,
    weight: Tensor,
    bias: Tensor,
    conv_state: Tensor,
    ragged: RaggedDecoderInputs,
    groups: int,
    padding: int,
    dilation: int = 1,
    tree_parent_ids: Optional[Tensor] = None,
    tree_depths: Optional[Tensor] = None,
    use_intermediate: bool = False,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """Run stateful depthwise causal convolution.

    ``padding`` must equal ``(kernel - 1) * dilation`` and the state supplied
    must be that many steps wide; the implementation derives the kernel width
    from the weight and validates both.
    """
    if (tree_parent_ids is None) != (tree_depths is None):
        raise ValueError(
            "tree parent IDs and depths must be supplied together")
    if tree_parent_ids is not None and not use_intermediate:
        raise ValueError("Recurrent ancestry requires intermediate output")
    if use_intermediate and (tree_parent_ids is None
                             or ragged.spec_verify_layout is None):
        raise ValueError(
            "Verify state requires parent IDs, depths and spec_verify_layout")
    attributes = {
        "stride": 1,
        "padding": padding,
        "dilation": dilation,
        "groups": groups,
        "use_spec_verify_state": int(use_intermediate),
    }
    inputs = [
        hidden_states, weight, bias, conv_state, ragged.query_lengths,
        ragged.query_start_offsets, ragged.state_indices,
        ragged.execution_phase_marker, ragged.context_sequence_count_carrier
    ]
    if use_intermediate:
        inputs.extend(
            (tree_parent_ids, tree_depths, ragged.spec_verify_layout))
    result = operation("causal_conv1d",
                       inputs,
                       output_count=3 if use_intermediate else 2,
                       **attributes)
    hidden_states, conv_state = result[:2]
    intermediate = result[2] if use_intermediate else None
    return hidden_states, conv_state, intermediate


def gated_delta_net(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    b: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    state: Tensor,
    ragged: RaggedDecoderInputs,
    key_head_dim: int,
    value_head_dim: int,
    tree_parent_ids: Optional[Tensor] = None,
    tree_depths: Optional[Tensor] = None,
    use_intermediate: bool = False,
    use_diffusion_state: bool = False,
    tree_scratch_rows: int = 0,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """Run recurrent Gated DeltaNet attention.

    ``tree_scratch_rows`` (DDTree only) declares the intermediate-states output as that many rows of
    ``num_value_heads * key_dim * value_dim`` fp32 per sequence instead of one row per verified token: the chunk-form
    tree verify only needs its stash and scratch there, not a full state per token. 0 keeps the token-major layout.
    """
    if tree_scratch_rows < 0:
        raise ValueError("tree_scratch_rows must be non-negative")
    if (tree_parent_ids is None) != (tree_depths is None):
        raise ValueError(
            "tree parent IDs and depths must be supplied together")
    if tree_parent_ids is not None and not use_intermediate:
        raise ValueError("Recurrent ancestry requires intermediate output")
    if use_intermediate and tree_parent_ids is None:
        raise ValueError("Verify state requires parent IDs and depths")
    attributes = {
        "k_dim": key_head_dim,
        "v_dim": value_head_dim,
        "use_spec_verify_state": int(use_intermediate),
        "use_diffusion_state": int(use_diffusion_state),
    }
    if tree_scratch_rows:
        if tree_parent_ids is None:
            raise ValueError("tree_scratch_rows applies to tree-verify recurrent state only")
        attributes["tree_scratch_rows"] = int(tree_scratch_rows)
    inputs = [
        q, k, v, a, b, a_log, dt_bias, state, ragged.query_lengths,
        ragged.query_start_offsets, ragged.state_indices,
        ragged.execution_phase_marker, ragged.context_sequence_count_carrier
    ]
    if use_intermediate:
        inputs.extend((tree_parent_ids, tree_depths))
    result = operation("gated_delta_net",
                       inputs,
                       output_count=3 if use_intermediate else 2,
                       **attributes)
    hidden_states, state = result[:2]
    intermediate = result[2] if use_intermediate else None
    return hidden_states, state, intermediate


def update_ssm_state(
    x: Tensor,
    a: Tensor,
    b: Tensor,
    c: Tensor,
    d: Tensor,
    dt: Tensor,
    dt_bias: Tensor,
    state: Tensor,
    ragged: RaggedDecoderInputs,
    dim: int,
    dstate: int,
    nheads: int,
    ngroups: int,
    tree_parent_ids: Optional[Tensor] = None,
    tree_depths: Optional[Tensor] = None,
    use_intermediate: bool = False,
) -> Union[Tuple[Tensor, Tensor], Tuple[Tensor, Tensor, Tensor, Tensor, Tensor,
                                        Tensor]]:
    """Run selective state update."""
    if (tree_parent_ids is None) != (tree_depths is None):
        raise ValueError(
            "tree parent IDs and depths must be supplied together")
    if tree_parent_ids is not None and not use_intermediate:
        raise ValueError("Recurrent ancestry requires intermediate output")
    if use_intermediate and (tree_parent_ids is None
                             or ragged.spec_verify_layout is None):
        raise ValueError(
            "Verify state requires parent IDs, depths and spec_verify_layout")
    inputs = [
        x, a, b, c, d, dt, dt_bias, state, ragged.query_lengths,
        ragged.query_start_offsets, ragged.state_indices,
        ragged.execution_phase_marker, ragged.context_sequence_count_carrier
    ]
    if use_intermediate:
        inputs.extend(
            (tree_parent_ids, tree_depths, ragged.spec_verify_layout))
    return operation("update_ssm_state",
                     inputs,
                     output_count=6 if use_intermediate else 2,
                     dim=dim,
                     dstate=dstate,
                     nheads=nheads,
                     ngroups=ngroups,
                     dt_softplus=1,
                     chunk_size=1,
                     use_spec_verify_state=int(use_intermediate),
                     time_step_limit=[0.0, float("inf")])


def inkling2_short_conv(
    x: Tensor,
    taps: Tensor,
    conv_state: Tensor,
    ragged: RaggedDecoderInputs,
    channels: int,
    kernel_size: int,
    scale: float,
    dynamic_taps: Optional[Tensor] = None,
    groups: int = 0,
    state_offset: int = 0,
    intermediate: int = 0,
    post_op: int = 0,
    head_dim: int = 0,
    post_param: float = 0.0,
) -> Tuple[Tensor, ...]:
    """Run one Inkling 2 short convolution with residual and return output plus present state.

    ``taps`` is [channels, kernel_size] FP32 with lag 0 (the current token) first.
    ``dynamic_taps`` [tokens, groups * kernel_size] adds per-token taps shared
    by ``channels / groups`` consecutive channels. The convolution uses state
    channels ``state_offset .. state_offset + channels``. With ``intermediate`` a third output [tokens, channels, kernel_size] holds the state after
    every token (speculative verification restores the last accepted one). ``post_op`` 1 applies a per-head L2 clip to ``post_param`` and 2 a per-head unweighted
    RMS norm with eps ``post_param`` to the FP16 output (heads of ``head_dim`` = 128 channels; the K and V paths of the attention blocks), instead of separate graph ops.
    """
    if (dynamic_taps is None) != (groups == 0):
        raise ValueError("dynamic_taps and groups must be given together")
    inputs = [
        x, taps, conv_state, ragged.query_start_offsets, ragged.query_lengths,
        ragged.state_indices
    ]
    if dynamic_taps is not None:
        inputs.append(dynamic_taps)
    return operation("inkling2_short_conv",
                     inputs,
                     output_count=3 if intermediate else 2,
                     channels=channels,
                     kernel_size=kernel_size,
                     groups=groups,
                     scale=scale,
                     state_offset=state_offset,
                     **({"intermediate": int(intermediate)} if intermediate else {}),
                     **({"post_op": int(post_op), "head_dim": int(head_dim), "post_param": float(post_param)} if post_op else {}))


def inkling2_block_residual(states: List[Tensor], queries: Tensor,
                            num_queries: int, hidden: int,
                            eps: float, tap: int = -1) -> List[Tensor]:
    """Softmax-weighted mix of the RMS-normalised block states for every query row.

    ``states`` are [tokens, hidden] FP32 tensors, ``queries`` is [num_queries, hidden] FP32; returns one
    [tokens, hidden] FP32 tensor per query.
    """
    outputs = operation("inkling2_block_residual",
                        list(states) + [queries],
                        output_count=num_queries,
                        hidden=hidden,
                        num_states=len(states),
                        num_queries=num_queries,
                        eps=eps,
                        **({"tap": tap} if tap >= 0 else {}))
    return [outputs] if isinstance(outputs, Tensor) else list(outputs)


def inkling2_message_gate(hidden: Tensor, message: Tensor, down: Tensor, forget: Tensor, gain: Tensor, hidden_size: int, rank: int, eps: float) -> Tensor:
    """Inkling 2 message gate in one plugin: (1 - tanh(forget(low))) * hidden + tanh(gain(low)) * message with low = down([rms(hidden), rms(message)]).

    ``hidden`` and ``message`` are [tokens, hidden] FP32; ``down`` [rank, hidden], ``forget`` and ``gain`` [hidden, rank / 2] are int32 constants holding
    packed BF16 pairs (the checkpoint's BF16 layout, so no value changes).
    """
    return operation("inkling2_message_gate", [hidden, message, down, forget, gain], hidden=hidden_size, rank=rank, eps=eps)


def inkling2_norm_route(x: Tensor, norm_w: Tensor, route_w: Optional[Tensor], hidden_size: int, experts: int, eps: float):
    """Weighted RMS norm of a layer input in one plugin, optionally with the MoE router matmul folded in.

    ``x`` is [tokens, hidden] FP32, ``norm_w`` [hidden] FP32 and, with ``experts`` > 0, ``route_w`` [experts, hidden] FP32 holds the router matrix times the norm weight
    (column-wise). Returns the normed activations [tokens, hidden] FP16, and with a router also the FP32 logits [tokens, experts].
    """
    inputs = [x, norm_w] + ([route_w] if experts > 0 else [])
    outputs = operation("inkling2_norm_route", inputs, output_count=2 if experts > 0 else 1, hidden=hidden_size, experts=experts, eps=eps)
    return list(outputs) if experts > 0 else outputs


def inkling2_hessian_tap(x: Tensor, dim: int, slot: int) -> Tensor:
    """Calibration identity: returns ``x`` ([tokens, dim] FP16) unchanged and, when EDGELLM_HESSIAN_DIR is set at run time, accumulates X^T X per ``slot``."""
    return operation("inkling2_hessian_tap", [x], dim=dim, slot=slot)


def sensenova_mhc_route(residual: Tensor, single_stream: bool, router_weight: Tensor, router_bias: Tensor, norm_weight: Tensor, hidden: int, iterations: int,
                        pre_scale: float, eps: float) -> Tuple[Tensor, Tensor, Tensor]:
    """SenseNova-Loop two-stream mHC router: returns (normed FP16 [T, H], post FP32 [T, 2], mix FP32 [T, 4]).

    ``residual`` is the [T, 2H] FP32 stream pair, or with ``single_stream`` one [T, H] FP16 row standing for both streams; ``router_weight`` [8, 2H], ``router_bias`` [8]
    and ``norm_weight`` [H] (the layer norm's 1 + weight) are FP32 constants.
    """
    return operation("sensenova_mhc", [residual, router_weight, router_bias, norm_weight],
                     output_count=3,
                     mode=0,
                     hidden=hidden,
                     iterations=iterations,
                     singleStream=int(single_stream),
                     leave=0,
                     preScale=float(pre_scale),
                     eps=float(eps),
                     tag=0)


def sensenova_mhc_merge(residual: Tensor, single_stream: bool, branch: Tensor, post: Tensor, mix: Tensor, hidden: int, leave: bool) -> Tensor:
    """mix @ streams + post * branch: [T, 2H] FP32, or with ``leave`` the stream mean as [T, H] FP16."""
    return operation("sensenova_mhc", [residual, branch, post, mix],
                     mode=1,
                     hidden=hidden,
                     iterations=1,
                     singleStream=int(single_stream),
                     leave=int(leave),
                     preScale=1.0,
                     eps=1e-6,
                     tag=0)


def sensenova_tap(x: Tensor, hidden: int, tag: int) -> Tensor:
    """Debug identity on an FP16 [T, H] tensor: with EDGELLM_SN_DUMP_DIR set at run time the tensor is written to a file named by ``tag``."""
    return operation("sensenova_mhc", [x], mode=2, hidden=hidden, iterations=1, singleStream=0, leave=0, preScale=1.0, eps=1e-6, tag=tag)
