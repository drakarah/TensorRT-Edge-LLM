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
"""DFlash2 runtime configuration and selector sidecar."""

import os

from ...core import contracts
from ...core.artifacts.runtime_artifacts import write_runtime_artifacts
from ...core.artifacts.tensors import save_safetensors
from ...core.safetensors_np import SafetensorsStore
from . import weights

_SELECTOR_KEYS = {
    "predecessor_codebook": "candidate_selector.predecessor_codebook",
    "successor_codebook": "candidate_selector.successor_codebook",
}


_UBTREE_TABLES_FILE = "ubtree_selector_tables.safetensors"


def _write_ubtree_selector_sidecar(config, args, engine_dir: str) -> None:
    """UBTree sidecar: precomputed token factor tables and the per-depth score scales.

    ``make_ubtree_tables.py`` evaluates ``MLP(target_embedding)`` for the whole vocabulary offline (the factor tables
    are a pure function of the target embedding and the selector's two token MLPs) and stores
    ``predecessor_codebook`` and ``successor_codebook`` [vocab, rank] FP16 and ``depth_alpha`` and ``depth_lambda``
    [block_size - 1] FP32 (the exponentials of the trained log scales) next to the draft checkpoint.
    """
    output_dir = contracts.component_spec(
        args.resolved_component).output_dir(engine_dir)
    expected_shape = (config.vocab_size, config.dflash2_selector_rank)
    depth_count = config.dflash2_block_size - 1
    tensors = {}
    from safetensors import safe_open
    tables_path = os.path.join(args.model_dir, _UBTREE_TABLES_FILE)
    if not os.path.exists(tables_path):
        raise FileNotFoundError(
            f"UBTree draft checkpoint needs {_UBTREE_TABLES_FILE} (made by make_ubtree_tables.py): {tables_path}")
    with safe_open(tables_path, "np") as store:
        keys = set(store.keys())
        for name in ("predecessor_codebook", "successor_codebook"):
            if name not in keys:
                raise KeyError(
                    f"UBTree tables file {_UBTREE_TABLES_FILE} is missing {name!r}")
            tensor = store.get_tensor(name).astype("float16")
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"UBTree table {name!r} must have shape {expected_shape}, got {tuple(tensor.shape)}")
            tensors[name] = tensor
        for name in ("depth_alpha", "depth_lambda"):
            if name not in keys:
                raise KeyError(
                    f"UBTree tables file {_UBTREE_TABLES_FILE} is missing {name!r}")
            tensor = store.get_tensor(name).astype("float32")
            if tuple(tensor.shape) != (depth_count, ):
                raise ValueError(
                    f"UBTree {name!r} must have shape ({depth_count},), got {tuple(tensor.shape)}")
            tensors[name] = tensor
    save_safetensors(os.path.join(output_dir, "dflash2_selector.safetensors"),
                     tensors)


def _write_selector_sidecar(config, args, engine_dir: str) -> None:
    if config.dflash2_ubtree:
        _write_ubtree_selector_sidecar(config, args, engine_dir)
        return
    output_dir = contracts.component_spec(
        args.resolved_component).output_dir(engine_dir)
    expected_shape = (config.vocab_size, config.dflash2_selector_rank)
    tensors = {}
    with SafetensorsStore(args.model_dir) as store:
        for output_name, checkpoint_name in _SELECTOR_KEYS.items():
            if not store.has(checkpoint_name):
                raise KeyError(
                    "DFlash2 draft checkpoint is missing required tensor "
                    f"{checkpoint_name!r}")
            tensor = store.get_f16(checkpoint_name)
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"DFlash2 selector tensor {checkpoint_name!r} must have "
                    f"shape {expected_shape}, got {tuple(tensor.shape)}")
            tensors[output_name] = tensor

    save_safetensors(os.path.join(output_dir, "dflash2_selector.safetensors"),
                     tensors)


def write_artifacts(bundle, config, args, engine_dir: str) -> None:
    del bundle
    if config is None:
        raise ValueError("DFlash2 artifacts require an LLM configuration")
    write_runtime_artifacts(config,
                            args,
                            engine_dir,
                            weight_conversion=weights)
    # LiLiCorr scores candidates in-graph; the runtime reads no selector file.
    if (args.resolved_spec_role == contracts.SpecRole.DRAFT
            and not config.is_lilicorr):
        _write_selector_sidecar(config, args, engine_dir)
