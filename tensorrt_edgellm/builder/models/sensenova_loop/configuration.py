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
"""SenseNova-Loop checkpoint configuration.

The model runs physical layers [start, end) ``count`` times. Every execution (visit) owns its own KV or recurrent-state slot, so the runtime sees one layer per
visit: ``layer_types`` is expanded to the visit order while the weights stay shared (the graph calls one physical layer object once per visit).
"""

from ...core import contracts


def component_config(root: dict, component: contracts.Component) -> dict:
    if component == contracts.Component.LLM:
        return root.get("text_config") or root
    raise ValueError(f"SenseNova-Loop has no {component.value} configuration")


def visit_order(text: dict, loop: dict):
    """Physical layer index of every execution: prelude, the loop block ``eval_count`` times, coda.

    EDGELLM_SN_DEBUG_LAYERS=k (debug only) keeps just the first k layers, no loop, for layer-by-layer comparison with a reference.
    """
    import os
    debug = int(os.environ.get("EDGELLM_SN_DEBUG_LAYERS", "0"))
    if debug > 0:
        return list(range(debug))
    layers = int(text["num_hidden_layers"])
    start, end, count = int(loop["start"]), int(loop["end"]), int(loop["eval_count"])
    return list(range(start)) + list(range(start, end)) * count + list(range(end, layers))


def prepare_text_config(config: dict, root: dict,
                        component: contracts.Component,
                        model_dir: str) -> dict:
    config = dict(config)
    loop = dict(root["loop_settings"])
    if loop.get("counts") != [loop["eval_count"]]:
        raise ValueError("only fixed-count loop checkpoints are supported")
    mhc = dict(root["mhc"])
    if int(mhc["streams"]) != 2:
        raise ValueError("only the two-stream mHC is implemented")
    if mhc.get("fixed_identity"):
        raise ValueError("fixed-identity mHC is not implemented")
    config.setdefault("model_type", "qwen3_5_text")
    config.setdefault("partial_rotary_factor", 0.25)
    physical = list(config["layer_types"])
    order = visit_order(config, loop)
    config["sensenova_loop"] = loop
    config["sensenova_mhc"] = mhc
    config["sensenova_physical_layer_types"] = physical
    config["sensenova_visit_order"] = order
    config["layer_types"] = [physical[index] for index in order]
    if len(order) < len(physical) and len(set(order)) == len(order):  # debug truncation
        config["num_hidden_layers"] = len(order)
    return config
