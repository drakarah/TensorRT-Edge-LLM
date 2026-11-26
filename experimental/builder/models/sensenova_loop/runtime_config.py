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
"""SenseNova-Loop runtime configuration."""

from typing import Any, Dict

from ...core import contracts


def update_llm_config(config: Dict[str, Any], root: Dict[str, Any], cfg, args) -> None:
    # speculative drafters may tap the final normalized hidden state: id == number of layer executions (model forward appends it to its hidden-state list)
    config["spec_final_hidden_feature"] = True


def component_runtime_config(bundle, component: contracts.Component, args):
    return None
