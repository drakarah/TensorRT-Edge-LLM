# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B (qwen4_moe_text): Qwen3.5-MoE hybrid plus hyper-connections and the n-gram PLE."""
from .modeling_qwen4 import QWEN4_CONV_WIDTH, Qwen4CausalLM

__all__ = ["Qwen4CausalLM", "QWEN4_CONV_WIDTH"]
