# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Typed OpenAI protocol models supported by the Edge-LLM server."""

import logging
import math
import os
import struct
import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import (BaseModel, ConfigDict, Field, StrictBool, StrictInt,
                      ValidationInfo, field_validator, model_serializer,
                      model_validator)

logger = logging.getLogger("edgellm.server.protocol")

def _env_default(name: str, cast, fallback, valid=lambda value: True):
    """Server-wide default for a request field that the client leaves out."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return fallback
    try:
        value = cast(raw)
    except ValueError:
        value = None
    if value is None or not valid(value):
        logger.warning("ignoring %s=%r", name, raw)
        return fallback
    return value


def _env_flag_default(name: str, fallback: bool) -> bool:
    return _env_default(name, lambda v: bool(int(v)), fallback)


_UNSUPPORTED_SAMPLING_DEFAULTS = {
    "min_p": 0.0,
}


class OpenAIBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


Stop = Optional[Union[str, List[str]]]


def _validate_stop_value(value: Stop) -> Stop:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, list) and all(
            isinstance(item, str) for item in value):
        return value
    raise ValueError("stop must be a string or an array of strings")


def _stop_strings(value: Stop) -> List[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else value


def _validate_repetition_penalty_value(value: float) -> float:
    # The runtime reads this as a 32-bit float, so 1e300 (inf, or OverflowError
    # on some CPython versions) and 1e-300 (0) must get a 400 here.
    try:
        as_float32 = struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        as_float32 = math.inf
    if not 0.0 < as_float32 < math.inf:
        raise ValueError("repetition_penalty must be positive and finite as "
                         "a 32-bit float")
    return value


class StreamOptions(OpenAIBaseModel):
    include_usage: StrictBool = False


class AudioGenerationConfig(OpenAIBaseModel):
    voice: str = ""
    talker_temperature: float = Field(default=0.9, ge=0.0)
    talker_top_k: int = Field(default=50, ge=0)
    talker_top_p: float = Field(default=1.0, ge=0.0)
    repetition_penalty: float = Field(default=1.05, ge=0.0)
    max_audio_length: int = Field(default=4096, ge=1)
    codec_chunk_frames: int = Field(default=10, ge=1)
    talker_prefill_threshold: int = Field(default=4, ge=1)

    def generation_kwargs(self) -> Dict[str, Any]:
        return self.model_dump(include=set(AudioGenerationConfig.model_fields))


class ChatAudioConfig(AudioGenerationConfig):
    format: Literal["pcm16"] = "pcm16"


_PASSTHROUGH_EFFORT_NAMES = frozenset(("minimal", "low", "medium", "high", "xhigh", "max"))


def _passthrough_effort(effort: str) -> str:
    if effort in _PASSTHROUGH_EFFORT_NAMES:
        return effort
    try:
        value = float(effort)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        logger.warning("Unknown reasoning_effort %r, using medium", effort)
        return "medium"
    return repr(min(max(value, 0.0), 0.99))


class ChatCompletionRequest(OpenAIBaseModel):
    messages: List[Dict[str, Any]]
    model: Optional[str] = None
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    presence_penalty: float = Field(
        default_factory=lambda: _env_default("EDGELLM_DEFAULT_PRESENCE_PENALTY", float, 0.0, lambda v: -2.0 <= v <= 2.0),
        ge=-2.0,
        le=2.0)
    reasoning_budget_tokens: int = Field(
        default_factory=lambda: _env_default("EDGELLM_DEFAULT_REASONING_BUDGET", int, -1, lambda v: v >= -1), ge=-1)
    reasoning_budget_message: str = Field(
        default_factory=lambda: os.environ.get("EDGELLM_DEFAULT_REASONING_BUDGET_MESSAGE", ""))
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: bool = False
    top_logprobs: Optional[int] = Field(default=None, ge=0, le=50)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    n: int = Field(default=1, ge=1, le=1)
    seed: Optional[int] = Field(default=None, ge=0, le=(1 << 64) - 1)
    stop: Stop = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    temperature: float = Field(default_factory=lambda: _env_default("EDGELLM_DEFAULT_TEMPERATURE", float, 0.7, lambda v: 0.0 <= v <= 2.0), ge=0.0, le=2.0)
    top_p: float = Field(default_factory=lambda: _env_default("EDGELLM_DEFAULT_TOP_P", float, 0.9, lambda v: 0.0 < v <= 1.0), gt=0.0, le=1.0)
    top_k: int = Field(default_factory=lambda: _env_default("EDGELLM_DEFAULT_TOP_K", int, 50, lambda v: -1 <= v <= 1024), ge=-1, le=1024)  # kMaxSamplingTopK
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, gt=0.0)
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    parallel_tool_calls: bool = True
    response_format: Optional[Dict[str, Any]] = None
    guided_decoding: Optional[Dict[str, Any]] = None
    modalities: Optional[List[Literal["text", "audio"]]] = None
    audio: Optional[ChatAudioConfig] = None
    apply_chat_template: StrictBool = True
    add_generation_prompt: StrictBool = True
    enable_thinking: bool = Field(default_factory=lambda: _env_flag_default("EDGELLM_DEFAULT_ENABLE_THINKING", False))
    reasoning_effort: Optional[str] = None
    # Other clients' spellings of the thinking switch: Z.ai / Anthropic style `thinking: {"type": "enabled"|"disabled", "budget_tokens": n}`
    # and OpenRouter style `reasoning: {"effort": ..., "enabled": bool, "max_tokens": n}` (or a bare effort string).
    thinking: Optional[Dict[str, Any]] = None
    reasoning: Optional[Union[Dict[str, Any], str]] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    disable_spec_decode: bool = False
    ignore_eos: bool = False
    reuse_context: StrictBool = True
    # None lets the deployment choose; see SamplingParams.cache_generated_tokens.
    cache_generated_tokens: Optional[StrictBool] = None
    priority: StrictInt = Field(default=0, ge=-(2**31), le=2**31 - 1)

    @field_validator("stop")
    @classmethod
    def _validate_stop(cls, value):
        return _validate_stop_value(value)

    @field_validator("repetition_penalty")
    @classmethod
    def _validate_repetition_penalty(cls, value):
        return _validate_repetition_penalty_value(value)

    @field_validator("min_p")
    @classmethod
    def _normalize_unsupported_sampling_fields(
            cls, value: Union[int, float],
            info: ValidationInfo) -> Union[int, float]:
        default = _UNSUPPORTED_SAMPLING_DEFAULTS[info.field_name]
        if value == default:
            return value
        logger.warning("%s=%s is unsupported; using default %s",
                       info.field_name, value, default)
        return default

    @model_validator(mode="after")
    def _validate_request(self):
        if not self.messages:
            raise ValueError("messages must not be empty")
        if (self.max_tokens is not None
                and self.max_completion_tokens is not None
                and self.max_tokens != self.max_completion_tokens):
            raise ValueError(
                "max_tokens and max_completion_tokens must match when both "
                "are provided")
        if self.top_logprobs is not None and not self.logprobs:
            raise ValueError("top_logprobs requires logprobs=true")
        if self.chat_template_kwargs is not None:
            extra = set(self.chat_template_kwargs) - {
                "enable_thinking", "reasoning_effort"
            }
            if extra:
                raise ValueError("unsupported chat_template_kwargs: " +
                                 ", ".join(sorted(extra)))
            value = self.chat_template_kwargs.get("enable_thinking")
            if value is not None and not isinstance(value, bool):
                raise ValueError(
                    "chat_template_kwargs.enable_thinking must be a bool")
            if value is not None:
                self.enable_thinking = value
            effort = self.chat_template_kwargs.get("reasoning_effort")
            if effort is not None and not isinstance(effort, str):
                raise ValueError(
                    "chat_template_kwargs.reasoning_effort must be a string")
            if effort is not None:
                self.reasoning_effort = effort
        explicit_enable = "enable_thinking" in self.model_fields_set
        on_requested = False
        off_requested = False
        if self.thinking is not None:
            kind = str(self.thinking.get("type", "")).strip().lower()
            if kind in ("disabled", "off", "none", "false"):
                off_requested = True
            elif kind in ("enabled", "adaptive", "auto", "on", "true"):
                on_requested = True
            budget = self.thinking.get("budget_tokens")
            if isinstance(budget, int) and budget > 0 and "reasoning_budget_tokens" not in self.model_fields_set:
                self.reasoning_budget_tokens = budget
        if self.reasoning is not None:
            if isinstance(self.reasoning, str):
                self.reasoning_effort = self.reasoning_effort or self.reasoning
            else:
                if self.reasoning.get("enabled") is False:
                    off_requested = True
                elif self.reasoning.get("enabled") is True:
                    on_requested = True
                if isinstance(self.reasoning.get("effort"), str):
                    self.reasoning_effort = self.reasoning_effort or self.reasoning["effort"]
                budget = self.reasoning.get("max_tokens")
                if isinstance(budget, int) and budget > 0 and "reasoning_budget_tokens" not in self.model_fields_set:
                    self.reasoning_budget_tokens = budget
        # Reasoning level as clients send it (OpenAI: minimal/low/medium/high, pi also xhigh/off): mapped onto the levels
        # the chat template knows (xhigh, medium, low); "none"/"off" turns thinking off. EDGELLM_DEFAULT_REASONING_EFFORT
        # applies to requests that carry no level.
        effort = (self.reasoning_effort or os.environ.get("EDGELLM_DEFAULT_REASONING_EFFORT") or "").strip().lower()
        # EDGELLM_REASONING_BUDGETS="minimal=512,low=1024,medium=4096,high=16384" turns the level of a client that
        # cannot send reasoning_budget_tokens into a hard budget (the level alone only changes the instruction).
        budgets = os.environ.get("EDGELLM_REASONING_BUDGETS", "")
        if effort and budgets and "reasoning_budget_tokens" not in self.model_fields_set:
            table = dict(item.split("=", 1) for item in budgets.split(",") if "=" in item)
            if effort in table:
                self.reasoning_budget_tokens = int(table[effort])
        if effort in ("none", "off", "disabled", "false") or off_requested:
            self.enable_thinking = False
            self.reasoning_effort = None
        elif effort and os.environ.get("EDGELLM_REASONING_EFFORT_PASSTHROUGH") == "1":
            # templates that know the OpenAI level names themselves (Inkling 2: minimal..max or a number in [0, 0.99]);
            # any other word (auto, default, ...) falls back to medium, a number is clamped into the template's range
            self.reasoning_effort = _passthrough_effort(effort)
        elif effort:
            # EDGELLM_REASONING_EFFORT_MAP="minimal=low,low=low,medium=high,high=high,xhigh=xhigh,max=xhigh" overrides the
            # mapping for chat templates with other levels (Qwen4 knows xhigh/high/low/off and raises on "medium").
            level_map = {"minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh"}
            custom = os.environ.get("EDGELLM_REASONING_EFFORT_MAP", "")
            if custom:
                level_map = dict(item.split("=", 1) for item in custom.split(",") if "=" in item)
            self.reasoning_effort = level_map.get(effort, level_map.get("medium", "medium"))
        # A reasoning level (or thinking/reasoning enabled) means the client wants thinking even when the server default is off;
        # an explicit enable_thinking=false still wins.
        if (effort or on_requested) and not off_requested and effort not in ("none", "off", "disabled", "false"):
            if not (explicit_enable and self.enable_thinking is False):
                self.enable_thinking = True
        logger.info("chat request reasoning: effort=%r thinking=%r reasoning=%r enable_thinking(sent)=%s ctk=%r -> thinking=%s effort=%r budget=%s max_tokens=%s",
                    effort or None, self.thinking, self.reasoning, explicit_enable, self.chat_template_kwargs,
                    self.enable_thinking, self.reasoning_effort, self.reasoning_budget_tokens,
                    self.max_tokens or self.max_completion_tokens)
        wants_audio = bool(self.modalities and "audio" in self.modalities)
        if wants_audio != (self.audio is not None):
            raise ValueError(
                "audio output requires both modalities including 'audio' "
                "and an audio configuration")
        return self

    @property
    def effective_max_tokens(self) -> Optional[int]:
        """The requested completion budget, or None when the client set none.

        None means "up to the remaining context", as in vLLM; the serving
        layer substitutes the KV capacity, which the runtime clamps to the
        room the prompt leaves.
        """
        return self.max_completion_tokens or self.max_tokens

    @property
    def stop_strings(self) -> List[str]:
        return _stop_strings(self.stop)


class CompletionRequest(OpenAIBaseModel):
    prompt: Union[str, List[StrictInt]]
    model: Optional[str] = None
    max_tokens: int = Field(default=16, ge=1)
    n: Literal[1] = 1
    echo: Literal[False] = False
    logprobs: None = None
    stop: Stop = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0, le=1024)  # kMaxSamplingTopK
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    repetition_penalty: float = Field(default=1.0, gt=0.0)
    disable_spec_decode: bool = False
    ignore_eos: bool = False
    reuse_context: StrictBool = True
    cache_generated_tokens: Optional[StrictBool] = None
    priority: StrictInt = Field(default=0, ge=-(2**31), le=2**31 - 1)

    @field_validator("prompt")
    @classmethod
    def _validate_prompt(cls, value):
        if isinstance(value, str):
            if not value:
                raise ValueError("prompt must not be empty")
            return value
        if not value:
            raise ValueError("prompt token IDs must not be empty")
        if any(token < 0 or token > 2**31 - 1 for token in value):
            raise ValueError(
                "prompt token IDs must be non-negative int32 values")
        return value

    @field_validator("stop")
    @classmethod
    def _validate_stop(cls, value):
        return _validate_stop_value(value)

    @field_validator("repetition_penalty")
    @classmethod
    def _validate_repetition_penalty(cls, value):
        return _validate_repetition_penalty_value(value)

    @property
    def stop_strings(self) -> List[str]:
        return _stop_strings(self.stop)

    @property
    def prompt_token_count(self) -> Optional[int]:
        return len(self.prompt) if isinstance(self.prompt, list) else None


class PromptTokensDetails(OpenAIBaseModel):
    cached_tokens: int = 0


class UsageInfo(OpenAIBaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_tokens_details: Optional[PromptTokensDetails] = None

    @model_serializer(mode="wrap")
    def _omit_unreported_details(self, handler):
        # Absent rather than null when the runtime did not report its reuse,
        # so a client cannot read a missing count as zero cached tokens.
        data = handler(self)
        if self.prompt_tokens_details is None:
            data.pop("prompt_tokens_details", None)
        return data


class ChatCompletionMessage(OpenAIBaseModel):
    role: Literal["assistant"] = "assistant"
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    audio: Optional[Dict[str, Any]] = None


class ChatCompletionChoice(OpenAIBaseModel):
    index: int = 0
    message: ChatCompletionMessage
    logprobs: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None


class ChatCompletionResponse(OpenAIBaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionChoice]
    usage: UsageInfo


class DeltaMessage(OpenAIBaseModel):
    role: Optional[Literal["assistant"]] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    audio: Optional[Dict[str, Any]] = None


class ChatCompletionStreamChoice(OpenAIBaseModel):
    index: int = 0
    delta: DeltaMessage
    logprobs: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None


class ChatCompletionStreamResponse(OpenAIBaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: List[ChatCompletionStreamChoice]
    usage: Optional[UsageInfo] = None


class CompletionChoice(OpenAIBaseModel):
    index: int = 0
    text: str
    logprobs: None = None
    finish_reason: Optional[str] = None


class CompletionResponse(OpenAIBaseModel):
    id: str = Field(default_factory=lambda: f"cmpl-{uuid.uuid4().hex}")
    object: Literal["text_completion"] = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionChoice]
    usage: UsageInfo


class CompletionStreamResponse(OpenAIBaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int
    model: str
    choices: List[CompletionChoice]
    usage: Optional[UsageInfo] = None


class ModelCard(OpenAIBaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "tensorrt-edgellm"
    max_model_len: Optional[int] = None


class ModelList(OpenAIBaseModel):
    object: Literal["list"] = "list"
    data: List[ModelCard]


class TranscriptionResponse(OpenAIBaseModel):
    text: str
    language: Optional[str] = None


class SpeechRequest(AudioGenerationConfig):
    model: Optional[str] = None
    input: str = Field(min_length=1)
    response_format: Literal["pcm", "pcm16"] = "pcm"
    speed: float = Field(default=1.0, gt=0.0, le=4.0)
