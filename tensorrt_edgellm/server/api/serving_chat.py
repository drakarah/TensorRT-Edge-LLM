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
"""OpenAI chat-completion serving logic independent of FastAPI routing."""

import asyncio
import base64
import dataclasses
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Dict, List, Optional

from ..config import ApiConfig
from ..parsing.reasoning import REASONING_PARSERS
from ..parsing.tool_calling import (StreamingAssistantOutputParser, ToolConfig,
                                    _select_parser, list_tool_parsers,
                                    parse_assistant_output,
                                    stream_assistant_output,
                                    validate_tool_request)
from ..runtime.engine import (OMNI_AUDIO_SAMPLE_RATE, AudioParams,
                              SamplingParams, StreamDelta)
from ..runtime.engine_client import EngineClient, PreparedRequest
from . import serving_utils
from .errors import (InvalidRequestError, ModelNotFoundError, ServerError,
                     UnsupportedFeatureError)
from .protocol import (ChatCompletionChoice, ChatCompletionMessage,
                       ChatCompletionRequest, ChatCompletionResponse,
                       ChatCompletionStreamChoice,
                       ChatCompletionStreamResponse, DeltaMessage)

logger = logging.getLogger("edgellm.server.chat")


def _guide_accepts(guided, text: str) -> bool:
    """Whether an unconstrained completion already satisfies the request's guide (json_schema / json_object only;
    any other guide type is never assumed satisfied, so its answer is regenerated under the grammar)."""
    import json as _json
    guide_type, guide = guided
    try:
        value = _json.loads(text)
        if guide_type == "json_object":
            return isinstance(value, dict)
        if guide_type == "json_schema":
            import jsonschema
            jsonschema.validate(value, _json.loads(guide))
            return True
    except Exception:  # invalid JSON, schema mismatch, or no validator: regenerate under the grammar
        return False
    return False

IM_END_TOKEN = "<|im_end|>"
# Completion budget for a request without max_tokens when the bundle does not
# report its KV capacity (the previous fixed default).
_FALLBACK_MAX_TOKENS = 2048


@dataclass(frozen=True)
class PreparedChatRequest:
    sampling: SamplingParams
    tool_config: ToolConfig
    reasoning_parser: str
    audio_params: Optional[AudioParams] = None


def _entry_to_openai(entry) -> Dict[str, Any]:
    token = getattr(entry, "token", "")
    raw_bytes = list(getattr(entry, "bytes", []))
    return {
        "token": token,
        "token_id": entry.token_id,
        "bytes": raw_bytes,
        "logprob": float(entry.logprob),
    }


def _format_logprob_steps(token_ids, steps,
                          include_top: bool) -> Optional[Dict[str, Any]]:
    if not steps:
        return None
    content = []
    for token_id, step in zip(token_ids, steps):
        top = [_entry_to_openai(entry) for entry in step]
        chosen = next(
            (candidate
             for candidate in top if candidate["token_id"] == token_id), None)
        content.append({
            "token": chosen["token"] if chosen else "",
            "token_id": token_id,
            "bytes": chosen["bytes"] if chosen else [],
            "logprob": chosen["logprob"] if chosen else None,
            "top_logprobs": top if include_top else [],
        })
    return {"content": content}


class OpenAIServingChat:
    """Validate OpenAI requests and translate them to ``EngineClient`` calls."""

    def __init__(self, engine_client: EngineClient, config: ApiConfig) -> None:
        self._client = engine_client
        self._config = config
        self._model_dir = engine_client.llm.model_dir
        # Without max_tokens a reply may run to the end of the context, as in
        # vLLM: ask for the whole KV capacity and let the runtime clamp it to
        # what the prompt leaves (clampMaxGenerateLengthForKVCapacity). The
        # capacity, not an unbounded value, because the runtime sizes some
        # per-request buffers (logprobs) from the unclamped length.
        max_model_len = getattr(
            getattr(engine_client, "capabilities", None), "max_model_len",
            None)
        self._default_max_tokens = (max_model_len if isinstance(
            max_model_len, int) and max_model_len > 0 else
                                    _FALLBACK_MAX_TOKENS)
        # EDGELLM_DEFAULT_MAX_TOKENS bounds only requests that send no
        # max_tokens, so a generation that never reaches its end token stops
        # after that many tokens instead of at the end of the context.
        cap = os.environ.get("EDGELLM_DEFAULT_MAX_TOKENS", "")
        if cap.isdigit() and int(cap) > 0:
            self._default_max_tokens = min(self._default_max_tokens, int(cap))
        # Fail during startup instead of after the first request.
        REASONING_PARSERS.resolve(config.reasoning_parser, self._model_dir)
        if config.tool_call_parser not in list_tool_parsers():
            available = ", ".join(list_tool_parsers())
            raise ValueError(
                f"unknown tool parser {config.tool_call_parser!r}; "
                f"available: {available}")

    @staticmethod
    def _resolve_guided_decoding(request, normalize_response_format,
                                 normalize_guided_decoding):
        """Resolve the two guided-decoding entry points into one low-level guide.

        `response_format` is the OpenAI-compatible surface and covers only json_object
        and json_schema; `guided_decoding` is the low-level field and additionally
        reaches regex, ebnf, structural_tag and choice. Setting both is rejected rather
        than silently picking one.

        Validation runs here so a malformed schema comes back as a 400 naming the
        offending field, instead of surfacing later as a generic request failure.
        """
        try:
            from_format = normalize_response_format(request.response_format)
        except ValueError as exc:
            raise InvalidRequestError(str(exc),
                                      param="response_format") from exc
        try:
            from_guide = normalize_guided_decoding(request.guided_decoding)
        except ValueError as exc:
            raise InvalidRequestError(str(exc),
                                      param="guided_decoding") from exc

        if from_format is not None and from_guide is not None:
            raise InvalidRequestError(
                "response_format and guided_decoding cannot be used together",
                param="guided_decoding")
        resolved = from_guide if from_guide is not None else from_format
        if resolved is None:
            return None

        param = "guided_decoding" if from_guide is not None else "response_format"
        from ..runtime.engine import _GUIDE_TYPE_ENUM, _import_runtime
        runtime = _import_runtime()

        guide_type, guide = resolved
        params = runtime.GuidedDecodingParams(
            _GUIDE_TYPE_ENUM[guide_type](runtime), guide)
        valid, reason = runtime.validate_guided_decoding_params(params)
        if not valid:
            raise InvalidRequestError(reason, param=param)
        return resolved

    def prepare_request(self,
                        request: ChatCompletionRequest) -> PreparedChatRequest:
        capabilities = self._client.capabilities
        if not capabilities.chat:
            raise UnsupportedFeatureError(
                "this runtime only supports /v1/audio/speech")
        if request.model and request.model != self._client.model_name:
            raise ModelNotFoundError(
                f"model {request.model!r} is not served by this process")
        from ..media.media_source import (enforce_local_media_policy,
                                          message_media_modalities)

        unsupported_media = (message_media_modalities(request.messages) -
                             set(capabilities.input_modalities))
        if unsupported_media:
            requested = ", ".join(sorted(unsupported_media))
            supported = ", ".join(capabilities.input_modalities)
            raise UnsupportedFeatureError(
                f"the loaded model does not accept {requested} input; "
                f"supported input modalities: {supported}",
                param="messages",
            )

        try:
            enforce_local_media_policy(
                request.messages,
                self._config.allowed_local_media_path,
            )
        except PermissionError as exc:
            raise ServerError(str(exc), status_code=403) from exc
        reasoning_budget = (request.reasoning_budget_tokens
                            if request.enable_thinking else -1)
        # The DFlash (v1) block drafter does not enforce a reasoning budget in its verification (MTP and DFlash2 do):
        # run such a request without the budget (the model ends its thinking itself, or max_tokens does) and say so,
        # unless EDGELLM_DFLASH_ENFORCE_BUDGET=1 asks for the refusal.
        capabilities_now = getattr(self._client, "capabilities", None)
        spec_method = getattr(capabilities_now, "speculative_method", "")
        dflash_v2 = getattr(capabilities_now, "dflash_version", 0) >= 2
        if (spec_method == "dflash" and not dflash_v2
                and os.environ.get("EDGELLM_DFLASH_ENFORCE_BUDGET", "0") != "1"
                and reasoning_budget >= 0):
            logger.info("DFlash decoding does not enforce reasoning budgets: running without the %d-token budget.",
                        reasoning_budget)
            reasoning_budget = -1
        if reasoning_budget >= 0 and (getattr(capabilities_now, "max_num_seqs", 1) or 1) > 1:
            raise UnsupportedFeatureError(
                "reasoning_budget_tokens needs a deployment with a single request slot",
                param="reasoning_budget_tokens")
        try:
            tool_config = validate_tool_request(request.messages,
                                                request.tools,
                                                request.tool_choice,
                                                request.parallel_tool_calls)
        except ValueError as exc:
            raise InvalidRequestError(str(exc), param="tools") from exc
        if (tool_config.parse_output
                and tool_config.tool_choice in {"auto", "required"}
                and not self._config.enable_auto_tool_choice):
            raise UnsupportedFeatureError(
                "automatic tool choice is disabled; launch with "
                "--enable-auto-tool-choice",
                param="tool_choice")

        audio_params = None
        if request.audio is not None:
            if not capabilities.speech:
                raise UnsupportedFeatureError(
                    "audio output requires an Omni engine bundle",
                    param="modalities")
            if tool_config.parse_output:
                raise UnsupportedFeatureError(
                    "tools cannot be combined with audio output",
                    param="tools")
            if request.logprobs:
                raise UnsupportedFeatureError(
                    "logprobs cannot be combined with audio output",
                    param="logprobs")
            voices = self._client.llm.list_voices()
            if (request.audio.voice and voices
                    and request.audio.voice not in voices):
                raise InvalidRequestError(
                    f"unknown voice {request.audio.voice!r}; available: " +
                    ", ".join(voices),
                    param="audio.voice",
                )
            audio_params = AudioParams(**request.audio.generation_kwargs())

        configured_parser = REASONING_PARSERS.resolve(
            self._config.reasoning_parser, self._model_dir)
        reasoning_parser = (self._config.reasoning_parser
                            if request.enable_thinking or
                            (configured_parser is not None
                             and configured_parser.always_enabled) else "none")
        try:
            parser = REASONING_PARSERS.resolve(reasoning_parser,
                                               self._model_dir)
        except KeyError as exc:
            raise InvalidRequestError(str(exc),
                                      param="reasoning_parser") from exc

        from ..runtime.engine import (_normalize_guided_decoding,
                                      _normalize_jump_forward,
                                      _normalize_logit_bias,
                                      _normalize_response_format)

        try:
            logit_bias = _normalize_logit_bias(request.logit_bias)
        except ValueError as exc:
            raise InvalidRequestError(str(exc), param="logit_bias") from exc

        guided_decoding = self._resolve_guided_decoding(
            request, _normalize_response_format, _normalize_guided_decoding)
        # Already validated by _normalize_guided_decoding inside the resolver.
        jump_forward = (guided_decoding is not None
                        and _normalize_jump_forward(request.guided_decoding))

        num_logprobs = 0
        if request.logprobs:
            num_logprobs = max(1, request.top_logprobs or 0)
        # Gemma 4 MTP tree drafting verifies greedy requests only; with
        # EDGELLM_FORCE_GREEDY=1 every request is served greedily instead of
        # being refused (the seed and sampling fields are then ignored).
        greedy = (request.temperature == 0
                  or os.environ.get("EDGELLM_FORCE_GREEDY") == "1")
        top_p = 1.0 if greedy else request.top_p
        top_k = 1 if greedy else request.top_k
        if not greedy and top_k <= 0 and top_p >= 1.0:
            # Plain sampling over the whole distribution: the sampler needs one of the two filters, and a nucleus of
            # 99.999% of the mass is the same distribution up to the last 1e-5.
            top_p = 0.99999
        sampling = SamplingParams(
            temperature=0.0 if greedy else request.temperature,
            top_p=top_p,
            top_k=top_k,
            reasoning_budget_tokens=reasoning_budget,
            reasoning_budget_message=request.reasoning_budget_message,
            seed=request.seed,
            max_tokens=(request.effective_max_tokens
                        or self._default_max_tokens),
            enable_thinking=request.enable_thinking,
            reasoning_effort=request.reasoning_effort or "",
            disable_spec_decode=request.disable_spec_decode,
            ignore_eos=request.ignore_eos,
            num_logprobs=num_logprobs,
            stop=request.stop_strings,
            logit_bias=logit_bias,
            presence_penalty=request.presence_penalty,
            frequency_penalty=request.frequency_penalty,
            repetition_penalty=request.repetition_penalty,
            guided_decoding=guided_decoding,
            jump_forward=jump_forward,
            skip_special_tokens=(parser is None
                                 and not tool_config.parse_output),
            reuse_context=request.reuse_context,
            cache_generated_tokens=request.cache_generated_tokens,
            priority=request.priority,
        )
        serving_utils.check_cache_generated_tokens(sampling, self._client.llm)
        return PreparedChatRequest(sampling, tool_config, reasoning_parser,
                                   audio_params)

    def parse_output(self, text: str, prepared: PreparedChatRequest):
        if os.environ.get("EDGELLM_DEBUG_RAW_OUTPUT") == "1":
            logging.getLogger("uvicorn.error").warning("raw output: %r", text)
        return parse_assistant_output(
            text,
            prepared.tool_config,
            self._model_dir,
            tool_parser=self._config.tool_call_parser,
            reasoning_parser=prepared.reasoning_parser,
        )

    def stream_output_parser(
            self,
            prepared: PreparedChatRequest) -> StreamingAssistantOutputParser:
        return stream_assistant_output(
            prepared.tool_config,
            self._model_dir,
            tool_parser=self._config.tool_call_parser,
            reasoning_parser=prepared.reasoning_parser,
            # a reasoning parser is only active when thinking is on, and the template then opens the block
            allow_implicit_reasoning=(True if prepared.reasoning_parser != "none" else None),
        )

    async def create_chat_completion(
            self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        prepared = self.prepare_request(request)
        # Tools (auto) together with a schema: the grammar must not block a tool call, but the final answer must still
        # obey the schema. First pass without the grammar; a tool call is returned as is, a final answer that already
        # validates is returned as is, otherwise it is regenerated under the grammar (second pass).
        deferred_guide = None
        first_prepared = prepared
        if (prepared.sampling.guided_decoding is not None
                and prepared.tool_config.parse_output
                and prepared.tool_config.tool_choice == "auto"
                and prepared.audio_params is None):
            deferred_guide = prepared.sampling.guided_decoding
            first_prepared = dataclasses.replace(
                prepared,
                sampling=dataclasses.replace(prepared.sampling,
                                             guided_decoding=None))
        engine_request = await self.prepare_engine_request(
            request, first_prepared)
        if prepared.audio_params is not None:
            return await self._create_audio_completion(request, prepared,
                                                       engine_request)
        try:
            output = await self._client.generate(
                request.messages,
                first_prepared.sampling,
                tools=prepared.tool_config.tools,
                tool_choice=prepared.tool_config.tool_choice,
                tool_config=prepared.tool_config,
                tool_parser=self._config.tool_call_parser,
                reasoning_parser=prepared.reasoning_parser,
                prepared=engine_request,
            )
            if (deferred_guide is not None and not output.tool_calls
                    and not _guide_accepts(
                        deferred_guide,
                        output.text.replace(IM_END_TOKEN, "").strip())):
                logger.info(
                    "tools + schema: final answer did not satisfy the schema, regenerating under the grammar")
                engine_request = await self.prepare_engine_request(
                    request, prepared)
                output = await self._client.generate(
                    request.messages,
                    prepared.sampling,
                    tools=prepared.tool_config.tools,
                    tool_choice=prepared.tool_config.tool_choice,
                    tool_config=prepared.tool_config,
                    tool_parser=self._config.tool_call_parser,
                    reasoning_parser=prepared.reasoning_parser,
                    prepared=engine_request,
                )
        except ValueError as exc:
            # The request was validated and rendered by prepare_request and
            # prepare_engine_request, so the client error left here is the
            # native tokenizer rejecting the input (std::invalid_argument
            # surfaces as ValueError). KeyError/TypeError are server bugs and
            # fall through to the 500 handler instead of reading as a 400.
            raise InvalidRequestError(str(exc)) from exc

        output.text = output.text.replace(IM_END_TOKEN, "")
        message = ChatCompletionMessage(
            content=(output.text or None)
            if output.tool_calls else output.text,
            reasoning_content=output.reasoning or None,
            tool_calls=output.tool_calls or None,
        )
        finish_reason = output.finish_reason or "stop"
        if output.tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"
        logprobs = None
        if request.logprobs:
            logprobs = _format_logprob_steps(
                output.token_ids,
                output.logprobs,
                request.top_logprobs is not None,
            )
        return ChatCompletionResponse(
            model=self._client.model_name,
            choices=[
                ChatCompletionChoice(
                    message=message,
                    logprobs=logprobs,
                    finish_reason=finish_reason,
                )
            ],
            usage=serving_utils.usage(output.prompt_tokens,
                                      len(output.token_ids),
                                      output.reused_prompt_tokens),
        )

    async def _create_audio_completion(
        self,
        request: ChatCompletionRequest,
        prepared: PreparedChatRequest,
        engine_request: PreparedRequest,
    ) -> ChatCompletionResponse:
        text_parts: List[str] = []
        audio_parts: List[bytes] = []
        completion_tokens = 0
        prompt_tokens = None
        reused_prompt_tokens = None
        finish_reason = "stop"
        async for delta in self._client.stream_with_audio(
                request.messages,
                prepared.sampling,
                prepared.audio_params,
                prepared=engine_request):
            if delta.text:
                text_parts.append(delta.text)
            if delta.audio_bytes:
                audio_parts.append(delta.audio_bytes)
            completion_tokens += len(delta.token_ids)
            if delta.prompt_tokens is not None:
                prompt_tokens = delta.prompt_tokens
            if delta.reused_prompt_tokens is not None:
                reused_prompt_tokens = delta.reused_prompt_tokens
            if delta.finished:
                finish_reason = delta.finish_reason or "stop"

        parsed = self.parse_output(
            "".join(text_parts).replace(IM_END_TOKEN, ""), prepared)
        response_id = f"chatcmpl-{uuid.uuid4().hex}"
        message = ChatCompletionMessage(
            content=parsed.content,
            reasoning_content=parsed.reasoning or None,
            audio={
                "id": f"audio-{response_id}",
                "data": base64.b64encode(b"".join(audio_parts)).decode(),
                "format": "pcm16",
                "sample_rate": OMNI_AUDIO_SAMPLE_RATE,
                "transcript": parsed.content,
            },
        )
        return ChatCompletionResponse(
            id=response_id,
            model=self._client.model_name,
            choices=[
                ChatCompletionChoice(message=message,
                                     finish_reason=finish_reason)
            ],
            usage=serving_utils.usage(prompt_tokens, completion_tokens,
                                      reused_prompt_tokens),
        )

    async def prepare_engine_request(
        self,
        request: ChatCompletionRequest,
        prepared: PreparedChatRequest,
    ) -> PreparedRequest:
        engine_request = None
        try:
            engine_request = await self._client.prepare_request(
                request.messages,
                prepared.sampling,
                tools=prepared.tool_config.tools,
                tool_choice=prepared.tool_config.tool_choice,
                tool_config=prepared.tool_config,
                apply_chat_template=request.apply_chat_template,
                add_generation_prompt=request.add_generation_prompt,
            )
            return engine_request
        except (KeyError, TypeError, ValueError) as exc:
            if engine_request is not None:
                engine_request.release()
            raise InvalidRequestError(str(exc)) from exc
        except BaseException:
            if engine_request is not None:
                engine_request.release()
            raise

    async def stream_chat_completion(
        self,
        request: ChatCompletionRequest,
        prepared: Optional[PreparedChatRequest] = None,
        engine_stream: Optional[PreparedRequest] = None,
    ) -> AsyncGenerator[str, None]:
        prepared = prepared or self.prepare_request(request)
        response_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        include_usage = bool(request.stream_options
                             and request.stream_options.include_usage)
        prompt_tokens = None
        reused_prompt_tokens = None

        if prepared.audio_params is not None:
            deltas = self._client.stream_with_audio(request.messages,
                                                    prepared.sampling,
                                                    prepared.audio_params,
                                                    prepared=engine_stream)
        else:
            deltas = self._client.stream(
                request.messages,
                prepared.sampling,
                tools=prepared.tool_config.tools,
                tool_choice=prepared.tool_config.tool_choice,
                prepared=engine_stream)
        deltas = await serving_utils.await_first_output(deltas)
        yield self._chunk(response_id, created, DeltaMessage(role="assistant"))
        if prepared.audio_params is not None:
            async for chunk in self._stream_audio(request, prepared,
                                                  response_id, created,
                                                  include_usage, deltas):
                yield chunk
            return
        if prepared.tool_config.parse_output:
            async for chunk in self._stream_tools(request, prepared,
                                                  response_id, created,
                                                  include_usage, deltas):
                yield chunk
            return

        parser = REASONING_PARSERS.resolve(prepared.reasoning_parser,
                                           self._model_dir)
        stream_parser = parser.stream() if parser else None
        completion_tokens = 0
        finish_reason = "stop"
        try:
            async for delta in deltas:
                completion_tokens += len(delta.token_ids)
                if delta.prompt_tokens is not None:
                    prompt_tokens = delta.prompt_tokens
                if delta.reused_prompt_tokens is not None:
                    reused_prompt_tokens = delta.reused_prompt_tokens
                logprobs = _format_logprob_steps(
                    delta.token_ids,
                    delta.logprobs,
                    request.top_logprobs is not None,
                ) if request.logprobs else None
                if delta.text:
                    text = delta.text.replace(IM_END_TOKEN, "")
                    if stream_parser:
                        for parsed in stream_parser.feed(text):
                            message = DeltaMessage(
                                **({
                                    "reasoning_content": parsed.text
                                } if parsed.field == "reasoning" else {
                                    "content": parsed.text
                                }))
                            yield self._chunk(
                                response_id,
                                created,
                                message,
                                logprobs=logprobs,
                            )
                            logprobs = None
                    else:
                        yield self._chunk(
                            response_id,
                            created,
                            DeltaMessage(content=text),
                            logprobs=logprobs,
                        )
                        logprobs = None
                if logprobs is not None:
                    # The parser may withhold this token's bytes.
                    yield self._chunk(response_id,
                                      created,
                                      DeltaMessage(),
                                      logprobs=logprobs)
                if delta.finished:
                    finish_reason = delta.finish_reason or "stop"
        except asyncio.CancelledError:
            raise
        except ServerError as exc:
            logger.warning("Streaming request failed: %s", exc)
            yield serving_utils.sse_error(exc)
            yield "data: [DONE]\n\n"
            return
        except (KeyError, TypeError, ValueError) as exc:
            error = InvalidRequestError(str(exc))
            logger.warning("Streaming request failed: %s", error)
            yield serving_utils.sse_error(error)
            yield "data: [DONE]\n\n"
            return

        if stream_parser:
            for parsed in stream_parser.flush():
                delta = ({
                    "reasoning_content": parsed.text
                } if parsed.field == "reasoning" else {
                    "content": parsed.text
                })
                yield self._chunk(response_id, created, DeltaMessage(**delta))
        yield self._chunk(response_id,
                          created,
                          DeltaMessage(),
                          finish_reason=finish_reason)
        if include_usage:
            usage_chunk = ChatCompletionStreamResponse(
                id=response_id,
                created=created,
                model=self._client.model_name,
                choices=[],
                usage=serving_utils.usage(prompt_tokens, completion_tokens,
                                          reused_prompt_tokens),
            )
            yield serving_utils.sse(usage_chunk)
        yield "data: [DONE]\n\n"

    async def _stream_audio(
        self,
        request: ChatCompletionRequest,
        prepared: PreparedChatRequest,
        response_id: str,
        created: int,
        include_usage: bool,
        deltas: AsyncGenerator[StreamDelta, None],
    ) -> AsyncGenerator[str, None]:
        parser = REASONING_PARSERS.resolve(prepared.reasoning_parser,
                                           self._model_dir)
        stream_parser = parser.stream() if parser else None
        completion_tokens = 0
        prompt_tokens = None
        reused_prompt_tokens = None
        finish_reason = "stop"
        audio_id = f"audio-{response_id}"
        try:
            async for delta in deltas:
                completion_tokens += len(delta.token_ids)
                if delta.prompt_tokens is not None:
                    prompt_tokens = delta.prompt_tokens
                if delta.reused_prompt_tokens is not None:
                    reused_prompt_tokens = delta.reused_prompt_tokens
                if delta.text:
                    text = delta.text.replace(IM_END_TOKEN, "")
                    if stream_parser:
                        for parsed in stream_parser.feed(text):
                            field = ("reasoning_content" if parsed.field
                                     == "reasoning" else "content")
                            yield self._chunk(
                                response_id,
                                created,
                                DeltaMessage(**{field: parsed.text}),
                            )
                    else:
                        yield self._chunk(response_id, created,
                                          DeltaMessage(content=text))
                if delta.audio_bytes:
                    yield self._chunk(
                        response_id,
                        created,
                        DeltaMessage(
                            audio={
                                "id":
                                audio_id,
                                "data":
                                base64.b64encode(delta.audio_bytes).decode(),
                                "format":
                                "pcm16",
                                "sample_rate":
                                OMNI_AUDIO_SAMPLE_RATE,
                            }),
                    )
                if delta.finished:
                    finish_reason = delta.finish_reason or "stop"
        except asyncio.CancelledError:
            raise
        except ServerError as exc:
            yield serving_utils.sse_error(exc)
            yield "data: [DONE]\n\n"
            return

        if stream_parser:
            for parsed in stream_parser.flush():
                field = ("reasoning_content"
                         if parsed.field == "reasoning" else "content")
                yield self._chunk(response_id, created,
                                  DeltaMessage(**{field: parsed.text}))
        yield self._chunk(response_id,
                          created,
                          DeltaMessage(),
                          finish_reason=finish_reason)
        if include_usage:
            yield serving_utils.sse(
                ChatCompletionStreamResponse(
                    id=response_id,
                    created=created,
                    model=self._client.model_name,
                    choices=[],
                    usage=serving_utils.usage(prompt_tokens, completion_tokens,
                                              reused_prompt_tokens),
                ))
        yield "data: [DONE]\n\n"

    async def _stream_tools(
        self,
        request: ChatCompletionRequest,
        prepared: PreparedChatRequest,
        response_id: str,
        created: int,
        include_usage: bool,
        deltas: AsyncGenerator[StreamDelta, None],
    ) -> AsyncGenerator[str, None]:
        parser = _select_parser(self._model_dir,
                                self._config.tool_call_parser).stream(
                                    prepared.tool_config)
        reasoning = REASONING_PARSERS.resolve(prepared.reasoning_parser,
                                              self._model_dir)
        reasoning_stream = reasoning.stream() if reasoning else None
        completion_tokens = 0
        prompt_tokens = None
        reused_prompt_tokens = None
        finish_reason = "stop"
        tool_heads = 0

        def messages_for(events):
            nonlocal tool_heads
            for event in events:
                if event.kind == "content":
                    if reasoning_stream is not None:
                        for parsed in reasoning_stream.feed(event.text):
                            field = ("reasoning_content" if parsed.field
                                     == "reasoning" else "content")
                            yield DeltaMessage(**{field: parsed.text})
                    elif event.text:
                        yield DeltaMessage(content=event.text)
                elif event.kind == "tool_head":
                    tool_heads += 1
                    yield DeltaMessage(tool_calls=[{
                        "index": event.index,
                        "id": event.call_id,
                        "type": "function",
                        "function": {
                            "name": event.name,
                            "arguments": "",
                        },
                    }])
                elif event.kind == "tool_args":
                    yield DeltaMessage(tool_calls=[{
                        "index": event.index,
                        "function": {
                            "arguments": event.text,
                        },
                    }])

        try:
            async for delta in deltas:
                completion_tokens += len(delta.token_ids)
                if delta.prompt_tokens is not None:
                    prompt_tokens = delta.prompt_tokens
                if delta.reused_prompt_tokens is not None:
                    reused_prompt_tokens = delta.reused_prompt_tokens
                logprobs = _format_logprob_steps(
                    delta.token_ids,
                    delta.logprobs,
                    request.top_logprobs is not None,
                ) if request.logprobs else None
                if delta.text:
                    text = delta.text.replace(IM_END_TOKEN, "")
                    for message in messages_for(parser.feed(text)):
                        yield self._chunk(response_id,
                                          created,
                                          message,
                                          logprobs=logprobs)
                        logprobs = None
                if logprobs is not None:
                    # Parsers may withhold a complete token delta. Preserve its
                    # logprobs on an otherwise empty streamed delta.
                    yield self._chunk(response_id,
                                      created,
                                      DeltaMessage(),
                                      logprobs=logprobs)
                if delta.finished:
                    finish_reason = delta.finish_reason or "stop"
        except asyncio.CancelledError:
            raise
        except ServerError as exc:
            logger.warning("Streaming tool request failed: %s", exc)
            yield serving_utils.sse_error(exc)
            yield "data: [DONE]\n\n"
            return
        except (KeyError, TypeError, ValueError) as exc:
            error = InvalidRequestError(str(exc))
            logger.warning("Streaming tool request failed: %s", error)
            yield serving_utils.sse_error(error)
            yield "data: [DONE]\n\n"
            return

        for message in messages_for(parser.flush()):
            yield self._chunk(response_id, created, message)
        if reasoning_stream is not None:
            for parsed in reasoning_stream.flush():
                field = ("reasoning_content"
                         if parsed.field == "reasoning" else "content")
                yield self._chunk(response_id, created,
                                  DeltaMessage(**{field: parsed.text}))

        if tool_heads and finish_reason == "stop":
            finish_reason = "tool_calls"
        yield self._chunk(response_id,
                          created,
                          DeltaMessage(),
                          finish_reason=finish_reason)
        if include_usage:
            usage_chunk = ChatCompletionStreamResponse(
                id=response_id,
                created=created,
                model=self._client.model_name,
                choices=[],
                usage=serving_utils.usage(prompt_tokens, completion_tokens,
                                          reused_prompt_tokens),
            )
            yield serving_utils.sse(usage_chunk)
        yield "data: [DONE]\n\n"

    def _chunk(
        self,
        response_id: str,
        created: int,
        delta: DeltaMessage,
        *,
        finish_reason: Optional[str] = None,
        logprobs: Optional[Dict[str, Any]] = None,
    ) -> str:
        response = ChatCompletionStreamResponse(
            id=response_id,
            created=created,
            model=self._client.model_name,
            choices=[
                ChatCompletionStreamChoice(
                    delta=delta,
                    logprobs=logprobs,
                    finish_reason=finish_reason,
                )
            ],
        )
        return serving_utils.sse(response)
