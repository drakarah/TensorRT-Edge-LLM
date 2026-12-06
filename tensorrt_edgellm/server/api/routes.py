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
"""FastAPI routes for OpenAI and Anthropic protocol adapters."""

import asyncio
import contextlib
import logging
import os
import time
from typing import Any, Dict, Optional

import anyio
from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import (HTMLResponse, JSONResponse, PlainTextResponse,
                               Response, StreamingResponse)
from pydantic import ValidationError

from . import anthropic_compat, responses_compat
from .errors import ServerError
from .protocol import (ChatCompletionRequest, CompletionRequest, ModelCard,
                       ModelList, SpeechRequest, TranscriptionResponse)
from ..runtime.memory_stats import runtime_memory
from .stats_page import PAGE as _STATS_PAGE

try:  # optional profiler annotations (no-ops unless a profiler is attached)
    from nvtx import annotate as _nvtx_range
except ImportError:  # pragma: no cover
    import contextlib as _contextlib

    def _nvtx_range(*_args, **_kwargs):
        return _contextlib.nullcontext()

router = APIRouter()
logger = logging.getLogger("edgellm.server")

_DISCONNECT_POLL_S = 0.25
_CLIENT_CLOSED_REQUEST = 499


def _dump_cancelled_request(body: ChatCompletionRequest, seconds: float) -> None:
    """EDGELLM_LOG_CANCELLED_DIR=<dir>: keep the body of every request cancelled by a disconnect, to replay a runaway generation."""
    directory = os.environ.get("EDGELLM_LOG_CANCELLED_DIR")
    if not directory:
        return
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"cancelled_{time.strftime('%H%M%S')}_{int(seconds)}s.json")
    with open(path, "w") as handle:
        handle.write(body.model_dump_json(exclude_none=True))
    logger.info("cancelled request after %.0f s saved to %s", seconds, path)


async def _cancel_on_disconnect(request: Request, awaitable):
    """Await a non-streaming handler and cancel it when the client goes away (returns None then).

    The ASGI server does not cancel a plain handler on disconnect, so a request
    that outlives the client would otherwise decode to its token limit while
    holding the engine's only seat.
    """
    task = asyncio.ensure_future(awaitable)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=_DISCONNECT_POLL_S)
            if done:
                return task.result()
            if await request.is_disconnected():
                logger.info("client disconnected; cancelling the request")
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
                return None
    finally:
        if not task.done():
            task.cancel()



class _ReleasingStreamingResponse(StreamingResponse):

    def __init__(self, *args, prepared_stream, **kwargs):
        super().__init__(*args, **kwargs)
        self._prepared_stream = prepared_stream

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    close = getattr(self.body_iterator, "aclose", None)
                    if close is not None:
                        await close()
                finally:
                    self._prepared_stream.release()


class _SseResponse(_ReleasingStreamingResponse):
    """An SSE response whose headers go out with its first chunk.

    A ServerError raised before that chunk reaches the app's exception
    handler, so the client gets the failure's HTTP status and JSON body, as
    without streaming. Later failures are error events in the stream.
    """

    def __init__(self, content, *, prepared_stream):
        super().__init__(content,
                         prepared_stream=prepared_stream,
                         media_type="text/event-stream",
                         headers={
                             "Cache-Control": "no-cache",
                             "Connection": "keep-alive",
                         })

    async def __call__(self, scope, receive, send):
        started = False

        async def send_and_track(message):
            nonlocal started
            started = True
            await send(message)

        await super().__call__(scope, receive, send_and_track)
        if not started:
            # The client left before the first chunk. ASGI middleware still
            # expects a response.
            await send({
                "type": "http.response.start",
                "status": 499,
                "headers": []
            })
            await send({"type": "http.response.body", "body": b""})

    async def stream_response(self, send):
        first = await anext(self.body_iterator, None)
        if first is not None:
            self.body_iterator = _prepend(first, self.body_iterator)
        await super().stream_response(send)


async def _prepend(first, rest):
    try:
        yield first
        async for chunk in rest:
            yield chunk
    finally:
        await rest.aclose()


def _prefix_cache_info(llm) -> Optional[dict]:
    """Bounded-SWA prefix cache figures (MiB and counters), or None when the runtime has no such cache."""
    try:
        runtime = runtime_memory(llm)
    except Exception:  # a binding older than the server
        return None
    if not runtime or "swa_prefix_budget_mib" not in runtime:
        return None
    return {
        "budget_mib": runtime["swa_prefix_budget_mib"],
        "used_mib": runtime["swa_prefix_used_mib"],
        "hits": runtime["swa_prefix_hits"],
        "lookups": runtime["swa_prefix_lookups"],
        "reused_tokens": runtime["swa_prefix_reused_tokens"],
    }


@router.get("/health")
async def health(request: Request):
    client = request.app.state.engine_client
    caps = client.capabilities
    scheduling = None
    getter = getattr(client.llm, "get_scheduling_metrics", None)
    if getter is not None:
        scheduling = getter()
    context_cache = None
    getter = getattr(client.llm, "get_context_cache_counters", None)
    if getter is not None:
        context_cache = getter()
    engine = client.engine_status()
    healthy = engine is None or engine["serving"]
    prefix_cache = _prefix_cache_info(client.llm)
    body = {
        "status": "healthy" if healthy else "unhealthy",
        "model": client.model_name,
        "active_requests": client.active_requests,
        "queued_requests": client.queued_requests,
        "scheduling": scheduling,
        "context_cache": context_cache,
        "engine": engine,
        "capabilities": {
            "chat": caps.chat,
            "transcription": caps.transcription,
            "speech": caps.speech,
            "input_modalities": list(caps.input_modalities),
            "output_modalities": list(caps.output_modalities),
            "max_model_len": caps.max_model_len,
            "max_input_len": caps.max_input_len,
            "max_batch_size": caps.max_batch_size,
            "max_num_seqs": caps.max_num_seqs,
            "kv_cache_dtype": caps.kv_cache_dtype,
            "speculative_decoding": caps.speculative_decoding,
            "speculative_method": caps.speculative_method,
            "context_reuse": caps.context_reuse or prefix_cache is not None,
            "prefix_cache": prefix_cache,
            "in_flight_batching": caps.in_flight_batching,
        },
    }
    if not healthy:
        # The engine fails every request until the server restarts; 503 lets a liveness probe act on it.
        body["reason"] = engine["unavailable_reason"]
        return JSONResponse(status_code=503, content=body)
    return body


@router.get("/stats", response_class=HTMLResponse)
async def stats_page():
    return HTMLResponse(_STATS_PAGE, headers={"Cache-Control": "no-store"})


@router.get("/api/stats")
async def request_stats(request: Request, limit: Optional[int] = None):
    client = request.app.state.engine_client
    memory = await client.memory_snapshot()
    stats = client.stats
    if stats is None:
        return {"enabled": False, "memory": memory}
    snapshot = stats.snapshot(limit)
    snapshot["memory"] = memory
    return snapshot


@router.post("/api/stats/reset")
async def reset_request_stats(request: Request):
    stats = request.app.state.engine_client.stats
    if stats is not None:
        stats.reset()
    return {"enabled": stats is not None}


@router.get("/health/ready")
async def readiness(request: Request):
    client = request.app.state.engine_client
    engine = client.engine_status()
    if engine is not None and not engine["serving"]:
        return JSONResponse(status_code=503,
                            content={
                                "status": "unavailable",
                                "reason": engine["unavailable_reason"],
                                "active_requests": client.active_requests,
                                "queued_requests": client.queued_requests,
                            })
    return {
        "status": "ready",
        "active_requests": client.active_requests,
        "queued_requests": client.queued_requests,
    }


@router.get("/v1/models")
async def list_models(request: Request):
    client = request.app.state.engine_client
    response = ModelList(data=[
        ModelCard(
            id=client.model_name,
            max_model_len=client.capabilities.max_model_len,
        )
    ])
    return JSONResponse(response.model_dump(exclude_none=True))


@router.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request):
    handler = request.app.state.openai_serving_chat
    if body.stream:
        prepared = handler.prepare_request(body)
        engine_stream = await handler.prepare_engine_request(body, prepared)
        return _SseResponse(handler.stream_chat_completion(
            body, prepared, engine_stream),
                            prepared_stream=engine_stream)
    started = time.monotonic()
    with _nvtx_range("PY_CHAT_COMPLETION"):
        response = await _cancel_on_disconnect(
            request, handler.create_chat_completion(body))
    if response is None:
        _dump_cancelled_request(body, time.monotonic() - started)
        return Response(status_code=_CLIENT_CLOSED_REQUEST)
    payload = response.model_dump(exclude_none=True)
    # OpenAI always sends message.content, as null on a tool-call-only reply;
    # clients read it unguarded. Other unset optional fields stay omitted.
    for choice in payload["choices"]:
        choice["message"].setdefault("content", None)
    return JSONResponse(payload)


@router.post("/v1/responses")
async def responses(body: Dict[str, Any], request: Request):
    handler = request.app.state.openai_serving_chat
    try:
        chat_fields = responses_compat.to_chat_request(body)
        streaming = bool(body.get("stream"))
        if streaming:
            chat_fields["stream"] = True
        chat_body = ChatCompletionRequest(**chat_fields)
        if streaming:
            prepared = handler.prepare_request(chat_body)
            engine_stream = await handler.prepare_engine_request(
                chat_body, prepared)
        else:
            completion = await handler.create_chat_completion(chat_body)
    except (ServerError, TypeError, ValueError, ValidationError) as exc:
        status = exc.status_code if isinstance(exc, ServerError) else 400
        return JSONResponse(status_code=status,
                            content={
                                "error": {
                                    "message": str(exc),
                                    "type": "invalid_request_error",
                                }
                            })
    if streaming:

        async def generate():
            translator = responses_compat.ResponsesStream(chat_body.model)
            # Sent with the first chat chunk, which waits for generation to start.
            pending = translator.start()
            async for chunk in handler.stream_chat_completion(
                    chat_body, prepared, engine_stream):
                for event in pending + translator.push_sse(chunk):
                    yield event
                pending = []
            for event in translator.finish():
                yield event

        return _SseResponse(generate(), prepared_stream=engine_stream)
    return JSONResponse(
        responses_compat.to_response_object(
            completion.model_dump(exclude_none=True)))


@router.post("/v1/completions")
async def completions(body: CompletionRequest, request: Request):
    handler = request.app.state.openai_serving_completion
    if body.stream:
        prepared = handler.prepare_request(body)
        engine_stream = await handler.prepare_engine_request(body, prepared)
        return _SseResponse(handler.stream_completion(body, prepared,
                                                      engine_stream),
                            prepared_stream=engine_stream)
    response = await handler.create_completion(body)
    return JSONResponse(response.model_dump(exclude_none=True))


def _anthropic_error(exc: Exception) -> JSONResponse:
    status = exc.status_code if isinstance(exc, ServerError) else 400
    if status == 429:
        status = 529
    return JSONResponse(status_code=status,
                        content=anthropic_compat.error_payload(
                            status, str(exc)))


@router.post("/v1/messages")
async def anthropic_messages(body: Dict[str, Any], request: Request):
    handler = request.app.state.anthropic_serving_messages
    try:
        if body.get("stream"):
            prepared = await handler.prepare_stream(body)
            return _SseResponse(handler.stream_message(prepared),
                                prepared_stream=prepared.engine)
        message = await _cancel_on_disconnect(request,
                                              handler.create_message(body))
        if message is None:
            return Response(status_code=_CLIENT_CLOSED_REQUEST)
        return JSONResponse(message)
    except (TypeError, ValueError) as exc:
        # A ServerError reaches the app's handler, which renders the Anthropic body with its Retry-After header.
        return _anthropic_error(exc)


@router.post("/v1/messages/count_tokens")
async def anthropic_count_tokens(body: Dict[str, Any], request: Request):
    handler = request.app.state.anthropic_serving_messages
    try:
        return {"input_tokens": await handler.count_tokens(body)}
    except (ServerError, TypeError, ValueError) as exc:
        return _anthropic_error(exc)


@router.post("/v1/audio/transcriptions")
async def audio_transcriptions(
        request: Request,
        file: UploadFile = File(...),
        model: str = Form(""),
        prompt: str = Form(""),
        language: str = Form(""),
        response_format: str = Form("json"),
        temperature: float = Form(0.0),
):
    if response_format not in {"json", "text"}:
        from .errors import InvalidRequestError
        raise InvalidRequestError(
            "response_format must be json or text",
            param="response_format",
        )
    handler = request.app.state.openai_serving_transcription
    result: TranscriptionResponse = await handler.transcribe(
        file,
        model=model,
        prompt=prompt,
        language=language,
        temperature=temperature,
    )
    if response_format == "text":
        return PlainTextResponse(result.text)
    return JSONResponse(result.model_dump(exclude_none=True))


@router.get("/v1/voices")
async def list_voices(request: Request):
    client = request.app.state.engine_client
    voices = client.llm.list_voices() if client.capabilities.speech else []
    return {
        "object": "list",
        "data": [{
            "id": voice,
            "object": "voice"
        } for voice in voices],
    }


@router.post("/v1/audio/speech")
async def audio_speech(body: SpeechRequest, request: Request):
    handler = request.app.state.openai_serving_speech
    prepared = await handler.prepare_stream(body)
    return _ReleasingStreamingResponse(
        handler.stream(body, prepared=prepared),
        prepared_stream=prepared,
        media_type="audio/pcm",
        headers={
            "X-Sample-Rate": "24000",
            "X-Channels": "1",
            "X-Sample-Format": "s16le",
        },
    )
