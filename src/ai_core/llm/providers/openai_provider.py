"""OpenAI, through the Responses API. The only module that imports the `openai` SDK.

The conversation is ours: nothing is stored at OpenAI (`store=False`). Reasoning models then
return their reasoning items with encrypted content; an assistant turn keeps all output items
(`provider_state`) and replays them unchanged to the same model, as tool calling requires.
Hosted web search is added when the operation asks for it; sources come back as citations.

One exception (ARCHITECTURE §14, Luna chat): a request with a `conversation_id` uses OpenAI's
Conversations API, so OpenAI keeps that conversation's history (the response is stored).
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Sequence
from functools import lru_cache
from typing import Any

import openai
import tiktoken

from ai_core.errors import AICoreError, LLMError, UpstreamUnavailableError
from ai_core.llm.catalog import ModelSpec
from ai_core.llm.providers.base import ProviderRequest, UsageSink
from ai_core.llm.types import (
    Citation,
    EmbeddingResult,
    LLMResponse,
    Message,
    ProviderState,
    StopReason,
    StreamCompleted,
    StreamEvent,
    TextDelta,
    ToolCall,
    Usage,
)

log = logging.getLogger("ai_core.llm.openai")


class OpenAIProvider:
    name = "openai"

    def __init__(self, client: openai.AsyncOpenAI) -> None:
        self._client = client

    @classmethod
    def from_settings(cls, api_key: str, *, timeout_seconds: float, max_retries: int) -> OpenAIProvider:
        return cls(openai.AsyncOpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=max_retries))

    async def generate(self, request: ProviderRequest) -> LLMResponse:
        try:
            response = await self._client.responses.create(**request_kwargs(request))
        except openai.OpenAIError as exc:
            raise _mapped(exc) from None
        return parse_response(response, request)

    async def stream(self, request: ProviderRequest, usage_sink: UsageSink) -> AsyncIterator[StreamEvent]:
        try:
            events = await self._client.responses.create(**request_kwargs(request), stream=True)
            async for event in events:
                if event.type == "response.output_text.delta":
                    yield TextDelta(event.delta)
                elif event.type in ("response.completed", "response.incomplete"):
                    result = parse_response(event.response, request)
                    usage_sink(result.usage)
                    yield StreamCompleted(result)
                elif event.type in ("response.failed", "error"):
                    log.error("openai stream failed", extra={"fields": {"event": event.type}})
                    raise LLMError()
        except openai.OpenAIError as exc:
            raise _mapped(exc) from None

    async def count_tokens(self, model: ModelSpec, text: str) -> int:
        """Counted locally with tiktoken (in a thread: large texts take a while)."""
        return await asyncio.to_thread(count_tokens_locally, model.key, text)

    async def embed(self, model: ModelSpec, texts: Sequence[str]) -> EmbeddingResult:
        # No encoding_format: the SDK then asks for base64 vectors and decodes them, a response
        # ~3.6x smaller than JSON floats.
        try:
            response = await self._client.embeddings.create(model=model.key, input=list(texts))
        except openai.OpenAIError as exc:
            raise _mapped(exc) from None
        items = sorted(response.data, key=lambda item: item.index)
        if len(items) != len(texts):
            log.error(
                "openai embeddings count mismatch",
                extra={"fields": {"model": model.key, "sent": len(texts), "received": len(items)}},
            )
            raise LLMError()
        usage = Usage(input_tokens=response.usage.prompt_tokens if response.usage else 0)
        return EmbeddingResult([list(item.embedding) for item in items], usage)

    async def create_conversation(self, metadata: dict[str, str]) -> str:
        try:
            conversation = await self._client.conversations.create(metadata=metadata)
        except openai.OpenAIError as exc:
            raise _mapped(exc) from None
        return str(conversation.id)

    async def conversation_metadata(self, conversation_id: str) -> dict[str, str] | None:
        try:
            conversation = await self._client.conversations.retrieve(conversation_id)
        except openai.NotFoundError:
            return None
        except openai.OpenAIError as exc:
            raise _mapped(exc) from None
        metadata = getattr(conversation, "metadata", None)
        return dict(metadata) if isinstance(metadata, dict) else {}

    async def add_conversation_items(self, conversation_id: str, messages: Sequence[Message]) -> None:
        items: list[Any] = [
            {"type": "message", "role": m.role, "content": m.text}
            for m in messages
            if m.role in ("user", "assistant")
        ]
        if not items:
            return
        try:
            await self._client.conversations.items.create(conversation_id, items=items)
        except openai.OpenAIError as exc:
            raise _mapped(exc) from None

    async def close(self) -> None:
        await self._client.close()


# tiktoken's tokenizer for models it does not know yet (e.g. GPT-6): that of OpenAI's current models.
FALLBACK_ENCODING = "o200k_base"


@lru_cache
def _encoding(model: str) -> tiktoken.Encoding:
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding(FALLBACK_ENCODING)


def count_tokens_locally(model: str, text: str) -> int:
    return len(_encoding(model).encode(text, disallowed_special=()))


def request_kwargs(request: ProviderRequest) -> dict[str, Any]:
    model = request.model
    kwargs: dict[str, Any] = {
        "model": model.key,
        "input": _input_items(request.messages, model.key),
        "max_output_tokens": max(request.max_output_tokens, model.min_output_tokens),
    }
    if request.conversation_id:
        # OpenAI keeps the history: the response is stored and added to the conversation.
        kwargs["conversation"] = request.conversation_id
    else:
        kwargs["store"] = False
    if request.system:
        kwargs["instructions"] = request.system
    if request.temperature is not None and model.supports_temperature:
        kwargs["temperature"] = request.temperature
    if request.reasoning.effort is not None:
        kwargs["reasoning"] = {"effort": request.reasoning.effort}
    tools: list[dict[str, Any]] = [tool.to_openai() for tool in request.tools]
    if request.web_search and model.web_search_tool:
        tools.append({"type": model.web_search_tool})
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = request.tool_choice
        kwargs["parallel_tool_calls"] = request.parallel_tool_calls
    return kwargs


def _input_items(messages: Sequence[Message], model: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "user":
            items.append({"role": "user", "content": message.text})
        elif message.role == "tool_result":
            output = f"ERROR: {message.text}" if message.is_error else message.text
            items.append({"type": "function_call_output", "call_id": message.tool_call_id, "output": output})
        else:
            state = message.provider_state
            if state is not None and state.provider == "openai" and state.model == model:
                items.extend(state.content)  # reasoning items included, unchanged
                continue
            if message.text:
                items.append({"role": "assistant", "content": message.text})
            for call in message.tool_calls:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": json.dumps(call.arguments or {}),
                    }
                )
    return items


def parse_response(response: Any, request: ProviderRequest) -> LLMResponse:
    texts: list[str] = []
    calls: list[ToolCall] = []
    citations: dict[str, Citation] = {}
    searches = 0
    refused = False
    for item in response.output or []:
        if item.type == "message":
            for block in item.content:
                if block.type == "output_text":
                    texts.append(block.text)
                    for note in getattr(block, "annotations", None) or []:
                        if getattr(note, "type", None) == "url_citation":
                            citations.setdefault(
                                note.url, Citation(note.url, getattr(note, "title", "") or "")
                            )
                elif block.type == "refusal":
                    refused = True
        elif item.type == "function_call":
            calls.append(ToolCall(id=item.call_id, name=item.name, arguments=_json_object(item.arguments)))
        elif (
            item.type == "web_search_call"
            and getattr(getattr(item, "action", None), "type", None) == "search"
        ):
            searches += 1

    stop: StopReason = "end"
    reason = getattr(response.incomplete_details, "reason", None) if response.incomplete_details else None
    if refused or reason == "content_filter":
        stop = "refusal"
    elif response.status == "incomplete" and reason == "max_output_tokens":
        stop = "max_tokens"
    elif calls:
        stop = "tool_use"
    elif response.status not in ("completed", None):
        stop = "other"

    text = "".join(texts)
    state = ProviderState(
        provider="openai",
        model=request.model.key,
        content=[_dump(item) for item in response.output or []],
    )
    return LLMResponse(
        text=text,
        tool_calls=tuple(calls),
        usage=_usage(response, searches),
        stop_reason=stop,
        model=request.model.key,
        provider="openai",
        message=Message("assistant", text, tool_calls=tuple(calls), provider_state=state),
        citations=tuple(citations.values()),
    )


def _usage(response: Any, counted_searches: int) -> Usage:
    usage = response.usage
    tool_usage = getattr(response, "tool_usage", None)
    web = getattr(tool_usage, "web_search", None) if tool_usage else None
    searches = web.num_requests if web is not None else counted_searches
    if usage is None:
        return Usage(web_searches=searches)
    details = usage.input_tokens_details
    return Usage(
        input_tokens=usage.input_tokens or 0,
        cached_input_tokens=(getattr(details, "cached_tokens", 0) or 0) if details else 0,
        cache_write_tokens=(getattr(details, "cache_write_tokens", 0) or 0) if details else 0,
        output_tokens=usage.output_tokens or 0,
        web_searches=searches,
    )


def _dump(item: Any) -> dict[str, Any]:
    if hasattr(item, "model_dump"):
        return item.model_dump(mode="json", exclude_none=True)
    return dict(vars(item))


def _json_object(raw: str) -> dict[str, Any] | None:
    try:
        value = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _mapped(exc: openai.OpenAIError) -> AICoreError:
    status = getattr(exc, "status_code", None)
    log.error("openai request failed", extra={"fields": {"error": type(exc).__name__, "status": status}})
    transient = (
        openai.APITimeoutError,
        openai.APIConnectionError,
        openai.RateLimitError,
        openai.InternalServerError,
    )
    if isinstance(exc, transient) or (isinstance(status, int) and status >= 500):
        return UpstreamUnavailableError("The AI service is temporarily unavailable.")
    return LLMError()
