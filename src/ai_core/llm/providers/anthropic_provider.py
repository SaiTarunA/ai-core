"""Anthropic, through the Messages API. The only module that imports the `anthropic` SDK.

Notes for current Claude models: sampling parameters (temperature) are not accepted; models
that think by default count thinking against `max_tokens`; forced tool use is rejected on them,
so "required" becomes "auto" with strict tools (the prompt must name the tool). Reasoning:
effort goes in `output_config`; effort "none" becomes the model's way of thinking least (see
the catalog). The system prompt is marked for prompt caching. Assistant turns are replayed
with their original content blocks (thinking included) to the same model, as the API requires.
A long web-search turn may pause (`pause_turn`); it is continued automatically.

Files (the Files API): a user message's files become `document` blocks before its text, read by the
model as they are (a PDF: each page's text and an image of the page). Uploaded files are visible to
every API key of the workspace: their ids never leave ai-core, and the gateway deletes each one
right after its call (docs/google_drive/README.md §5).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import anthropic

from ai_core.errors import AICoreError, LLMError, UpstreamUnavailableError
from ai_core.llm.catalog import ModelSpec
from ai_core.llm.providers.base import ProviderRequest, UsageSink
from ai_core.llm.types import (
    Citation,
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

log = logging.getLogger("ai_core.llm.anthropic")

MAX_CONTINUATIONS = 3  # pause_turn continuations per call
_STOP_REASONS: dict[str | None, StopReason] = {
    "end_turn": "end",
    "stop_sequence": "end",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
}


class AnthropicProvider:
    name = "anthropic"
    supports_files = True

    def __init__(self, client: anthropic.AsyncAnthropic) -> None:
        self._client = client

    @classmethod
    def from_settings(cls, api_key: str, *, timeout_seconds: float, max_retries: int) -> AnthropicProvider:
        client = anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_seconds, max_retries=max_retries)
        return cls(client)

    async def generate(self, request: ProviderRequest) -> LLMResponse:
        kwargs = request_kwargs(request)
        blocks: list[Any] = []
        usage = Usage()
        for attempt in range(MAX_CONTINUATIONS + 1):
            try:
                message = await self._client.messages.create(**_continued(kwargs, blocks))
            except anthropic.AnthropicError as exc:
                raise _mapped(exc) from None
            blocks.extend(message.content)
            usage = usage + _usage(message.usage)
            if message.stop_reason != "pause_turn" or attempt == MAX_CONTINUATIONS:
                return build_response(blocks, message.stop_reason, usage, request)
        raise AssertionError("unreachable")

    async def stream(self, request: ProviderRequest, usage_sink: UsageSink) -> AsyncIterator[StreamEvent]:
        kwargs = request_kwargs(request)
        blocks: list[Any] = []
        done = Usage()  # usage of the finished parts of a paused turn
        for attempt in range(MAX_CONTINUATIONS + 1):
            try:
                async with self._client.messages.stream(**_continued(kwargs, blocks)) as stream:
                    started: Any = None
                    async for event in stream:
                        if event.type == "message_start":
                            started = event.message.usage
                            usage_sink(done + _usage(started))
                        elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                            yield TextDelta(event.delta.text)
                        elif event.type == "message_delta" and started is not None:
                            usage_sink(done + _usage(started, output_tokens=event.usage.output_tokens))
                    final = await stream.get_final_message()
            except anthropic.AnthropicError as exc:
                raise _mapped(exc) from None
            blocks.extend(final.content)
            done = done + _usage(final.usage)
            usage_sink(done)
            if final.stop_reason != "pause_turn" or attempt == MAX_CONTINUATIONS:
                yield StreamCompleted(build_response(blocks, final.stop_reason, done, request))
                return

    async def count_tokens(self, model: ModelSpec, text: str) -> int:
        """Anthropic has no local tokenizer: its token-counting endpoint (free, rate limited)."""
        try:
            counted = await self._client.messages.count_tokens(
                model=model.key, messages=[{"role": "user", "content": text}]
            )
        except anthropic.AnthropicError as exc:
            raise _mapped(exc) from None
        return counted.input_tokens

    async def create_conversation(self, metadata: dict[str, str]) -> str:
        """Anthropic keeps no conversations: an operation using one needs an OpenAI model."""
        log.error("anthropic keeps no conversations")
        raise LLMError()

    async def conversation_metadata(self, conversation_id: str) -> dict[str, str] | None:
        log.error("anthropic keeps no conversations")
        raise LLMError()

    async def add_conversation_items(self, conversation_id: str, messages: Sequence[Message]) -> None:
        log.error("anthropic keeps no conversations")
        raise LLMError()

    async def upload_file(
        self, path: Path, *, filename: str, media_type: str, expires_in_seconds: int
    ) -> str:
        try:
            with path.open("rb") as handle:  # sent in chunks as it is read
                uploaded = await self._client.files.upload(
                    file=(filename, handle, media_type), expires_in_seconds=expires_in_seconds
                )
        except anthropic.AnthropicError as exc:
            raise _mapped(exc) from None
        return str(uploaded.id)

    async def delete_file(self, file_id: str) -> None:
        try:
            await self._client.files.delete(file_id)
        except anthropic.NotFoundError:
            return  # already deleted, or expired
        except anthropic.AnthropicError as exc:
            raise _mapped(exc) from None

    async def close(self) -> None:
        await self._client.close()


def request_kwargs(request: ProviderRequest) -> dict[str, Any]:
    if request.conversation_id:  # never silently answer without the conversation's history
        log.error("anthropic keeps no conversations", extra={"fields": {"model": request.model.key}})
        raise LLMError()
    model = request.model
    kwargs: dict[str, Any] = {
        "model": model.key,
        "max_tokens": max(request.max_output_tokens, model.min_output_tokens),
        "messages": _messages(request.messages, model.key),
    }
    if request.system:
        kwargs["system"] = [{"type": "text", "text": request.system, "cache_control": {"type": "ephemeral"}}]
    tools: list[dict[str, Any]] = [tool.to_anthropic() for tool in request.tools]
    if request.web_search and model.web_search_tool:
        tools.append({"type": model.web_search_tool, "name": "web_search"})
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = _tool_choice(request)
    if request.reasoning.effort is not None:
        kwargs["output_config"] = {"effort": request.reasoning.effort}
    if request.reasoning.thinking != "default":
        kwargs["thinking"] = {"type": request.reasoning.thinking}
    return kwargs


def _continued(kwargs: dict[str, Any], blocks: list[Any]) -> dict[str, Any]:
    """After pause_turn: the same request plus the paused assistant turn, unchanged."""
    if not blocks:
        return kwargs
    paused = {"role": "assistant", "content": [_dump(block) for block in blocks]}
    return {**kwargs, "messages": [*kwargs["messages"], paused]}


def _tool_choice(request: ProviderRequest) -> dict[str, Any]:
    if request.tool_choice == "none":
        return {"type": "none"}
    choice: dict[str, Any] = {"type": "auto"}
    if request.tool_choice == "required" and request.model.supports_forced_tool_choice:
        choice = {"type": "any"}
    if not request.parallel_tool_calls:
        choice["disable_parallel_tool_use"] = True
    return choice


def _messages(messages: Sequence[Message], model: str) -> list[dict[str, Any]]:
    """Our messages in Anthropic's shape. Consecutive tool results go into ONE user message."""
    result: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "user" and message.files:
            text = {"type": "text", "text": message.text}
            result.append({"role": "user", "content": [*_documents(message), text]})
        elif message.role == "user":
            result.append({"role": "user", "content": message.text})
        elif message.role == "tool_result":
            block = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.text,
                "is_error": message.is_error,
            }
            previous = result[-1] if result else None
            if previous and previous["role"] == "user" and isinstance(previous["content"], list):
                previous["content"].append(block)
            else:
                result.append({"role": "user", "content": [block]})
        else:
            state = message.provider_state
            if state is not None and state.provider == "anthropic" and state.model == model:
                result.append({"role": "assistant", "content": state.content})
                continue
            content: list[dict[str, Any]] = []
            if message.text:
                content.append({"type": "text", "text": message.text})
            for call in message.tool_calls:
                content.append(
                    {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments or {}}
                )
            result.append({"role": "assistant", "content": content})
    return result


def _documents(message: Message) -> list[dict[str, Any]]:
    """A user message's files as document blocks (PDF or plain text, uploaded to Anthropic)."""
    blocks: list[dict[str, Any]] = []
    for file in message.files:
        if file.provider != "anthropic":
            log.error("file uploaded to another provider", extra={"fields": {"provider": file.provider}})
            raise LLMError()
        blocks.append({"type": "document", "source": {"type": "file", "file_id": file.file_id}})
    return blocks


def parse_message(message: Any, request: ProviderRequest) -> LLMResponse:
    return build_response(list(message.content), message.stop_reason, _usage(message.usage), request)


def build_response(
    blocks: list[Any], stop_reason: str | None, usage: Usage, request: ProviderRequest
) -> LLMResponse:
    texts: list[str] = []
    calls: list[ToolCall] = []
    citations: dict[str, Citation] = {}
    for block in blocks:
        if block.type == "text":
            texts.append(block.text)
            for cite in getattr(block, "citations", None) or []:
                url = getattr(cite, "url", None)
                if url:
                    citations.setdefault(url, Citation(url, getattr(cite, "title", "") or ""))
        elif block.type == "tool_use":
            arguments = block.input if isinstance(block.input, dict) else None
            calls.append(ToolCall(id=block.id, name=block.name, arguments=arguments))
    text = "".join(texts)
    state = ProviderState(provider="anthropic", model=request.model.key, content=[_dump(b) for b in blocks])
    return LLMResponse(
        text=text,
        tool_calls=tuple(calls),
        usage=usage,
        stop_reason=_STOP_REASONS.get(stop_reason, "other"),
        model=request.model.key,
        provider="anthropic",
        message=Message("assistant", text, tool_calls=tuple(calls), provider_state=state),
        citations=tuple(citations.values()),
    )


def _usage(usage: Any, *, output_tokens: int | None = None) -> Usage:
    """Anthropic's input_tokens excludes cache reads and writes; ours includes them."""
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    server_tools = getattr(usage, "server_tool_use", None)
    searches = (getattr(server_tools, "web_search_requests", 0) or 0) if server_tools else 0
    return Usage(
        input_tokens=(usage.input_tokens or 0) + cache_read + cache_write,
        cached_input_tokens=cache_read,
        cache_write_tokens=cache_write,
        output_tokens=output_tokens if output_tokens is not None else (usage.output_tokens or 0),
        web_searches=searches,
    )


def _dump(block: Any) -> dict[str, Any]:
    return block.model_dump(mode="json", exclude_none=True)


def _mapped(exc: anthropic.AnthropicError) -> AICoreError:
    status = getattr(exc, "status_code", None)
    log.error("anthropic request failed", extra={"fields": {"error": type(exc).__name__, "status": status}})
    transient = (
        anthropic.APITimeoutError,
        anthropic.APIConnectionError,
        anthropic.RateLimitError,
        anthropic.InternalServerError,
        anthropic.OverloadedError,
        anthropic.ServiceUnavailableError,
    )
    if isinstance(exc, transient) or (isinstance(status, int) and status >= 500):
        return UpstreamUnavailableError("The AI service is temporarily unavailable.")
    return LLMError()
