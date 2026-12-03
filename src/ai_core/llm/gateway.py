"""The single entry point every feature uses to call a model.

A feature names an `Operation` ("chat_summary") and calls `gateway.generate(ctx, operation, ...)`
or `gateway.stream(...)`. A file the model should read as it is (a PDF, a text file) is uploaded
with `async with gateway.attach_file(operation, path, media_type=...) as file:` and sent in
`Message.user(text, files=(file,))`; the upload is deleted when the block ends.

How the operation calls a model (model, limits, effort, web search) is defined only in
`llm/operations.toml`: `[defaults]` plus the operation's own entry, with
`AI_CORE_LLM__FORCE_MODEL` as an emergency switch for the model of every operation (see
llm/choices.py). Embedding models are not here: `embeddings/` (Embedder). The
gateway calls the provider and records usage for EVERY call, including a stream cut off before it
finished. Features never import a provider SDK or `llm/providers/`.

Never logged: prompts, messages, outputs, tool arguments. Logged: operation, model, tokens,
stop reason, duration.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from ai_core.config import LLMSettings
from ai_core.context import RequestContext
from ai_core.errors import InputSizeError, LLMError, NotFoundError, UpstreamUnavailableError
from ai_core.llm.catalog import ModelSpec, ReasoningPlan, get_model
from ai_core.llm.choices import ModelChoices
from ai_core.llm.providers.base import LLMProvider, ProviderRequest
from ai_core.llm.tools import ToolSpec
from ai_core.llm.types import (
    Conversation,
    FileInput,
    LLMResponse,
    Message,
    StreamCompleted,
    StreamEvent,
    ToolChoice,
    Usage,
)

log = logging.getLogger("ai_core.llm")

# Below this, there is too little text to work with (DEFAULT_OPENAI_MIN_OUTPUT_TOKENS before).
MIN_INPUT_TOKENS = 30
_OPERATION_NAME = re.compile(r"^[a-z][a-z0-9_]{0,29}$")  # ai_billing_info.ai_operation_type is 30 chars
# An uploaded file is deleted as soon as its call is done; if that delete fails (or the process dies
# first), the provider deletes it after this long (Anthropic's shortest expiry).
FILE_EXPIRY_SECONDS = 3600
# What a file may be sent as, and the name it is uploaded under: never the user's file name.
_UPLOAD_NAMES = {"application/pdf": "document.pdf", "text/plain": "document.txt"}
ATTACHABLE_MEDIA_TYPES = frozenset(_UPLOAD_NAMES)


# Every Operation created so far (features create theirs when imported, before startup checks).
DECLARED_OPERATIONS: set[str] = set()


@dataclass(frozen=True, slots=True)
class Operation:
    """One kind of model call a feature makes. Only a name: how it calls a model is defined in
    llm/operations.toml. The name is also recorded on every billing row."""

    name: str

    def __post_init__(self) -> None:
        if not _OPERATION_NAME.match(self.name):
            raise ValueError(f"Operation name {self.name!r}: lowercase, digits, _; at most 30 chars.")
        DECLARED_OPERATIONS.add(self.name)


class UsageRecorder(Protocol):
    async def record(
        self, ctx: RequestContext, *, operation: str, model: ModelSpec, usage: Usage, complete: bool
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class _Resolved:
    model: ModelSpec
    max_output_tokens: int
    temperature: float | None
    reasoning: ReasoningPlan
    web_search: bool
    parallel_tool_calls: bool


class LLMGateway:
    def __init__(
        self,
        providers: Mapping[str, LLMProvider],
        recorder: UsageRecorder,
        settings: LLMSettings,
        choices: ModelChoices,
        *,
        require_a_provider: bool = True,
    ) -> None:
        """`require_a_provider`: fail at startup when no provider has an API key (outside local;
        locally the app also runs without keys). One provider is enough: an operation whose model's
        provider has no key uses its `fallback_model` (operations.toml), and one with no usable
        model is logged at startup and answers 503 upstream_unavailable when called."""
        self._providers = dict(providers)
        self._recorder = recorder
        self._settings = settings
        self._choices = choices
        self._check_settings(require_a_provider)

    async def generate(
        self,
        ctx: RequestContext,
        operation: Operation,
        messages: Sequence[Message],
        *,
        system: str = "",
        tools: Sequence[ToolSpec] = (),  # type: ignore[type-arg]
        tool_choice: ToolChoice = "auto",
        conversation: Conversation | None = None,
    ) -> LLMResponse:
        """`conversation` (from `open_conversation`): the provider reads its history and adds this
        turn to it; `messages` then holds only the new turn."""
        request = self._request(operation, messages, system, tools, tool_choice)
        if conversation is not None:
            if conversation.provider != request.model.provider:
                log.error(
                    "conversation belongs to another provider",
                    extra={"fields": {"operation": operation.name, "model": request.model.key}},
                )
                raise LLMError()
            request = replace(request, conversation_id=conversation.id)
        provider = self._provider(request.model)
        started = time.perf_counter()
        response = await provider.generate(request)
        self._log(operation, request.model, response.usage, response.stop_reason, started)
        await self._record(ctx, operation, request.model, response.usage, complete=True)
        return response

    async def stream(
        self,
        ctx: RequestContext,
        operation: Operation,
        messages: Sequence[Message],
        *,
        system: str = "",
        tools: Sequence[ToolSpec] = (),  # type: ignore[type-arg]
        tool_choice: ToolChoice = "auto",
    ) -> AsyncIterator[StreamEvent]:
        """Text deltas, then a StreamCompleted. Usage is recorded even if the caller stops early."""
        request = self._request(operation, messages, system, tools, tool_choice)
        provider = self._provider(request.model)
        started = time.perf_counter()
        latest = Usage()
        complete = False

        def sink(usage: Usage) -> None:
            nonlocal latest
            latest = usage

        try:
            async for event in provider.stream(request, sink):
                if isinstance(event, StreamCompleted):
                    complete = True
                    self._log(
                        operation, request.model, event.response.usage, event.response.stop_reason, started
                    )
                yield event
        finally:
            if not latest.is_empty:
                await self._record(ctx, operation, request.model, latest, complete=complete)

    async def open_conversation(
        self, ctx: RequestContext, operation: Operation, conversation_id: str | None = None
    ) -> Conversation:
        """A provider-kept conversation for the caller, with the provider of `operation`'s model.
        Without an id, a new one tagged with the caller's site and user. With an id (sent by the
        caller, so untrusted), that conversation only if it was created for this same site and
        user; otherwise NotFoundError, which does not reveal whether it exists."""
        model = self._resolve(operation).model
        provider = self._provider(model)
        owner = {"site_id": ctx.site_id, "archive_id": ctx.archive_id}
        if conversation_id is None:
            return Conversation(await provider.create_conversation(owner), provider.name)
        metadata = await provider.conversation_metadata(conversation_id)
        if metadata is None or any(metadata.get(key) != value for key, value in owner.items()):
            log.warning(
                "conversation not found for caller",
                extra={"fields": {"operation": operation.name, "exists": metadata is not None}},
            )
            raise NotFoundError("Conversation not found.")
        return Conversation(conversation_id, provider.name)

    async def add_to_conversation(self, conversation: Conversation, messages: Sequence[Message]) -> None:
        """Adds turns that were answered without a model call in the conversation (e.g. a cached
        summary), so the next calls in it see them. Only a conversation from `open_conversation`."""
        await self._provider_named(conversation.provider).add_conversation_items(conversation.id, messages)

    async def check_input_size(
        self, operation: Operation, content: Any, *, min_tokens: int = MIN_INPUT_TOKENS
    ) -> int:
        """The existing projects' check before a model call, for any provider: counts the tokens of
        `content` (serialised as JSON, as before) for the operation's model, and rejects too little
        ("Insufficient Text found", under `min_tokens`; 0 for chat, where "hi" is a valid message)
        or more than the model accepts ("Too much Text found") with a 422. Returns the count."""
        model = self._resolve(operation).model
        # As before: the content serialised as JSON. ensure_ascii=False counts non-English text as
        # written; escaped (backslash-u) sequences would inflate its count several times.
        text = json.dumps(content, indent=4, ensure_ascii=False, default=str)
        tokens = await self._provider(model).count_tokens(model, text)
        log.info(
            "input size",
            extra={"fields": {"operation": operation.name, "model": model.key, "tokens": tokens}},
        )
        if tokens < min_tokens:
            raise InputSizeError("Insufficient Text found")
        if tokens > model.max_input_tokens:
            raise InputSizeError("Too much Text found")
        return tokens

    def accepts_files(self, operation: Operation) -> bool:
        """Whether `attach_file` works for the operation's model (its provider takes files)."""
        provider = self._providers.get(self._resolve(operation).model.provider)
        return provider is not None and provider.supports_files

    def max_input_tokens(self, operation: Operation) -> int:
        """The most input tokens the operation's model accepts in one call."""
        return self._resolve(operation).model.max_input_tokens

    @asynccontextmanager
    async def attach_file(
        self, operation: Operation, path: Path, *, media_type: str
    ) -> AsyncGenerator[FileInput, None]:
        """The file at `path`, uploaded to the provider of `operation`'s model for calls inside the
        block (`Message.user(text, files=(file,))`), and deleted when the block ends, also on failure
        or cancellation. A failed delete is logged; the provider deletes the file within
        FILE_EXPIRY_SECONDS anyway. Uploading is free; the calls bill the file as input tokens."""
        if media_type not in _UPLOAD_NAMES:
            raise ValueError(f"Files of type {media_type!r} cannot be attached.")
        model = self._resolve(operation).model
        provider = self._provider(model)
        if not provider.supports_files:
            log.error("llm provider takes no files", extra={"fields": {"provider": provider.name}})
            raise LLMError()
        started = time.perf_counter()
        file_id = await provider.upload_file(
            path,
            filename=_UPLOAD_NAMES[media_type],
            media_type=media_type,
            expires_in_seconds=FILE_EXPIRY_SECONDS,
        )
        fields = {"operation": operation.name, "provider": provider.name, "bytes": path.stat().st_size}
        log.info("llm file uploaded", extra={"fields": {**fields, "duration_ms": _ms(started)}})
        try:
            yield FileInput(file_id, provider.name)
        finally:
            # Shielded: a cancelled request still deletes the file.
            await asyncio.shield(self._delete_file(provider, file_id, fields))

    @staticmethod
    async def _delete_file(provider: LLMProvider, file_id: str, fields: dict[str, Any]) -> None:
        try:
            await provider.delete_file(file_id)
        except Exception:
            # The id (not the content) lets an operator delete it by hand before it expires.
            log.warning(
                "llm file not deleted; the provider deletes it when it expires",
                extra={"fields": {**fields, "file_id": file_id, "expires_in_s": FILE_EXPIRY_SECONDS}},
            )
            return
        log.info("llm file deleted", extra={"fields": fields})

    async def close(self) -> None:
        for provider in self._providers.values():
            await provider.close()

    def _request(
        self,
        operation: Operation,
        messages: Sequence[Message],
        system: str,
        tools: Sequence[ToolSpec],  # type: ignore[type-arg]
        tool_choice: ToolChoice,
    ) -> ProviderRequest:
        resolved = self._resolve(operation)
        return ProviderRequest(
            model=resolved.model,
            system=system,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=resolved.parallel_tool_calls,
            max_output_tokens=min(resolved.max_output_tokens, resolved.model.max_output_tokens),
            temperature=resolved.temperature,
            reasoning=resolved.reasoning,
            web_search=resolved.web_search,
        )

    def _resolve(self, operation: Operation) -> _Resolved:
        return self._resolve_name(operation.name)

    def _resolve_name(self, name: str) -> _Resolved:
        entry = self._choices.operations.get(name)
        if entry is None:
            log.error("operation not in operations.toml", extra={"fields": {"operation": name}})
            raise LLMError()
        defaults = self._choices.defaults

        def pick(name: str) -> object:
            value = getattr(entry, name)
            return value if value is not None else getattr(defaults, name)

        model = get_model(entry.model or defaults.model)
        if self._settings.force_model:
            model = get_model(self._settings.force_model)
        fallback = pick("fallback_model")
        if model.provider not in self._providers and isinstance(fallback, str):
            model = get_model(fallback)  # this server has no key for the model's provider

        web_search = bool(pick("web_search"))
        if web_search and model.web_search_tool is None:
            log.error("model has no web search", extra={"fields": {"model": model.key}})
            raise LLMError()
        effort = pick("effort")
        return _Resolved(
            model=model,
            max_output_tokens=int(pick("max_output_tokens")),  # type: ignore[call-overload]
            temperature=pick("temperature"),  # type: ignore[arg-type]
            reasoning=model.reasoning_for(effort if isinstance(effort, str) else None),
            web_search=web_search,
            parallel_tool_calls=bool(pick("parallel_tool_calls")),
        )

    def _provider(self, model: ModelSpec) -> LLMProvider:
        provider = self._providers.get(model.provider)
        if provider is None:
            log.error("llm provider not configured", extra={"fields": {"provider": model.provider}})
            raise UpstreamUnavailableError("The AI service is not configured on this server.")
        return provider

    def _provider_named(self, name: str) -> LLMProvider:
        provider = self._providers.get(name)
        if provider is None:
            log.error("llm provider not configured", extra={"fields": {"provider": name}})
            raise LLMError()
        return provider

    def _check_settings(self, require_a_provider: bool) -> None:
        """At startup: every operation the code declares has an entry in operations.toml, entry
        names are valid, every model named exists, fallbacks are generating models, (outside local)
        at least one provider has a key, and each operation without a usable model is logged."""
        missing = sorted(DECLARED_OPERATIONS - self._choices.operations.keys())
        if missing:
            raise ValueError(f"operations.toml has no entry for: {missing}")
        for name in self._choices.operations:
            if not _OPERATION_NAME.match(name):
                raise ValueError(f"operations.toml: invalid operation name {name!r}")
        defaults = self._choices.defaults
        named = [defaults.model, defaults.fallback_model, self._settings.force_model]
        for choice in self._choices.operations.values():
            named += [choice.model, choice.fallback_model]
        for key in filter(None, named):
            get_model(key)  # an unknown model fails here
        if not self._providers:
            if require_a_provider:
                raise ValueError(
                    "No model provider has an API key: set AI_CORE_LLM__OPENAI_API_KEY and/or "
                    "AI_CORE_LLM__ANTHROPIC_API_KEY."
                )
            log.warning("no llm provider configured")
        for name in sorted(self._choices.operations):
            model = self._resolve_name(name).model
            if model.provider not in self._providers:
                log.warning(
                    "operation has no usable model on this server; its calls answer 503",
                    extra={"fields": {"operation": name, "model": model.key, "provider": model.provider}},
                )

    async def _record(
        self, ctx: RequestContext, operation: Operation, model: ModelSpec, usage: Usage, *, complete: bool
    ) -> None:
        try:
            await self._recorder.record(
                ctx, operation=operation.name, model=model, usage=usage, complete=complete
            )
        except Exception:  # billing must never fail the user's request; the recorder logs details
            log.exception("llm usage not recorded", extra={"fields": {"operation": operation.name}})

    @staticmethod
    def _log(operation: Operation, model: ModelSpec, usage: Usage, stop_reason: str, started: float) -> None:
        log.info(
            "llm call",
            extra={
                "fields": {
                    "operation": operation.name,
                    "provider": model.provider,
                    "model": model.key,
                    "input_tokens": usage.input_tokens,
                    "cached_input_tokens": usage.cached_input_tokens,
                    "cache_write_tokens": usage.cache_write_tokens,
                    "output_tokens": usage.output_tokens,
                    "web_searches": usage.web_searches,
                    "stop_reason": stop_reason,
                    "duration_ms": _ms(started),
                }
            },
        )


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
