"""The single entry point every feature uses to call a model.

A feature names an `Operation` ("chat_summary") and calls `gateway.generate(ctx, operation, ...)`
or `gateway.stream(...)`, or `gateway.embed(...)` for an operation whose model is an embedding
model. How the operation calls a model (model, limits, effort, web search) is defined only in
`llm/operations.toml`: `[defaults]` plus the operation's own entry, with
`AI_CORE_LLM__FORCE_MODEL` as an emergency switch for the model of every generating operation (see
llm/choices.py; embeddings are exempt: stored vectors only match vectors of the same model). The
gateway calls the provider and records usage for EVERY call, including a stream cut off before it
finished. Features never import a provider SDK or `llm/providers/`.

Never logged: prompts, messages, outputs, tool arguments. Logged: operation, model, tokens,
stop reason, duration.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from ai_core.config import LLMSettings
from ai_core.context import RequestContext
from ai_core.errors import InputSizeError, LLMError, NotFoundError
from ai_core.llm.catalog import ModelSpec, ReasoningPlan, get_model
from ai_core.llm.choices import ModelChoices
from ai_core.llm.providers.base import LLMProvider, ProviderRequest
from ai_core.llm.tools import ToolSpec
from ai_core.llm.types import (
    Conversation,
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
# Most texts one embed call takes (OpenAI accepts up to 2,048 per request).
MAX_EMBED_TEXTS = 2048
_OPERATION_NAME = re.compile(r"^[a-z][a-z0-9_]{0,29}$")  # ai_billing_info.ai_operation_type is 30 chars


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
        require_providers: bool = True,
    ) -> None:
        """`require_providers`: fail at startup when a configured model's provider has no API key
        (outside local; locally it is only logged, so the app runs without keys)."""
        self._providers = dict(providers)
        self._recorder = recorder
        self._settings = settings
        self._choices = choices
        self._check_settings(require_providers)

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

    async def embed(
        self, ctx: RequestContext, operation: Operation, texts: Sequence[str]
    ) -> list[list[float]]:
        """One vector per text, in order: one provider request, billed like any other call. The
        operation's model must be an embedding model; at most MAX_EMBED_TEXTS texts per call."""
        if not texts:
            return []
        if len(texts) > MAX_EMBED_TEXTS:
            raise ValueError(f"At most {MAX_EMBED_TEXTS} texts per embed call, got {len(texts)}.")
        model = self.embedding_model(operation)
        started = time.perf_counter()
        result = await self._provider(model).embed(model, texts)
        if len(result.vectors) != len(texts):
            log.error("embedding count mismatch", extra={"fields": {"operation": operation.name}})
            raise LLMError()
        self._log(operation, model, result.usage, "end", started)
        await self._record(ctx, operation, model, result.usage, complete=True)
        return result.vectors

    def embedding_model(self, operation: Operation) -> ModelSpec:
        """The embedding model an operation uses (to check an index was built with the same one)."""
        model = self._resolve(operation).model
        if model.kind != "embedding":
            log.error("operation's model cannot embed", extra={"fields": {"operation": operation.name}})
            raise LLMError()
        return model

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
        if resolved.model.kind != "llm":
            log.error("operation's model cannot generate", extra={"fields": {"operation": operation.name}})
            raise LLMError()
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
        entry = self._choices.operations.get(operation.name)
        if entry is None:
            log.error("operation not in operations.toml", extra={"fields": {"operation": operation.name}})
            raise LLMError()
        defaults = self._choices.defaults
        model = get_model(entry.model or defaults.model)
        if self._settings.force_model and model.kind == "llm":
            model = get_model(self._settings.force_model)

        def pick(name: str) -> object:
            value = getattr(entry, name)
            return value if value is not None else getattr(defaults, name)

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
            raise LLMError()
        return provider

    def _provider_named(self, name: str) -> LLMProvider:
        provider = self._providers.get(name)
        if provider is None:
            log.error("llm provider not configured", extra={"fields": {"provider": name}})
            raise LLMError()
        return provider

    def _check_settings(self, require_providers: bool) -> None:
        """At startup: every operation the code declares has an entry in operations.toml, entry
        names are valid, every model named exists, and (outside local) its provider has a key."""
        missing = sorted(DECLARED_OPERATIONS - self._choices.operations.keys())
        if missing:
            raise ValueError(f"operations.toml has no entry for: {missing}")
        for name in self._choices.operations:
            if not _OPERATION_NAME.match(name):
                raise ValueError(f"operations.toml: invalid operation name {name!r}")
        for key, where in (
            (self._choices.defaults.model, "defaults.model"),
            (self._settings.force_model, ""),
        ):
            if key and get_model(key).kind != "llm":
                raise ValueError(f"{where or 'AI_CORE_LLM__FORCE_MODEL'} must be a generating model: {key!r}")
        keys = [self._settings.force_model, self._choices.defaults.model]
        keys += [choice.model for choice in self._choices.operations.values()]
        for key in filter(None, keys):
            model = get_model(key)
            if model.provider not in self._providers:
                if require_providers:
                    raise ValueError(f"Model {key!r} needs the {model.provider} API key (AI_CORE_LLM__...).")
                log.warning("llm provider not configured", extra={"fields": {"model": key}})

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
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                }
            },
        )
