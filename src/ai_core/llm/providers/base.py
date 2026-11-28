"""The contract each provider adapter implements, and the request it receives."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from ai_core.llm.catalog import ModelSpec, ReasoningPlan
from ai_core.llm.tools import ToolSpec
from ai_core.llm.types import (
    EmbeddingResult,
    LLMResponse,
    Message,
    StreamEvent,
    ToolChoice,
    Usage,
)

UsageSink = Callable[[Usage], None]


@dataclass(frozen=True, slots=True)
class ProviderRequest:
    model: ModelSpec
    system: str
    messages: Sequence[Message]
    tools: Sequence[ToolSpec]  # type: ignore[type-arg]
    tool_choice: ToolChoice
    parallel_tool_calls: bool
    max_output_tokens: int
    temperature: float | None  # dropped for models that do not support it
    reasoning: ReasoningPlan  # resolved for this model from the requested effort
    web_search: bool  # add the provider's hosted web search tool
    # A provider-kept conversation (OpenAI Conversations API): the call reads its history and adds
    # this turn to it. Only ever an id the gateway created or checked for the caller.
    conversation_id: str | None = None


class LLMProvider(Protocol):
    name: str

    async def generate(self, request: ProviderRequest) -> LLMResponse: ...

    def stream(self, request: ProviderRequest, usage_sink: UsageSink) -> AsyncIterator[StreamEvent]:
        """Text deltas, then one StreamCompleted. Reports usage to `usage_sink` as soon as it is
        known, so a stream cut off early can still be billed for what it used."""
        ...

    async def count_tokens(self, model: ModelSpec, text: str) -> int:
        """Input tokens `text` takes for `model`, as one user message."""
        ...

    async def embed(self, model: ModelSpec, texts: Sequence[str]) -> EmbeddingResult:
        """One vector per text, in order, from an embedding model, in one request."""
        ...

    async def create_conversation(self, metadata: dict[str, str]) -> str:
        """A new provider-kept conversation tagged with `metadata`; its id. Raises LLMError where
        the provider keeps no conversations."""
        ...

    async def conversation_metadata(self, conversation_id: str) -> dict[str, str] | None:
        """The metadata a conversation was created with, or None if it does not exist."""
        ...

    async def add_conversation_items(self, conversation_id: str, messages: Sequence[Message]) -> None:
        """Adds user/assistant text turns to a conversation (a reply made without a model call in it,
        e.g. a cached summary), so later calls in the conversation see them."""
        ...

    async def close(self) -> None: ...
