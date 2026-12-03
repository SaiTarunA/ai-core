"""Provider-neutral shapes: what features send to and get back from a model.

No provider SDK type ever leaves `llm/providers/`. A conversation is a list of `Message`s;
the system prompt is passed separately. An assistant `Message` may carry `provider_state`:
the provider's own content (for Anthropic, including thinking blocks), replayed unchanged
when the next request goes to the same provider and model, and ignored otherwise.
A `Conversation` is the exception: history kept by the provider (OpenAI only; Luna chat).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant", "tool_result"]
ToolChoice = Literal["auto", "none", "required"]
StopReason = Literal["end", "tool_use", "max_tokens", "refusal", "other"]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One tool call the model asked for. `arguments` is None when the model sent invalid JSON."""

    id: str
    name: str
    arguments: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class ProviderState:
    provider: str
    model: str
    content: Any


@dataclass(frozen=True, slots=True)
class FileInput:
    """A file uploaded to a provider for a call, sent with a user message. Only
    `LLMGateway.attach_file` creates one (and deletes the upload afterwards); never from a request."""

    file_id: str
    provider: str


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str = ""  # tool_result: which call this answers
    is_error: bool = False  # tool_result: the tool failed
    provider_state: ProviderState | None = None
    files: tuple[FileInput, ...] = ()  # user: files the model reads before the text

    @classmethod
    def user(cls, text: str, *, files: tuple[FileInput, ...] = ()) -> Message:
        return cls("user", text, files=files)

    @classmethod
    def tool_result(cls, tool_call_id: str, text: str, *, is_error: bool = False) -> Message:
        return cls("tool_result", text, tool_call_id=tool_call_id, is_error=is_error)


@dataclass(frozen=True, slots=True)
class Conversation:
    """A conversation whose history the provider keeps (OpenAI Conversations API), opened by
    `LLMGateway.open_conversation` for the caller: only that call creates one or checks that an
    existing one belongs to the caller, so features never build one from a request's id."""

    id: str
    provider: str


@dataclass(frozen=True, slots=True)
class Usage:
    """Tokens of one call. `input_tokens` counts ALL input, including cached reads and writes."""

    input_tokens: int = 0
    cached_input_tokens: int = 0  # read from the provider's prompt cache (cheaper)
    cache_write_tokens: int = 0  # written to the prompt cache (Anthropic: dearer)
    output_tokens: int = 0  # includes reasoning/thinking tokens
    web_searches: int = 0  # hosted web searches run (billed per search)

    @property
    def is_empty(self) -> bool:
        return self.input_tokens == 0 and self.output_tokens == 0 and self.web_searches == 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.cached_input_tokens + other.cached_input_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
            self.output_tokens + other.output_tokens,
            self.web_searches + other.web_searches,
        )


@dataclass(frozen=True, slots=True)
class Citation:
    """A web source the answer cites (from hosted web search)."""

    url: str
    title: str = ""


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    tool_calls: tuple[ToolCall, ...]
    usage: Usage
    stop_reason: StopReason
    model: str  # catalog key
    provider: str
    message: Message = field(repr=False)  # the assistant turn, to append to the conversation
    citations: tuple[Citation, ...] = ()  # web sources, when web search was used


@dataclass(frozen=True, slots=True)
class TextDelta:
    """A piece of the answer while streaming."""

    text: str


@dataclass(frozen=True, slots=True)
class StreamCompleted:
    """The last event of a stream: the whole response, as `generate` would return it."""

    response: LLMResponse


StreamEvent = TextDelta | StreamCompleted
