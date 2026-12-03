"""Provider adapters: the request each SDK receives, response parsing, streaming. No network."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import anthropic
import httpx2
import openai
import pytest
from anthropic.types import Message as AnthropicMessage
from pydantic import BaseModel

from ai_core.errors import LLMError, UpstreamUnavailableError
from ai_core.llm.catalog import ReasoningPlan, get_model
from ai_core.llm.providers import anthropic_provider, openai_provider
from ai_core.llm.providers.anthropic_provider import AnthropicProvider
from ai_core.llm.providers.base import ProviderRequest
from ai_core.llm.providers.openai_provider import OpenAIProvider
from ai_core.llm.tools import ToolSpec
from ai_core.llm.types import FileInput, Message, ProviderState, StreamCompleted, TextDelta, ToolCall, Usage


class Lookup(BaseModel):
    query: str


LOOKUP = ToolSpec("lookup", "Look something up.", Lookup)
HISTORY = (
    Message.user("Find the launch date."),
    Message("assistant", "Looking.", tool_calls=(ToolCall("call_1", "lookup", {"query": "launch"}),)),
    Message.tool_result("call_1", "June 3"),
    Message.tool_result("call_2", "boom", is_error=True),
)


def _request(model: str, **overrides: Any) -> ProviderRequest:
    values: dict[str, Any] = {
        "model": get_model(model),
        "system": "Be brief.",
        "messages": HISTORY,
        "tools": (LOOKUP,),
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "max_output_tokens": 300,
        "temperature": 0.2,
        "reasoning": ReasoningPlan(effort="low"),
        "web_search": False,
    }
    return ProviderRequest(**{**values, **overrides})


# --- OpenAI -----------------------------------------------------------------------------------


def test_openai_request() -> None:
    kwargs = openai_provider.request_kwargs(_request("gpt-4.1-mini"))
    assert kwargs["store"] is False  # nothing kept at OpenAI
    assert kwargs["instructions"] == "Be brief." and kwargs["temperature"] == 0.2
    assert kwargs["tool_choice"] == "required" and kwargs["parallel_tool_calls"] is False
    assert kwargs["tools"][0]["name"] == "lookup"
    assert "conversation" not in kwargs and "previous_response_id" not in kwargs
    assert kwargs["input"] == [
        {"role": "user", "content": "Find the launch date."},
        {"role": "assistant", "content": "Looking."},
        {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": '{"query": "launch"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "June 3"},
        {"type": "function_call_output", "call_id": "call_2", "output": "ERROR: boom"},
    ]


def _openai_response(**overrides: Any) -> NS:
    values: dict[str, Any] = {
        "status": "completed",
        "incomplete_details": None,
        "output": [
            NS(
                type="message",
                content=[NS(type="output_text", text="Hello "), NS(type="output_text", text="there")],
            ),
            NS(type="function_call", call_id="c9", name="lookup", arguments='{"query": "q"}'),
        ],
        "usage": NS(
            input_tokens=1000,
            output_tokens=50,
            input_tokens_details=NS(cached_tokens=400, cache_write_tokens=0),
        ),
    }
    return NS(**{**values, **overrides})


def test_openai_parse() -> None:
    result = openai_provider.parse_response(_openai_response(), _request("gpt-4.1-mini"))
    assert result.text == "Hello there" and result.stop_reason == "tool_use"
    assert result.tool_calls == (ToolCall("c9", "lookup", {"query": "q"}),)
    assert result.usage == Usage(input_tokens=1000, cached_input_tokens=400, output_tokens=50)
    assert result.message.role == "assistant" and result.message.tool_calls == result.tool_calls


@pytest.mark.parametrize(
    ("overrides", "stop"),
    [
        (
            {"status": "incomplete", "incomplete_details": NS(reason="max_output_tokens"), "output": []},
            "max_tokens",
        ),
        (
            {"status": "incomplete", "incomplete_details": NS(reason="content_filter"), "output": []},
            "refusal",
        ),
        ({"output": [NS(type="message", content=[NS(type="refusal", refusal="no")])]}, "refusal"),
        ({"output": []}, "end"),
    ],
)
def test_openai_stop_reasons(overrides: dict[str, Any], stop: str) -> None:
    assert (
        openai_provider.parse_response(_openai_response(**overrides), _request("gpt-4.1-mini")).stop_reason
        == stop
    )


def test_openai_invalid_tool_arguments_are_flagged() -> None:
    response = _openai_response(
        output=[NS(type="function_call", call_id="c", name="lookup", arguments="{bad")]
    )
    assert openai_provider.parse_response(response, _request("gpt-4.1-mini")).tool_calls[0].arguments is None


class _FakeOpenAIResponses:
    def __init__(self, events: list[Any] | None = None, error: Exception | None = None) -> None:
        self.events, self.error, self.calls = events or [], error, []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        if kwargs.get("stream"):
            return self._stream()
        return _openai_response()

    async def _stream(self):  # type: ignore[no-untyped-def]
        for event in self.events:
            yield event


def _openai(responses: _FakeOpenAIResponses) -> OpenAIProvider:
    return OpenAIProvider(NS(responses=responses))  # type: ignore[arg-type]


async def test_openai_stream() -> None:
    done = _openai_response(output=[NS(type="message", content=[NS(type="output_text", text="Hi!")])])
    events = [
        NS(type="response.output_text.delta", delta="Hi"),
        NS(type="response.output_text.delta", delta="!"),
        NS(type="response.completed", response=done),
    ]
    usages: list[Usage] = []
    out = [
        e async for e in _openai(_FakeOpenAIResponses(events)).stream(_request("gpt-4.1-mini"), usages.append)
    ]
    assert out[:2] == [TextDelta("Hi"), TextDelta("!")]
    assert isinstance(out[2], StreamCompleted) and out[2].response.text == "Hi!"
    assert usages[-1].input_tokens == 1000


def _status_error(cls: type, status: int, sdk: Any) -> Exception:
    response = httpx2.Response(status, request=httpx2.Request("POST", "https://api.example"))
    return cls("failed", response=response, body=None)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_status_error(openai.RateLimitError, 429, openai), UpstreamUnavailableError),
        (_status_error(openai.InternalServerError, 500, openai), UpstreamUnavailableError),
        (_status_error(openai.BadRequestError, 400, openai), LLMError),
        (_status_error(openai.AuthenticationError, 401, openai), LLMError),
    ],
)
async def test_openai_errors(error: Exception, expected: type) -> None:
    with pytest.raises(expected):
        await _openai(_FakeOpenAIResponses(error=error)).generate(_request("gpt-4.1-mini"))


# --- Anthropic --------------------------------------------------------------------------------


def test_anthropic_request() -> None:
    kwargs = anthropic_provider.request_kwargs(_request("claude-sonnet-5-5"))
    assert "temperature" not in kwargs  # rejected by current models
    assert kwargs["max_tokens"] == 4096  # room for thinking: never below the model's minimum
    assert kwargs["system"] == [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}]
    # forced tool use is rejected on current models: auto + strict tools instead
    assert kwargs["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert kwargs["tools"][0]["input_schema"]["required"] == ["query"]
    assert kwargs["output_config"] == {"effort": "low"}
    messages = kwargs["messages"]
    assert messages[1] == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Looking."},
            {"type": "tool_use", "id": "call_1", "name": "lookup", "input": {"query": "launch"}},
        ],
    }
    assert messages[2]["role"] == "user" and len(messages[2]["content"]) == 2  # both results, one message
    assert messages[2]["content"][1] == {
        "type": "tool_result",
        "tool_use_id": "call_2",
        "content": "boom",
        "is_error": True,
    }


def test_anthropic_replays_its_own_content_for_the_same_model_only() -> None:
    blocks = [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": "Looking."}]
    turn = Message(
        "assistant", "Looking.", provider_state=ProviderState("anthropic", "claude-sonnet-5-5", blocks)
    )
    request = _request("claude-sonnet-5-5", messages=(Message.user("hi"), turn))
    assert anthropic_provider.request_kwargs(request)["messages"][1]["content"] == blocks
    other = _request("claude-opus-5-5", messages=(Message.user("hi"), turn))
    assert anthropic_provider.request_kwargs(other)["messages"][1]["content"] == [
        {"type": "text", "text": "Looking."}
    ]


def _anthropic_message(**overrides: Any) -> AnthropicMessage:
    values: dict[str, Any] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {"query": "q"}},
        ],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 40,
            "cache_read_input_tokens": 2000,
            "cache_creation_input_tokens": 500,
        },
    }
    return AnthropicMessage.model_validate({**values, **overrides})


def test_anthropic_parse() -> None:
    result = anthropic_provider.parse_message(_anthropic_message(), _request("claude-sonnet-5-5"))
    assert result.text == "Checking." and result.stop_reason == "tool_use"
    assert result.tool_calls == (ToolCall("tu_1", "lookup", {"query": "q"}),)
    # input_tokens includes cache reads and writes; Anthropic reports them separately
    assert result.usage == Usage(
        input_tokens=2600, cached_input_tokens=2000, cache_write_tokens=500, output_tokens=40
    )
    state = result.message.provider_state
    assert state is not None and state.content[0]["type"] == "thinking"  # kept for replay


@pytest.mark.parametrize(
    ("reason", "stop"), [("end_turn", "end"), ("max_tokens", "max_tokens"), ("refusal", "refusal")]
)
def test_anthropic_stop_reasons(reason: str, stop: str) -> None:
    message = _anthropic_message(stop_reason=reason, content=[{"type": "text", "text": "x"}])
    assert anthropic_provider.parse_message(message, _request("claude-sonnet-5-5")).stop_reason == stop


class _FakeAnthropicStream:
    def __init__(self, events: list[Any], final: AnthropicMessage, cut_after: int | None = None) -> None:
        self.events, self.final, self.cut_after = events, final, cut_after

    async def __aenter__(self) -> _FakeAnthropicStream:
        return self

    async def __aexit__(self, *exc: object) -> None:
        pass

    def __aiter__(self):  # type: ignore[no-untyped-def]
        return self._iterate()

    async def _iterate(self):  # type: ignore[no-untyped-def]
        for event in self.events:
            yield event

    async def get_final_message(self) -> AnthropicMessage:
        return self.final


class _FakeMessages:
    def __init__(self, stream: _FakeAnthropicStream | None = None, error: Exception | None = None) -> None:
        self._stream, self.error = stream, error

    async def create(self, **kwargs: Any) -> AnthropicMessage:
        if self.error:
            raise self.error
        return _anthropic_message()

    def stream(self, **kwargs: Any) -> _FakeAnthropicStream:
        assert self._stream is not None
        return self._stream


def _anthropic(messages: _FakeMessages) -> AnthropicProvider:
    return AnthropicProvider(NS(messages=messages))  # type: ignore[arg-type]


_START = NS(
    type="message_start",
    message=NS(
        usage=NS(input_tokens=100, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    ),
)


async def test_anthropic_stream_reports_usage_as_it_goes() -> None:
    events = [
        _START,
        NS(type="content_block_delta", delta=NS(type="text_delta", text="Hel")),
        NS(type="content_block_delta", delta=NS(type="thinking_delta", thinking="")),
        NS(type="content_block_delta", delta=NS(type="text_delta", text="lo")),
        NS(type="message_delta", usage=NS(output_tokens=30)),
    ]
    final = _anthropic_message(stop_reason="end_turn", content=[{"type": "text", "text": "Hello"}])
    usages: list[Usage] = []
    provider = _anthropic(_FakeMessages(_FakeAnthropicStream(events, final)))
    out = [e async for e in provider.stream(_request("claude-sonnet-5-5"), usages.append)]
    assert out[:2] == [TextDelta("Hel"), TextDelta("lo")]
    assert isinstance(out[-1], StreamCompleted) and out[-1].response.text == "Hello"
    assert usages[0] == Usage(input_tokens=100, output_tokens=1)  # known at the start
    assert usages[1] == Usage(input_tokens=100, output_tokens=30)  # updated as it streams


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_status_error(anthropic.RateLimitError, 429, anthropic), UpstreamUnavailableError),
        (_status_error(anthropic.OverloadedError, 529, anthropic), UpstreamUnavailableError),
        (_status_error(anthropic.BadRequestError, 400, anthropic), LLMError),
        (_status_error(anthropic.NotFoundError, 404, anthropic), LLMError),
    ],
)
async def test_anthropic_errors(error: Exception, expected: type) -> None:
    with pytest.raises(expected):
        await _anthropic(_FakeMessages(error=error)).generate(_request("claude-sonnet-5-5"))


def test_openai_counts_tokens_locally_for_known_and_new_models() -> None:
    known = openai_provider.count_tokens_locally("gpt-4.1-mini", "Summarise the last seven days.")
    assert known == openai_provider.count_tokens_locally("gpt-6-luna", "Summarise the last seven days.")
    assert known > 0  # gpt-6-* is unknown to tiktoken: o200k_base, the same as gpt-4.1-mini


async def test_anthropic_counts_tokens_with_the_api() -> None:
    calls: list[dict[str, Any]] = []

    class _Counting:
        async def count_tokens(self, **kwargs: Any) -> NS:
            calls.append(kwargs)
            return NS(input_tokens=57)

    provider = AnthropicProvider(NS(messages=_Counting()))  # type: ignore[arg-type]
    assert await provider.count_tokens(get_model("claude-sonnet-5-5"), "hello") == 57
    assert calls == [{"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hello"}]}]


# --- Files (Anthropic's Files API) -------------------------------------------------------------

PDF = FileInput("file_abc", "anthropic")


def test_anthropic_sends_a_files_documents_before_the_text() -> None:
    request = _request("claude-haiku-5-5", messages=(Message.user("Summarise it.", files=(PDF,)),), tools=())
    [message] = anthropic_provider.request_kwargs(request)["messages"]
    assert message == {
        "role": "user",
        "content": [
            {"type": "document", "source": {"type": "file", "file_id": "file_abc"}},
            {"type": "text", "text": "Summarise it."},
        ],
    }


def test_a_file_uploaded_to_another_provider_is_refused() -> None:
    other = FileInput("file-x", "openai")
    request = _request("claude-haiku-5-5", messages=(Message.user("Summarise it.", files=(other,)),))
    with pytest.raises(LLMError):
        anthropic_provider.request_kwargs(request)


def test_openai_never_answers_without_a_file_it_was_sent() -> None:
    request = _request("gpt-6-luna", messages=(Message.user("Summarise it.", files=(PDF,)),))
    with pytest.raises(LLMError):
        openai_provider.request_kwargs(request)


async def test_openai_takes_no_files(tmp_path: Path) -> None:
    provider = _openai(_FakeOpenAIResponses())
    assert provider.supports_files is False
    with pytest.raises(LLMError):
        await provider.upload_file(
            tmp_path / "f", filename="document.pdf", media_type="application/pdf", expires_in_seconds=3600
        )


class _FakeFiles:
    def __init__(self, delete_error: Exception | None = None) -> None:
        self.uploaded: list[dict[str, Any]] = []
        self.deleted: list[str] = []
        self._delete_error = delete_error

    async def upload(self, **kwargs: Any) -> NS:
        name, handle, media_type = kwargs["file"]
        self.uploaded.append({**kwargs, "file": (name, handle.read(), media_type)})  # an open file
        return NS(id="file_011")

    async def delete(self, file_id: str) -> NS:
        if self._delete_error is not None:
            raise self._delete_error
        self.deleted.append(file_id)
        return NS(id=file_id)


async def test_anthropic_streams_the_file_with_an_expiry_and_deletes(tmp_path: Path) -> None:
    files = _FakeFiles()
    provider = AnthropicProvider(NS(files=files))  # type: ignore[arg-type]
    (tmp_path / "file").write_bytes(b"%PDF-1.4")
    file_id = await provider.upload_file(
        tmp_path / "file", filename="document.pdf", media_type="application/pdf", expires_in_seconds=3600
    )
    await provider.delete_file(file_id)
    assert file_id == "file_011" and provider.supports_files
    assert files.uploaded == [
        {"file": ("document.pdf", b"%PDF-1.4", "application/pdf"), "expires_in_seconds": 3600}
    ]
    assert files.deleted == ["file_011"]


async def test_deleting_a_file_already_gone_is_not_an_error() -> None:
    gone = _status_error(anthropic.NotFoundError, 404, anthropic)
    await AnthropicProvider(NS(files=_FakeFiles(delete_error=gone))).delete_file("file_011")  # type: ignore[arg-type]


async def test_a_failed_delete_is_reported() -> None:
    busy = _status_error(anthropic.InternalServerError, 500, anthropic)
    with pytest.raises(UpstreamUnavailableError):
        await AnthropicProvider(NS(files=_FakeFiles(delete_error=busy))).delete_file("file_011")  # type: ignore[arg-type]
