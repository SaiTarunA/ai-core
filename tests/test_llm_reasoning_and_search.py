"""Reasoning effort (incl. "none") per model, and hosted web search: request, citations, billing."""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace as NS
from typing import Any

import pytest
from anthropic.types import Message as AnthropicMessage

from ai_core.billing.service import cost
from ai_core.llm.catalog import ReasoningPlan, get_model
from ai_core.llm.providers import anthropic_provider, openai_provider
from ai_core.llm.providers.anthropic_provider import AnthropicProvider
from ai_core.llm.providers.base import ProviderRequest
from ai_core.llm.types import Citation, Message, ProviderState, Usage


@pytest.mark.parametrize(
    ("model", "effort", "plan"),
    [
        # OpenAI
        ("gpt-6-luna", "none", ReasoningPlan(effort="none")),
        ("gpt-6.2-astra", "none", ReasoningPlan(effort="low")),  # rejects none: lowest level instead
        ("gpt-5.5", "max", ReasoningPlan(effort="xhigh")),  # no max: highest level below
        ("gpt-6-luna", "minimal", ReasoningPlan(effort="low")),  # no minimal: nearest level
        ("gpt-4.1", "high", ReasoningPlan(effort=None)),  # not a reasoning model
        ("gpt-4.1", "none", ReasoningPlan(effort=None)),
        # Anthropic
        ("claude-opus-5-5", "none", ReasoningPlan(effort="low")),  # thinking cannot be disabled
        ("claude-opus-5", "none", ReasoningPlan(effort=None, thinking="disabled")),
        ("claude-sonnet-5-5", "none", ReasoningPlan(effort=None, thinking="between_tools")),
        ("claude-haiku-5-5", "none", ReasoningPlan(effort=None, thinking="disabled")),
        ("claude-opus-4-8", "none", ReasoningPlan(effort=None)),  # off unless asked for
        ("claude-opus-4-6", "xhigh", ReasoningPlan(effort="high")),  # no xhigh on 4.6
        ("claude-sonnet-4-5-20250929", "high", ReasoningPlan(effort=None)),  # no effort parameter
        ("claude-sonnet-5-5", None, ReasoningPlan(effort=None)),
    ],
)
def test_reasoning_plan(model: str, effort: str | None, plan: ReasoningPlan) -> None:
    assert get_model(model).reasoning_for(effort) == plan


def _request(model: str, **overrides: Any) -> ProviderRequest:
    spec = get_model(model)
    values: dict[str, Any] = {
        "model": spec,
        "system": "",
        "messages": (Message.user("What changed in the tax rules?"),),
        "tools": (),
        "tool_choice": "auto",
        "parallel_tool_calls": True,
        "max_output_tokens": 1000,
        "temperature": 0.3,
        "reasoning": spec.reasoning_for("none"),
        "web_search": True,
    }
    return ProviderRequest(**{**values, **overrides})


# --- OpenAI -----------------------------------------------------------------------------------


def test_openai_reasoning_model_request() -> None:
    kwargs = openai_provider.request_kwargs(_request("gpt-6-luna"))
    assert kwargs["reasoning"] == {"effort": "none"}
    assert "temperature" not in kwargs  # never sent to reasoning models
    assert kwargs["tools"] == [{"type": "web_search"}] and kwargs["tool_choice"] == "auto"


def test_openai_non_reasoning_model_keeps_temperature() -> None:
    kwargs = openai_provider.request_kwargs(_request("gpt-4.1-mini", web_search=False))
    assert kwargs["temperature"] == 0.3 and "reasoning" not in kwargs and "tools" not in kwargs


def _search_response() -> NS:
    annotation = NS(type="url_citation", url="https://gov.example/tax", title="Tax rules 2026", start_index=0)
    return NS(
        status="completed",
        incomplete_details=None,
        output=[
            NS(type="reasoning", id="rs_1", summary=[], encrypted_content="enc"),
            NS(type="web_search_call", id="ws_1", status="completed", action=NS(type="search", query="tax")),
            NS(
                type="message",
                content=[NS(type="output_text", text="The rate rose.", annotations=[annotation])],
            ),
        ],
        usage=NS(
            input_tokens=900, output_tokens=60, input_tokens_details=NS(cached_tokens=0, cache_write_tokens=0)
        ),
        tool_usage=NS(web_search=NS(num_requests=2), image_gen=None),
    )


def test_openai_search_response() -> None:
    result = openai_provider.parse_response(_search_response(), _request("gpt-6-luna"))
    assert result.text == "The rate rose."
    assert result.citations == (Citation("https://gov.example/tax", "Tax rules 2026"),)
    assert result.usage.web_searches == 2  # from tool_usage, not by counting items


def test_openai_replays_its_reasoning_items_to_the_same_model() -> None:
    result = openai_provider.parse_response(_search_response(), _request("gpt-6-luna"))
    history = (Message.user("q"), result.message, Message.user("and now?"))
    same = openai_provider.request_kwargs(_request("gpt-6-luna", messages=history))["input"]
    assert [item.get("type") for item in same[1:4]] == ["reasoning", "web_search_call", "message"]
    assert same[1]["encrypted_content"] == "enc"
    other = openai_provider.request_kwargs(_request("gpt-5.5", messages=history))["input"]
    assert other[1] == {"role": "assistant", "content": "The rate rose."}  # other model: plain text


# --- Anthropic --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "thinking", "search_tool"),
    [
        ("claude-sonnet-5-5", {"type": "between_tools"}, "web_search_20260209"),
        ("claude-opus-5", {"type": "disabled"}, "web_search_20260209"),
        ("claude-haiku-4-5-20251001", None, "web_search_20250305"),
    ],
)
def test_anthropic_none_and_web_search(model: str, thinking: dict | None, search_tool: str) -> None:
    kwargs = anthropic_provider.request_kwargs(_request(model))
    assert kwargs.get("thinking") == thinking
    assert "output_config" not in kwargs
    assert kwargs["tools"] == [{"type": search_tool, "name": "web_search"}]


def test_anthropic_none_on_a_model_that_always_thinks() -> None:
    kwargs = anthropic_provider.request_kwargs(_request("claude-opus-5-5"))
    assert kwargs["output_config"] == {"effort": "low"} and "thinking" not in kwargs


def _message(stop: str, content: list[dict], searches: int = 0) -> AnthropicMessage:
    return AnthropicMessage.model_validate(
        {
            "id": "msg",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "stop_reason": stop,
            "stop_sequence": None,
            "content": content,
            "usage": {
                "input_tokens": 500,
                "output_tokens": 80,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "server_tool_use": {"web_search_requests": searches, "web_fetch_requests": 0},
            },
        }
    )


_CITED_TEXT = {
    "type": "text",
    "text": "The rate rose.",
    "citations": [
        {
            "type": "web_search_result_location",
            "url": "https://gov.example/tax",
            "title": "Tax rules 2026",
            "cited_text": "rate rose",
            "encrypted_index": "x",
        }
    ],
}


class _Messages:
    def __init__(self, replies: list[AnthropicMessage]) -> None:
        self.replies, self.calls = replies, []

    async def create(self, **kwargs: Any) -> AnthropicMessage:
        self.calls.append(kwargs)
        return self.replies.pop(0)


async def test_anthropic_paused_search_turn_is_continued() -> None:
    first = _message("pause_turn", [{"type": "text", "text": "Searching. "}], searches=1)
    second = _message("end_turn", [_CITED_TEXT], searches=2)
    messages = _Messages([first, second])
    provider = AnthropicProvider(NS(messages=messages))  # type: ignore[arg-type]
    result = await provider.generate(_request("claude-sonnet-5-5"))
    assert result.text == "Searching. The rate rose." and result.stop_reason == "end"
    assert result.usage.web_searches == 3 and result.usage.input_tokens == 1000  # both parts billed
    assert result.citations == (Citation("https://gov.example/tax", "Tax rules 2026"),)
    resent = messages.calls[1]["messages"][-1]
    assert resent["role"] == "assistant" and resent["content"][0]["text"] == "Searching. "  # unchanged


def test_anthropic_replays_its_content() -> None:
    result = anthropic_provider.parse_message(
        _message("end_turn", [_CITED_TEXT]), _request("claude-sonnet-5-5")
    )
    assert isinstance(result.message.provider_state, ProviderState)
    assert result.message.provider_state.content[0]["citations"][0]["url"] == "https://gov.example/tax"


# --- Billing ----------------------------------------------------------------------------------


def test_web_searches_are_billed_per_search() -> None:
    bill = cost(get_model("claude-sonnet-5-5"), Usage(input_tokens=1000, output_tokens=100, web_searches=3))
    assert bill["billing_web_search"] == Decimal("0.03")  # $10 per 1,000
    assert bill["bill_amount"] == Decimal("0.033000")  # 0.002 input + 0.001 output + 0.03 search
