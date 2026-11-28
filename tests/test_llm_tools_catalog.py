"""Model catalog and tool definitions."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import BaseModel

from ai_core.llm.catalog import MODELS, get_model
from ai_core.llm.tools import ToolSpec
from ai_core.llm.types import ToolCall


def test_every_model_fits_the_billing_table() -> None:
    for model in MODELS.values():
        assert len(model.billing_id) <= 20 and len(model.billing_name) <= 20
        assert len(model.billing_provider) <= 30


def test_billing_ids_follow_ai_model_details() -> None:
    assert get_model("gpt-4o-mini").billing_id == "4" and get_model("gpt-4.1").billing_id == "5"
    assert int(get_model("gpt-6-luna").billing_id) >= 100  # placeholder until the table has it


def test_billing_names_fit_for_dated_model_ids() -> None:
    assert get_model("claude-sonnet-4-5-20250929").billing_name == "claude-sonnet-4-5"


def test_long_prompt_prices() -> None:
    assert get_model("gpt-6-sol").prices_for(272_001).input == Decimal("4")  # a model with long-prompt rates
    haiku = get_model("claude-haiku-5-5")
    assert haiku.prices_for(100_000).input == Decimal("0.10")
    assert haiku.prices_for(100_001).input == Decimal("0.50")


def test_unknown_model() -> None:
    with pytest.raises(ValueError):
        get_model("gpt-9")


class Citation(BaseModel):
    message_id: str
    snippet: str


class Answer(BaseModel):
    answer: str
    confidence: float | None = None
    citations: list[Citation]


ANSWER = ToolSpec("provide_answer", "Answer with citations.", Answer)


def test_strict_schema_at_every_level() -> None:
    schema = ANSWER.schema
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["answer", "confidence", "citations"]  # optional ones too
    nested = schema["$defs"]["Citation"]
    assert nested["additionalProperties"] is False and nested["required"] == ["message_id", "snippet"]
    assert "title" not in schema and "title" not in schema["properties"]["answer"]


def test_provider_formats() -> None:
    assert ANSWER.to_openai()["type"] == "function" and ANSWER.to_openai()["strict"] is True
    anthropic = ANSWER.to_anthropic()
    assert anthropic["input_schema"] is ANSWER.schema and anthropic["strict"] is True


def test_parse_validates_arguments() -> None:
    call = ToolCall("c1", "provide_answer", {"answer": "x", "confidence": None, "citations": []})
    assert ANSWER.parse(call).answer == "x"
    with pytest.raises(ValueError):
        ANSWER.parse(ToolCall("c1", "provide_answer", {"answer": 1}))
    with pytest.raises(ValueError):
        ANSWER.parse(ToolCall("c1", "provide_answer", None))  # invalid JSON from the model
    with pytest.raises(ValueError):
        ANSWER.parse(ToolCall("c1", "other_tool", {}))
