"""Embeddings through the gateway: billed like every model call, never mixed up with generation."""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace as NS
from typing import Any

import httpx2
import openai
import pytest

from ai_core.billing.service import cost
from ai_core.config import LLMSettings
from ai_core.errors import LLMError, UpstreamUnavailableError
from ai_core.llm.catalog import get_model
from ai_core.llm.choices import Defaults, ModelChoices, OperationChoice
from ai_core.llm.gateway import MAX_EMBED_TEXTS, LLMGateway, Operation
from ai_core.llm.providers.anthropic_provider import AnthropicProvider
from ai_core.llm.providers.openai_provider import OpenAIProvider
from ai_core.llm.types import Message, Usage
from tests.fakes import FakeLLMProvider, RecordingBilling, make_ctx, make_gateway

CTX = make_ctx()


async def test_embed_returns_one_vector_per_text_in_order_and_bills_the_call() -> None:
    gateway, provider, billing = make_gateway(embedding_operations=["doc_embed"])

    vectors = await gateway.embed(CTX, Operation("doc_embed"), ["annual leave", "sick pay"])

    assert len(vectors) == 2 and len(vectors[0]) == 1536  # text-embedding-3-small's size
    assert provider.embedded == [["annual leave", "sick pay"]]
    [record] = billing.records
    assert record["operation"] == "doc_embed" and record["model"] == "text-embedding-3-small"
    assert record["ctx"] is CTX and record["usage"].input_tokens == 4


async def test_embedding_nothing_calls_nothing() -> None:
    gateway, provider, billing = make_gateway(embedding_operations=["doc_embed"])
    assert await gateway.embed(CTX, Operation("doc_embed"), []) == []
    assert provider.embedded == [] and billing.records == []


async def test_too_many_texts_for_one_call_is_a_programming_error() -> None:
    gateway, _, _ = make_gateway(embedding_operations=["doc_embed"])
    with pytest.raises(ValueError):
        await gateway.embed(CTX, Operation("doc_embed"), ["x"] * (MAX_EMBED_TEXTS + 1))


async def test_a_generating_model_cannot_embed_and_an_embedding_model_cannot_generate() -> None:
    gateway, provider, billing = make_gateway("summary", embedding_operations=["doc_embed"])
    with pytest.raises(LLMError):
        await gateway.embed(CTX, Operation("summary"), ["text"])
    with pytest.raises(LLMError):
        await gateway.generate(CTX, Operation("doc_embed"), [Message.user("hi")])
    assert provider.embedded == [] and provider.requests == [] and billing.records == []


async def test_force_model_never_redirects_embeddings() -> None:
    provider, billing = FakeLLMProvider(), RecordingBilling()
    choices = ModelChoices(
        defaults=Defaults(model="gpt-6-sol", max_output_tokens=100),
        operations={"doc_embed": OperationChoice(model="text-embedding-3-small")},
    )
    settings = LLMSettings(force_model="claude-sonnet-5-5")
    gateway = LLMGateway({"openai": provider, "anthropic": provider}, billing, settings, choices)

    await gateway.embed(CTX, Operation("doc_embed"), ["text"])

    assert billing.records[0]["model"] == "text-embedding-3-small"
    assert gateway.embedding_model(Operation("doc_embed")).dimensions == 1536


@pytest.mark.parametrize(
    ("defaults_model", "force_model"),
    [("text-embedding-3-small", None), ("gpt-6-sol", "text-embedding-3-small")],
)
def test_startup_rejects_an_embedding_model_where_a_generating_one_is_needed(
    defaults_model: str, force_model: str | None
) -> None:
    choices = ModelChoices(defaults=Defaults(model=defaults_model, max_output_tokens=100))
    with pytest.raises(ValueError, match="generating model"):
        LLMGateway({}, RecordingBilling(), LLMSettings(force_model=force_model), choices)


def test_embedding_models_are_priced_on_input_tokens_only() -> None:
    model = get_model("text-embedding-3-small")
    assert model.kind == "embedding" and model.max_output_tokens == 0
    assert cost(model, Usage(input_tokens=1_000_000))["bill_amount"] == Decimal("0.020000")
    assert len(model.billing_name) <= 20  # ai_billing_info.modelname


class _FakeEmbeddings:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response, self.error, self.calls = response, error, []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


async def test_openai_embed_keeps_input_order_and_reports_usage() -> None:
    response = NS(
        data=[NS(index=1, embedding=[0.0, 1.0]), NS(index=0, embedding=[1.0, 0.0])],
        usage=NS(prompt_tokens=7),
    )
    embeddings = _FakeEmbeddings(response)
    provider = OpenAIProvider(NS(embeddings=embeddings))  # type: ignore[arg-type]

    result = await provider.embed(get_model("text-embedding-3-small"), ["first", "second"])

    assert result.vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert result.usage.input_tokens == 7
    assert embeddings.calls == [{"model": "text-embedding-3-small", "input": ["first", "second"]}]


async def test_openai_embed_rejects_a_short_answer() -> None:
    response = NS(data=[NS(index=0, embedding=[1.0])], usage=NS(prompt_tokens=1))
    provider = OpenAIProvider(NS(embeddings=_FakeEmbeddings(response)))  # type: ignore[arg-type]
    with pytest.raises(LLMError):
        await provider.embed(get_model("text-embedding-3-small"), ["one", "two"])


async def test_openai_embed_rate_limit_is_retryable() -> None:
    response = httpx2.Response(429, request=httpx2.Request("POST", "https://api.example"))
    error = openai.RateLimitError("slow down", response=response, body=None)
    provider = OpenAIProvider(NS(embeddings=_FakeEmbeddings(error=error)))  # type: ignore[arg-type]
    with pytest.raises(UpstreamUnavailableError):
        await provider.embed(get_model("text-embedding-3-small"), ["text"])


async def test_anthropic_has_no_embeddings() -> None:
    provider = AnthropicProvider(NS())  # type: ignore[arg-type]
    with pytest.raises(LLMError):
        await provider.embed(get_model("text-embedding-3-small"), ["text"])
