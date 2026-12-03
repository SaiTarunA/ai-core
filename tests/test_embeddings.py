"""Embeddings (embeddings/): one vector per text, every call billed, models chosen only in
embeddings/operations.toml, and nothing shared with the language models (llm/)."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import httpx2
import openai
import pytest

from ai_core.billing.repository import BillingRepository
from ai_core.billing.service import BillingRecorder, embedding_cost
from ai_core.config import ApiSettings, EmbeddingSettings, LLMSettings
from ai_core.container import build_embedding_providers
from ai_core.embeddings.catalog import EMBEDDING_MODELS, get_embedding_model
from ai_core.embeddings.choices import EmbeddingChoice, EmbeddingChoices, load_embedding_choices
from ai_core.embeddings.embedder import Embedder, EmbeddingOperation
from ai_core.embeddings.providers.openai_provider import OpenAIEmbeddings
from ai_core.errors import LLMError, UpstreamUnavailableError
from ai_core.llm.catalog import MODELS
from ai_core.llm.choices import Defaults, ModelChoices
from ai_core.llm.gateway import LLMGateway
from tests.fakes import FakeEmbeddingProvider, FakeMySQL, RecordingBilling, make_ctx, make_embedder

CTX = make_ctx()
DOC = EmbeddingOperation("doc_embed")


async def test_embed_returns_one_vector_per_text_in_order_and_bills_the_call() -> None:
    embedder, provider, billing = make_embedder(DOC.name)

    vectors = await embedder.embed(CTX, DOC, ["annual leave", "sick pay"], purpose="document")

    assert len(vectors) == 2 and len(vectors[0]) == 1536  # text-embedding-3-small's size
    assert provider.embedded == [["annual leave", "sick pay"]] and provider.purposes == ["document"]
    [record] = billing.records
    assert record["operation"] == "doc_embed" and record["model"] == "text-embedding-3-small"
    assert record["ctx"] is CTX and record["usage"].input_tokens == 4


async def test_the_purpose_reaches_the_provider() -> None:
    embedder, provider, _ = make_embedder(DOC.name)
    await embedder.embed(CTX, DOC, ["how many leave days?"], purpose="query")
    assert provider.purposes == ["query"]


async def test_embedding_nothing_calls_nothing() -> None:
    embedder, provider, billing = make_embedder(DOC.name)
    assert await embedder.embed(CTX, DOC, [], purpose="document") == []
    assert provider.embedded == [] and billing.records == []


async def test_more_texts_than_the_model_takes_in_one_call_is_a_programming_error() -> None:
    embedder, provider, _ = make_embedder(DOC.name)
    limit = get_embedding_model("text-embedding-3-small").max_texts
    with pytest.raises(ValueError):
        await embedder.embed(CTX, DOC, ["x"] * (limit + 1), purpose="document")
    assert provider.embedded == []


async def test_an_operation_without_an_entry_fails_and_calls_nothing() -> None:
    embedder, provider, billing = make_embedder()  # no entries
    with pytest.raises(LLMError):
        await embedder.embed(CTX, EmbeddingOperation("not_configured"), ["x"], purpose="query")
    assert provider.embedded == [] and billing.records == []


async def test_a_failed_billing_insert_never_fails_the_call() -> None:
    class Broken(RecordingBilling):
        async def record_embedding(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("database down")

    choices = EmbeddingChoices(operations={DOC.name: EmbeddingChoice(model="text-embedding-3-small")})
    embedder = Embedder({"openai": FakeEmbeddingProvider()}, Broken(), choices)
    assert len(await embedder.embed(CTX, DOC, ["text"], purpose="document")) == 1


def test_model_tells_the_index_which_model_and_size_to_expect() -> None:
    embedder, _, _ = make_embedder(DOC.name, model="text-embedding-3-large")
    model = embedder.model(DOC)
    assert (model.key, model.dimensions) == ("text-embedding-3-large", 3072)


# --- Startup checks -----------------------------------------------------------------------------


def test_startup_requires_an_entry_for_every_declared_operation() -> None:
    EmbeddingOperation("declared_somewhere")
    with pytest.raises(ValueError, match="declared_somewhere"):
        Embedder({}, RecordingBilling(), EmbeddingChoices())


def test_startup_rejects_an_unknown_model_or_a_generating_one(tmp_path: Path) -> None:
    for model in ("no-such-model", "gpt-6-luna"):
        choices = EmbeddingChoices(operations={DOC.name: EmbeddingChoice(model=model)})
        with pytest.raises(ValueError, match="Unknown embedding model"):
            Embedder({"openai": FakeEmbeddingProvider()}, RecordingBilling(), choices)


async def test_without_its_key_the_embedder_starts_says_so_and_calls_answer_503(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One model key is enough to start (2026-12-02): a missing embeddings key is logged, naming the
    setting, and embedding calls answer 503 upstream_unavailable."""
    choices = EmbeddingChoices(operations={DOC.name: EmbeddingChoice(model="text-embedding-3-small")})

    embedder = Embedder({}, RecordingBilling(), choices)

    [warning] = [r for r in caplog.records if "embedding provider not configured" in r.getMessage()]
    assert warning.fields["key"] == "AI_CORE_EMBEDDINGS__OPENAI_API_KEY"  # type: ignore[attr-defined]
    with pytest.raises(UpstreamUnavailableError):
        await embedder.embed(CTX, DOC, ["hello"], purpose="document")


def test_the_committed_operations_file_loads_and_names_known_models() -> None:
    choices = load_embedding_choices()
    assert choices.operations["document_embedding"].model == "text-embedding-3-small"
    assert all(entry.model in EMBEDDING_MODELS for entry in choices.operations.values())


def test_the_embedding_key_is_its_own_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_CORE_EMBEDDINGS__OPENAI_API_KEY", "sk-embeddings")
    settings = ApiSettings(_env_file=None)  # type: ignore[call-arg]
    assert settings.embeddings.openai_api_key is not None
    assert settings.embeddings.openai_api_key.get_secret_value() == "sk-embeddings"
    assert settings.llm.openai_api_key is None  # the language models' key is not set by it
    assert set(build_embedding_providers(settings.embeddings)) == {"openai"}
    assert build_embedding_providers(EmbeddingSettings()) == {}  # no key: no client


# --- Kept apart from the language models -----------------------------------------------------


def test_llm_and_embedding_catalogs_do_not_overlap() -> None:
    assert not set(MODELS) & set(EMBEDDING_MODELS)


def test_force_model_cannot_name_an_embedding_model() -> None:
    choices = ModelChoices(defaults=Defaults(model="gpt-6-sol", max_output_tokens=100))
    with pytest.raises(ValueError, match="Unknown model"):
        LLMGateway({}, RecordingBilling(), LLMSettings(force_model="text-embedding-3-small"), choices)


# --- Billing ------------------------------------------------------------------------------------


def test_embeddings_are_priced_on_input_tokens_only() -> None:
    model = get_embedding_model("text-embedding-3-small")
    breakdown = embedding_cost(model, 1_000_000)
    assert breakdown["bill_amount"] == Decimal("0.020000")
    assert breakdown["output_tokens"] == 0 and breakdown["max_output_tokens"] == 0
    assert breakdown["web_search_price"] == 0
    assert len(model.billing_name) <= 20  # ai_billing_info.modelname


async def test_the_billing_row_names_the_embedding_model_and_operation() -> None:
    mysql = FakeMySQL()
    recorder = BillingRecorder(BillingRepository(mysql))  # type: ignore[arg-type]
    model = get_embedding_model("text-embedding-3-small")

    await recorder.record_embedding(CTX, operation="doc_embed", model=model, input_tokens=500)

    [(_, _, params)] = mysql.calls
    assert (params["model_id"], params["model_name"], params["model_provider"]) == (
        "140",
        "text-embed-3-small",
        "OpenAI",
    )
    assert params["operation"] == "doc_embed" and params["site_id"] == CTX.site_id
    extra = json.loads(params["extra_data"])
    assert extra["input_tokens"] == 500 and extra["complete"] is True


# --- OpenAI adapter -----------------------------------------------------------------------------


class _FakeEmbeddingsAPI:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response, self.error, self.calls = response, error, []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


async def test_openai_keeps_input_order_and_reports_tokens() -> None:
    response = NS(
        data=[NS(index=1, embedding=[0.0, 1.0]), NS(index=0, embedding=[1.0, 0.0])],
        usage=NS(prompt_tokens=7),
    )
    api = _FakeEmbeddingsAPI(response)
    provider = OpenAIEmbeddings(NS(embeddings=api))  # type: ignore[arg-type]

    result = await provider.embed(get_embedding_model("text-embedding-3-small"), ["first", "second"], "query")

    assert result.vectors == [[1.0, 0.0], [0.0, 1.0]] and result.input_tokens == 7
    # The purpose changes nothing for OpenAI's models.
    assert api.calls == [{"model": "text-embedding-3-small", "input": ["first", "second"]}]


async def test_openai_rejects_a_short_answer() -> None:
    response = NS(data=[NS(index=0, embedding=[1.0])], usage=NS(prompt_tokens=1))
    provider = OpenAIEmbeddings(NS(embeddings=_FakeEmbeddingsAPI(response)))  # type: ignore[arg-type]
    with pytest.raises(LLMError):
        await provider.embed(get_embedding_model("text-embedding-3-small"), ["one", "two"], "document")


async def test_openai_rate_limit_is_retryable() -> None:
    response = httpx2.Response(429, request=httpx2.Request("POST", "https://api.example"))
    error = openai.RateLimitError("slow down", response=response, body=None)
    provider = OpenAIEmbeddings(NS(embeddings=_FakeEmbeddingsAPI(error=error)))  # type: ignore[arg-type]
    with pytest.raises(UpstreamUnavailableError):
        await provider.embed(get_embedding_model("text-embedding-3-small"), ["text"], "document")
