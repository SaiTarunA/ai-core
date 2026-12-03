"""The shared resources of one process (pools, clients), opened at startup and closed at shutdown.

Entrypoints call `open_resources` / `close_resources` in their lifespan. The transport layers
(REST routes, MCP tools, workers) take what they need from `resources()` and pass it to the
feature services they build; features themselves never reach for globals.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from ai_core.billing.repository import BillingRepository
from ai_core.billing.service import BillingRecorder
from ai_core.config import ApiSettings, EmbeddingSettings, LLMSettings
from ai_core.datastores.mysql import MySQL
from ai_core.datastores.opensearch import OpenSearch
from ai_core.embeddings.choices import load_embedding_choices
from ai_core.embeddings.embedder import Embedder
from ai_core.embeddings.providers.base import EmbeddingProvider
from ai_core.llm.choices import load_model_choices
from ai_core.llm.gateway import LLMGateway
from ai_core.llm.providers.base import LLMProvider

# Outbound HTTPS to third-party APIs (Google Drive): per attempt, generous for file downloads.
HTTP_TIMEOUT = httpx.Timeout(60.0, connect=10.0)


@dataclass(frozen=True, slots=True)
class Resources:
    mysql: MySQL
    llm: LLMGateway
    embedder: Embedder
    opensearch: OpenSearch | None  # None only locally, when AI_CORE_OPENSEARCH__... is not set
    http: httpx.AsyncClient  # outbound HTTPS to third-party APIs (Google Drive); never to user URLs


_resources: Resources | None = None


def build_llm_providers(settings: LLMSettings) -> dict[str, LLMProvider]:
    """One client per provider that has an API key configured. Each SDK is imported only when its
    provider is configured: they are large and slow to import."""
    options = {"timeout_seconds": settings.timeout_seconds, "max_retries": settings.max_retries}
    providers: dict[str, LLMProvider] = {}
    if settings.openai_api_key is not None:
        from ai_core.llm.providers.openai_provider import OpenAIProvider

        providers["openai"] = OpenAIProvider.from_settings(
            settings.openai_api_key.get_secret_value(), **options
        )
    if settings.anthropic_api_key is not None:
        from ai_core.llm.providers.anthropic_provider import AnthropicProvider

        providers["anthropic"] = AnthropicProvider.from_settings(
            settings.anthropic_api_key.get_secret_value(), **options
        )
    return providers


def build_embedding_providers(settings: EmbeddingSettings) -> dict[str, EmbeddingProvider]:
    """One client per embedding provider that has an API key configured (its own key, not the
    language models')."""
    options = {"timeout_seconds": settings.timeout_seconds, "max_retries": settings.max_retries}
    providers: dict[str, EmbeddingProvider] = {}
    if settings.openai_api_key is not None:
        from ai_core.embeddings.providers.openai_provider import OpenAIEmbeddings

        providers["openai"] = OpenAIEmbeddings.from_settings(
            settings.openai_api_key.get_secret_value(), **options
        )
    return providers


async def open_resources(settings: ApiSettings) -> Resources:
    global _resources
    if _resources is not None:
        raise RuntimeError("Resources are already open.")
    mysql = MySQL(settings.mysql, retry_count=settings.mysql_failover_retry_count)
    await mysql.check_connections()
    billing = BillingRecorder(BillingRepository(mysql))
    require_a_provider = settings.environment != "local"  # one model key is enough to start
    llm = LLMGateway(
        build_llm_providers(settings.llm),
        billing,
        settings.llm,
        load_model_choices(),
        require_a_provider=require_a_provider,
    )
    # Without its key the embedder still starts: it says so, and embedding calls answer 503.
    embedder = Embedder(build_embedding_providers(settings.embeddings), billing, load_embedding_choices())
    opensearch = None
    if settings.opensearch is not None:
        opensearch = OpenSearch(settings.opensearch)
        await opensearch.check_connection()
    http = httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=False)
    _resources = Resources(mysql=mysql, llm=llm, embedder=embedder, opensearch=opensearch, http=http)
    return _resources


async def close_resources() -> None:
    global _resources
    if _resources is not None:
        await _resources.http.aclose()
        if _resources.opensearch is not None:
            await _resources.opensearch.close()
        await _resources.embedder.close()
        await _resources.llm.close()
        await _resources.mysql.close()
        _resources = None


def resources() -> Resources:
    if _resources is None:
        raise RuntimeError("Resources are not open: is this running inside the process lifespan?")
    return _resources
