"""The shared resources of one process (pools, clients), opened at startup and closed at shutdown.

Entrypoints call `open_resources` / `close_resources` in their lifespan. The transport layers
(REST routes, MCP tools, workers) take what they need from `resources()` and pass it to the
feature services they build; features themselves never reach for globals.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from ai_core.billing.repository import BillingRepository
from ai_core.billing.service import BillingRecorder
from ai_core.config import ApiSettings, LLMSettings
from ai_core.datastores.mysql import MySQL
from ai_core.datastores.opensearch import OpenSearch
from ai_core.llm.choices import load_model_choices
from ai_core.llm.gateway import LLMGateway
from ai_core.llm.providers.base import LLMProvider

log = logging.getLogger("ai_core.container")

# Outbound HTTPS to third-party APIs (Google Drive): per attempt, generous for file downloads.
HTTP_TIMEOUT = httpx.Timeout(60.0, connect=10.0)


@dataclass(frozen=True, slots=True)
class Resources:
    mysql: MySQL
    llm: LLMGateway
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


async def open_resources(settings: ApiSettings) -> Resources:
    global _resources
    if _resources is not None:
        raise RuntimeError("Resources are already open.")
    if settings.dev_no_db:
        # Local testing (devmode.py): no database. MySQL has no databases, so any query that is not
        # routed to the in-memory stores fails loudly; billing rows are logged.
        from ai_core.devmode import LoggedBillingRepository

        log.warning("DEV no-db mode: MySQL and OpenSearch replaced by in-memory stores, nothing saved")
        mysql = MySQL({})
        billing = BillingRecorder(LoggedBillingRepository())  # type: ignore[arg-type]
    else:
        mysql = MySQL(settings.mysql, retry_count=settings.mysql_failover_retry_count)
        await mysql.check_connections()
        billing = BillingRecorder(BillingRepository(mysql))
    llm = LLMGateway(
        build_llm_providers(settings.llm),
        billing,
        settings.llm,
        load_model_choices(),
        require_providers=settings.environment != "local",
    )
    opensearch = None
    if settings.opensearch is not None and not settings.dev_no_db:
        opensearch = OpenSearch(settings.opensearch)
        await opensearch.check_connection()
    http = httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=False)
    _resources = Resources(mysql=mysql, llm=llm, opensearch=opensearch, http=http)
    return _resources


async def close_resources() -> None:
    global _resources
    if _resources is not None:
        await _resources.http.aclose()
        if _resources.opensearch is not None:
            await _resources.opensearch.close()
        await _resources.llm.close()
        await _resources.mysql.close()
        _resources = None


def resources() -> Resources:
    if _resources is None:
        raise RuntimeError("Resources are not open: is this running inside the process lifespan?")
    return _resources
