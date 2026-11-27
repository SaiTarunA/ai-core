"""The shared resources of one process (pools, clients), opened at startup and closed at shutdown.

Entrypoints call `open_resources` / `close_resources` in their lifespan. The transport layers
(REST routes, MCP tools, workers) take what they need from `resources()` and pass it to the
feature services they build; features themselves never reach for globals.
"""

from __future__ import annotations

from dataclasses import dataclass

from ai_core.billing.repository import BillingRepository
from ai_core.billing.service import BillingRecorder
from ai_core.config import ApiSettings, LLMSettings
from ai_core.datastores.mysql import MySQL
from ai_core.llm.choices import load_model_choices
from ai_core.llm.gateway import LLMGateway
from ai_core.llm.providers.base import LLMProvider


@dataclass(frozen=True, slots=True)
class Resources:
    mysql: MySQL
    llm: LLMGateway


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
    mysql = MySQL(settings.mysql, retry_count=settings.mysql_failover_retry_count)
    await mysql.check_connections()
    llm = LLMGateway(
        build_llm_providers(settings.llm),
        BillingRecorder(BillingRepository(mysql)),
        settings.llm,
        load_model_choices(),
        require_providers=settings.environment != "local",
    )
    _resources = Resources(mysql=mysql, llm=llm)
    return _resources


async def close_resources() -> None:
    global _resources
    if _resources is not None:
        await _resources.llm.close()
        await _resources.mysql.close()
        _resources = None


def resources() -> Resources:
    if _resources is None:
        raise RuntimeError("Resources are not open: is this running inside the process lifespan?")
    return _resources
