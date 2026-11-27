"""Shared test doubles for feature tests: no MySQL server, no model provider, no network.

    from tests.fakes import FakeMySQL, FakeLLMProvider, make_ctx, make_gateway

- `make_ctx()`: a RequestContext, as a verified token would produce it.
- `FakeMySQL`: answers queries with rows you choose, records every call with its parameters
  (so tests can assert the site and user were bound from the context, not from the caller).
- `FakeLLMProvider` + `make_gateway()`: a real `LLMGateway` (real operations, billing, logging)
  in front of a provider that answers with text you choose and records each request.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from typing import Any

from ai_core.config import LLMSettings
from ai_core.context import RequestContext
from ai_core.datastores.mysql import ExecuteResult
from ai_core.llm.catalog import ModelSpec
from ai_core.llm.choices import Defaults, ModelChoices, OperationChoice
from ai_core.llm.gateway import LLMGateway
from ai_core.llm.providers.base import ProviderRequest, UsageSink
from ai_core.llm.types import LLMResponse, Message, StreamCompleted, StreamEvent, TextDelta, Usage


def make_ctx(
    site_id: str = "1",
    archive_id: str = "1001",
    agent_id: str = "alice",
    site_name: str = "Acme",
    client: str = "streams-node",
) -> RequestContext:
    return RequestContext(
        site_id=site_id, archive_id=archive_id, agent_id=agent_id, site_name=site_name, client=client
    )


Rows = list[dict[str, Any]]


class FakeMySQL:
    """Stands in for `datastores.mysql.MySQL`. `rows` decides what each read returns: a fixed list,
    or a function of (sql, params). Every call is kept in `calls` as (database, sql, params)."""

    def __init__(self, rows: Rows | Callable[[str, Mapping[str, Any]], Rows] | None = None) -> None:
        self._rows = rows if rows is not None else []
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    async def fetch_all(
        self, database: str, sql: str, params: Mapping[str, Any] | None = None, *, from_primary: bool = False
    ) -> Rows:
        self.calls.append((database, sql, dict(params or {})))
        return self._rows(sql, params or {}) if callable(self._rows) else list(self._rows)

    async def execute(
        self, database: str, sql: str, params: Mapping[str, Any] | None = None
    ) -> ExecuteResult:
        self.calls.append((database, sql, dict(params or {})))
        return ExecuteResult(rowcount=1, last_insert_id=1)


class FakeLLMProvider:
    """Answers every call with `text`, streamed word by word. Records each request in `requests`."""

    def __init__(self, name: str = "openai", text: str = "Done.", usage: Usage | None = None) -> None:
        self.name = name
        self.text = text
        self.usage = usage or Usage(input_tokens=1000, output_tokens=100)
        self.requests: list[ProviderRequest] = []

    def _response(self, request: ProviderRequest) -> LLMResponse:
        message = Message("assistant", self.text)
        return LLMResponse(self.text, (), self.usage, "end", request.model.key, self.name, message)

    async def generate(self, request: ProviderRequest) -> LLMResponse:
        self.requests.append(request)
        return self._response(request)

    async def stream(self, request: ProviderRequest, usage_sink: UsageSink) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        for word in self.text.split(" "):
            yield TextDelta(word + " ")
        usage_sink(self.usage)
        yield StreamCompleted(self._response(request))

    async def count_tokens(self, model: ModelSpec, text: str) -> int:
        return len(text.split())  # one token per word

    async def close(self) -> None:
        pass


class RecordingBilling:
    """Stands in for billing: keeps every usage record instead of writing ai_billing_info."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    async def record(
        self, ctx: RequestContext, *, operation: str, model: ModelSpec, usage: Usage, complete: bool
    ) -> None:
        self.records.append(
            {"ctx": ctx, "operation": operation, "model": model.key, "usage": usage, "complete": complete}
        )


def make_gateway(
    *operations: str,
    provider: FakeLLMProvider | None = None,
    model: str = "gpt-6-sol",
    max_output_tokens: int = 1000,
) -> tuple[LLMGateway, FakeLLMProvider, RecordingBilling]:
    """A real LLMGateway whose operations.toml holds `[defaults]` plus an empty entry for each
    named operation. The provider answers for every model."""
    provider = provider or FakeLLMProvider()
    billing = RecordingBilling()
    choices = ModelChoices(
        defaults=Defaults(model=model, max_output_tokens=max_output_tokens),
        operations={name: OperationChoice() for name in operations},
    )
    providers = {"openai": provider, "anthropic": provider}
    return LLMGateway(providers, billing, LLMSettings(), choices), provider, billing
