"""Shared test doubles for feature tests: no MySQL server, no model provider, no network.

    from tests.fakes import FakeMySQL, FakeLLMProvider, make_ctx, make_gateway

- `make_ctx()`: a RequestContext, as a verified token would produce it.
- `FakeMySQL`: answers queries with rows you choose, records every call with its parameters
  (so tests can assert the site and user were bound from the context, not from the caller).
- `FakeLLMProvider` + `make_gateway()`: a real `LLMGateway` (real operations, billing, logging)
  in front of a provider that answers with text you choose and records each request.
  `ConversationProvider` also keeps conversations (Luna chat).
- `FakeEmbeddingProvider` + `make_embedder()`: a real `Embedder` in front of a provider whose
  vectors are bag-of-words: texts sharing words get similar vectors.
- `FakeOpenSearchClient` + `fake_opensearch()`: the real `datastores.opensearch.OpenSearch` (site
  scoping included) in front of a client that records every request instead of sending it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from opensearchpy.exceptions import NotFoundError, RequestError

from ai_core.config import LLMSettings, OpenSearchSettings
from ai_core.context import RequestContext
from ai_core.datastores.mysql import ExecuteResult
from ai_core.datastores.opensearch import OpenSearch
from ai_core.embeddings.catalog import EmbeddingModel
from ai_core.embeddings.choices import EmbeddingChoice, EmbeddingChoices
from ai_core.embeddings.embedder import Embedder
from ai_core.embeddings.types import EmbeddingResult, Purpose
from ai_core.errors import UpstreamUnavailableError
from ai_core.llm.catalog import ModelSpec
from ai_core.llm.choices import Defaults, ModelChoices, OperationChoice
from ai_core.llm.gateway import LLMGateway
from ai_core.llm.providers.base import ProviderRequest, UsageSink
from ai_core.llm.types import (
    LLMResponse,
    Message,
    StreamCompleted,
    StreamEvent,
    TextDelta,
    Usage,
)


def word_vector(text: str, dimensions: int) -> list[float]:
    """A unit vector from the words of `text`: texts sharing words point the same way."""
    vector = [0.0] * dimensions
    vector[0] = 0.01  # never the zero vector (its cosine is undefined)
    for word in re.findall(r"\w+", text.lower()):
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % dimensions] += 1.0
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector]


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
    """Answers every call with `text`, streamed word by word. Records each request in `requests`.
    With `supports_files`, keeps uploads in `files` (id -> name, type, bytes, expiry) until deleted;
    `deleted` lists the ids deleted. `fail_generate_with` / `fail_delete` make those calls fail."""

    def __init__(
        self,
        name: str = "openai",
        text: str = "Done.",
        usage: Usage | None = None,
        *,
        supports_files: bool = False,
    ) -> None:
        self.name = name
        self.text = text
        self.usage = usage or Usage(input_tokens=1000, output_tokens=100)
        self.requests: list[ProviderRequest] = []
        self.supports_files = supports_files
        self.files: dict[str, dict[str, Any]] = {}  # uploads not deleted yet
        self.uploaded: list[dict[str, Any]] = []  # every upload, in order
        self.uploads = 0
        self.deleted: list[str] = []
        self.fail_generate_with: Exception | None = None  # raised by generate while a file is attached
        self.fail_upload_with: Exception | None = None
        self.fail_delete = False

    def _response(self, request: ProviderRequest) -> LLMResponse:
        message = Message("assistant", self.text)
        return LLMResponse(self.text, (), self.usage, "end", request.model.key, self.name, message)

    async def generate(self, request: ProviderRequest) -> LLMResponse:
        self.requests.append(request)
        attached = [file.file_id for message in request.messages for file in message.files]
        if any(file_id not in self.files for file_id in attached):
            raise AssertionError("a call referenced a file that is not uploaded")
        if attached and self.fail_generate_with is not None:
            raise self.fail_generate_with
        return self._response(request)

    async def stream(self, request: ProviderRequest, usage_sink: UsageSink) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        for word in self.text.split(" "):
            yield TextDelta(word + " ")
        usage_sink(self.usage)
        yield StreamCompleted(self._response(request))

    async def count_tokens(self, model: ModelSpec, text: str) -> int:
        return len(text.split())  # one token per word

    async def upload_file(
        self, path: Path, *, filename: str, media_type: str, expires_in_seconds: int
    ) -> str:
        assert self.supports_files
        if self.fail_upload_with is not None:
            raise self.fail_upload_with
        self.uploads += 1
        file_id = f"file_{self.uploads}"
        self.files[file_id] = {
            "filename": filename,
            "media_type": media_type,
            "data": path.read_bytes(),
            "expires_in_seconds": expires_in_seconds,
        }
        self.uploaded.append(self.files[file_id])
        return file_id

    async def delete_file(self, file_id: str) -> None:
        if self.fail_delete:
            raise UpstreamUnavailableError()
        self.files.pop(file_id, None)
        self.deleted.append(file_id)

    async def close(self) -> None:
        pass


class ConversationProvider(FakeLLMProvider):
    """Also keeps conversations, as OpenAI's Conversations API does: `conversations` (id -> owner
    metadata) and `items` (turns added without a model call, in order)."""

    def __init__(self, text: str = "Done.") -> None:
        super().__init__(text=text)
        self.conversations: dict[str, dict[str, str]] = {}
        self.items: list[Message] = []

    async def create_conversation(self, metadata: dict[str, str]) -> str:
        conversation_id = f"conv_{len(self.conversations) + 1}"
        self.conversations[conversation_id] = dict(metadata)
        return conversation_id

    async def conversation_metadata(self, conversation_id: str) -> dict[str, str] | None:
        return self.conversations.get(conversation_id)

    async def add_conversation_items(self, conversation_id: str, messages: Sequence[Message]) -> None:
        self.items.extend(messages)


class FakeEmbeddingProvider:
    """Bag-of-words vectors of the model's size, one token per word. Records each call's texts in
    `embedded` and its purpose in `purposes`."""

    def __init__(self, name: str = "openai") -> None:
        self.name = name
        self.embedded: list[list[str]] = []
        self.purposes: list[Purpose] = []

    async def embed(self, model: EmbeddingModel, texts: Sequence[str], purpose: Purpose) -> EmbeddingResult:
        self.embedded.append(list(texts))
        self.purposes.append(purpose)
        vectors = [word_vector(text, model.dimensions) for text in texts]
        return EmbeddingResult(vectors, sum(len(t.split()) for t in texts))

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

    async def record_embedding(
        self, ctx: RequestContext, *, operation: str, model: EmbeddingModel, input_tokens: int
    ) -> None:
        usage = Usage(input_tokens=input_tokens)
        self.records.append(
            {"ctx": ctx, "operation": operation, "model": model.key, "usage": usage, "complete": True}
        )


def make_gateway(
    *operations: str,
    provider: FakeLLMProvider | None = None,
    model: str = "gpt-6-luna",
    max_output_tokens: int = 1000,
    billing: RecordingBilling | None = None,
) -> tuple[LLMGateway, FakeLLMProvider, RecordingBilling]:
    """A real LLMGateway whose operations.toml holds `[defaults]` plus an empty entry for each
    named operation. The provider answers for every model."""
    provider = provider or FakeLLMProvider()
    billing = billing or RecordingBilling()
    entries = {name: OperationChoice() for name in operations}
    choices = ModelChoices(
        defaults=Defaults(model=model, max_output_tokens=max_output_tokens), operations=entries
    )
    providers = {"openai": provider, "anthropic": provider}
    return LLMGateway(providers, billing, LLMSettings(), choices), provider, billing


def make_embedder(
    *operations: str,
    model: str = "text-embedding-3-small",
    billing: RecordingBilling | None = None,
) -> tuple[Embedder, FakeEmbeddingProvider, RecordingBilling]:
    """A real Embedder whose operations.toml has an entry using `model` for each named operation.
    Pass the gateway's `billing` to see both kinds of calls in one list."""
    provider = FakeEmbeddingProvider()
    billing = billing or RecordingBilling()
    choices = EmbeddingChoices(operations={name: EmbeddingChoice(model=model) for name in operations})
    return Embedder({"openai": provider}, billing, choices), provider, billing


class _FakeIndices:
    def __init__(self) -> None:
        self.refreshed: list[str] = []
        self.existing: dict[str, Any] = {}
        self.created: list[tuple[str, Any]] = []
        self.settings: list[tuple[str, Any]] = []
        self.merges: list[tuple[str, dict[str, Any]]] = []
        self.deleted = 0  # deleted documents the index reports (stats)

    async def refresh(self, index: str) -> None:
        self.refreshed.append(index)

    async def get(self, index: str) -> dict[str, Any]:
        if index not in self.existing:
            raise NotFoundError(404, "index_not_found_exception", {})
        return {index: self.existing[index]}

    async def create(self, index: str, body: Any) -> None:
        if index in self.existing:
            raise RequestError(400, "resource_already_exists_exception", {})
        self.created.append((index, body))

    async def put_settings(self, index: str, body: Any) -> None:
        self.settings.append((index, body))

    async def forcemerge(self, index: str, **params: Any) -> None:
        self.merges.append((index, params))

    async def stats(self, index: str, metric: str) -> dict[str, Any]:
        assert metric == "docs"
        return {"_all": {"primaries": {"docs": {"count": 10, "deleted": self.deleted}}}}


class _FakePipelines:
    def __init__(self) -> None:
        self.put_calls: list[tuple[str, Any]] = []

    async def put(self, id: str, body: Any) -> None:
        self.put_calls.append((id, body))


class FakeOpenSearchClient:
    """Stands in for `opensearchpy.AsyncOpenSearch`: records bulk writes, searches and deletes;
    every search answers with `hits` (raw OpenSearch hits, ids with their site prefix)."""

    def __init__(self, hits: list[dict[str, Any]] | None = None) -> None:
        self.indices = _FakeIndices()
        self.search_pipeline = _FakePipelines()
        self.hits = hits or []
        self.bulks: list[list[dict[str, Any]]] = []
        self.bulk_responses: list[dict[str, Any]] = []
        self.searches: list[dict[str, Any]] = []
        self.deletes: list[dict[str, Any]] = []
        self.error: Exception | None = None

    async def bulk(self, body: str) -> dict[str, Any]:
        self.bulks.append([json.loads(line) for line in body.splitlines()])  # NDJSON, one line each
        return self.bulk_responses.pop(0) if self.bulk_responses else {"errors": False, "items": []}

    async def search(self, index: str, body: dict[str, Any], params: dict[str, str]) -> dict[str, Any]:
        if self.error:
            raise self.error
        self.searches.append({"index": index, "body": body, "params": params})
        return {"hits": {"hits": self.hits}}

    async def delete_by_query(
        self, index: str, body: dict[str, Any], params: dict[str, str]
    ) -> dict[str, Any]:
        self.deletes.append({"index": index, "body": body, "params": params})
        return {"deleted": 3}

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        pass


def fake_opensearch(client: FakeOpenSearchClient | None = None) -> OpenSearch:
    settings = OpenSearchSettings(hosts=["http://localhost:9200"], number_of_replicas=0)
    return OpenSearch(settings, client=client or FakeOpenSearchClient())  # type: ignore[arg-type]
