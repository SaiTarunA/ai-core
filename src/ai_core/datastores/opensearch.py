"""OpenSearch: one async client per process. The connection only, like `mysql.py` for MySQL.

Features never use this module directly: they subclass `datastores.tenant_index.TenantIndex`,
which adds the caller's site to every document, id and query (ARCHITECTURE §10). This module
gives that layer its unscoped building blocks (`raw_search`, `raw_bulk`, `raw_delete_by_query`;
for `tenant_index.py` only, as `MySQL.fetch_all` is for `TenantRepository`) and handles what is
the same for every index: the client, error translation, bulk retries, index administration,
and the cluster-level index settings (replicas, from config).

It knows nothing about any index's fields. Query text, vectors, documents and results are never
logged: they are user content.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Mapping
from typing import Any

from opensearchpy import AsyncOpenSearch
from opensearchpy.exceptions import (
    ConnectionError as OpenSearchConnectionError,
)
from opensearchpy.exceptions import (
    NotFoundError,
    OpenSearchException,
    RequestError,
    TransportError,
)

from ai_core.config import OpenSearchSettings
from ai_core.errors import DatastoreError, UpstreamUnavailableError

log = logging.getLogger("ai_core.datastores.opensearch")

BULK_BATCH = 500  # documents per bulk request
# How long an expunge (force merge) request waits; past it the merge goes on in the cluster.
EXPUNGE_TIMEOUT_SECONDS = 900
_BULK_ATTEMPTS = 3  # per batch, while the cluster rejects it as too busy (429)


def create_client(settings: OpenSearchSettings) -> AsyncOpenSearch:
    auth = None
    if settings.username and settings.password is not None:
        auth = (settings.username, settings.password.get_secret_value())
    return AsyncOpenSearch(
        hosts=settings.hosts,
        http_auth=auth,
        verify_certs=settings.verify_certs,
        ca_certs=settings.ca_certs,
        timeout=settings.timeout_seconds,
        max_retries=settings.max_retries,
        retry_on_timeout=True,
        # No request compression: gzipping bulks of vectors costs more event-loop CPU than it saves
        # on a private network.
        http_compress=False,
    )


class OpenSearch:
    def __init__(self, settings: OpenSearchSettings, client: AsyncOpenSearch | None = None) -> None:
        self._client = client if client is not None else create_client(settings)
        self._number_of_replicas = settings.number_of_replicas

    async def check_connection(self) -> None:
        """At startup: log whether the cluster answers. A cluster that is down at startup is
        still used once it comes back."""
        if await self.ping():
            log.info("opensearch reachable")
        else:
            log.warning("opensearch unreachable")

    async def ping(self) -> bool:
        try:
            return bool(await self._client.ping())
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.close()

    # -- index administration: startup only, no tenant data ---------------------------------

    async def index_definition(self, index: str) -> dict[str, Any] | None:
        """The index's mappings and settings, or None when it does not exist."""
        async with _translated("get index", index):
            try:
                response = await self._client.indices.get(index=index)
            except NotFoundError:
                return None
        return dict(next(iter(response.values())))

    async def create_index(self, index: str, body: Mapping[str, Any]) -> bool:
        """Create the index; False when it already exists (another process created it first).
        The number of replicas is a cluster setting, from config: the body must not set it."""
        settings = dict(body.get("settings", {}))
        index_settings = dict(settings.get("index", {}))
        if "number_of_replicas" in index_settings:
            raise ValueError("number_of_replicas comes from AI_CORE_OPENSEARCH__NUMBER_OF_REPLICAS")
        index_settings["number_of_replicas"] = self._number_of_replicas
        full_body = {**body, "settings": {**settings, "index": index_settings}}
        async with _translated("create index", index):
            try:
                await self._client.indices.create(index=index, body=full_body)
            except RequestError as exc:
                if exc.error == "resource_already_exists_exception":
                    return False
                raise
        log.info("opensearch index created", extra={"fields": {"index": index}})
        return True

    async def put_search_pipeline(self, name: str, body: Mapping[str, Any]) -> None:
        async with _translated("put search pipeline", name):
            await self._client.search_pipeline.put(id=name, body=dict(body))

    async def refresh(self, index: str) -> None:
        """Make everything written so far searchable (~0.1 s; otherwise within a second)."""
        async with _translated("refresh", index):
            await self._client.indices.refresh(index=index)

    async def put_index_settings(self, index: str, settings: Mapping[str, Any]) -> None:
        """Change dynamic settings of an existing index."""
        async with _translated("put index settings", index):
            await self._client.indices.put_settings(index=index, body=dict(settings))

    async def expunge_deletes(self, index: str) -> None:
        """Rewrite the index's segments that hold deleted documents, so those documents leave the
        disk and memory (a delete only marks them). Heavy I/O: run it after deletions, not per
        request. On a timeout the merge goes on in the cluster."""
        started = time.perf_counter()
        async with _translated("expunge deletes", index):
            await self._client.indices.forcemerge(
                index=index, only_expunge_deletes=True, request_timeout=EXPUNGE_TIMEOUT_SECONDS
            )
        fields = {"index": index, "duration_ms": _ms(started)}
        log.info("opensearch deletes expunged", extra={"fields": fields})

    async def deleted_documents(self, index: str) -> int:
        """Deleted documents still in the index's segments (primaries): what a purge has left."""
        await self.refresh(index)
        async with _translated("index stats", index):
            response = await self._client.indices.stats(index=index, metric="docs")
        return int(response["_all"]["primaries"]["docs"]["deleted"])

    # -- unscoped building blocks: for datastores.tenant_index only -------------------------

    async def raw_search(
        self, index: str, body: dict[str, Any], params: dict[str, str]
    ) -> list[dict[str, Any]]:
        """One search request as given; the raw hits."""
        started = time.perf_counter()
        async with _translated("search", index):
            response = await self._client.search(index=index, body=body, params=params)
        hits: list[dict[str, Any]] = response["hits"]["hits"]
        log.info(
            "opensearch search",
            extra={"fields": {"index": index, "hits": len(hits), "duration_ms": _ms(started)}},
        )
        return hits

    async def raw_bulk(self, index: str, lines: list[dict[str, Any]]) -> None:
        """One bulk request (action and document lines), retried while the cluster is busy."""
        # The body is built in a thread: 100 vectors are ~80 ms of JSON, which would hold up every
        # other request this process serves.
        body = await asyncio.to_thread(_ndjson, lines)
        for attempt in range(1, _BULK_ATTEMPTS + 1):
            async with _translated("bulk", index):
                response = await self._client.bulk(body=body)
            if not response.get("errors"):
                return
            failed = [item["index"] for item in response["items"] if item["index"].get("error")]
            if attempt < _BULK_ATTEMPTS and all(item.get("status") == 429 for item in failed):
                await asyncio.sleep(attempt)  # the cluster is busy: retry the batch
                continue
            first = failed[0] if failed else {}
            log.error(
                "opensearch bulk failed",
                extra={
                    "fields": {
                        "index": index,
                        "failed": len(failed),
                        "status": first.get("status"),
                        "error_type": (first.get("error") or {}).get("type"),
                    }
                },
            )
            if first.get("status") == 429:
                raise UpstreamUnavailableError()
            raise DatastoreError("A search index operation failed.")

    async def raw_delete_by_query(self, index: str, query: dict[str, Any], params: dict[str, str]) -> int:
        """Delete the documents matching `query`; how many were deleted."""
        async with _translated("delete", index):
            response = await self._client.delete_by_query(index=index, body={"query": query}, params=params)
        return int(response.get("deleted", 0))


def _ndjson(lines: list[dict[str, Any]]) -> str:
    """A bulk request body: one JSON document per line."""
    return "".join(json.dumps(line, separators=(",", ":"), ensure_ascii=False) + "\n" for line in lines)


class _translated:
    """Turns OpenSearch failures into ai-core errors, logging the status but never the request."""

    def __init__(self, operation: str, target: str) -> None:
        self._operation, self._target = operation, target

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any
    ) -> bool:
        if exc is None or not isinstance(exc, OpenSearchException):
            return False
        status = exc.status_code if isinstance(exc, TransportError) else None
        fields = {"operation": self._operation, "target": self._target, "status": status}
        fields["error_type"] = type(exc).__name__
        log.error("opensearch request failed", extra={"fields": fields})
        if isinstance(exc, OpenSearchConnectionError) or status in (429, 502, 503, 504):
            raise UpstreamUnavailableError() from None
        raise DatastoreError("A search index operation failed.") from None


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
