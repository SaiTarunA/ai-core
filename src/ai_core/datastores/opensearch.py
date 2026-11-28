"""OpenSearch: one async client per process, and the only way feature code reaches an index.

ARCHITECTURE §10: indexes are shared by every site and routed by site (a site's documents sit on
one shard), and every query carries the caller's site filter, added here, never by a feature.
Features describe what they want (equality filters on their own fields, a hybrid text + vector
query, documents to write) and never send a query body, so they cannot forget or widen the site
filter. Document ids get the site as a prefix the same way, so one site can never overwrite or
delete another's documents, even when both index the same file.

This module knows nothing about any index's fields (features define their mappings) except
`site_id`, which it writes into every document. Query text, vectors, documents and results are
never logged: they are user content.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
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
from ai_core.context import RequestContext
from ai_core.errors import DatastoreError, UpstreamUnavailableError

log = logging.getLogger("ai_core.datastores.opensearch")

SITE_FIELD = "site_id"  # written into every document, filtered on by every query
BULK_BATCH = 500  # documents per bulk request
_BULK_ATTEMPTS = 3  # per batch, while the cluster rejects it as too busy (429)

Value = str | int | bool | list[str] | list[int]  # a list matches any of its items


@dataclass(frozen=True, slots=True)
class Hit:
    id: str  # the feature's own id, without the site prefix
    score: float | None
    source: dict[str, Any]


@dataclass(frozen=True, slots=True)
class HybridQuery:
    """Keyword (BM25 on `text_field`) and vector (kNN on `vector_field`) results of one query,
    combined by the search pipeline `pipeline` (score normalisation and weights)."""

    text_field: str
    text: str
    vector_field: str
    vector: Sequence[float]
    k: int  # nearest neighbours the vector part returns
    pipeline: str
    knn_options: Mapping[str, Any] | None = None  # e.g. {"method_parameters": {"ef_search": 100}}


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
        self.number_of_replicas = settings.number_of_replicas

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
        """Create the index; False when it already exists (another process created it first)."""
        async with _translated("create index", index):
            try:
                await self._client.indices.create(index=index, body=dict(body))
            except RequestError as exc:
                if exc.error == "resource_already_exists_exception":
                    return False
                raise
        log.info("opensearch index created", extra={"fields": {"index": index}})
        return True

    async def put_search_pipeline(self, name: str, body: Mapping[str, Any]) -> None:
        async with _translated("put search pipeline", name):
            await self._client.search_pipeline.put(id=name, body=dict(body))

    # -- tenant-scoped reads and writes -----------------------------------------------------

    async def write(
        self,
        ctx: RequestContext,
        index: str,
        documents: Sequence[tuple[str, Mapping[str, Any]]],
        *,
        refresh: bool = True,
    ) -> None:
        """Index `(id, document)` pairs for the caller's site (replacing documents with the same
        id). With `refresh`, they are searchable when this returns; a caller writing many batches
        refreshes once at the end instead (`refresh`)."""
        site = ctx.site_id
        started = time.perf_counter()
        for start in range(0, len(documents), BULK_BATCH):
            lines: list[dict[str, Any]] = []
            for local_id, document in documents[start : start + BULK_BATCH]:
                lines.append({"index": {"_index": index, "_id": _scoped_id(site, local_id), "routing": site}})
                lines.append({**document, SITE_FIELD: site})
            await self._bulk(index, lines)
        if refresh:
            await self.refresh(index)
        log.info(
            "opensearch write",
            extra={"fields": {"index": index, "documents": len(documents), "duration_ms": _ms(started)}},
        )

    async def refresh(self, index: str) -> None:
        """Make everything written so far searchable (~0.1 s; otherwise within a second)."""
        async with _translated("refresh", index):
            await self._client.indices.refresh(index=index)

    async def search(
        self,
        ctx: RequestContext,
        index: str,
        *,
        filters: Mapping[str, Value],
        size: int,
        fields: Sequence[str] | None = None,
        sort: Sequence[Mapping[str, Any]] = (),
    ) -> list[Hit]:
        """Documents of the caller's site matching every filter (a list value matches any of its
        items). `fields`: only these source fields (None: all of them). At most 10,000 (the
        cluster's result window): use `iterate` for more."""
        body: dict[str, Any] = {"size": size, "query": {"bool": {"filter": _filters(ctx, filters)}}}
        if fields is not None:
            body["_source"] = list(fields)
        if sort:
            body["sort"] = [dict(item) for item in sort]
        return await self._search(ctx, index, body, {})

    async def iterate(
        self,
        ctx: RequestContext,
        index: str,
        *,
        filters: Mapping[str, Value],
        fields: Sequence[str],
        order_by: str,
        page_size: int = 1000,
    ) -> AsyncIterator[Hit]:
        """Every matching document of the caller's site, in `order_by` order (a field that is
        unique among the matches), page by page: no result window limit, little memory."""
        after: list[Any] | None = None
        while True:
            body: dict[str, Any] = {
                "size": page_size,
                "query": {"bool": {"filter": _filters(ctx, filters)}},
                "_source": list(fields),
                "sort": [{order_by: "asc"}],
            }
            if after is not None:
                body["search_after"] = after
            async with _translated("search", index):
                response = await self._client.search(index=index, body=body, params={"routing": ctx.site_id})
            hits = response["hits"]["hits"]
            for hit in hits:
                yield _hit(ctx, hit)
            if len(hits) < page_size:
                return
            after = hits[-1]["sort"]

    async def hybrid_search(
        self,
        ctx: RequestContext,
        index: str,
        query: HybridQuery,
        *,
        filters: Mapping[str, Value],
        size: int,
        exclude_fields: Sequence[str] = (),
    ) -> list[Hit]:
        """The caller's site's documents matching every filter, ranked by keyword and vector
        relevance together. The site filter is applied inside both parts, so it costs no recall."""
        scope = _filters(ctx, filters)
        knn: dict[str, Any] = {
            "vector": list(query.vector),
            "k": query.k,
            "filter": {"bool": {"filter": scope}},
            **(query.knn_options or {}),
        }
        body: dict[str, Any] = {
            "size": size,
            "query": {
                "hybrid": {
                    "queries": [
                        {"bool": {"must": [{"match": {query.text_field: query.text}}], "filter": scope}},
                        {"knn": {query.vector_field: knn}},
                    ]
                }
            },
        }
        if exclude_fields:
            body["_source"] = {"excludes": list(exclude_fields)}
        return await self._search(ctx, index, body, {"search_pipeline": query.pipeline})

    async def delete(
        self,
        ctx: RequestContext,
        index: str,
        *,
        filters: Mapping[str, Value],
        exclude: Mapping[str, Value] | None = None,
    ) -> int:
        """Delete the caller's site's documents matching every filter and none of `exclude`."""
        query: dict[str, Any] = {"bool": {"filter": _filters(ctx, filters)}}
        if exclude:
            query["bool"]["must_not"] = [{"term": {field: value}} for field, value in exclude.items()]
        params = {"routing": ctx.site_id, "refresh": "true", "conflicts": "proceed"}
        async with _translated("delete", index):
            response = await self._client.delete_by_query(index=index, body={"query": query}, params=params)
        return int(response.get("deleted", 0))

    async def _search(
        self, ctx: RequestContext, index: str, body: dict[str, Any], params: dict[str, str]
    ) -> list[Hit]:
        started = time.perf_counter()
        async with _translated("search", index):
            response = await self._client.search(
                index=index, body=body, params={**params, "routing": ctx.site_id}
            )
        hits = [_hit(ctx, hit) for hit in response["hits"]["hits"]]
        log.info(
            "opensearch search",
            extra={"fields": {"index": index, "hits": len(hits), "duration_ms": _ms(started)}},
        )
        return hits

    async def _bulk(self, index: str, lines: list[dict[str, Any]]) -> None:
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


def _filters(ctx: RequestContext, filters: Mapping[str, Value]) -> list[dict[str, Any]]:
    """The site filter first, then the feature's: a value, or any of a list of values."""
    if SITE_FIELD in filters:
        raise ValueError(f"{SITE_FIELD} is bound from RequestContext; do not pass it.")
    return [{"term": {SITE_FIELD: ctx.site_id}}] + [
        {"terms": {field: list(value)}} if isinstance(value, list | tuple) else {"term": {field: value}}
        for field, value in filters.items()
    ]


def _hit(ctx: RequestContext, hit: dict[str, Any]) -> Hit:
    return Hit(
        id=hit["_id"].removeprefix(f"{ctx.site_id}:"),
        score=hit.get("_score"),
        source={k: v for k, v in hit.get("_source", {}).items() if k != SITE_FIELD},
    )


def _scoped_id(site: str, local_id: str) -> str:
    return f"{site}:{local_id}"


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
