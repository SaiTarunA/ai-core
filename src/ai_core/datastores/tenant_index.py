"""Tenant-scoped access to one OpenSearch index: the base class every feature's index store
subclasses, like `tenant_repository.TenantRepository` for MySQL.

ARCHITECTURE §10: indexes are shared by every site and routed by site (a site's documents sit on
one shard), and every query carries the caller's site filter, added here, never by a feature.
Features describe what they want (equality filters on their own fields, a hybrid text + vector
query, documents to write) and never send a query body, so they cannot forget or widen the site
filter. Document ids get the site as a prefix the same way, so one site can never overwrite or
delete another's documents, even when both index the same file.

A feature owns its index: name, mapping, search pipeline, field names, document ids. This class
adds the tenant parts of the mapping when the index is created (`site_id` as a keyword, routing
required) and refuses a mapping that contradicts them. The connection, errors and cluster
settings are `opensearch.py`'s.

    class ChunkStore(TenantIndex):
        def __init__(self, opensearch: OpenSearch) -> None:
            super().__init__(opensearch, "ai-documents-v1")

        async def chunks(self, ctx: RequestContext, document_id: str) -> list[Hit]:
            return await self._search(ctx, filters={"document_id": document_id}, size=100)
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ai_core.context import RequestContext
from ai_core.datastores.opensearch import BULK_BATCH, OpenSearch

log = logging.getLogger("ai_core.datastores.opensearch")

SITE_FIELD = "site_id"  # written into every document, filtered on by every query
_SITE_MAPPING = {"type": "keyword"}
_ROUTING = {"required": True}  # by site: every write, search and delete routes by it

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


class TenantIndex:
    """One index, every operation scoped to the caller's site. Subclasses call the `_` methods."""

    def __init__(self, opensearch: OpenSearch, index: str) -> None:
        self._opensearch = opensearch
        self._index = index

    # -- administration: startup only, no tenant data ---------------------------------------

    async def _index_definition(self) -> dict[str, Any] | None:
        """The index's mappings and settings, or None when it does not exist."""
        return await self._opensearch.index_definition(self._index)

    async def _create_index(self, body: Mapping[str, Any]) -> bool:
        """Create the index from the feature's body plus the tenant parts of the mapping; False
        when it already exists. A body that maps `site_id` or `_routing` otherwise is refused."""
        mappings = dict(body.get("mappings", {}))
        properties = dict(mappings.get("properties", {}))
        if properties.setdefault(SITE_FIELD, dict(_SITE_MAPPING)) != _SITE_MAPPING:
            raise ValueError(f"{SITE_FIELD} is mapped by datastores.tenant_index; do not map it otherwise.")
        if mappings.setdefault("_routing", dict(_ROUTING)) != _ROUTING:
            raise ValueError("_routing is set by datastores.tenant_index (required, by site).")
        mappings["properties"] = properties
        return await self._opensearch.create_index(self._index, {**body, "mappings": mappings})

    async def _put_search_pipeline(self, name: str, body: Mapping[str, Any]) -> None:
        await self._opensearch.put_search_pipeline(name, body)

    async def _put_index_settings(self, settings: Mapping[str, Any]) -> None:
        """Change dynamic settings of the index (startup only)."""
        await self._opensearch.put_index_settings(self._index, settings)

    async def _deleted_count(self) -> int:
        """Deleted documents still in this index's segments (every site: an index-wide figure)."""
        return await self._opensearch.deleted_documents(self._index)

    async def _expunge_deletes(self) -> None:
        """Purge every deleted document of the index from its segments (all sites at once: it
        reads and returns no data). Heavy: after deletions, in the background, never per request."""
        await self._opensearch.expunge_deletes(self._index)

    async def _refresh(self) -> None:
        """Make everything written so far searchable (~0.1 s; otherwise within a second)."""
        await self._opensearch.refresh(self._index)

    # -- tenant-scoped reads and writes -----------------------------------------------------

    async def _write(
        self, ctx: RequestContext, documents: Sequence[tuple[str, Mapping[str, Any]]], *, refresh: bool = True
    ) -> None:
        """Index `(id, document)` pairs for the caller's site (replacing documents with the same
        id). With `refresh`, they are searchable when this returns; a caller writing many batches
        passes `refresh=False` and calls `_refresh` once at the end."""
        site = ctx.site_id
        started = time.perf_counter()
        for start in range(0, len(documents), BULK_BATCH):
            lines: list[dict[str, Any]] = []
            for local_id, document in documents[start : start + BULK_BATCH]:
                lines.append(
                    {"index": {"_index": self._index, "_id": _scoped_id(site, local_id), "routing": site}}
                )
                lines.append({**document, SITE_FIELD: site})
            await self._opensearch.raw_bulk(self._index, lines)
        if refresh:
            await self._refresh()
        log.info(
            "opensearch write",
            extra={
                "fields": {"index": self._index, "documents": len(documents), "duration_ms": _ms(started)}
            },
        )

    async def _search(
        self,
        ctx: RequestContext,
        *,
        filters: Mapping[str, Value],
        size: int,
        fields: Sequence[str] | None = None,
        sort: Sequence[Mapping[str, Any]] = (),
    ) -> list[Hit]:
        """Documents of the caller's site matching every filter (a list value matches any of its
        items). `fields`: only these source fields (None: all of them). At most 10,000 (the
        cluster's result window): use `_iterate` for more."""
        body: dict[str, Any] = {"size": size, "query": {"bool": {"filter": _scope(ctx, filters)}}}
        if fields is not None:
            body["_source"] = list(fields)
        if sort:
            body["sort"] = [dict(item) for item in sort]
        return await self._run(ctx, body, {})

    async def _iterate(
        self,
        ctx: RequestContext,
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
                "query": {"bool": {"filter": _scope(ctx, filters)}},
                "_source": list(fields),
                "sort": [{order_by: "asc"}],
            }
            if after is not None:
                body["search_after"] = after
            hits = await self._opensearch.raw_search(self._index, body, {"routing": ctx.site_id})
            for hit in hits:
                yield _hit(ctx, hit)
            if len(hits) < page_size:
                return
            after = hits[-1]["sort"]

    async def _hybrid_search(
        self,
        ctx: RequestContext,
        query: HybridQuery,
        *,
        filters: Mapping[str, Value],
        size: int,
        exclude_fields: Sequence[str] = (),
    ) -> list[Hit]:
        """The caller's site's documents matching every filter, ranked by keyword and vector
        relevance together. The site filter is applied inside both parts, so it costs no recall."""
        scope = _scope(ctx, filters)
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
        return await self._run(ctx, body, {"search_pipeline": query.pipeline})

    async def _delete(
        self, ctx: RequestContext, *, filters: Mapping[str, Value], exclude: Mapping[str, Value] | None = None
    ) -> int:
        """Delete the caller's site's documents matching every filter and none of `exclude` (a
        list value, in either, matches any of its items)."""
        query: dict[str, Any] = {"bool": {"filter": _scope(ctx, filters)}}
        if exclude:
            query["bool"]["must_not"] = _conditions(exclude)
        params = {"routing": ctx.site_id, "refresh": "true", "conflicts": "proceed"}
        return await self._opensearch.raw_delete_by_query(self._index, query, params)

    async def _run(self, ctx: RequestContext, body: dict[str, Any], params: dict[str, str]) -> list[Hit]:
        hits = await self._opensearch.raw_search(self._index, body, {**params, "routing": ctx.site_id})
        return [_hit(ctx, hit) for hit in hits]


def _scope(ctx: RequestContext, filters: Mapping[str, Value]) -> list[dict[str, Any]]:
    """The site filter first, then the feature's."""
    if SITE_FIELD in filters:
        raise ValueError(f"{SITE_FIELD} is bound from RequestContext; do not pass it.")
    return [{"term": {SITE_FIELD: ctx.site_id}}, *_conditions(filters)]


def _conditions(filters: Mapping[str, Value]) -> list[dict[str, Any]]:
    """One condition per field: a value, or any of a list of values."""
    return [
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


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
