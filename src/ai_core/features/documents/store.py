"""Document chunks in OpenSearch: one index for every site's documents (datastores.opensearch adds
the site to every document and query), each chunk stored with its vector under its document and
revision. Search is hybrid: BM25 on the chunk's text and context, kNN on its vector, combined by a
search pipeline that normalises both scores (see constants: NORMALIZATION, VECTOR_WEIGHT).

A document's new revision is written beside the old one; the caller switches to it, then removes
the old one. Searches name the revision they want, so a half-written revision is never searched.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from ai_core.context import RequestContext
from ai_core.datastores.opensearch import HybridQuery, OpenSearch
from ai_core.features.documents.constants import (
    CANDIDATES,
    COMPRESSION_LEVEL,
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
    HNSW_M,
    INDEX_NAME,
    KNN_ENGINE,
    KNN_MODE,
    NORMALIZATION,
    NUMBER_OF_SHARDS,
    RESCORE_OVERSAMPLE,
    SCHEMA_VERSION,
    SEARCH_PIPELINE,
    VECTOR_WEIGHT,
)
from ai_core.features.documents.models import Chunk, Passage

_CHUNK_FIELDS = ["number", "text", "context", "pages", "tokens", "content_hash"]


class IndexMismatchError(RuntimeError):
    """The index was built for another embedding model or mapping: refuse to start."""


class ChunkStore:
    def __init__(
        self, opensearch: OpenSearch, *, index: str = INDEX_NAME, pipeline: str = SEARCH_PIPELINE
    ) -> None:
        self._opensearch = opensearch
        self._index = index
        self._pipeline = pipeline

    async def ensure_ready(self, embedding_model: str, dimensions: int) -> None:
        """At startup: create the index and search pipeline if missing, and refuse an index built
        for another embedding model, vector size, storage or schema (its vectors would not compare)."""
        expected = {
            "schema_version": SCHEMA_VERSION,
            "embedding_model": embedding_model,
            "dimensions": dimensions,
            "knn_mode": KNN_MODE,
            "compression_level": COMPRESSION_LEVEL,
        }
        definition = await self._opensearch.index_definition(self._index)
        if definition is None and not await self._opensearch.create_index(
            self._index, self._index_body(expected, self._opensearch.number_of_replicas)
        ):
            definition = await self._opensearch.index_definition(self._index)  # created meanwhile
        if definition is not None:
            meta = definition.get("mappings", {}).get("_meta", {})
            built = {key: meta.get(key) for key in expected}
            if built != expected:
                raise IndexMismatchError(
                    f"Index {self._index!r} was built with {built}, but ai-core is configured for "
                    f"{expected}. Set a new INDEX_NAME (features/documents/constants.py) and re-index."
                )
        await self._opensearch.put_search_pipeline(self._pipeline, _pipeline_body())

    async def write(
        self,
        ctx: RequestContext,
        document_id: str,
        revision: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        *,
        refresh: bool = True,
    ) -> None:
        indexed_at = datetime.now(UTC).isoformat()
        documents = [
            (
                _chunk_id(document_id, revision, chunk.number),
                {
                    "document_id": document_id,
                    "revision": revision,
                    "number": chunk.number,
                    "text": chunk.text,
                    "context": chunk.context,
                    "pages": list(chunk.pages),
                    "tokens": chunk.tokens,
                    "content_hash": chunk.content_hash,
                    "indexed_at": indexed_at,
                    "embedding": list(vector),
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        await self._opensearch.write(ctx, self._index, documents, refresh=refresh)

    async def refresh(self) -> None:
        await self._opensearch.refresh(self._index)

    async def fingerprints(self, ctx: RequestContext, document_id: str, revision: str) -> dict[int, str]:
        """The content hash of each chunk stored for a revision, by chunk number."""
        hits = self._opensearch.iterate(
            ctx,
            self._index,
            filters={"document_id": document_id, "revision": revision},
            fields=["number", "content_hash"],
            order_by="number",
        )
        return {int(hit.source["number"]): str(hit.source["content_hash"]) async for hit in hits}

    async def vectors(
        self, ctx: RequestContext, document_id: str, revision: str, numbers: Sequence[int]
    ) -> dict[int, list[float]]:
        """The stored vectors of some chunks of a revision, by chunk number."""
        if not numbers:
            return {}
        hits = await self._opensearch.search(
            ctx,
            self._index,
            filters={"document_id": document_id, "revision": revision, "number": list(numbers)},
            size=len(numbers),
            fields=["number", "embedding"],
        )
        return {
            int(hit.source["number"]): [float(x) for x in hit.source["embedding"]]
            for hit in hits
            if hit.source.get("embedding")
        }

    async def chunks(self, ctx: RequestContext, document_id: str, revision: str) -> list[Chunk]:
        """Every chunk of a revision, in document order, without vectors."""
        hits = self._opensearch.iterate(
            ctx,
            self._index,
            filters={"document_id": document_id, "revision": revision},
            fields=_CHUNK_FIELDS,
            order_by="number",
        )
        return [_chunk(hit.source) async for hit in hits]

    async def search(
        self,
        ctx: RequestContext,
        document_id: str,
        revision: str,
        *,
        text: str,
        vector: Sequence[float],
        top_k: int,
    ) -> list[Passage]:
        size = max(CANDIDATES, top_k)
        query = HybridQuery(
            text_field="keywords",
            text=text,
            vector_field="embedding",
            vector=vector,
            k=size,
            pipeline=self._pipeline,
            knn_options={
                "method_parameters": {"ef_search": HNSW_EF_SEARCH},
                "rescore": {"oversample_factor": RESCORE_OVERSAMPLE},
            },
        )
        hits = await self._opensearch.hybrid_search(
            ctx,
            self._index,
            query,
            filters={"document_id": document_id, "revision": revision},
            size=size,
            exclude_fields=["embedding"],
        )
        return [
            Passage(
                number=int(hit.source["number"]),
                text=str(hit.source["text"]),
                context=str(hit.source.get("context") or ""),
                pages=tuple(int(page) for page in hit.source.get("pages") or ()),
                score=float(hit.score or 0.0),
            )
            for hit in hits[:top_k]
        ]

    async def delete_other_revisions(self, ctx: RequestContext, document_id: str, keep: str) -> int:
        return await self._opensearch.delete(
            ctx, self._index, filters={"document_id": document_id}, exclude={"revision": keep}
        )

    async def delete(self, ctx: RequestContext, document_id: str) -> int:
        return await self._opensearch.delete(ctx, self._index, filters={"document_id": document_id})

    @staticmethod
    def _index_body(meta: dict[str, Any], replicas: int) -> dict[str, Any]:
        text = {"type": "text", "copy_to": "keywords"}
        return {
            "settings": {
                "index": {"knn": True, "number_of_shards": NUMBER_OF_SHARDS, "number_of_replicas": replicas}
            },
            "mappings": {
                "dynamic": "strict",
                "_routing": {"required": True},  # by site: datastores.opensearch sets it
                "_meta": meta,
                "properties": {
                    "site_id": {"type": "keyword"},
                    "document_id": {"type": "keyword"},
                    "revision": {"type": "keyword"},
                    "number": {"type": "integer"},
                    "text": text,
                    "context": text,
                    "keywords": {"type": "text"},  # text and context, for keyword search
                    "pages": {"type": "integer"},
                    "tokens": {"type": "integer"},
                    "content_hash": {"type": "keyword"},
                    "indexed_at": {"type": "date"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": meta["dimensions"],
                        "space_type": "cosinesimil",
                        "mode": KNN_MODE,
                        "compression_level": COMPRESSION_LEVEL,
                        "method": {
                            "name": "hnsw",
                            "engine": KNN_ENGINE,
                            "parameters": {"m": HNSW_M, "ef_construction": HNSW_EF_CONSTRUCTION},
                        },
                    },
                },
            },
        }


def _pipeline_body() -> dict[str, Any]:
    weights = [round(1 - VECTOR_WEIGHT, 4), VECTOR_WEIGHT]  # keyword, vector: the hybrid query's order
    return {
        "description": "Documents: hybrid keyword + vector score fusion",
        "phase_results_processors": [
            {
                "normalization-processor": {
                    "normalization": {"technique": NORMALIZATION},
                    "combination": {"technique": "arithmetic_mean", "parameters": {"weights": weights}},
                }
            }
        ],
    }


def _chunk_id(document_id: str, revision: str, number: int) -> str:
    return f"{document_id}:{revision}:{number}"


def _chunk(source: dict[str, Any]) -> Chunk:
    return Chunk(
        number=int(source["number"]),
        text=str(source["text"]),
        context=str(source.get("context") or ""),
        pages=tuple(int(page) for page in source.get("pages") or ()),
        tokens=int(source.get("tokens") or 0),
        content_hash=str(source.get("content_hash") or ""),
    )
