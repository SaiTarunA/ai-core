"""In-memory stand-ins for the documents feature, for its tests and for features built on it."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ai_core.context import RequestContext
from ai_core.features.google_drive.documents.models import Chunk, Passage, ReadDocument
from ai_core.features.google_drive.documents.text_extraction import extract_and_chunk

Key = tuple[str, str, str, int]  # site, document, revision, chunk number


class InMemoryChunkStore:
    """`ChunkStore` in memory, scoped by site like the real one; search ranks by cosine only."""

    def __init__(self) -> None:
        self.rows: dict[Key, tuple[Chunk, list[float]]] = {}
        self.ready: tuple[str, int] | None = None
        self.writes = 0
        self.refreshes = 0
        self.fail_writes_after: int | None = None  # simulate a crash after this many writes
        self.expunges = 0  # purges of deleted chunks
        self.deletes = 0  # delete requests (each may name many documents)
        self.unpurged = 0  # chunks deleted since the last purge, like OpenSearch's docs.deleted
        self.deleted_left: list[int] = []  # overrides: what each count reports, in order

    async def ensure_ready(self, embedding_model: str, dimensions: int) -> None:
        self.ready = (embedding_model, dimensions)

    async def expunge_deleted(self) -> None:
        self.expunges += 1
        self.unpurged = 0

    async def deleted_count(self) -> int:
        return self.deleted_left.pop(0) if self.deleted_left else self.unpurged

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
        if self.fail_writes_after is not None and self.writes >= self.fail_writes_after:
            raise RuntimeError("the store went away")
        self.writes += 1
        for chunk, vector in zip(chunks, vectors, strict=True):
            self.rows[(ctx.site_id, document_id, revision, chunk.number)] = (chunk, list(vector))
        if refresh:
            self.refreshes += 1

    async def refresh(self) -> None:
        self.refreshes += 1

    def _of(self, ctx: RequestContext, document_id: str, revision: str) -> list[tuple[Chunk, list[float]]]:
        found = [
            row
            for (site, doc, rev, _), row in self.rows.items()
            if (site, doc, rev) == (ctx.site_id, document_id, revision)
        ]
        return sorted(found, key=lambda row: row[0].number)

    async def fingerprints(self, ctx: RequestContext, document_id: str, revision: str) -> dict[int, str]:
        return {chunk.number: chunk.content_hash for chunk, _ in self._of(ctx, document_id, revision)}

    async def vectors(
        self, ctx: RequestContext, document_id: str, revision: str, numbers: Sequence[int]
    ) -> dict[int, list[float]]:
        return {c.number: v for c, v in self._of(ctx, document_id, revision) if c.number in set(numbers)}

    async def chunks(self, ctx: RequestContext, document_id: str, revision: str) -> list[Chunk]:
        return [chunk for chunk, _ in self._of(ctx, document_id, revision)]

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
        scored = [
            (sum(a * b for a, b in zip(vector, stored, strict=True)) / (_norm(vector) * _norm(stored)), chunk)
            for chunk, stored in self._of(ctx, document_id, revision)
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [Passage(c.number, c.text, c.context, c.pages, score) for score, c in scored[:top_k]]

    async def delete_other_revisions(self, ctx: RequestContext, document_id: str, keep: str) -> int:
        site = ctx.site_id
        return self._drop([k for k in self.rows if k[0] == site and k[1] == document_id and k[2] != keep])

    async def delete(self, ctx: RequestContext, document_ids: Sequence[str]) -> int:
        self.deletes += 1
        return self._drop([k for k in self.rows if k[0] == ctx.site_id and k[1] in document_ids])

    def _drop(self, keys: list[Any]) -> int:
        for key in keys:
            del self.rows[key]
        self.unpurged += len(keys)
        return len(keys)

    def revisions(self, site_id: str, document_id: str) -> set[str]:
        return {rev for site, doc, rev, _ in self.rows if (site, doc) == (site_id, document_id)}


async def read_here(filename: str, path: Path) -> ReadDocument:
    """The real reading and chunking, in this process: tests need no child process."""
    return extract_and_chunk(filename, path.read_bytes())


def _norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vector)) or 1.0
