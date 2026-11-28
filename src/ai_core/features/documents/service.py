"""Document intelligence for other features: index a document file as searchable chunks, and search
one document's chunks for a question. A feature names its documents (e.g. "gdrive:<file id>") and
their revisions; this feature reads, chunks, embeds and stores them.

Indexing goes batch by batch (EMBEDDING_BATCH chunks, EMBEDDING_CONCURRENCY batches at a time),
each batch written as soon as its vectors are ready, so memory stays flat for any file size and
an interrupted run picks up where it stopped. Only chunks whose text (with its context) is new are
embedded: unchanged ones keep the vectors stored with the previous revision. The whole file is
still read, since sources like Google Drive only give whole files, but embedding is what costs.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from ai_core.context import RequestContext
from ai_core.errors import UnreadableDocumentError
from ai_core.features.documents.chunking import text_hash
from ai_core.features.documents.constants import EMBEDDING_BATCH, EMBEDDING_CONCURRENCY, MAX_TOP_K, TOP_K
from ai_core.features.documents.models import Chunk, IndexResult, Passage, Progress, ReadDocument
from ai_core.features.documents.parsing import read_in_child
from ai_core.features.documents.store import ChunkStore
from ai_core.llm.gateway import LLMGateway, Operation

log = logging.getLogger("ai_core.documents")

EMBEDDING = Operation("document_embedding")  # chunks and questions, the same model for both

Reader = Callable[[str, Path], Awaitable[ReadDocument]]


async def _no_progress(stage: str, done: int, total: int) -> None:
    pass


class DocumentService:
    def __init__(self, store: ChunkStore, llm: LLMGateway, *, reader: Reader = read_in_child) -> None:
        self._store = store
        self._llm = llm
        self._read = reader

    async def ensure_ready(self) -> None:
        """At startup: the index exists and was built for the configured embedding model."""
        model = self._llm.embedding_model(EMBEDDING)
        await self._store.ensure_ready(model.key, model.dimensions or 0)

    async def index(
        self,
        ctx: RequestContext,
        *,
        document_id: str,
        revision: str,
        filename: str,
        path: Path,
        previous_revision: str | None = None,
        progress: Progress | None = None,
    ) -> IndexResult:
        """Read, chunk and store one revision of a document from the file at `path`.
        `previous_revision`: the revision indexed before, whose unchanged chunks keep their vectors."""
        report = progress or _no_progress
        started = time.perf_counter()
        await report("reading", 0, 0)
        document = await self._read(filename, path)
        chunks = document.chunks
        if not chunks:
            raise UnreadableDocumentError("No text could be read from this file.")
        read = time.perf_counter()

        # What is stored already: this revision's chunks from an interrupted run, and the previous
        # revision's chunks, by text, whose vectors still hold.
        written = await self._store.fingerprints(ctx, document_id, revision)
        previous: dict[str, int] = {}
        if previous_revision and previous_revision != revision:
            stored = await self._store.fingerprints(ctx, document_id, previous_revision)
            previous = {content_hash: number for number, content_hash in stored.items()}
        todo = [chunk for chunk in chunks if written.get(chunk.number) != chunk.content_hash]
        counts = {"done": len(chunks) - len(todo), "embedded": 0, "reused": len(chunks) - len(todo)}
        await report("embedding", counts["done"], len(chunks))
        slots = asyncio.Semaphore(EMBEDDING_CONCURRENCY)

        async def batch(part: Sequence[Chunk]) -> None:
            async with slots:
                vectors, embedded = await self._vectors(ctx, document_id, previous_revision, previous, part)
                await self._store.write(
                    ctx, document_id, revision, part, [vectors[c.number] for c in part], refresh=False
                )
            counts["done"] += len(part)
            counts["embedded"] += embedded
            counts["reused"] += len(part) - embedded
            await report("embedding", counts["done"], len(chunks))

        await _all([batch(todo[n : n + EMBEDDING_BATCH]) for n in range(0, len(todo), EMBEDDING_BATCH)])
        await self._store.refresh()
        log.info(
            "document indexed",
            extra={
                "fields": {
                    "document_id": document_id,
                    "chunks": len(chunks),
                    "embedded": counts["embedded"],
                    "reused": counts["reused"],
                    "pages": document.num_pages,
                    "truncated": document.truncated,
                    "read_ms": _ms(started, read),
                    "embed_and_write_ms": _ms(read, time.perf_counter()),
                }
            },
        )
        return IndexResult(
            chunks=chunks,
            num_pages=document.num_pages,
            embedded=counts["embedded"],
            reused=counts["reused"],
            text_hash=text_hash(chunks),
            truncated=document.truncated,
        )

    async def search(
        self, ctx: RequestContext, *, document_id: str, revision: str, query: str, top_k: int = TOP_K
    ) -> list[Passage]:
        """The chunks of one revision of one document that best match `query`, best first."""
        [vector] = await self._llm.embed(ctx, EMBEDDING, [query])
        top_k = min(max(top_k, 1), MAX_TOP_K)
        return await self._store.search(ctx, document_id, revision, text=query, vector=vector, top_k=top_k)

    async def chunks(self, ctx: RequestContext, *, document_id: str, revision: str) -> list[Chunk]:
        return await self._store.chunks(ctx, document_id, revision)

    async def remove_other_revisions(self, ctx: RequestContext, *, document_id: str, keep: str) -> None:
        """Delete every revision of the document but `keep`. A failure is logged, not raised: the
        stale chunks are never searched (searches name their revision) and go with the next one."""
        try:
            await self._store.delete_other_revisions(ctx, document_id, keep)
        except Exception:
            log.exception("old revisions not deleted", extra={"fields": {"document_id": document_id}})

    async def _vectors(
        self,
        ctx: RequestContext,
        document_id: str,
        previous_revision: str | None,
        previous: dict[str, int],
        part: Sequence[Chunk],
    ) -> tuple[dict[int, list[float]], int]:
        """Each chunk's vector, by number: the previous revision's where the text is unchanged,
        else embedded now (once per distinct text). Also how many texts were embedded."""
        reuse = {c.number: previous[c.content_hash] for c in part if c.content_hash in previous}
        stored = {}
        if reuse and previous_revision:
            stored = await self._store.vectors(
                ctx, document_id, previous_revision, sorted(set(reuse.values()))
            )
        vectors = {number: stored[old] for number, old in reuse.items() if old in stored}
        new = {c.content_hash: c for c in part if c.number not in vectors}
        embedded = await self._llm.embed(ctx, EMBEDDING, [c.embedding_text for c in new.values()])
        by_hash = dict(zip(new, embedded, strict=True))
        for chunk in part:
            vectors.setdefault(chunk.number, by_hash.get(chunk.content_hash, []))
        return vectors, len(new)


async def _all(work: Sequence[Awaitable[None]]) -> None:
    """Run every coroutine; on the first failure cancel the rest and raise it (not wrapped)."""
    tasks = [asyncio.ensure_future(item) for item in work]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _ms(start: float, end: float) -> float:
    return round((end - start) * 1000, 1)
