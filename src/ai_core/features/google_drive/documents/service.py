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
from ai_core.embeddings.embedder import Embedder, EmbeddingOperation
from ai_core.errors import UnreadableDocumentError
from ai_core.features.google_drive.documents.chunk_store import ChunkStore
from ai_core.features.google_drive.documents.chunking import text_hash
from ai_core.features.google_drive.documents.constants import (
    EMBEDDING_BATCH,
    EMBEDDING_CONCURRENCY,
    MAX_TOP_K,
    PURGE_DELAY_SECONDS,
    PURGE_RETRIES,
    PURGE_RETRY_SECONDS,
    TOP_K,
)
from ai_core.features.google_drive.documents.models import Chunk, IndexResult, Passage, ReadDocument
from ai_core.features.google_drive.documents.text_extraction import extract_and_chunk_in_child

log = logging.getLogger("ai_core.documents")

EMBEDDING = EmbeddingOperation("document_embedding")  # chunks and questions, the same model for both

Reader = Callable[[str, Path], Awaitable[ReadDocument]]


class DocumentService:
    def __init__(
        self, store: ChunkStore, embedder: Embedder | None, *, reader: Reader = extract_and_chunk_in_child
    ) -> None:
        """`embedder`: None in a process that only removes documents (the retention job)."""
        self._store = store
        self._embedder_or_none = embedder
        self._read = reader

    @property
    def _embedder(self) -> Embedder:
        if self._embedder_or_none is None:
            raise RuntimeError("This DocumentService only removes documents: it has no embedder.")
        return self._embedder_or_none

    async def ensure_ready(self) -> None:
        """At startup: the index exists and was built for the configured embedding model."""
        model = self._embedder.model(EMBEDDING)
        await self._store.ensure_ready(model.key, model.dimensions)

    async def index(
        self,
        ctx: RequestContext,
        *,
        document_id: str,
        revision: str,
        filename: str,
        path: Path,
        previous_revision: str | None = None,
    ) -> IndexResult:
        """Read, chunk and store one revision of a document from the file at `path`.
        `previous_revision`: the revision indexed before, whose unchanged chunks keep their vectors."""
        started = time.perf_counter()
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
        counts = {"embedded": 0, "reused": len(chunks) - len(todo)}
        slots = asyncio.Semaphore(EMBEDDING_CONCURRENCY)

        async def batch(part: Sequence[Chunk]) -> None:
            async with slots:
                vectors, embedded = await self._vectors(ctx, document_id, previous_revision, previous, part)
                await self._store.write(
                    ctx, document_id, revision, part, [vectors[c.number] for c in part], refresh=False
                )
            counts["embedded"] += embedded
            counts["reused"] += len(part) - embedded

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
        [vector] = await self._embedder.embed(ctx, EMBEDDING, [query], purpose="query")
        top_k = min(max(top_k, 1), MAX_TOP_K)
        return await self._store.search(ctx, document_id, revision, text=query, vector=vector, top_k=top_k)

    async def chunks(self, ctx: RequestContext, *, document_id: str, revision: str) -> list[Chunk]:
        return await self._store.chunks(ctx, document_id, revision)

    async def remove(self, ctx: RequestContext, *, document_ids: Sequence[str]) -> None:
        """Delete every revision of these documents (their text and vectors), in one request.
        Failures raise."""
        if document_ids:
            await self._store.delete(ctx, document_ids)

    async def purge_removed(
        self, *, retries: int = PURGE_RETRIES, retry_delay: float = PURGE_RETRY_SECONDS
    ) -> int:
        """Make removed documents' text and vectors leave the index's disk and memory (a removal only
        marks them deleted). Repeated `retry_delay` apart, at most `retries` more times, while the index
        still holds deleted documents (OpenSearch drops them only once its retention leases pass
        them, constants.py). Returns how many are left (logged; the next purge covers them). Heavy:
        after deletions, in the background (`RemovalPurge`, the Drive retention job)."""
        left = await self._store.deleted_count()  # nothing deleted: no merge
        for attempt in range(retries + 1):
            if left == 0:
                return 0
            if attempt:
                await asyncio.sleep(retry_delay)
            await self._store.expunge_deleted()
            left = await self._store.deleted_count()
        if left == 0:
            return 0
        log.warning(
            "deleted documents left in the index; the next purge covers them",
            extra={"fields": {"deleted": left, "attempts": retries + 1}},
        )
        return left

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
        embedded = await self._embedder.embed(
            ctx, EMBEDDING, [c.embedding_text for c in new.values()], purpose="document"
        )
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


class RemovalPurge:
    """Runs `DocumentService.purge_removed` in the background after a request removed documents, so
    the request never waits for the merge: once, PURGE_DELAY_SECONDS later (with its retries), for
    every removal until then; removals while it runs get another run. It only awaits (timers, and
    OpenSearch doing the merge), so the process keeps serving other requests meanwhile. One per
    process (create it in the transport layer). A purge lost at shutdown is done by the next one
    (the Drive retention job purges on every run)."""

    def __init__(self, delay: float = PURGE_DELAY_SECONDS) -> None:
        self._delay = delay
        self._task: asyncio.Task[None] | None = None
        self._pending = False

    def schedule(self, documents: DocumentService) -> None:
        self._pending = True
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(documents))

    async def _run(self, documents: DocumentService) -> None:
        while self._pending:
            await asyncio.sleep(self._delay)
            self._pending = False  # removals from now on need another run
            try:
                await documents.purge_removed()
            except Exception:
                log.exception("removed documents not purged; the next purge covers them")
