"""Local testing only: the whole Luna / Google Drive flow with no database (AI_CORE_DEV_NO_DB=true).

In-memory stand-ins, one set per process, for what MySQL and OpenSearch hold:

- `MemoryDriveRepository`: `ai_drive_files` (file records). Chat membership is not checked.
- `MemoryChunkStore`: the documents index. Its hybrid search approximates OpenSearch's: BM25 on
  text and context, cosine on vectors, each normalised (NORMALIZATION) and weighted
  (VECTOR_WEIGHT) over the CANDIDATES best of each, as in features/documents/constants.py.
- `LoggedBillingRepository`: `ai_billing_info` rows, logged instead of written.

Drive access needs AI_CORE_GOOGLE__DEV_ACCESS_TOKEN or DEV_REFRESH_TOKEN (one Google account for
every caller; `scripts/dev_google_token.py connect`): the in-memory store has no user connections.

Everything else is the real code: token verification, Drive credentials and API, download, reading
in a child process, chunking, embedding, summaries and chat (real model calls). Data stays scoped by
site. Nothing survives a restart. config.py refuses AI_CORE_DEV_NO_DB outside local.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import httpx

from ai_core.config import GoogleSettings
from ai_core.context import RequestContext
from ai_core.features.documents.constants import CANDIDATES, NORMALIZATION, VECTOR_WEIGHT
from ai_core.features.documents.models import Chunk, Passage
from ai_core.features.documents.service import DocumentService
from ai_core.features.drive.credentials import AccessTokenCache, DriveCredentials
from ai_core.features.drive.google import GoogleDrive
from ai_core.features.drive.jobs import FileJobs
from ai_core.features.drive.models import DriveFile, FileRecord
from ai_core.features.drive.service import DriveService
from ai_core.llm.gateway import LLMGateway

log = logging.getLogger("ai_core.devmode")


class MemoryDriveRepository:
    """`DriveRepository` over a dict: each site's file records."""

    def __init__(self) -> None:
        self.records: dict[tuple[str, str], FileRecord] = {}

    async def is_chat_member(self, ctx: RequestContext, chat_id: int) -> bool:
        return True

    async def refresh_token(self, ctx: RequestContext) -> str | None:
        return None  # no stored connections: Drive works with AI_CORE_GOOGLE__DEV_..._TOKEN only

    async def file_record(self, ctx: RequestContext, file_id: str) -> FileRecord | None:
        return self.records.get((ctx.site_id, file_id))

    async def save_index(
        self,
        ctx: RequestContext,
        file: DriveFile,
        *,
        text_hash: str,
        num_chunks: int,
        num_pages: int | None,
        partial: bool,
    ) -> None:
        old = self.records.get((ctx.site_id, file.file_id))
        self.records[(ctx.site_id, file.file_id)] = FileRecord(
            revision=file.revision,
            text_hash=text_hash,
            summary=old.summary if old else None,
            summary_text_hash=old.summary_text_hash if old else None,
        )

    async def save_summary(self, ctx: RequestContext, file_id: str, *, text_hash: str, summary: str) -> None:
        old = self.records[(ctx.site_id, file_id)]
        self.records[(ctx.site_id, file_id)] = replace(old, summary=summary, summary_text_hash=text_hash)


_Key = tuple[str, str, str, int]  # site, document, revision, chunk number


class MemoryChunkStore:
    """`ChunkStore` in memory, scoped by site like the real one."""

    def __init__(self) -> None:
        self.rows: dict[_Key, tuple[Chunk, list[float]]] = {}

    async def ensure_ready(self, embedding_model: str, dimensions: int) -> None:
        pass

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
        for chunk, vector in zip(chunks, vectors, strict=True):
            self.rows[(ctx.site_id, document_id, revision, chunk.number)] = (chunk, list(vector))

    async def refresh(self) -> None:
        pass

    async def fingerprints(self, ctx: RequestContext, document_id: str, revision: str) -> dict[int, str]:
        return {chunk.number: chunk.content_hash for chunk, _ in self._of(ctx, document_id, revision)}

    async def vectors(
        self, ctx: RequestContext, document_id: str, revision: str, numbers: Sequence[int]
    ) -> dict[int, list[float]]:
        wanted = set(numbers)
        return {c.number: v for c, v in self._of(ctx, document_id, revision) if c.number in wanted}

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
        rows = self._of(ctx, document_id, revision)
        size = max(CANDIDATES, top_k)
        keyword = _normalise(_best(_bm25(text, [chunk for chunk, _ in rows]), size))
        semantic = _normalise(_best({c.number: _cosine(vector, v) for c, v in rows}, size))
        combined = {
            number: (1 - VECTOR_WEIGHT) * keyword.get(number, 0.0) + VECTOR_WEIGHT * semantic.get(number, 0.0)
            for number in keyword.keys() | semantic.keys()
        }
        by_number = {chunk.number: chunk for chunk, _ in rows}
        ranked = sorted(combined.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [
            Passage(n, by_number[n].text, by_number[n].context, by_number[n].pages, score)
            for n, score in ranked
        ]

    async def delete_other_revisions(self, ctx: RequestContext, document_id: str, keep: str) -> int:
        return self._drop(lambda key: key[:2] == (ctx.site_id, document_id) and key[2] != keep)

    async def delete(self, ctx: RequestContext, document_id: str) -> int:
        return self._drop(lambda key: key[:2] == (ctx.site_id, document_id))

    def _of(self, ctx: RequestContext, document_id: str, revision: str) -> list[tuple[Chunk, list[float]]]:
        found = [row for key, row in self.rows.items() if key[:3] == (ctx.site_id, document_id, revision)]
        return sorted(found, key=lambda row: row[0].number)

    def _drop(self, doomed: Any) -> int:
        keys = [key for key in self.rows if doomed(key)]
        for key in keys:
            del self.rows[key]
        return len(keys)


class LoggedBillingRepository:
    """`BillingRepository` that logs each `ai_billing_info` row instead of writing it."""

    async def insert(self, ctx: RequestContext, record: dict[str, Any]) -> None:
        breakdown = json.loads(record["extra_data"])
        fields = {k: str(v) for k, v in record.items() if k != "extra_data"}
        tokens = {k: breakdown.get(k) for k in ("input_tokens", "output_tokens", "complete")}
        log.info("billing record (dev: not saved)", extra={"fields": {**fields, **tokens}})


# One set per process, like the databases they stand in for.
DRIVE_RECORDS = MemoryDriveRepository()
CHUNKS = MemoryChunkStore()


def drive_service(
    http: httpx.AsyncClient, llm: LLMGateway, google: GoogleSettings, tokens: AccessTokenCache, jobs: FileJobs
) -> DriveService:
    """The Drive service on the in-memory stores (api/routes/luna_sessions.py, in no-db mode)."""
    drive = GoogleDrive(http, google)
    credentials = DriveCredentials(DRIVE_RECORDS, drive, google, tokens)  # type: ignore[arg-type]
    documents = DocumentService(CHUNKS, llm)  # type: ignore[arg-type]
    return DriveService(DRIVE_RECORDS, credentials, drive, documents, llm, jobs)  # type: ignore[arg-type]


# -- hybrid search scoring ------------------------------------------------------------------

_K1, _B = 1.2, 0.75  # Lucene's BM25 defaults


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _bm25(query: str, chunks: Sequence[Chunk]) -> dict[int, float]:
    """BM25 of each chunk (text and context, like the index's `keywords` field); matches only."""
    docs = [_words(f"{chunk.text} {chunk.context}") for chunk in chunks]
    if not docs:
        return {}
    average = sum(len(doc) for doc in docs) / len(docs) or 1.0
    terms = set(_words(query))
    containing = {term: sum(1 for doc in docs if term in doc) for term in terms}
    scores: dict[int, float] = {}
    for chunk, doc in zip(chunks, docs, strict=True):
        counts = Counter(doc)
        score = 0.0
        for term in terms:
            if counts[term]:
                idf = math.log(1 + (len(docs) - containing[term] + 0.5) / (containing[term] + 0.5))
                score += (
                    idf * counts[term] * (_K1 + 1) / (counts[term] + _K1 * (1 - _B + _B * len(doc) / average))
                )
        if score > 0:
            scores[chunk.number] = score
    return scores


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / norms if norms else 0.0


def _best(scores: Mapping[int, float], size: int) -> dict[int, float]:
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True)[:size])


def _normalise(scores: Mapping[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    values = list(scores.values())
    if NORMALIZATION == "l2":
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return {n: v / norm for n, v in scores.items()}
    if NORMALIZATION == "z_score":
        mean = sum(values) / len(values)
        spread = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
        return {n: (v - mean) / spread if spread else 0.0 for n, v in scores.items()}
    low, high = min(values), max(values)
    return {n: (v - low) / (high - low) if high > low else 1.0 for n, v in scores.items()}
