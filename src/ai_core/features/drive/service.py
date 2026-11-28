"""Google Drive files in chats: a file's summary, and the parts of it that match a question.

Every request is checked, in this order, before any data is read:
1. the caller is a member of the chat (Streams): DISABLED for now, see the TODO in `_open`;
2. the caller's own Google account can open the file now (Drive, with their stored connection).
Summaries and indexes are kept once per site and file and shared by every chat it is shared in, so
these checks, not the cache, decide who sees them.

A file is read again only when Drive says its content changed: its md5 (uploaded files) or its
version (Google Docs, Sheets, Slides) differs from the revision indexed. Then only chunks whose text
changed are embedded, and the summary is written again only if the text changed (a Google Doc's
version also moves on renames and shares).

Reading a file (download, read, embed, summarise) runs in the background, and the request waits
for it (up to MAX_WAIT_SECONDS, checking access again on each round). Jobs live in the process
(jobs.py); a run cut short (a restart) is started again by the next request, without embedding again
what was already written.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeVar

from ai_core.context import RequestContext
from ai_core.errors import (
    AICoreError,
    ConnectionRequiredError,
    FileTooLargeError,
    ProcessingTimeoutError,
    UnreadableDocumentError,
    UnsupportedFileTypeError,
)
from ai_core.features.documents.models import MAX_FILE_BYTES, TOP_K, Chunk
from ai_core.features.documents.service import DocumentService
from ai_core.features.drive.constants import (
    INLINE_WAIT_SECONDS,
    MAX_WAIT_SECONDS,
    POLL_SECONDS,
)
from ai_core.features.drive.credentials import DriveCredentials
from ai_core.features.drive.google import GoogleDrive
from ai_core.features.drive.jobs import FileJobs
from ai_core.features.drive.models import DriveFile, FileRecord, FileSearch, FileSummary
from ai_core.features.drive.repository import DriveRepository
from ai_core.features.drive.summary import summarize
from ai_core.llm.gateway import LLMGateway

log = logging.getLogger("ai_core.drive")

T = TypeVar("T")

# Failures of the file itself: the same for everyone, so not retried until the file changes.
_FILE_ERRORS = (UnsupportedFileTypeError, FileTooLargeError, UnreadableDocumentError)


class DriveService:
    def __init__(
        self,
        repository: DriveRepository,
        credentials: DriveCredentials,
        google: GoogleDrive,
        documents: DocumentService,
        llm: LLMGateway,
        jobs: FileJobs,
    ) -> None:
        self._repository = repository
        self._credentials = credentials
        self._google = google
        self._documents = documents
        self._llm = llm
        self._jobs = jobs

    async def summary(self, ctx: RequestContext, *, chat_id: int, file_id: str) -> FileSummary:
        """The file's summary, once the file is read and summarised."""
        return await _until_ready(lambda: self._summary(ctx, chat_id, file_id))

    async def search(
        self, ctx: RequestContext, *, chat_id: int, file_id: str, query: str, top_k: int = TOP_K
    ) -> FileSearch:
        """The parts of the file that best match `query`, best first, once the file is indexed (the
        summary need not be written yet)."""
        return await _until_ready(lambda: self._search(ctx, chat_id, file_id, query, top_k))

    async def _summary(self, ctx: RequestContext, chat_id: int, file_id: str) -> FileSummary | None:
        """One round: the summary, or None while the file is still being worked on."""
        file, token = await self._open(ctx, chat_id, file_id)
        record = await self._repository.file_record(ctx, file.file_id)
        if not _summarized(record, file):
            ready = await self._work(ctx, file, token, indexed_only=False)
            record = await self._repository.file_record(ctx, file.file_id)
            if not ready and not _summarized(record, file):
                return None
        if record is None or record.summary is None:
            raise AICoreError("The summary could not be written.")
        return FileSummary(file, record.summary)

    async def _search(
        self, ctx: RequestContext, chat_id: int, file_id: str, query: str, top_k: int
    ) -> FileSearch | None:
        """One round: the matching parts, or None while the file is still being worked on."""
        file, token = await self._open(ctx, chat_id, file_id)
        record = await self._repository.file_record(ctx, file.file_id)
        if not _indexed(record, file):
            ready = await self._work(ctx, file, token, indexed_only=True)
            record = await self._repository.file_record(ctx, file.file_id)
            if not ready and not _indexed(record, file):  # indexed meanwhile (here or elsewhere): search
                return None
        if record is None:
            raise AICoreError("The file could not be indexed.")
        passages = await self._documents.search(
            ctx, document_id=file.document_id, revision=record.revision, query=query, top_k=top_k
        )
        return FileSearch(file, passages)

    async def _open(self, ctx: RequestContext, chat_id: int, file_id: str) -> tuple[DriveFile, str]:
        """The checks every request passes before anything is read (see the module docstring)."""
        # TODO(later): check the caller is a member of the chat, before anything else:
        #     if not await self._repository.is_chat_member(ctx, chat_id):
        #         raise NotFoundError("The chat was not found.")  # not saying whether it exists
        # Disabled until the Streams chat-membership table is confirmed (queries.IS_CHAT_MEMBER).
        # Until then only Drive decides access: the caller's own Google account must open the file.
        token = await self._credentials.access_token(ctx)
        try:
            file = await self._google.get_file(token, file_id)
        except ConnectionRequiredError:
            self._credentials.forget(ctx)  # Google refused the cached token
            raise
        if file.filename is None:
            raise UnsupportedFileTypeError("This type of file cannot be read yet.")
        if file.size is not None and file.size > MAX_FILE_BYTES:
            raise FileTooLargeError(f"The file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
        return file, token

    async def _work(self, ctx: RequestContext, file: DriveFile, token: str, *, indexed_only: bool) -> bool:
        """Start or join this process's work on the file, and wait for it a little. True when what
        the caller needs is done."""
        job = self._jobs.get(ctx, file.file_id)
        if job is None:
            failure = self._jobs.failure(ctx, file.file_id, file.revision)
            if failure is not None:
                raise failure.error(failure.message)
            job = self._jobs.start(
                ctx, file.file_id, lambda indexed: self._process(ctx, file, token, indexed)
            )
        return await self._jobs.wait(job, indexed_only=indexed_only, timeout=INLINE_WAIT_SECONDS)

    async def _process(
        self, ctx: RequestContext, file: DriveFile, token: str, indexed: asyncio.Event
    ) -> None:
        """The background work: index the file's current revision if needed, then summarise it."""
        try:
            async with self._jobs.slot():
                record = await self._repository.file_record(ctx, file.file_id)
                chunks: list[Chunk] | None = None
                if not _indexed(record, file):
                    record, chunks = await self._index(ctx, file, token, record)
                indexed.set()
                if not _summarized(record, file):
                    await self._summarize(ctx, file, record, chunks)
        except _FILE_ERRORS as exc:
            self._jobs.remember_failure(ctx, file.file_id, file.revision, exc)  # until the file changes
            raise
        except AICoreError:
            raise  # Google or OpenAI busy, the user's Drive access...: the next request tries again
        except Exception as exc:
            log.error(
                "drive file processing failed", exc_info=exc, extra={"fields": {"file_id": file.file_id}}
            )
            raise

    async def _index(
        self, ctx: RequestContext, file: DriveFile, token: str, record: FileRecord | None
    ) -> tuple[FileRecord, list[Chunk]]:
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="ai-core-drive-") as folder:
            path = Path(folder) / "file"
            download = await self._google.download(token, file, path, max_bytes=MAX_FILE_BYTES)
            result = await self._documents.index(
                ctx,
                document_id=file.document_id,
                revision=file.revision,
                filename=download.filename,
                path=path,
                previous_revision=record.revision if record else None,
            )
        partial = result.truncated or download.partial
        await self._repository.save_index(
            ctx,
            file,
            text_hash=result.text_hash,
            num_chunks=len(result.chunks),
            num_pages=result.num_pages,
            partial=partial,
        )
        await self._documents.remove_other_revisions(ctx, document_id=file.document_id, keep=file.revision)
        log.info(
            "drive file indexed",
            extra={
                "fields": {
                    "file_id": file.file_id,
                    "revision": file.revision,
                    "previous_revision": record.revision if record else None,
                    "bytes": file.size,
                    "chunks": len(result.chunks),
                    "embedded": result.embedded,
                    "reused": result.reused,
                    "partial": partial,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                }
            },
        )
        saved = await self._repository.file_record(ctx, file.file_id)
        if saved is None:
            raise AICoreError("The file could not be indexed.")
        return saved, list(result.chunks)

    async def _summarize(
        self, ctx: RequestContext, file: DriveFile, record: FileRecord, chunks: list[Chunk] | None
    ) -> None:
        if chunks is None:
            chunks = await self._documents.chunks(ctx, document_id=file.document_id, revision=record.revision)
        summary = await summarize(self._llm, ctx, file.name, chunks)
        await self._repository.save_summary(ctx, file.file_id, text_hash=record.text_hash, summary=summary)


async def _until_ready(attempt: Callable[[], Awaitable[T | None]]) -> T:
    """Repeat `attempt` while the file is still being read, for at most MAX_WAIT_SECONDS."""
    deadline = time.monotonic() + MAX_WAIT_SECONDS
    while True:
        result = await attempt()
        if result is not None:
            return result
        if time.monotonic() >= deadline:
            raise ProcessingTimeoutError()
        await asyncio.sleep(POLL_SECONDS)


def _indexed(record: FileRecord | None, file: DriveFile) -> bool:
    return record is not None and record.revision == file.revision


def _summarized(record: FileRecord | None, file: DriveFile) -> bool:
    """A summary of the text indexed: a new revision with the same text (a rename) keeps it."""
    return (
        _indexed(record, file)
        and record is not None
        and record.summary is not None
        and record.summary_text_hash == record.text_hash
    )
