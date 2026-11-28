"""Google Drive files in chats: a file's summary, and the parts of it that match a question.

Every request is checked, in this order, before any data is read:
1. the caller is a member of the chat (Streams);
2. the caller's own Google account can open the file now (Drive, with their stored connection).
Summaries and indexes are kept once per site and file and shared by every chat it is shared in, so
these checks, not the cache, decide who sees them.

A file is read again only when Drive says its content changed: its md5 (uploaded files) or its
version (Google Docs, Sheets, Slides) differs from the revision indexed. Then only chunks whose text
changed are embedded, and the summary is written again only if the text changed (a Google Doc's
version also moves on renames and shares).

Reading a file (download, read, embed, summarise) runs in the background, and the request waits
for it (up to MAX_WAIT_SECONDS, checking access again on each round). A MySQL lease keeps one
process per file; progress is saved as it goes, and a run cut short (a restart) is picked up by the
next request without embedding again what was done.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeVar

from ai_core.context import RequestContext
from ai_core.errors import (
    AICoreError,
    ConnectionRequiredError,
    FileTooLargeError,
    NotFoundError,
    ProcessingTimeoutError,
    UnreadableDocumentError,
    UnsupportedFileTypeError,
)
from ai_core.features.documents.models import MAX_FILE_BYTES, TOP_K, Chunk
from ai_core.features.documents.service import DocumentService
from ai_core.features.drive.constants import (
    INLINE_WAIT_SECONDS,
    JOB_LEASE_SECONDS,
    MAX_WAIT_SECONDS,
    POLL_SECONDS,
    PROGRESS_EVERY_SECONDS,
)
from ai_core.features.drive.credentials import DriveCredentials
from ai_core.features.drive.google import GoogleDrive
from ai_core.features.drive.jobs import FileJobs
from ai_core.features.drive.models import (
    DriveFile,
    DriveJob,
    FileProgress,
    FileRecord,
    FileSearch,
    FileSummary,
)
from ai_core.features.drive.repository import DriveRepository
from ai_core.features.drive.summary import summarize
from ai_core.llm.gateway import LLMGateway

log = logging.getLogger("ai_core.drive")

T = TypeVar("T")

# Failures of the file itself: the same for everyone, so not retried until the file changes.
_FILE_ERRORS: dict[str, type[AICoreError]] = {
    error.code: error for error in (UnsupportedFileTypeError, FileTooLargeError, UnreadableDocumentError)
}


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

    async def _summary(self, ctx: RequestContext, chat_id: int, file_id: str) -> FileSummary | FileProgress:
        """One round: the summary, or how far the work on the file got."""
        file, token = await self._open(ctx, chat_id, file_id)
        record = await self._repository.file_record(ctx, file.file_id)
        if not _summarized(record, file):
            progress = await self._work(ctx, file, token, indexed_only=False)
            record = await self._repository.file_record(ctx, file.file_id)
            if progress and not _summarized(record, file):
                return progress
        if record is None or record.summary is None:
            raise AICoreError("The summary could not be written.")
        chats = await self._repository.chat_count(ctx, file.file_id)
        return FileSummary(file, record.summary, chats, record.partial)

    async def _search(
        self, ctx: RequestContext, chat_id: int, file_id: str, query: str, top_k: int
    ) -> FileSearch | FileProgress:
        """One round: the matching parts, or how far the work on the file got."""
        file, token = await self._open(ctx, chat_id, file_id)
        record = await self._repository.file_record(ctx, file.file_id)
        if not _indexed(record, file):
            progress = await self._work(ctx, file, token, indexed_only=True)
            record = await self._repository.file_record(ctx, file.file_id)
            if progress and not _indexed(record, file):  # indexed meanwhile (here or elsewhere): search
                return progress
        if record is None:
            raise AICoreError("The file could not be indexed.")
        passages = await self._documents.search(
            ctx, document_id=file.document_id, revision=record.revision, query=query, top_k=top_k
        )
        chats = await self._repository.chat_count(ctx, file.file_id)
        return FileSearch(file, passages, chats, record.partial)

    async def _open(self, ctx: RequestContext, chat_id: int, file_id: str) -> tuple[DriveFile, str]:
        """The checks every request passes before anything is read (see the module docstring)."""
        if not await self._repository.is_chat_member(ctx, chat_id):
            raise NotFoundError("The chat was not found.")  # not saying whether it exists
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
        await self._repository.link_chat(ctx, file.file_id, chat_id)
        return file, token

    async def _work(
        self, ctx: RequestContext, file: DriveFile, token: str, *, indexed_only: bool
    ) -> FileProgress | None:
        """Start or join the background work on the file, and wait for it a little. None when what
        the caller needs is done; otherwise how far the work got."""
        job = self._jobs.get(ctx, file.file_id)
        if job is None:
            stored = await self._repository.job(ctx, file.file_id)
            if (
                stored
                and stored.status == "failed"
                and stored.revision == file.revision
                and not stored.retryable
            ):
                raise _FILE_ERRORS.get(stored.error_code or "", UnreadableDocumentError)(stored.error_message)
            owner = uuid.uuid4().hex
            if await self._repository.claim_job(ctx, file.file_id, file.revision, owner):
                job = self._jobs.start(
                    ctx, file.file_id, lambda indexed: self._process(ctx, file, token, owner, indexed)
                )
        if job is not None and await self._jobs.wait(
            job, indexed_only=indexed_only, timeout=INLINE_WAIT_SECONDS
        ):
            return None
        # Still running here, or in another process (or waiting to retry after a passing failure).
        stored = await self._repository.job(ctx, file.file_id)
        if stored is not None and stored.status == "done" and stored.revision == file.revision:
            return None
        return _progress(file, stored)

    async def _process(
        self, ctx: RequestContext, file: DriveFile, token: str, owner: str, indexed: asyncio.Event
    ) -> None:
        """The background work: index the file's current revision if needed, then summarise it."""
        progress = _JobProgress(self._repository, ctx, file.file_id, owner)
        keep_alive = asyncio.create_task(progress.keep_alive())
        try:
            async with self._jobs.slot():
                record = await self._repository.file_record(ctx, file.file_id)
                chunks: list[Chunk] | None = None
                if not _indexed(record, file):
                    record, chunks = await self._index(ctx, file, token, record, progress)
                indexed.set()
                if not _summarized(record, file):
                    await progress.update("summarising", 0, 0, force=True)
                    await self._summarize(ctx, file, record, chunks)
            await self._repository.job_done(ctx, file.file_id, owner)
        except Exception as exc:
            await self._failed(ctx, file, owner, exc)
            raise
        finally:
            keep_alive.cancel()

    async def _index(
        self,
        ctx: RequestContext,
        file: DriveFile,
        token: str,
        record: FileRecord | None,
        progress: _JobProgress,
    ) -> tuple[FileRecord, list[Chunk]]:
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="ai-core-drive-") as folder:
            path = Path(folder) / "file"
            await progress.update("downloading", 0, file.size or 0, force=True)
            download = await self._google.download(token, file, path, max_bytes=MAX_FILE_BYTES)
            result = await self._documents.index(
                ctx,
                document_id=file.document_id,
                revision=file.revision,
                filename=download.filename,
                path=path,
                previous_revision=record.revision if record else None,
                progress=progress.update,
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
        if record.summary is not None and record.summary_text_hash == record.text_hash:
            # A new revision with the same text (a rename, a new share): the summary still holds.
            summary = record.summary
        else:
            if chunks is None:
                chunks = await self._documents.chunks(
                    ctx, document_id=file.document_id, revision=record.revision
                )
            summary = await summarize(self._llm, ctx, file.name, chunks)
        await self._repository.save_summary(
            ctx, file.file_id, revision=file.revision, text_hash=record.text_hash, summary=summary
        )

    async def _failed(self, ctx: RequestContext, file: DriveFile, owner: str, error: Exception) -> None:
        """Record why the work failed: a fault of the file waits for the file to change; anything
        else (Google or OpenAI busy, the user's own Drive access) is retried by a later request."""
        if isinstance(error, AICoreError):
            code, message = error.code, error.message
        else:
            log.error(
                "drive file processing failed", exc_info=error, extra={"fields": {"file_id": file.file_id}}
            )
            code, message = "internal_error", "Processing the file failed."
        try:
            await self._repository.job_failed(
                ctx, file.file_id, owner, code=code, message=message, retryable=code not in _FILE_ERRORS
            )
        except Exception:
            log.exception("drive job failure not saved", extra={"fields": {"file_id": file.file_id}})


class _JobProgress:
    """Saves how far the work got (at most every PROGRESS_EVERY_SECONDS) and keeps the job's lease."""

    def __init__(self, repository: DriveRepository, ctx: RequestContext, file_id: str, owner: str) -> None:
        self._repository, self._ctx, self._file_id, self._owner = repository, ctx, file_id, owner
        self._state = ("queued", 0, 0)
        self._saved_at = 0.0

    async def update(self, stage: str, done: int, total: int, *, force: bool = False) -> None:
        self._state = (stage, done, total)
        if force or time.monotonic() - self._saved_at >= PROGRESS_EVERY_SECONDS:
            await self._save()

    async def keep_alive(self) -> None:
        """Renew the lease while the work runs, even when nothing new is reported."""
        while True:
            await asyncio.sleep(JOB_LEASE_SECONDS / 3)
            try:
                await self._save()
            except Exception:
                log.warning("drive job lease not renewed", extra={"fields": {"file_id": self._file_id}})

    async def _save(self) -> None:
        self._saved_at = time.monotonic()
        stage, done, total = self._state
        await self._repository.job_progress(
            self._ctx, self._file_id, self._owner, stage=stage, done=done, total=total
        )


async def _until_ready(attempt: Callable[[], Awaitable[T | FileProgress]]) -> T:
    """Repeat `attempt` while the file is still being read, for at most MAX_WAIT_SECONDS."""
    deadline = time.monotonic() + MAX_WAIT_SECONDS
    while True:
        result = await attempt()
        if not isinstance(result, FileProgress):
            return result
        if time.monotonic() >= deadline:
            raise ProcessingTimeoutError()
        await asyncio.sleep(POLL_SECONDS)


def _indexed(record: FileRecord | None, file: DriveFile) -> bool:
    return record is not None and record.revision == file.revision


def _summarized(record: FileRecord | None, file: DriveFile) -> bool:
    return (
        _indexed(record, file)
        and record is not None
        and record.summary is not None
        and (record.summary_revision == file.revision)
    )


def _progress(file: DriveFile, job: DriveJob | None) -> FileProgress:
    if job is None or job.revision != file.revision or job.status != "running":
        return FileProgress(file, "queued", 0, 0)  # just claimed elsewhere, or waiting to retry
    return FileProgress(file, job.stage or "queued", job.done, job.total)
