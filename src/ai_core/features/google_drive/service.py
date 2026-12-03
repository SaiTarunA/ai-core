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
for it (up to MAX_WAIT_SECONDS, checking access again on each round). The download stays on disk
until the summary is written: a PDF or text file is summarised from the file itself (summary.py).
Jobs live in the process (background_jobs.py); a run cut short (a restart) is started again by the next
request, without embedding again what was already written.
"""

from __future__ import annotations

import asyncio
import errno
import logging
import shutil
import tempfile
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import TypeVar

from ai_core.context import RequestContext
from ai_core.errors import (
    AICoreError,
    ConnectionRequiredError,
    FileTooLargeError,
    ProcessingTimeoutError,
    ServerBusyError,
    UnreadableDocumentError,
    UnsupportedFileTypeError,
)
from ai_core.features.google_drive.background_jobs import FileJobs
from ai_core.features.google_drive.constants import (
    DELETE_BATCH,
    INLINE_WAIT_SECONDS,
    MAX_JOBS_PER_PROCESS,
    MAX_WAIT_SECONDS,
    POLL_SECONDS,
)
from ai_core.features.google_drive.documents.models import MAX_FILE_BYTES, TOP_K, Chunk
from ai_core.features.google_drive.documents.service import DocumentService, RemovalPurge
from ai_core.features.google_drive.google_api.client import GoogleDrive
from ai_core.features.google_drive.google_api.credentials import DriveCredentials
from ai_core.features.google_drive.models import (
    Download,
    DriveFile,
    FileRecord,
    FileSearch,
    FileSummary,
    document_id,
)
from ai_core.features.google_drive.mysql_store import DriveMySQLStore
from ai_core.features.google_drive.summary import SourceFile, file_media_type, may_send_file, summarize
from ai_core.llm.gateway import LLMGateway

log = logging.getLogger("ai_core.drive")

T = TypeVar("T")

# Failures of the file itself: the same for everyone, so not retried until the file changes.
_FILE_ERRORS = (UnsupportedFileTypeError, FileTooLargeError, UnreadableDocumentError)
# A full temporary folder: answered 503 server_busy (retryable), not 500.
_DISK_FULL = frozenset({errno.ENOSPC, errno.EDQUOT})
# The temporary folder space one api worker may fill at once: its jobs, each downloading a whole file.
DOWNLOAD_SPACE_PER_WORKER = MAX_JOBS_PER_PROCESS * MAX_FILE_BYTES
_MB = 1024 * 1024


async def delete_files(
    repository: DriveMySQLStore, documents: DocumentService, ctx: RequestContext, file_ids: Sequence[str]
) -> None:
    """Deletes these files of the caller's site, DELETE_BATCH at a time: text and embeddings first,
    then the records, so a delete that fails part-way leaves the records for the next attempt."""
    for start in range(0, len(file_ids), DELETE_BATCH):
        batch = file_ids[start : start + DELETE_BATCH]
        await documents.remove(ctx, document_ids=[document_id(file_id) for file_id in batch])
        await repository.delete_files(ctx, batch)


def check_download_space(workers: int) -> None:
    """At startup: warns when the temporary folder has less free space than `workers` processes may
    fill with downloads at once. Only a warning: a full folder answers 503 server_busy."""
    folder = tempfile.gettempdir()
    free = shutil.disk_usage(folder).free
    needed = workers * DOWNLOAD_SPACE_PER_WORKER
    if free < needed:
        log.warning(
            "temporary folder has less free space than drive downloads may need",
            extra={
                "fields": {
                    "folder": folder,
                    "free_mb": free // _MB,
                    "needed_mb": needed // _MB,
                    "workers": workers,
                }
            },
        )


class DriveService:
    def __init__(
        self,
        repository: DriveMySQLStore,
        credentials: DriveCredentials,
        google: GoogleDrive,
        documents: DocumentService,
        llm: LLMGateway,
        jobs: FileJobs,
        purge: RemovalPurge | None = None,
    ) -> None:
        """`purge`: one per process; after a disconnect it purges the deleted text and vectors from
        the index (None: the retention job's next run does, within 6 hours)."""
        self._repository = repository
        self._credentials = credentials
        self._google = google
        self._documents = documents
        self._llm = llm
        self._jobs = jobs
        self._purge = purge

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

    async def delete_user_data(self, ctx: RequestContext) -> int:
        """The caller disconnected Drive: every file whose stored copy their Google account
        downloaded (`read_by`) is deleted for the whole site (record, summary, text, embeddings).
        Others in the site who use one get it read again with their own account; files the caller
        only used, read by someone else's account, stay. Returns the number of files. Idempotent:
        each file's record goes last, so a call that failed part-way finds the rest again."""
        self._credentials.forget(ctx)  # this process's cached access token (Google revokes the rest)
        file_ids = await self._repository.files_read_by(ctx)
        await delete_files(self._repository, self._documents, ctx, file_ids)
        log.info("drive data of a user deleted", extra={"fields": {"files": len(file_ids)}})
        if file_ids and self._purge is not None:
            self._purge.schedule(self._documents)  # off the index's disk and memory, in the background
        return len(file_ids)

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
            raise FileTooLargeError(f"The file is larger than {MAX_FILE_BYTES // _MB} MB.")
        await self._repository.mark_used(ctx, file.file_id)  # its retention period starts again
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
        """The background work: index the file's current revision if needed, then summarise it.
        The file is downloaded to index it, or, already indexed, when its summary may read the file
        itself (summary.may_send_file); the download is kept until the summary is written."""
        try:
            async with self._jobs.slot(), AsyncExitStack() as stack:
                record = await self._repository.file_record(ctx, file.file_id)
                chunks: list[Chunk] | None = None
                download: tuple[Path, Download] | None = None
                if not _indexed(record, file) or self._summary_reads_file(record, file, file.filename):
                    download = await stack.enter_async_context(self._downloaded(file, token))
                    if not _indexed(record, file):
                        record, chunks = await self._index(ctx, file, *download, record)
                assert record is not None
                indexed.set()
                if _summarized(record, file):
                    return
                source = None
                if download is not None and self._summary_reads_file(record, file, download[1].filename):
                    media_type = file_media_type(download[1].filename)
                    assert media_type is not None
                    source = SourceFile(download[0], media_type, record.num_pages)
                await self._summarize(ctx, file, record, chunks, source)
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

    def _summary_reads_file(self, record: FileRecord | None, file: DriveFile, filename: str | None) -> bool:
        """The summary is still to write and may read the file itself (known before downloading,
        from the stored record, so a file that cannot be sent is not downloaded again)."""
        return (
            record is not None
            and not _summarized(record, file)
            and may_send_file(self._llm, filename, partial=record.partial, num_pages=record.num_pages)
        )

    @asynccontextmanager
    async def _downloaded(self, file: DriveFile, token: str) -> AsyncGenerator[tuple[Path, Download], None]:
        """The file's content in a temporary folder, deleted when the block ends, also on failure
        (docs/google_drive/README.md §5). A full temporary folder answers 503 server_busy."""
        try:
            with tempfile.TemporaryDirectory(prefix="ai-core-drive-") as folder:
                path = Path(folder) / "file"
                download = await self._google.download(token, file, path, max_bytes=MAX_FILE_BYTES)
                yield path, download
        except OSError as exc:
            if exc.errno not in _DISK_FULL:
                raise
            log.error(
                "temporary folder full, file not read",
                extra={"fields": {"file_id": file.file_id, "bytes": file.size}},
            )
            raise ServerBusyError() from None  # not remembered as the file's failure: retried next time

    async def _index(
        self, ctx: RequestContext, file: DriveFile, path: Path, download: Download, record: FileRecord | None
    ) -> tuple[FileRecord, list[Chunk]]:
        started = time.perf_counter()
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
            ctx, file, text_hash=result.text_hash, num_pages=result.num_pages, partial=partial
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
        self,
        ctx: RequestContext,
        file: DriveFile,
        record: FileRecord,
        chunks: list[Chunk] | None = None,
        source: SourceFile | None = None,
    ) -> None:
        """`source`: the downloaded file, which the summary may read instead of its text."""
        if chunks is None:
            chunks = await self._documents.chunks(ctx, document_id=file.document_id, revision=record.revision)
        summary = await summarize(self._llm, ctx, file.name, chunks, source=source)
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
