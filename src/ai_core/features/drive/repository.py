"""MySQL for the Google Drive feature. Site and user are bound from RequestContext (never passed)."""

from __future__ import annotations

from datetime import UTC

from ai_core.context import RequestContext
from ai_core.datastores.tenant_repository import TenantRepository
from ai_core.features.drive.constants import JOB_LEASE_SECONDS, RETRY_FAILED_AFTER_SECONDS
from ai_core.features.drive.models import DriveFile, DriveJob, FileRecord
from ai_core.features.drive.queries import (
    CHAT_COUNT,
    CLAIM_JOB,
    DRIVE_REFRESH_TOKEN,
    FILE_RECORD,
    IS_CHAT_MEMBER,
    JOB,
    JOB_DONE,
    JOB_FAILED,
    JOB_PROGRESS,
    LINK_CHAT,
    NEW_JOB,
    SAVE_INDEX,
    SAVE_SUMMARY,
)


class DriveRepository(TenantRepository):
    async def is_chat_member(self, ctx: RequestContext, chat_id: int) -> bool:
        return await self._fetch_one(ctx, IS_CHAT_MEMBER, chat_id=chat_id) is not None

    async def refresh_token(self, ctx: RequestContext) -> str | None:
        """The caller's Drive refresh token, as stored (encrypted), or None if not connected."""
        row = await self._fetch_one(ctx, DRIVE_REFRESH_TOKEN)
        return str(row["refresh_token"]) if row and row.get("refresh_token") else None

    async def file_record(self, ctx: RequestContext, file_id: str) -> FileRecord | None:
        """Read from the primary: the record changes while a file is processed."""
        row = await self._fetch_one(ctx, FILE_RECORD, from_primary=True, file_id=file_id)
        if row is None:
            return None
        return FileRecord(
            file_id=str(row["file_id"]),
            name=str(row["name"]),
            mime_type=str(row["mime_type"]),
            md5_checksum=row.get("md5_checksum"),
            drive_version=None if row.get("drive_version") is None else int(row["drive_version"]),
            revision=str(row["revision"]),
            text_hash=str(row["text_hash"]),
            num_chunks=int(row["num_chunks"]),
            partial=bool(row.get("partial")),
            summary=row.get("summary"),
            summary_revision=row.get("summary_revision"),
            summary_text_hash=row.get("summary_text_hash"),
        )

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
        """Record the revision now indexed (the summary columns are left as they are)."""
        modified = file.modified_time.astimezone(UTC).replace(tzinfo=None) if file.modified_time else None
        await self._execute(
            ctx,
            SAVE_INDEX,
            file_id=file.file_id,
            name=file.name[:1024],
            mime_type=file.mime_type,
            md5_checksum=file.md5_checksum,
            drive_version=file.version,
            modified_time=modified,
            revision=file.revision,
            text_hash=text_hash,
            num_chunks=num_chunks,
            num_pages=num_pages,
            partial=int(partial),
        )

    async def save_summary(
        self, ctx: RequestContext, file_id: str, *, revision: str, text_hash: str, summary: str
    ) -> None:
        await self._execute(
            ctx, SAVE_SUMMARY, file_id=file_id, revision=revision, text_hash=text_hash, summary=summary
        )

    async def link_chat(self, ctx: RequestContext, file_id: str, chat_id: int) -> None:
        """Record that the file is shared in the chat (once per chat; the caller as the sharer)."""
        await self._execute(ctx, LINK_CHAT, file_id=file_id, chat_id=chat_id)

    async def chat_count(self, ctx: RequestContext, file_id: str) -> int:
        row = await self._fetch_one(ctx, CHAT_COUNT, from_primary=True, file_id=file_id)
        return int(row["chats"]) if row else 0

    # -- background work on a file ----------------------------------------------------------

    async def job(self, ctx: RequestContext, file_id: str) -> DriveJob | None:
        row = await self._fetch_one(
            ctx, JOB, from_primary=True, file_id=file_id, retry_after=RETRY_FAILED_AFTER_SECONDS
        )
        if row is None:
            return None
        return DriveJob(
            revision=str(row["revision"]),
            status=str(row["status"]),
            stage=str(row.get("stage") or ""),
            done=int(row.get("done") or 0),
            total=int(row.get("total") or 0),
            error_code=row.get("error_code"),
            error_message=row.get("error_message"),
            retryable=bool(row.get("retryable")),
            leased=bool(row.get("leased")),
            retry_due=bool(row.get("retry_due")),
        )

    async def claim_job(self, ctx: RequestContext, file_id: str, revision: str, owner: str) -> bool:
        """Take the work on the file for this process (`owner`), unless another one has it."""
        await self._execute(ctx, NEW_JOB, file_id=file_id, revision=revision)
        claimed = await self._execute(
            ctx,
            CLAIM_JOB,
            file_id=file_id,
            revision=revision,
            owner=owner,
            lease=JOB_LEASE_SECONDS,
            retry_after=RETRY_FAILED_AFTER_SECONDS,
        )
        return claimed.rowcount == 1

    async def job_progress(
        self, ctx: RequestContext, file_id: str, owner: str, *, stage: str, done: int, total: int
    ) -> None:
        await self._execute(
            ctx,
            JOB_PROGRESS,
            file_id=file_id,
            owner=owner,
            stage=stage,
            done=done,
            total=total,
            lease=JOB_LEASE_SECONDS,
        )

    async def job_done(self, ctx: RequestContext, file_id: str, owner: str) -> None:
        await self._execute(ctx, JOB_DONE, file_id=file_id, owner=owner)

    async def job_failed(
        self, ctx: RequestContext, file_id: str, owner: str, *, code: str, message: str, retryable: bool
    ) -> None:
        await self._execute(
            ctx,
            JOB_FAILED,
            file_id=file_id,
            owner=owner,
            error_code=code[:64],
            error_message=message[:512],
            retryable=int(retryable),
        )
