"""MySQL for the Google Drive feature. Site and user are bound from RequestContext (never passed)."""

from __future__ import annotations

from datetime import UTC

from ai_core.context import RequestContext
from ai_core.datastores.tenant_repository import TenantRepository
from ai_core.features.drive.models import DriveFile, FileRecord
from ai_core.features.drive.queries import (
    DRIVE_REFRESH_TOKEN,
    FILE_RECORD,
    IS_CHAT_MEMBER,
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
            revision=str(row["revision"]),
            text_hash=str(row["text_hash"]),
            summary=row.get("summary"),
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
        """Record the revision now indexed, with the file's metadata (the summary is left as it is)."""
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

    async def save_summary(self, ctx: RequestContext, file_id: str, *, text_hash: str, summary: str) -> None:
        await self._execute(ctx, SAVE_SUMMARY, file_id=file_id, text_hash=text_hash, summary=summary)
