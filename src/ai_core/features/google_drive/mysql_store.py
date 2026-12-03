"""MySQL for the Google Drive feature. Site and user are bound from RequestContext (never passed)."""

from __future__ import annotations

from collections.abc import Sequence

from ai_core.context import RequestContext
from ai_core.datastores.tenant_repository import TenantRepository
from ai_core.features.google_drive.models import DriveFile, FileRecord
from ai_core.features.google_drive.queries import (
    DELETE_FILES,
    DRIVE_REFRESH_TOKEN,
    EXPIRED_FILES,
    FILE_RECORD,
    FILES_READ_BY,
    IS_CHAT_MEMBER,
    MARK_USED,
    SAVE_INDEX,
    SAVE_SUMMARY,
)


class DriveMySQLStore(TenantRepository):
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
            num_pages=int(row["num_pages"]) if row.get("num_pages") is not None else None,
            partial=bool(row.get("partial")),
        )

    async def save_index(
        self, ctx: RequestContext, file: DriveFile, *, text_hash: str, num_pages: int | None, partial: bool
    ) -> None:
        """Record the revision now indexed (the summary is left as it is)."""
        await self._execute(
            ctx,
            SAVE_INDEX,
            file_id=file.file_id,
            md5_checksum=file.md5_checksum,
            drive_version=file.version,
            revision=file.revision,
            text_hash=text_hash,
            num_pages=num_pages,
            partial=int(partial),
        )

    async def save_summary(self, ctx: RequestContext, file_id: str, *, text_hash: str, summary: str) -> None:
        await self._execute(ctx, SAVE_SUMMARY, file_id=file_id, text_hash=text_hash, summary=summary)

    async def mark_used(self, ctx: RequestContext, file_id: str) -> None:
        """The file was used now: its retention period starts again (at most one write an hour)."""
        await self._execute(ctx, MARK_USED, file_id=file_id)

    async def expired_files(self, *, days: int, limit: int) -> list[tuple[str, str]]:
        """(site id, file id) of files of every site unused for `days`, longest unused first. For
        the retention job only: it has no caller."""
        rows = await self._fetch_all_unscoped(EXPIRED_FILES, from_primary=True, days=days, limit=limit)
        return [(str(row["siteid"]), str(row["file_id"])) for row in rows]

    async def delete_files(self, ctx: RequestContext, file_ids: Sequence[str]) -> None:
        if file_ids:
            await self._execute(ctx, DELETE_FILES, file_ids=list(file_ids))

    async def files_read_by(self, ctx: RequestContext) -> list[str]:
        """The ids of the files whose stored copy the caller's Google account downloaded (read from
        the primary: a delete follows)."""
        rows = await self._fetch_all(ctx, FILES_READ_BY, from_primary=True)
        return [str(row["file_id"]) for row in rows]
