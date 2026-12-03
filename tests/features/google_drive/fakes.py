"""In-memory stand-ins for the Drive feature's MySQL tables and for Google."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet

from ai_core.config import GoogleSettings
from ai_core.context import RequestContext
from ai_core.errors import ConnectionRequiredError, NotFoundError
from ai_core.features.google_drive.google_api.client import NOT_FOUND
from ai_core.features.google_drive.models import Download, DriveFile, FileRecord

FERNET_KEY = Fernet.generate_key()
GOOGLE = GoogleSettings(
    client_id="client", client_secret="secret", token_encryption_keys=[FERNET_KEY.decode()]
)


def encrypted(refresh_token: str) -> str:
    return Fernet(FERNET_KEY).encrypt(refresh_token.encode()).decode()


class InMemoryDriveMySQLStore:
    """`DriveMySQLStore` over dicts: chat members, Drive connections and file records."""

    def __init__(self) -> None:
        self.members: set[tuple[str, str, int]] = set()  # site, archive id, chat id
        self.connections: dict[tuple[str, str], str] = {}  # site, archive id -> encrypted token
        self.records: dict[tuple[str, str], FileRecord] = {}
        self.saved: dict[tuple[str, str], dict[str, Any]] = {}  # metadata written with each index
        self.last_used: dict[tuple[str, str], datetime] = {}
        self.read_by: dict[tuple[str, str], str] = {}  # site, file id -> archive id that downloaded it
        self.delete_calls = 0  # DELETE statements (each may name many files)
        self.now = datetime(2026, 12, 1, tzinfo=UTC)  # the clock: tests move it on

    def connect(self, ctx: RequestContext, refresh_token: str, *chat_ids: int) -> None:
        self.connections[(ctx.site_id, ctx.archive_id)] = encrypted(refresh_token)
        self.members |= {(ctx.site_id, ctx.archive_id, chat_id) for chat_id in chat_ids}

    async def is_chat_member(self, ctx: RequestContext, chat_id: int) -> bool:
        return (ctx.site_id, ctx.archive_id, chat_id) in self.members

    async def refresh_token(self, ctx: RequestContext) -> str | None:
        return self.connections.get((ctx.site_id, ctx.archive_id))

    async def file_record(self, ctx: RequestContext, file_id: str) -> FileRecord | None:
        return self.records.get((ctx.site_id, file_id))

    async def save_index(
        self, ctx: RequestContext, file: DriveFile, *, text_hash: str, num_pages: int | None, partial: bool
    ) -> None:
        self.saved[(ctx.site_id, file.file_id)] = {"file": file, "num_pages": num_pages, "partial": partial}
        old = self.records.get((ctx.site_id, file.file_id))
        self.last_used[(ctx.site_id, file.file_id)] = self.now
        self.read_by[(ctx.site_id, file.file_id)] = ctx.archive_id
        self.records[(ctx.site_id, file.file_id)] = FileRecord(
            revision=file.revision,
            text_hash=text_hash,
            summary=old.summary if old else None,
            summary_text_hash=old.summary_text_hash if old else None,
            num_pages=num_pages,
            partial=partial,
        )

    async def save_summary(self, ctx: RequestContext, file_id: str, *, text_hash: str, summary: str) -> None:
        old = self.records[(ctx.site_id, file_id)]
        self.records[(ctx.site_id, file_id)] = replace(old, summary=summary, summary_text_hash=text_hash)

    async def mark_used(self, ctx: RequestContext, file_id: str) -> None:
        key = (ctx.site_id, file_id)
        if key in self.last_used and self.last_used[key] < self.now - timedelta(hours=1):
            self.last_used[key] = self.now

    async def expired_files(self, *, days: int, limit: int) -> list[tuple[str, str]]:
        cutoff = self.now - timedelta(days=days)
        expired = sorted((used, key) for key, used in self.last_used.items() if used < cutoff)
        return [key for _, key in expired[:limit]]

    async def files_read_by(self, ctx: RequestContext) -> list[str]:
        return sorted(
            f for (site, f), reader in self.read_by.items() if (site, reader) == (ctx.site_id, ctx.archive_id)
        )

    async def delete_files(self, ctx: RequestContext, file_ids: Sequence[str]) -> None:
        self.delete_calls += 1
        for file_id in file_ids:
            for table in (self.records, self.saved, self.last_used, self.read_by):
                table.pop((ctx.site_id, file_id), None)


class FakeGoogle:
    """`GoogleDrive` over a dict of files. A file may list the access tokens allowed to open it;
    `gate` (when set) holds every download until it is set, like a slow, large file."""

    def __init__(self) -> None:
        self.files: dict[str, tuple[DriveFile, bytes]] = {}
        self.allowed: dict[str, set[str]] = {}  # file id -> access tokens that may open it
        self.tokens: dict[str, str] = {}  # refresh token -> access token
        self.token_calls = 0
        self.metadata_calls = 0
        self.downloads = 0
        self.refuse_access_tokens: set[str] = set()  # Google answers 401 to these
        self.gate: asyncio.Event | None = None
        self.partial_exports: set[str] = set()  # files whose export comes back partial (Sheet as CSV)

    def put(
        self,
        file_id: str,
        name: str,
        mime_type: str,
        data: bytes,
        *,
        md5: str | None = None,
        version: int = 1,
        size: int | None = None,
    ) -> DriveFile:
        google_file = mime_type.startswith("application/vnd.google-apps")
        file = DriveFile(
            file_id=file_id,
            name=name,
            mime_type=mime_type,
            md5_checksum=md5,
            version=version,
            modified_time=datetime(2026, 11, 20, 10, 15, tzinfo=UTC),
            size=size if size is not None else (None if google_file else len(data)),
        )
        self.files[file_id] = (file, data)
        return file

    async def access_token(self, refresh_token: str) -> tuple[str, int]:
        self.token_calls += 1
        if refresh_token not in self.tokens:
            raise ConnectionRequiredError("Google Drive access has expired or was revoked.")
        return self.tokens[refresh_token], 3600

    async def get_file(self, token: str, file_id: str) -> DriveFile:
        self.metadata_calls += 1
        if token in self.refuse_access_tokens:
            raise ConnectionRequiredError("Google Drive access has expired or was revoked.")
        allowed = self.allowed.get(file_id)
        if file_id not in self.files or (allowed is not None and token not in allowed):
            raise NotFoundError(NOT_FOUND)
        return self.files[file_id][0]

    async def download(self, token: str, file: DriveFile, path: Path, *, max_bytes: int) -> Download:
        self.downloads += 1
        if self.gate is not None:
            await self.gate.wait()
        path.write_bytes(self.files[file.file_id][1])
        assert file.filename is not None
        if file.file_id in self.partial_exports:  # like a Sheet past Google's export limit: its CSV
            return Download(f"{file.name}.csv", partial=True)
        return Download(file.filename, partial=False)
