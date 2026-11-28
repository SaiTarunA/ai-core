"""In-memory stand-ins for the Drive feature's MySQL tables and for Google."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet

from ai_core.config import GoogleSettings
from ai_core.context import RequestContext
from ai_core.errors import ConnectionRequiredError, NotFoundError
from ai_core.features.drive.constants import JOB_LEASE_SECONDS
from ai_core.features.drive.google import NOT_FOUND
from ai_core.features.drive.models import Download, DriveFile, DriveJob, FileRecord

FERNET_KEY = Fernet.generate_key()
GOOGLE = GoogleSettings(
    client_id="client", client_secret="secret", token_encryption_keys=[FERNET_KEY.decode()]
)


def encrypted(refresh_token: str) -> str:
    return Fernet(FERNET_KEY).encrypt(refresh_token.encode()).decode()


class InMemoryDriveRepository:
    """`DriveRepository` over dicts: chat members, Drive connections, file records, chat links and
    jobs (with the same claim rules as the SQL: no live lease, no retrying a fault of the file)."""

    def __init__(self) -> None:
        self.members: set[tuple[str, str, int]] = set()  # site, archive id, chat id
        self.connections: dict[tuple[str, str], str] = {}  # site, archive id -> encrypted token
        self.records: dict[tuple[str, str], FileRecord] = {}
        self.chats: dict[tuple[str, str], dict[int, str]] = {}  # chat id -> who shared it first
        self.jobs: dict[tuple[str, str], dict[str, Any]] = {}
        self.retry_failed_after = 0.0  # seconds; the SQL uses RETRY_FAILED_AFTER_SECONDS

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
            file_id=file.file_id,
            name=file.name,
            mime_type=file.mime_type,
            md5_checksum=file.md5_checksum,
            drive_version=file.version,
            revision=file.revision,
            text_hash=text_hash,
            num_chunks=num_chunks,
            partial=partial,
            summary=old.summary if old else None,
            summary_revision=old.summary_revision if old else None,
            summary_text_hash=old.summary_text_hash if old else None,
        )

    async def save_summary(
        self, ctx: RequestContext, file_id: str, *, revision: str, text_hash: str, summary: str
    ) -> None:
        old = self.records[(ctx.site_id, file_id)]
        self.records[(ctx.site_id, file_id)] = replace(
            old, summary=summary, summary_revision=revision, summary_text_hash=text_hash
        )

    async def link_chat(self, ctx: RequestContext, file_id: str, chat_id: int) -> None:
        self.chats.setdefault((ctx.site_id, file_id), {}).setdefault(chat_id, ctx.archive_id)

    async def chat_count(self, ctx: RequestContext, file_id: str) -> int:
        return len(self.chats.get((ctx.site_id, file_id), {}))

    async def job(self, ctx: RequestContext, file_id: str) -> DriveJob | None:
        row = self.jobs.get((ctx.site_id, file_id))
        if row is None:
            return None
        now = time.monotonic()
        return DriveJob(
            revision=row["revision"],
            status=row["status"],
            stage=row["stage"],
            done=row["done"],
            total=row["total"],
            error_code=row["error_code"],
            error_message=row["error_message"],
            retryable=row["retryable"],
            leased=row["lease_until"] > now,
            retry_due=row["updated_at"] < now - self.retry_failed_after,
        )

    async def claim_job(self, ctx: RequestContext, file_id: str, revision: str, owner: str) -> bool:
        now = time.monotonic()
        row = self.jobs.setdefault((ctx.site_id, file_id), _new_job(revision))
        if row["status"] == "running" and row["lease_until"] >= now:
            return False  # another process works on it
        if row["status"] == "failed" and row["revision"] == revision:
            if not row["retryable"] or row["updated_at"] > now - self.retry_failed_after:
                return False
        row |= {
            "revision": revision,
            "status": "running",
            "stage": "queued",
            "done": 0,
            "total": 0,
            "error_code": None,
            "error_message": None,
            "retryable": False,
            "owner": owner,
            "lease_until": now + JOB_LEASE_SECONDS,
            "updated_at": now,
        }
        return True

    async def job_progress(
        self, ctx: RequestContext, file_id: str, owner: str, *, stage: str, done: int, total: int
    ) -> None:
        row = self.jobs[(ctx.site_id, file_id)]
        if row["owner"] == owner and row["status"] == "running":
            now = time.monotonic()
            row |= {"stage": stage, "done": done, "total": total, "lease_until": now + JOB_LEASE_SECONDS}
            row["updated_at"] = now

    async def job_done(self, ctx: RequestContext, file_id: str, owner: str) -> None:
        row = self.jobs[(ctx.site_id, file_id)]
        if row["owner"] == owner:
            row |= {"status": "done", "stage": "", "updated_at": time.monotonic()}

    async def job_failed(
        self, ctx: RequestContext, file_id: str, owner: str, *, code: str, message: str, retryable: bool
    ) -> None:
        row = self.jobs[(ctx.site_id, file_id)]
        if row["owner"] == owner:
            row |= {"status": "failed", "error_code": code, "error_message": message, "retryable": retryable}
            row["updated_at"] = time.monotonic()


def _new_job(revision: str) -> dict[str, Any]:
    return {
        "revision": revision,
        "status": "new",
        "stage": "",
        "done": 0,
        "total": 0,
        "error_code": None,
        "error_message": None,
        "retryable": False,
        "owner": None,
        "lease_until": 0.0,
        "updated_at": 0.0,
    }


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
