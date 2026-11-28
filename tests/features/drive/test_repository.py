"""The Drive repository's SQL: the site and user always come from the caller's token."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from ai_core.features.drive.models import DriveFile
from ai_core.features.drive.repository import DriveRepository
from tests.fakes import FakeMySQL, make_ctx

CTX = make_ctx(site_id="7", archive_id="1001")
FILE = DriveFile(
    file_id="1aBcD_efGhIjKlMn",
    name="Handbook.pdf",
    mime_type="application/pdf",
    md5_checksum="9e107d9d372bb6826bd81d3542a419d6",
    version=57,
    modified_time=datetime(2026, 11, 20, 10, 15, tzinfo=UTC),
    size=11,
)


def _params(mysql: FakeMySQL) -> dict[str, Any]:
    return mysql.calls[-1][2]


async def test_membership_and_connection_are_the_callers_own() -> None:
    mysql = FakeMySQL([{"refresh_token": "gAAAA..."}])
    repository = DriveRepository(mysql)

    assert await repository.is_chat_member(CTX, 42)
    assert _params(mysql) == {"chat_id": 42, "archive_id": "1001"}
    assert await repository.refresh_token(CTX) == "gAAAA..."
    assert _params(mysql) == {"archive_id": "1001", "site_id": "7"}


async def test_writes_are_scoped_to_the_callers_site() -> None:
    mysql = FakeMySQL()
    repository = DriveRepository(mysql)

    await repository.save_index(CTX, FILE, text_hash="h" * 64, num_chunks=12, num_pages=3, partial=True)
    saved = _params(mysql)
    assert saved["site_id"] == "7" and saved["revision"] == FILE.revision and saved["partial"] == 1
    assert (saved["name"], saved["mime_type"]) == ("Handbook.pdf", "application/pdf")
    assert (saved["md5_checksum"], saved["drive_version"]) == (FILE.md5_checksum, 57)
    assert saved["modified_time"] == datetime(2026, 11, 20, 10, 15)  # naive UTC for DATETIME


async def test_a_file_record_is_read_from_the_primary_and_mapped() -> None:
    row = {
        "revision": FILE.revision,
        "text_hash": "h" * 64,
        "summary": "- Leave is 24 days.",
        "summary_text_hash": "h" * 64,
    }
    mysql = FakeMySQL([row])

    record = await DriveRepository(mysql).file_record(CTX, FILE.file_id)

    assert record is not None and record.summary == "- Leave is 24 days." and record.revision == FILE.revision
    assert _params(mysql) == {"file_id": FILE.file_id, "site_id": "7"}
