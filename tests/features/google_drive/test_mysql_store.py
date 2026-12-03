"""The Drive repository's SQL: the site and user always come from the caller's token."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from ai_core.features.google_drive.models import DriveFile
from ai_core.features.google_drive.mysql_store import DriveMySQLStore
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
    repository = DriveMySQLStore(mysql)

    assert await repository.is_chat_member(CTX, 42)
    assert _params(mysql) == {"chat_id": 42, "archive_id": "1001"}
    assert await repository.refresh_token(CTX) == "gAAAA..."
    assert _params(mysql) == {"archive_id": "1001", "site_id": "7"}


async def test_writes_are_scoped_to_the_callers_site() -> None:
    mysql = FakeMySQL()
    repository = DriveMySQLStore(mysql)

    await repository.save_index(CTX, FILE, text_hash="h" * 64, num_pages=3, partial=True)
    assert _params(mysql) == {
        "site_id": "7",
        "archive_id": "1001",  # read_by: the caller
        "file_id": FILE.file_id,
        "md5_checksum": FILE.md5_checksum,
        "drive_version": 57,
        "revision": FILE.revision,
        "text_hash": "h" * 64,
        "num_pages": 3,
        "partial": 1,
    }


async def test_a_file_record_is_read_from_the_primary_and_mapped() -> None:
    row = {
        "revision": FILE.revision,
        "text_hash": "h" * 64,
        "summary": "- Leave is 24 days.",
        "summary_text_hash": "h" * 64,
        "num_pages": 12,
        "partial": 1,
    }
    mysql = FakeMySQL([row])

    record = await DriveMySQLStore(mysql).file_record(CTX, FILE.file_id)

    assert record is not None and record.summary == "- Leave is 24 days." and record.revision == FILE.revision
    assert record.num_pages == 12 and record.partial is True  # decide whether a summary may send the file
    assert _params(mysql) == {"file_id": FILE.file_id, "site_id": "7"}


async def test_retention_lists_across_sites_but_deletes_and_marks_within_one() -> None:
    mysql = FakeMySQL([{"siteid": "7", "file_id": FILE.file_id}, {"siteid": "8", "file_id": "f2"}])
    repository = DriveMySQLStore(mysql)

    assert await repository.expired_files(days=30, limit=500) == [("7", FILE.file_id), ("8", "f2")]
    assert _params(mysql) == {"days": 30, "limit": 500}  # ids only, no caller to bind
    await repository.delete_files(CTX, [FILE.file_id, "f2"])
    assert _params(mysql) == {"file_ids": [FILE.file_id, "f2"], "site_id": "7"}  # one statement
    assert mysql.calls[-1][1].startswith("DELETE FROM ai_drive_files WHERE siteid = :site_id")
    calls = len(mysql.calls)
    await repository.delete_files(CTX, [])
    assert len(mysql.calls) == calls  # nothing to delete: no statement
    await repository.mark_used(CTX, FILE.file_id)
    assert _params(mysql) == {"file_id": FILE.file_id, "site_id": "7"}


async def test_the_reader_is_the_caller_and_its_files_are_listed_for_it_only() -> None:
    mysql = FakeMySQL([{"file_id": FILE.file_id}])
    repository = DriveMySQLStore(mysql)

    await repository.save_index(CTX, FILE, text_hash="h" * 64, num_pages=None, partial=False)
    assert _params(mysql)["archive_id"] == "1001" and "read_by" in mysql.calls[-1][1]
    assert await repository.files_read_by(CTX) == [FILE.file_id]
    assert _params(mysql) == {"site_id": "7", "archive_id": "1001"}
