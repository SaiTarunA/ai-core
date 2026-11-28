"""The Drive feature's stores against real servers: the SQL of the repository (MySQL, with
docs/drive/schema.sql and the Streams tables it reads) and the chunk index (OpenSearch). Skipped
unless the servers are given:

    AI_CORE_TEST_MYSQL_HOST=127.0.0.1 AI_CORE_TEST_OPENSEARCH_URL=http://127.0.0.1:9201 \\
        uv run pytest tests/integration
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime

import pytest
from opensearchpy import AsyncOpenSearch

from ai_core.config import MySQLDatabase, OpenSearchSettings
from ai_core.context import RequestContext
from ai_core.datastores.mysql import MySQL
from ai_core.datastores.opensearch import OpenSearch
from ai_core.features.documents.models import Chunk
from ai_core.features.documents.store import ChunkStore, IndexMismatchError
from ai_core.features.drive.models import DriveFile
from ai_core.features.drive.repository import DriveRepository
from tests.fakes import make_ctx

MYSQL_HOST = os.environ.get("AI_CORE_TEST_MYSQL_HOST")
OPENSEARCH_URL = os.environ.get("AI_CORE_TEST_OPENSEARCH_URL")
DIMENSIONS = 16  # small vectors; on_disk 32x compression needs a multiple of 8


def _ctx(archive_id: str = "1001", site_id: str | None = None) -> RequestContext:
    return make_ctx(site_id=site_id or f"site-{uuid.uuid4().hex[:8]}", archive_id=archive_id)


def _file(revision_md5: str = "a" * 32, name: str = "Handbook.pdf") -> DriveFile:
    return DriveFile(
        file_id="1aBcD_efGhIjKlMn",
        name=name,
        mime_type="application/pdf",
        md5_checksum=revision_md5,
        version=57,
        modified_time=datetime(2026, 11, 20, 10, 15, tzinfo=UTC),
        size=11,
    )


# --- MySQL -------------------------------------------------------------------------------------

mysql_only = pytest.mark.skipif(not MYSQL_HOST, reason="set AI_CORE_TEST_MYSQL_HOST")


@pytest.fixture
async def mysql() -> AsyncGenerator[MySQL, None]:
    assert MYSQL_HOST
    config = MySQLDatabase(
        primary_hosts=[MYSQL_HOST],
        replica_hosts=[MYSQL_HOST],
        user=os.environ.get("AI_CORE_TEST_MYSQL_USER", "ai_core_api"),
        password=os.environ.get("AI_CORE_TEST_MYSQL_PASSWORD", "testui"),
        database="streams",
    )
    database = MySQL({"streams": config})
    yield database
    await database.close()


@mysql_only
async def test_a_file_record_round_trips_and_an_upsert_keeps_the_summary(mysql: MySQL) -> None:
    ctx, repository = _ctx(), DriveRepository(mysql)
    file = _file()

    await repository.save_index(ctx, file, text_hash="h" * 64, num_chunks=12, num_pages=3, partial=True)
    await repository.save_summary(
        ctx, file.file_id, revision=file.revision, text_hash="h" * 64, summary="- S"
    )
    renamed = _file(name="Handbook (final).pdf")
    await repository.save_index(ctx, renamed, text_hash="h" * 64, num_chunks=12, num_pages=3, partial=False)

    record = await repository.file_record(ctx, file.file_id)
    assert record is not None and record.name == "Handbook (final).pdf" and not record.partial
    assert record.summary == "- S" and record.summary_revision == file.revision == record.revision
    assert await repository.file_record(_ctx(), file.file_id) is None  # another site sees nothing


@mysql_only
async def test_file_ids_are_case_sensitive(mysql: MySQL) -> None:
    ctx, repository = _ctx(), DriveRepository(mysql)
    upper, lower = _file(), _file()
    lower = DriveFile(**{**{f: getattr(upper, f) for f in upper.__slots__}, "file_id": upper.file_id.lower()})

    await repository.save_index(ctx, upper, text_hash="u" * 64, num_chunks=1, num_pages=None, partial=False)
    await repository.save_index(ctx, lower, text_hash="l" * 64, num_chunks=2, num_pages=None, partial=False)

    assert (await repository.file_record(ctx, upper.file_id)).text_hash == "u" * 64  # type: ignore[union-attr]
    assert (await repository.file_record(ctx, lower.file_id)).text_hash == "l" * 64  # type: ignore[union-attr]


@mysql_only
async def test_chats_are_counted_once_each_with_their_first_sharer(mysql: MySQL) -> None:
    alice = _ctx("1001")
    bob = make_ctx(site_id=alice.site_id, archive_id="1002")
    repository = DriveRepository(mysql)

    await repository.link_chat(alice, "file_123456789", 42)
    await repository.link_chat(bob, "file_123456789", 42)
    await repository.link_chat(bob, "file_123456789", 43)

    assert await repository.chat_count(alice, "file_123456789") == 2
    rows = await mysql.fetch_all(
        "streams",
        "SELECT chat_id, shared_by_archiveid FROM ai_drive_file_chats WHERE siteid = :s ORDER BY chat_id",
        {"s": alice.site_id},
    )
    assert [(r["chat_id"], r["shared_by_archiveid"]) for r in rows] == [(42, "1001"), (43, "1002")]


@mysql_only
async def test_one_process_at_a_time_holds_a_file(mysql: MySQL) -> None:
    ctx, repository = _ctx(), DriveRepository(mysql)

    assert await repository.claim_job(ctx, "file_123456789", "md5:a", "owner-1")
    assert not await repository.claim_job(ctx, "file_123456789", "md5:a", "owner-2")  # leased

    await repository.job_progress(ctx, "file_123456789", "owner-1", stage="embedding", done=3, total=9)
    job = await repository.job(ctx, "file_123456789")
    assert (
        job is not None
        and job.leased
        and (job.status, job.stage, job.done, job.total) == ("running", "embedding", 3, 9)
    )

    await repository.job_done(ctx, "file_123456789", "owner-1")
    assert (await repository.job(ctx, "file_123456789")).status == "done"  # type: ignore[union-attr]
    assert await repository.claim_job(ctx, "file_123456789", "md5:b", "owner-2")  # the next revision


@mysql_only
async def test_an_expired_lease_is_taken_over(mysql: MySQL) -> None:
    ctx, repository = _ctx(), DriveRepository(mysql)
    assert await repository.claim_job(ctx, "file_123456789", "md5:a", "dead-owner")
    await mysql.execute(
        "streams",
        "UPDATE ai_drive_jobs SET lease_until = UTC_TIMESTAMP(3) - INTERVAL 1 SECOND WHERE siteid = :s",
        {"s": ctx.site_id},
    )

    assert await repository.claim_job(ctx, "file_123456789", "md5:a", "owner-2")
    # The dead run can no longer write: progress and results are bound to the owner.
    await repository.job_done(ctx, "file_123456789", "dead-owner")
    assert (await repository.job(ctx, "file_123456789")).status == "running"  # type: ignore[union-attr]


@mysql_only
async def test_failures_of_the_file_wait_for_a_new_revision_others_are_retried(mysql: MySQL) -> None:
    ctx, repository = _ctx(), DriveRepository(mysql)
    assert await repository.claim_job(ctx, "file_123456789", "md5:a", "o1")
    await repository.job_failed(
        ctx, "file_123456789", "o1", code="unreadable_document", message="No text.", retryable=False
    )
    assert not await repository.claim_job(ctx, "file_123456789", "md5:a", "o2")
    job = await repository.job(ctx, "file_123456789")
    assert job is not None and (job.status, job.error_code, job.retryable) == (
        "failed",
        "unreadable_document",
        False,
    )
    assert await repository.claim_job(ctx, "file_123456789", "md5:b", "o2")  # the file changed

    await repository.job_failed(
        ctx, "file_123456789", "o2", code="upstream_unavailable", message="", retryable=True
    )
    assert not await repository.claim_job(ctx, "file_123456789", "md5:b", "o3")  # too soon
    await mysql.execute(
        "streams",
        "UPDATE ai_drive_jobs SET updated_at = UTC_TIMESTAMP(3) - INTERVAL 61 SECOND WHERE siteid = :s",
        {"s": ctx.site_id},
    )
    assert await repository.claim_job(ctx, "file_123456789", "md5:b", "o3")


@mysql_only
async def test_membership_and_the_drive_connection_are_read_for_the_caller(mysql: MySQL) -> None:
    ctx, repository = _ctx("arch-77"), DriveRepository(mysql)
    await mysql.execute(
        "streams",
        "INSERT INTO streammembersinfo (sid, archiveid, isdeleted) VALUES (:sid, :a, 0) "
        "ON DUPLICATE KEY UPDATE isdeleted = 0",
        {"sid": 4242, "a": "arch-77"},
    )
    await mysql.execute(
        "streams",
        "REPLACE INTO ai_google_drive_connections (archiveid, siteid, google_email, refresh_token, scopes, "
        "connected_at) VALUES (:a, :s, 'a@example.com', 'gAAAA-token', 'drive.readonly', UTC_TIMESTAMP(3))",
        {"a": "arch-77", "s": ctx.site_id},
    )

    assert await repository.is_chat_member(ctx, 4242) and not await repository.is_chat_member(ctx, 4243)
    assert await repository.refresh_token(ctx) == "gAAAA-token"
    assert await repository.refresh_token(_ctx("arch-77")) is None  # same user id, other site


# --- OpenSearch ----------------------------------------------------------------------------------

opensearch_only = pytest.mark.skipif(not OPENSEARCH_URL, reason="set AI_CORE_TEST_OPENSEARCH_URL")


@pytest.fixture
async def chunks() -> AsyncGenerator[tuple[ChunkStore, OpenSearch], None]:
    assert OPENSEARCH_URL
    index = f"test-documents-{uuid.uuid4().hex[:8]}"
    opensearch = OpenSearch(OpenSearchSettings(hosts=[OPENSEARCH_URL], number_of_replicas=0))
    store = ChunkStore(opensearch, index=index, pipeline=f"{index}-hybrid")
    await store.ensure_ready("text-embedding-3-small", DIMENSIONS)
    yield store, opensearch
    client = AsyncOpenSearch(hosts=[OPENSEARCH_URL])
    await client.indices.delete(index=index)
    await client.transport.perform_request("DELETE", f"/_search/pipeline/{index}-hybrid")
    await client.close()
    await opensearch.close()


def _vector(seed: int) -> list[float]:
    return [1.0 if n == seed % DIMENSIONS else 0.01 for n in range(DIMENSIONS)]


def _chunk(number: int, text: str) -> Chunk:
    return Chunk(
        number=number, text=text, context="Handbook", pages=(number + 1,), tokens=5, content_hash=f"h{number}"
    )


@opensearch_only
async def test_the_index_is_checked_at_startup(chunks: tuple[ChunkStore, OpenSearch]) -> None:
    store, _ = chunks
    await store.ensure_ready("text-embedding-3-small", DIMENSIONS)  # built the same: fine
    with pytest.raises(IndexMismatchError):
        await store.ensure_ready("text-embedding-3-large", DIMENSIONS)


@opensearch_only
async def test_hybrid_search_within_a_site_and_revision(chunks: tuple[ChunkStore, OpenSearch]) -> None:
    store, _ = chunks
    site_a, site_b = _ctx(), _ctx()
    texts = ["Annual leave is 24 days.", "Travel needs approval.", "Sick pay starts on day one."]
    for ctx in (site_a, site_b):  # the same file in two sites: the same chunk ids, kept apart
        await store.write(
            ctx,
            "gdrive:f",
            "md5:a",
            [_chunk(n, t) for n, t in enumerate(texts)],
            [_vector(n) for n in range(3)],
        )
    await store.write(site_b, "gdrive:f", "md5:a", [_chunk(1, "Site B only: travel is free.")], [_vector(1)])

    found = await store.search(
        site_a, "gdrive:f", "md5:a", text="travel approval", vector=_vector(1), top_k=2
    )

    assert found[0].text == "Travel needs approval." and found[0].pages == (2,)
    assert all("Site B" not in passage.text for passage in found)
    assert await store.search(site_a, "gdrive:f", "md5:zzz", text="travel", vector=_vector(1), top_k=2) == []


@opensearch_only
async def test_vectors_and_fingerprints_read_back(chunks: tuple[ChunkStore, OpenSearch]) -> None:
    store, opensearch = chunks
    ctx = _ctx()
    many = [_chunk(n, f"Row {n}") for n in range(25)]
    await store.write(ctx, "gdrive:f", "md5:a", many, [_vector(n) for n in range(25)])

    fingerprints = await store.fingerprints(ctx, "gdrive:f", "md5:a")
    assert fingerprints == {n: f"h{n}" for n in range(25)}
    vectors = await store.vectors(ctx, "gdrive:f", "md5:a", [3, 7])
    # Full precision, as the cosine index stores it: unit length (OpenAI's vectors already are).
    norm = sum(x * x for x in _vector(3)) ** 0.5
    assert set(vectors) == {3, 7} and vectors[3] == pytest.approx([x / norm for x in _vector(3)], rel=1e-5)
    paged = [
        hit
        async for hit in opensearch.iterate(
            ctx,
            store._index,
            filters={"document_id": "gdrive:f"},
            fields=["number"],
            order_by="number",
            page_size=10,
        )
    ]
    assert [hit.source["number"] for hit in paged] == list(range(25))  # three pages, in order
    assert [c.number for c in await store.chunks(ctx, "gdrive:f", "md5:a")] == list(range(25))


@opensearch_only
async def test_old_revisions_are_removed_for_one_site_only(chunks: tuple[ChunkStore, OpenSearch]) -> None:
    store, _ = chunks
    site_a, site_b = _ctx(), _ctx()
    for ctx in (site_a, site_b):
        await store.write(ctx, "gdrive:f", "md5:a", [_chunk(0, "old")], [_vector(0)])
    await store.write(site_a, "gdrive:f", "md5:b", [_chunk(0, "new")], [_vector(0)])

    assert await store.delete_other_revisions(site_a, "gdrive:f", "md5:b") == 1

    assert await store.fingerprints(site_a, "gdrive:f", "md5:a") == {}
    assert await store.fingerprints(site_a, "gdrive:f", "md5:b") == {0: "h0"}
    assert await store.fingerprints(site_b, "gdrive:f", "md5:a") == {0: "h0"}  # untouched
