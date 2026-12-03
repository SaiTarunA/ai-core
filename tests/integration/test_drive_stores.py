"""The Drive feature's stores against real servers: the SQL of the repository (MySQL, with
docs/google_drive/schema.sql and the Streams tables it reads) and the chunk index (OpenSearch). Skipped
unless the servers are given:

    AI_CORE_TEST_MYSQL_HOST=127.0.0.1 AI_CORE_TEST_OPENSEARCH_URL=http://127.0.0.1:9201 \\
        uv run pytest tests/integration

AI_CORE_TEST_MYSQL_SSL_CA (the CA of a MySQL that requires TLS) also runs the TLS checks.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime

import certifi
import pytest
from opensearchpy import AsyncOpenSearch

from ai_core.config import MySQLDatabase, OpenSearchSettings
from ai_core.context import RequestContext, system_context
from ai_core.datastores.mysql import MySQL
from ai_core.datastores.opensearch import OpenSearch
from ai_core.errors import AICoreError
from ai_core.features.google_drive.documents.chunk_store import ChunkStore, IndexMismatchError
from ai_core.features.google_drive.documents.constants import PURGE_DELAY_SECONDS
from ai_core.features.google_drive.documents.models import Chunk
from ai_core.features.google_drive.documents.service import DocumentService
from ai_core.features.google_drive.models import DriveFile
from ai_core.features.google_drive.mysql_store import DriveMySQLStore
from ai_core.features.google_drive.retention import remove_expired_files
from tests.fakes import make_ctx

MYSQL_HOST = os.environ.get("AI_CORE_TEST_MYSQL_HOST")
MYSQL_SSL_CA = os.environ.get("AI_CORE_TEST_MYSQL_SSL_CA")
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


def _mysql_config(ssl_ca: str | None = MYSQL_SSL_CA) -> MySQLDatabase:
    assert MYSQL_HOST
    return MySQLDatabase(
        primary_hosts=[MYSQL_HOST],
        replica_hosts=[MYSQL_HOST],
        user=os.environ.get("AI_CORE_TEST_MYSQL_USER", "ai_core_api"),
        password=os.environ.get("AI_CORE_TEST_MYSQL_PASSWORD", "testui"),
        database="streams",
        ssl_ca=ssl_ca,
    )


@pytest.fixture
async def mysql() -> AsyncGenerator[MySQL, None]:
    database = MySQL({"streams": _mysql_config()})
    yield database
    await database.close()


@mysql_only
async def test_a_file_record_round_trips_and_an_upsert_keeps_the_summary(mysql: MySQL) -> None:
    ctx, repository = _ctx(), DriveMySQLStore(mysql)
    file = _file()

    await repository.save_index(ctx, file, text_hash="h" * 64, num_pages=3, partial=True)
    await repository.save_summary(ctx, file.file_id, text_hash="h" * 64, summary="- S")
    edited = _file(revision_md5="b" * 32, name="Handbook (final).pdf")
    await repository.save_index(ctx, edited, text_hash="e" * 64, num_pages=3, partial=False)

    record = await repository.file_record(ctx, file.file_id)
    assert record is not None and (record.revision, record.text_hash) == (edited.revision, "e" * 64)
    assert record.summary == "- S" and record.summary_text_hash == "h" * 64  # kept, now out of date
    assert record.num_pages == 3 and record.partial is False
    [row] = await mysql.fetch_all(
        "streams",
        "SELECT md5_checksum, drive_version, partial, read_by FROM ai_drive_files "
        "WHERE siteid = :s AND file_id = :f",
        {"s": ctx.site_id, "f": file.file_id},
    )
    assert (row["md5_checksum"], row["drive_version"], row["partial"]) == ("b" * 32, edited.version, 0)
    assert row["read_by"] == ctx.archive_id
    assert await repository.file_record(_ctx(), file.file_id) is None  # another site sees nothing


@mysql_only
async def test_file_ids_are_case_sensitive(mysql: MySQL) -> None:
    ctx, repository = _ctx(), DriveMySQLStore(mysql)
    upper, lower = _file(), _file()
    lower = DriveFile(**{**{f: getattr(upper, f) for f in upper.__slots__}, "file_id": upper.file_id.lower()})

    await repository.save_index(ctx, upper, text_hash="u" * 64, num_pages=None, partial=False)
    await repository.save_index(ctx, lower, text_hash="l" * 64, num_pages=None, partial=False)

    assert (await repository.file_record(ctx, upper.file_id)).text_hash == "u" * 64  # type: ignore[union-attr]
    assert (await repository.file_record(ctx, lower.file_id)).text_hash == "l" * 64  # type: ignore[union-attr]


@mysql_only
async def test_membership_and_the_drive_connection_are_read_for_the_caller(mysql: MySQL) -> None:
    ctx, repository = _ctx("arch-77"), DriveMySQLStore(mysql)
    await mysql.execute(
        "streams",
        "INSERT INTO streammembersinfo (sid, archiveid, isdeleted) VALUES (:sid, :a, 0) "
        "ON DUPLICATE KEY UPDATE isdeleted = 0",
        {"sid": 4242, "a": "arch-77"},
    )
    await mysql.execute(
        "streams",
        # The test page's stand-in for the Drive-connection team's table (testui/local_schema.sql).
        "REPLACE INTO ai_google_drive_connections (archiveid, siteid, google_email, refresh_token, scopes, "
        "connected_at) VALUES (:a, :s, 'a@example.com', 'gAAAA-token', 'drive.readonly', UTC_TIMESTAMP(3))",
        {"a": "arch-77", "s": ctx.site_id},
    )

    assert await repository.is_chat_member(ctx, 4242) and not await repository.is_chat_member(ctx, 4243)
    assert await repository.refresh_token(ctx) == "gAAAA-token"
    assert await repository.refresh_token(_ctx("arch-77")) is None  # same user id, other site


@mysql_only
async def test_the_reader_is_the_account_that_downloaded_the_stored_copy(mysql: MySQL) -> None:
    alice = _ctx("alice-1")
    bob = make_ctx(site_id=alice.site_id, archive_id="bob-2")
    repository, file = DriveMySQLStore(mysql), _file()

    await repository.save_index(alice, file, text_hash="h" * 64, num_pages=None, partial=False)
    assert await repository.files_read_by(alice) == [file.file_id]
    assert await repository.files_read_by(bob) == []

    await repository.save_index(bob, file, text_hash="h" * 64, num_pages=None, partial=False)
    assert await repository.files_read_by(alice) == [] and await repository.files_read_by(bob) == [
        file.file_id
    ]


async def _last_used(mysql: MySQL, ctx: RequestContext, file_id: str) -> datetime:
    [row] = await mysql.fetch_all(
        "streams",
        "SELECT last_used_at FROM ai_drive_files WHERE siteid = :s AND file_id = :f",
        {"s": ctx.site_id, "f": file_id},
        from_primary=True,
    )
    return row["last_used_at"]  # type: ignore[no-any-return]


async def _age(mysql: MySQL, ctx: RequestContext, file_id: str, sql_interval: str) -> None:
    await mysql.execute(
        "streams",
        f"UPDATE ai_drive_files SET last_used_at = UTC_TIMESTAMP(3) - INTERVAL {sql_interval} "
        "WHERE siteid = :s AND file_id = :f",
        {"s": ctx.site_id, "f": file_id},
    )


@mysql_only
async def test_using_a_file_writes_its_last_use_at_most_once_an_hour(mysql: MySQL) -> None:
    ctx, repository, file = _ctx(), DriveMySQLStore(mysql), _file()
    await repository.save_index(ctx, file, text_hash="h" * 64, num_pages=None, partial=False)
    await _age(mysql, ctx, file.file_id, "2 HOUR")
    before = await _last_used(mysql, ctx, file.file_id)

    await repository.mark_used(ctx, file.file_id)
    marked = await _last_used(mysql, ctx, file.file_id)
    await repository.mark_used(ctx, file.file_id)  # within the hour: no write

    assert marked > before and await _last_used(mysql, ctx, file.file_id) == marked


@mysql_only
async def test_expired_files_are_listed_across_sites_and_deleted_per_site(mysql: MySQL) -> None:
    old_site, fresh_site = _ctx(), _ctx()
    repository, file = DriveMySQLStore(mysql), _file()
    for ctx in (old_site, fresh_site):
        await repository.save_index(ctx, file, text_hash="h" * 64, num_pages=None, partial=False)
    await _age(mysql, old_site, file.file_id, "40 DAY")

    expired = await repository.expired_files(days=30, limit=10_000)

    assert (old_site.site_id, file.file_id) in expired and (fresh_site.site_id, file.file_id) not in expired
    assert len(await repository.expired_files(days=30, limit=1)) == 1  # LIMIT is bound as a number
    await repository.delete_files(system_context(old_site.site_id, "test"), [file.file_id])
    assert await repository.file_record(old_site, file.file_id) is None
    assert await repository.file_record(fresh_site, file.file_id) is not None


tls_only = pytest.mark.skipif(not (MYSQL_HOST and MYSQL_SSL_CA), reason="set AI_CORE_TEST_MYSQL_SSL_CA")


@tls_only
async def test_connections_use_tls(mysql: MySQL) -> None:
    [row] = await mysql.fetch_all("streams", "SHOW SESSION STATUS LIKE 'Ssl_version'", {})
    assert str(row["Value"]).startswith("TLSv1.")


@tls_only
@pytest.mark.parametrize(
    "ssl_ca",
    [pytest.param(certifi.where(), id="untrusted-server-certificate"), pytest.param(None, id="no-tls")],
)
async def test_a_server_not_proven_by_the_ca_or_a_plain_connection_is_refused(ssl_ca: str | None) -> None:
    database = MySQL({"streams": _mysql_config(ssl_ca=ssl_ca)})
    try:
        with pytest.raises(AICoreError):
            await database.fetch_all("streams", "SELECT 1", {})
    finally:
        await database.close()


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
        async for hit in store._iterate(
            ctx,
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


@opensearch_only
async def test_deleted_chunks_are_purged_from_the_index(chunks: tuple[ChunkStore, OpenSearch]) -> None:
    store, _ = chunks
    ctx = _ctx()
    for document in ("gdrive:gone", "gdrive:kept"):
        await store.write(
            ctx,
            document,
            "md5:a",
            [_chunk(n, f"Row {n}") for n in range(20)],
            [_vector(n) for n in range(20)],
        )
    client = AsyncOpenSearch(hosts=[OPENSEARCH_URL])
    try:
        settings = await client.indices.get_settings(index=store._index)
        merge = settings[store._index]["settings"]["index"]["merge"]["policy"]
        assert merge["expunge_deletes_allowed"] == "0"  # every segment with a deleted chunk is rewritten

        await store.delete(ctx, ["gdrive:gone"])
        assert await store.deleted_count() > 0  # a delete only marks them
        # Kept until the shard's retention lease passes the deletes (about 30 s): the purge's own
        # timing (first merge PURGE_DELAY_SECONDS later, then its retries) removes them.
        await asyncio.sleep(PURGE_DELAY_SECONDS)
        assert await DocumentService(store, None).purge_removed() == 0  # type: ignore[arg-type]

        assert await _deleted_docs(client, store._index) == 0  # gone from the segments
        assert len(await store.fingerprints(ctx, "gdrive:kept", "md5:a")) == 20
        assert await store.fingerprints(ctx, "gdrive:gone", "md5:a") == {}
    finally:
        await client.close()


async def _deleted_docs(client: AsyncOpenSearch, index: str) -> int:
    await client.indices.refresh(index=index)
    stats = await client.indices.stats(index=index, metric="docs")
    return int(stats["indices"][index]["primaries"]["docs"]["deleted"])


@mysql_only
@opensearch_only
async def test_a_retention_run_deletes_the_record_and_the_chunks(
    mysql: MySQL, chunks: tuple[ChunkStore, OpenSearch]
) -> None:
    store, _ = chunks
    ctx, repository, file = _ctx(), DriveMySQLStore(mysql), _file()
    documents = DocumentService(store, None)  # type: ignore[arg-type]  # removing embeds nothing
    await repository.save_index(ctx, file, text_hash="h" * 64, num_pages=None, partial=False)
    await store.write(
        ctx,
        file.document_id,
        file.revision,
        [_chunk(n, f"Row {n}") for n in range(3)],
        [_vector(n) for n in range(3)],
    )
    await _age(mysql, ctx, file.file_id, "40 DAY")

    assert await remove_expired_files(repository, documents, days=30, batch=10_000) >= 1

    assert await repository.file_record(ctx, file.file_id) is None
    assert await store.fingerprints(ctx, file.document_id, file.revision) == {}
