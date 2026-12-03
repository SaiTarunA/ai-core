"""Drive retention: a file unused for the retention period loses its record, summary, text and
embeddings, per site; using it starts the period again; a failed run leaves nothing behind; each
run (started by cron) ends with a purge of the index's deleted chunks."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from ai_core.features.google_drive.models import document_id
from ai_core.features.google_drive.retention import remove_expired_files, run_retention
from tests.fakes import make_ctx
from tests.features.google_drive.helpers import CTX, FILE_ID, HANDBOOK, SUMMARY, Setup

DAYS = 30
OTHER_SITE = make_ctx(site_id="2", archive_id="2001")


@pytest.fixture
def setup() -> Setup:
    setup = Setup()
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    return setup


def _chunks(setup: Setup, site_id: str = "1") -> int:
    return sum(1 for key in setup.store.rows if key[0] == site_id and key[1] == document_id(FILE_ID))


async def _remove(setup: Setup, batch: int = 500) -> int:
    return await remove_expired_files(setup.repository, setup.documents, days=DAYS, batch=batch)  # type: ignore[arg-type]


async def test_a_file_unused_for_the_retention_period_is_deleted_everywhere(setup: Setup) -> None:
    await setup.summary()
    assert _chunks(setup) > 0
    setup.repository.now += timedelta(days=DAYS - 1)
    assert await _remove(setup) == 0

    setup.repository.now += timedelta(days=2)
    assert await _remove(setup) == 1

    assert setup.repository.records == {} and _chunks(setup) == 0 and not setup.repository.read_by
    assert (await setup.summary()).summary == SUMMARY and setup.google.downloads == 2  # read again


async def test_using_a_file_starts_its_retention_period_again(setup: Setup) -> None:
    await setup.summary()
    setup.repository.now += timedelta(days=20)
    await setup.service.search(CTX, chat_id=42, file_id=FILE_ID, query="Travel rule", top_k=2)

    setup.repository.now += timedelta(days=20)  # 40 days after reading, 20 after the last use
    assert await _remove(setup) == 0 and setup.google.downloads == 1

    setup.repository.now += timedelta(days=11)
    assert await _remove(setup) == 1


async def test_each_site_keeps_its_own_copy_for_its_own_period(setup: Setup) -> None:
    setup.repository.connect(OTHER_SITE, "refresh-other", 42)
    setup.google.tokens["refresh-other"] = "token-other"
    await setup.summary()
    setup.repository.now += timedelta(days=20)
    await setup.summary(OTHER_SITE)

    setup.repository.now += timedelta(days=11)
    assert await _remove(setup) == 1

    assert ("1", FILE_ID) not in setup.repository.records and _chunks(setup, "1") == 0
    assert ("2", FILE_ID) in setup.repository.records and _chunks(setup, "2") > 0


async def test_a_failed_deletion_keeps_the_record_for_the_next_run(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    await setup.summary()
    setup.repository.now += timedelta(days=DAYS + 1)
    delete = setup.store.delete

    async def unavailable(*args: object, **kwargs: object) -> int:
        raise ConnectionError("OpenSearch down")

    monkeypatch.setattr(setup.store, "delete", unavailable)
    with pytest.raises(ConnectionError):
        await _remove(setup)
    assert ("1", FILE_ID) in setup.repository.records  # the record still names what to delete

    monkeypatch.setattr(setup.store, "delete", delete)
    assert await _remove(setup) == 1 and _chunks(setup) == 0


async def test_expired_files_are_deleted_in_batches(setup: Setup) -> None:
    for n in range(3):
        file_id = f"{FILE_ID}{n}"
        setup.google.put(file_id, "Handbook.md", "text/markdown", HANDBOOK, md5=f"a{n}")
        await setup.service.summary(CTX, chat_id=42, file_id=file_id)
    setup.repository.now += timedelta(days=DAYS + 1)

    assert await _remove(setup, batch=1) == 3 and setup.repository.records == {}


async def _run(setup: Setup) -> int:
    return await run_retention(setup.repository, setup.documents, days=DAYS, purge_delay=0)  # type: ignore[arg-type]


async def test_a_run_deletes_then_purges_and_merges_only_when_something_is_deleted(setup: Setup) -> None:
    await setup.summary()
    setup.repository.now += timedelta(days=DAYS + 1)

    assert await _run(setup) == 1
    assert setup.repository.records == {} and setup.store.expunges == 1 and setup.store.unpurged == 0
    assert await _run(setup) == 0 and setup.store.expunges == 1  # nothing deleted since: no merge


async def test_two_runs_at_once_are_harmless(setup: Setup) -> None:
    """Cron on two servers, or a run still going when the next starts: harmless."""
    await setup.summary()
    setup.repository.now += timedelta(days=DAYS + 1)

    removed = await asyncio.gather(_run(setup), _run(setup))

    assert sum(removed) >= 1 and setup.repository.records == {} and _chunks(setup) == 0


async def test_a_failed_run_raises_for_the_caller_and_the_next_run_deletes(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    await setup.summary()
    setup.repository.now += timedelta(days=DAYS + 1)
    expired = setup.repository.expired_files

    async def down(*, days: int, limit: int) -> list[tuple[str, str]]:
        raise ConnectionError("MySQL down")

    monkeypatch.setattr(setup.repository, "expired_files", down)
    with pytest.raises(ConnectionError):
        await _run(setup)
    assert ("1", FILE_ID) in setup.repository.records

    monkeypatch.setattr(setup.repository, "expired_files", expired)
    assert await _run(setup) == 1 and setup.repository.records == {}
