"""Purging removed documents in the background: one merge for a burst of removals, another for
removals made while it runs, retries while OpenSearch still holds deleted chunks, failures logged and
covered by the next purge."""

from __future__ import annotations

import asyncio
import logging

import pytest

from ai_core.features.google_drive.documents.service import DocumentService, RemovalPurge
from tests.fakes import make_ctx
from tests.features.google_drive.documents.fakes import InMemoryChunkStore


class _Documents:
    def __init__(self) -> None:
        self.purges = 0
        self.during: list[RemovalPurge] = []  # purges to schedule again while a merge runs
        self.fail = False

    async def purge_removed(self) -> None:
        self.purges += 1
        for purge in self.during:
            purge.schedule(self)  # type: ignore[arg-type]
        self.during = []
        if self.fail:
            raise ConnectionError("OpenSearch down")


async def _settle(purge: RemovalPurge) -> None:
    for _ in range(20):
        await asyncio.sleep(0)
    assert purge._task is not None
    await purge._task


async def test_a_burst_of_removals_is_purged_once() -> None:
    purge, documents = RemovalPurge(delay=0), _Documents()
    for _ in range(3):
        purge.schedule(documents)  # type: ignore[arg-type]
    await _settle(purge)
    assert documents.purges == 1


async def test_removals_while_a_purge_runs_get_another() -> None:
    purge, documents = RemovalPurge(delay=0), _Documents()
    documents.during = [purge]
    purge.schedule(documents)  # type: ignore[arg-type]
    await _settle(purge)
    assert documents.purges == 2


async def test_a_failed_purge_is_logged_not_raised(caplog: pytest.LogCaptureFixture) -> None:
    purge, documents = RemovalPurge(delay=0), _Documents()
    documents.fail = True
    with caplog.at_level(logging.ERROR):
        purge.schedule(documents)  # type: ignore[arg-type]
        await _settle(purge)
    assert documents.purges == 1 and "not purged" in caplog.text


@pytest.mark.parametrize(
    ("counts", "merges", "left"),  # counts: deleted chunks before the first merge, then after each
    [
        pytest.param([0], 0, 0, id="nothing-deleted-no-merge"),
        pytest.param([7, 0], 1, 0, id="first-merge-enough"),
        pytest.param([7, 7, 7, 0], 3, 0, id="leases-passed-on-the-third"),
        pytest.param([7, 7, 7, 7, 7], 4, 7, id="gives-up-after-three-retries"),
    ],
)
async def test_the_purge_retries_while_deleted_chunks_remain(
    counts: list[int], merges: int, left: int, caplog: pytest.LogCaptureFixture
) -> None:
    """OpenSearch drops deleted chunks only once its retention leases pass them (about 30 s), so a
    merge can come too early: it is repeated, PURGE_RETRY_SECONDS apart, at most PURGE_RETRIES times."""
    store = InMemoryChunkStore()
    store.deleted_left = list(counts)
    documents = DocumentService(store, None)  # a purge calls no model

    with caplog.at_level(logging.WARNING):
        remaining = await documents.purge_removed(retry_delay=0)

    assert (store.expunges, remaining) == (merges, left)
    assert ("deleted documents left in the index" in caplog.text) == (left > 0)


async def test_a_service_without_an_embedder_removes_but_cannot_index_or_search() -> None:
    """The retention job's DocumentService: it only removes documents."""
    documents = DocumentService(InMemoryChunkStore(), None)
    await documents.remove(make_ctx(), document_ids=["gdrive:x"])
    await documents.purge_removed()
    with pytest.raises(RuntimeError, match="no embedder"):
        await documents.search(make_ctx(), document_id="gdrive:x", revision="r", query="q")
