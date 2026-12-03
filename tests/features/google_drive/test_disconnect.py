"""A user disconnects Drive: every file their Google account downloaded (read_by) is deleted for the
whole site; files they only used, another site's copies and readers stay; calling again is harmless."""

from __future__ import annotations

import pytest

from ai_core.features.google_drive.models import document_id
from tests.fakes import make_ctx
from tests.features.google_drive.helpers import BOB, CTX, FILE_ID, HANDBOOK, Setup

OTHER_FILE = "9zYxW_otherFile12"
OTHER_SITE = make_ctx(site_id="2", archive_id="1001")  # same archive id, another site


@pytest.fixture
def setup() -> Setup:
    setup = Setup()
    setup.google.put(FILE_ID, "Handbook.md", "text/markdown", HANDBOOK, md5="aaa")
    setup.google.put(OTHER_FILE, "Other.md", "text/markdown", HANDBOOK, md5="bbb")
    for ctx, token in ((BOB, "bob"), (OTHER_SITE, "other-site")):
        setup.repository.connect(ctx, f"refresh-{token}", 42)
        setup.google.tokens[f"refresh-{token}"] = f"token-{token}"
    return setup


def _chunks(setup: Setup, site_id: str, file_id: str) -> int:
    return sum(1 for key in setup.store.rows if key[0] == site_id and key[1] == document_id(file_id))


async def test_every_file_the_users_account_read_is_deleted_for_the_whole_site(setup: Setup) -> None:
    await setup.summary()  # Alice's account reads the handbook; Bob only uses it
    await setup.summary(BOB)
    await setup.service.summary(BOB, chat_id=42, file_id=OTHER_FILE)  # Bob's account reads this one

    assert await setup.service.delete_user_data(CTX) == 1

    assert ("1", FILE_ID) not in setup.repository.records and _chunks(setup, "1", FILE_ID) == 0
    assert ("1", OTHER_FILE) in setup.repository.records and _chunks(setup, "1", OTHER_FILE) > 0
    await setup.summary(BOB)  # Bob still has access: read again with his own account
    assert setup.google.downloads == 3 and setup.repository.read_by[("1", FILE_ID)] == "1002"


async def test_files_the_user_only_used_stay(setup: Setup) -> None:
    await setup.summary()  # read by Alice's account
    await setup.summary(BOB)

    assert await setup.service.delete_user_data(BOB) == 0
    assert ("1", FILE_ID) in setup.repository.records and _chunks(setup, "1", FILE_ID) > 0


async def test_another_sites_copy_is_untouched(setup: Setup) -> None:
    await setup.summary()
    await setup.summary(OTHER_SITE)  # same archive id, another site

    await setup.service.delete_user_data(CTX)

    assert ("2", FILE_ID) in setup.repository.records and _chunks(setup, "2", FILE_ID) > 0


async def test_calling_again_or_without_data_deletes_nothing(setup: Setup) -> None:
    await setup.summary()
    assert await setup.service.delete_user_data(CTX) == 1
    assert await setup.service.delete_user_data(CTX) == 0
    assert await setup.service.delete_user_data(BOB) == 0


async def test_a_failed_call_is_completed_by_the_next(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    await setup.summary()
    delete = setup.store.delete

    async def unavailable(*args: object, **kwargs: object) -> int:
        raise ConnectionError("OpenSearch down")

    monkeypatch.setattr(setup.store, "delete", unavailable)
    with pytest.raises(ConnectionError):
        await setup.service.delete_user_data(CTX)
    monkeypatch.setattr(setup.store, "delete", delete)

    assert await setup.service.delete_user_data(CTX) == 1 and _chunks(setup, "1", FILE_ID) == 0


async def test_the_cached_access_token_is_forgotten(setup: Setup) -> None:
    await setup.summary()
    calls = setup.google.token_calls

    await setup.service.delete_user_data(CTX)
    await setup.summary()

    assert setup.google.token_calls == calls + 1  # a new access token was asked for


async def test_deleted_text_and_vectors_are_purged_from_the_index_in_the_background(setup: Setup) -> None:
    scheduled: list[object] = []

    class _Purge:
        def schedule(self, documents: object) -> None:
            scheduled.append(documents)

    setup.service._purge = _Purge()  # type: ignore[assignment]
    await setup.service.delete_user_data(CTX)  # nothing used yet: nothing to purge
    assert scheduled == []

    await setup.summary()
    await setup.service.delete_user_data(CTX)
    assert scheduled == [setup.documents]


async def test_many_files_are_deleted_in_one_request_per_store(setup: Setup) -> None:
    for number in range(3):
        file_id = f"{FILE_ID}{number}"
        setup.google.put(file_id, f"Notes {number}.md", "text/markdown", HANDBOOK, md5=f"m{number}")
        await setup.service.summary(CTX, chat_id=42, file_id=file_id)
    deletes, statements = setup.store.deletes, setup.repository.delete_calls

    assert await setup.service.delete_user_data(CTX) == 3
    assert (setup.store.deletes - deletes, setup.repository.delete_calls - statements) == (1, 1)
