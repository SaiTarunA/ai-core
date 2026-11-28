"""Drive credentials: each caller's stored connection, and the local-only dev token override that
makes every caller read one Google account (refused outside local: tests/test_config.py)."""

from __future__ import annotations

import pytest

from ai_core.config import GoogleSettings
from ai_core.errors import ConnectionRequiredError
from ai_core.features.drive.credentials import AccessTokenCache, DriveCredentials
from tests.fakes import make_ctx
from tests.features.drive.fakes import FERNET_KEY, FakeGoogle, InMemoryDriveRepository

ALICE = make_ctx(site_id="1", archive_id="1001")
BOB = make_ctx(site_id="2", archive_id="2001", agent_id="bob")


def _credentials(google: FakeGoogle, repository: InMemoryDriveRepository, **dev: str) -> DriveCredentials:
    settings = GoogleSettings(
        client_id="client", client_secret="secret", token_encryption_keys=[FERNET_KEY.decode()], **dev
    )
    return DriveCredentials(repository, google, settings, AccessTokenCache())  # type: ignore[arg-type]


async def test_the_stored_connection_is_used_and_others_must_connect() -> None:
    google, repository = FakeGoogle(), InMemoryDriveRepository()
    repository.connect(ALICE, "refresh-alice")
    google.tokens["refresh-alice"] = "token-alice"
    credentials = _credentials(google, repository)

    assert await credentials.access_token(ALICE) == "token-alice"
    with pytest.raises(ConnectionRequiredError):
        await credentials.access_token(BOB)


async def test_a_dev_access_token_is_used_for_every_caller_as_is() -> None:
    google, repository = FakeGoogle(), InMemoryDriveRepository()  # nobody has a stored connection
    credentials = _credentials(google, repository, dev_access_token="dev-token")

    assert await credentials.access_token(ALICE) == "dev-token"
    assert await credentials.access_token(BOB) == "dev-token"
    assert google.token_calls == 0  # used as is: no client secret needed


async def test_a_dev_refresh_token_is_exchanged_for_every_caller_without_a_stored_connection() -> None:
    google, repository = FakeGoogle(), InMemoryDriveRepository()
    google.tokens["dev-refresh"] = "token-dev"
    credentials = _credentials(google, repository, dev_refresh_token="dev-refresh")

    assert await credentials.access_token(ALICE) == "token-dev"
    assert await credentials.access_token(ALICE) == "token-dev"  # cached
    assert await credentials.access_token(BOB) == "token-dev"
    assert google.token_calls == 2  # once per caller, then cached


async def test_a_dev_refresh_token_google_refuses_asks_to_connect() -> None:
    credentials = _credentials(FakeGoogle(), InMemoryDriveRepository(), dev_refresh_token="revoked")
    with pytest.raises(ConnectionRequiredError):
        await credentials.access_token(ALICE)
