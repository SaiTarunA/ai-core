"""Drive credentials: each caller's own stored connection, turned into cached access tokens."""

from __future__ import annotations

import pytest

from ai_core.config import GoogleSettings
from ai_core.errors import ConnectionRequiredError
from ai_core.features.google_drive.google_api.credentials import AccessTokenCache, DriveCredentials
from tests.fakes import make_ctx
from tests.features.google_drive.fakes import FERNET_KEY, FakeGoogle, InMemoryDriveMySQLStore

ALICE = make_ctx(site_id="1", archive_id="1001")
BOB = make_ctx(site_id="2", archive_id="2001", agent_id="bob")


def _credentials(google: FakeGoogle, repository: InMemoryDriveMySQLStore) -> DriveCredentials:
    settings = GoogleSettings(
        client_id="client", client_secret="secret", token_encryption_keys=[FERNET_KEY.decode()]
    )
    return DriveCredentials(repository, google, settings, AccessTokenCache())  # type: ignore[arg-type]


async def test_the_stored_connection_is_used_and_others_must_connect() -> None:
    google, repository = FakeGoogle(), InMemoryDriveMySQLStore()
    repository.connect(ALICE, "refresh-alice")
    google.tokens["refresh-alice"] = "token-alice"
    credentials = _credentials(google, repository)

    assert await credentials.access_token(ALICE) == "token-alice"
    with pytest.raises(ConnectionRequiredError):
        await credentials.access_token(BOB)

    assert await credentials.access_token(ALICE) == "token-alice"  # cached
    assert google.token_calls == 1
