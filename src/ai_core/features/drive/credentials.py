"""A user's Google Drive access: the refresh token stored when they connected their Drive (by the
team that owns the connection, in MySQL), turned into short-lived access tokens.

The user is always the caller of the request (RequestContext, from the verified token): ai-core
never reads Drive with anyone else's credentials, and never receives Google tokens from a caller.
"""

from __future__ import annotations

import logging
import time

from cryptography.fernet import Fernet, InvalidToken, MultiFernet

from ai_core.config import GoogleSettings
from ai_core.context import RequestContext
from ai_core.errors import ConnectionRequiredError, DatastoreError
from ai_core.features.drive.constants import TOKEN_EXPIRY_MARGIN_SECONDS
from ai_core.features.drive.google import GoogleDrive
from ai_core.features.drive.repository import DriveRepository

log = logging.getLogger("ai_core.drive.credentials")


class AccessTokenCache:
    """Access tokens by user, until shortly before they expire. One per process: create it once in
    the transport layer and pass it to every DriveCredentials."""

    def __init__(self) -> None:
        self._tokens: dict[tuple[str, str], tuple[str, float]] = {}

    def get(self, ctx: RequestContext) -> str | None:
        entry = self._tokens.get((ctx.site_id, ctx.archive_id))
        if entry is None or entry[1] <= time.monotonic():
            return None
        return entry[0]

    def put(self, ctx: RequestContext, token: str, lifetime_seconds: int) -> None:
        expires = time.monotonic() + max(lifetime_seconds - TOKEN_EXPIRY_MARGIN_SECONDS, 0)
        self._tokens[(ctx.site_id, ctx.archive_id)] = (token, expires)

    def forget(self, ctx: RequestContext) -> None:
        self._tokens.pop((ctx.site_id, ctx.archive_id), None)


class DriveCredentials:
    def __init__(
        self,
        repository: DriveRepository,
        google: GoogleDrive,
        settings: GoogleSettings,
        cache: AccessTokenCache,
    ) -> None:
        self._repository = repository
        self._google = google
        # TODO(external): assumes the Drive-connection team encrypts refresh tokens with Fernet, with
        # keys shared with ai-core. Change this if they store them another way.
        self._fernet = MultiFernet([Fernet(key.get_secret_value()) for key in settings.token_encryption_keys])
        self._cache = cache

    async def access_token(self, ctx: RequestContext) -> str:
        """The caller's Drive access token. ConnectionRequiredError when they have not connected
        their Drive, or Google no longer accepts the connection."""
        if token := self._cache.get(ctx):
            return token
        token, lifetime = await self._google.access_token(await self._stored_refresh_token(ctx))
        self._cache.put(ctx, token, lifetime)
        return token

    async def _stored_refresh_token(self, ctx: RequestContext) -> str:
        """The refresh token stored when the caller connected their Drive, decrypted."""
        encrypted = await self._repository.refresh_token(ctx)
        if encrypted is None:
            raise ConnectionRequiredError("Google Drive is not connected.")
        try:
            return self._fernet.decrypt(encrypted.encode()).decode()
        except (InvalidToken, ValueError):
            # Encrypted with a key ai-core does not have: a configuration problem, not the user's.
            log.error(
                "stored drive token cannot be decrypted", extra={"fields": {"archive_id": ctx.archive_id}}
            )
            raise DatastoreError("The stored Google Drive connection could not be read.") from None

    def forget(self, ctx: RequestContext) -> None:
        """Drop the caller's cached access token (Google refused it)."""
        self._cache.forget(ctx)
