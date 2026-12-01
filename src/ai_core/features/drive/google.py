"""Google's APIs, always with the requesting user's own credentials: OAuth (their stored refresh
token for a short-lived access token) and Drive (a file's metadata and its content).

Drive decides who may read a file: a file the user cannot open is reported as not found, whether
it does not exist or is hidden from them. Tokens, file names and contents are never logged.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import httpx

from ai_core.config import GoogleSettings
from ai_core.errors import (
    AICoreError,
    ConnectionRequiredError,
    FileTooLargeError,
    NotFoundError,
    PermissionDeniedError,
    UpstreamUnavailableError,
)
from ai_core.features.drive.constants import (
    DRIVE_API,
    DRIVE_ATTEMPTS,
    EXPORT_FALLBACKS,
    EXPORTS,
    FILE_FIELDS,
    FILE_ID_PATTERN,
    LINK_HOSTS,
    MAX_EXPORT_BYTES,
    PARTIAL_EXPORTS,
    SHORTCUT,
    TOKEN_URL,
)
from ai_core.features.drive.models import Download, DriveFile

log = logging.getLogger("ai_core.drive.google")

NOT_FOUND = "The file was not found, or you do not have access to it."
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
_RATE_LIMITED = frozenset({"rateLimitExceeded", "userRateLimitExceeded"})
_FILE_ID = re.compile(FILE_ID_PATTERN)


def file_id_from_link(link: str) -> str | None:
    """Google's file id in a link to a Doc, Sheet, Slides or any Drive file (`.../d/<id>/...` or
    `...?id=<id>`), or None for anything else (folders included). The link is never fetched."""
    try:
        url = urlsplit(link.strip())
        host = url.hostname
    except ValueError:
        return None
    if url.scheme not in ("https", "http") or host not in LINK_HOSTS:
        return None
    parts = url.path.split("/")
    if "d" in parts:
        index = parts.index("d") + 1
        candidate = parts[index] if index < len(parts) else ""
    else:
        candidate = (parse_qs(url.query).get("id") or [""])[0]
    return candidate if _FILE_ID.fullmatch(candidate) else None


class GoogleDrive:
    def __init__(self, http: httpx.AsyncClient, settings: GoogleSettings) -> None:
        self._http = http
        self._settings = settings

    async def access_token(self, refresh_token: str) -> tuple[str, int]:
        """A fresh access token for the user whose refresh token this is, and its lifetime (s)."""
        form = {
            "client_id": self._settings.client_id,
            "client_secret": self._settings.client_secret.get_secret_value(),
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }
        response = await self._send("POST", TOKEN_URL, data=form)
        body = _json(response)
        if response.status_code == 200 and body.get("access_token"):
            return str(body["access_token"]), int(body.get("expires_in") or 3600)
        error = body.get("error")
        if error in ("invalid_grant", "unauthorized_client"):  # revoked, expired, or another client's
            raise ConnectionRequiredError("Google Drive access has expired or was revoked.")
        log.error(
            "google token refresh failed", extra={"fields": {"status": response.status_code, "error": error}}
        )
        if response.status_code in _RETRYABLE_STATUSES:
            raise UpstreamUnavailableError()
        raise AICoreError("Google Drive could not be reached.")

    async def get_file(self, token: str, file_id: str) -> DriveFile:
        """The file's metadata now. A shortcut is followed to the file it points to."""
        body = await self._metadata(token, file_id)
        if body.get("mimeType") == SHORTCUT:
            target = (body.get("shortcutDetails") or {}).get("targetId")
            if not target:
                raise NotFoundError(NOT_FOUND)
            body = await self._metadata(token, str(target))
        return _drive_file(body)

    async def download(self, token: str, file: DriveFile, path: Path, *, max_bytes: int) -> Download:
        """Save the file's content to `path`, streamed (never whole in memory). Google Docs, Sheets
        and Slides are exported (.docx, .xlsx, .pptx); past Google's 10 MB export limit, as their
        text (Markdown, CSV of the first sheet, plain text)."""
        if file.mime_type not in EXPORTS:
            if file.size is not None and file.size > max_bytes:
                raise FileTooLargeError(_too_large(max_bytes))
            url = f"{DRIVE_API}/files/{quote(file.file_id)}"
            params = {"alt": "media", "supportsAllDrives": "true"}
            await self._save(token, url, params, path, max_bytes, file, resumable=True)
            assert file.filename is not None
            return Download(file.filename, partial=False)
        url = f"{DRIVE_API}/files/{quote(file.file_id)}/export"
        formats = (EXPORTS[file.mime_type], *EXPORT_FALLBACKS.get(file.mime_type, ()))
        for number, (mime_type, extension) in enumerate(formats):
            try:
                await self._save(
                    token, url, {"mimeType": mime_type}, path, min(max_bytes, MAX_EXPORT_BYTES), file
                )
            except (FileTooLargeError, NotFoundError):
                # Too large for Google to export this way (or this format not offered): try the next.
                if number == len(formats) - 1:
                    raise
                log.info(
                    "drive export too large, trying a lighter format",
                    extra={"fields": {"file_id": file.file_id}},
                )
                continue
            return Download(f"{file.name}{extension}", partial=mime_type in PARTIAL_EXPORTS)
        raise AssertionError("unreachable")

    async def _save(
        self,
        token: str,
        url: str,
        params: dict[str, str],
        path: Path,
        max_bytes: int,
        file: DriveFile,
        *,
        resumable: bool = False,
    ) -> None:
        """Stream the content into `path`, retried while Google is busy or the connection drops. A
        cut-off download of an uploaded file resumes where it stopped (HTTP Range), then the whole
        file is checked against its md5Checksum; one without a checksum, or an export (Google
        cannot resume those), starts again from the first byte."""
        resumable = resumable and file.md5_checksum is not None
        received = 0  # bytes in `path` kept from a cut-off attempt
        resumed = False
        for attempt in range(1, DRIVE_ATTEMPTS + 1):
            headers = _auth(token)
            if resumable:
                headers["Accept-Encoding"] = "identity"  # ranges count the file's own bytes
            if received:
                headers["Range"] = f"bytes={received}-"
            try:
                async with self._http.stream("GET", url, params=params, headers=headers) as response:
                    start = _start(response, received)
                    if start is not None:
                        resumed = resumed or start > 0
                        await _write_capped(response, path, max_bytes, start)
                        break
                    await response.aread()
                    if received and response.status_code in (206, 416):  # range not served: start over
                        received = 0
                        if attempt < DRIVE_ATTEMPTS:
                            continue
                        raise UpstreamUnavailableError()
                    if attempt < DRIVE_ATTEMPTS and _retryable(response):
                        await asyncio.sleep(attempt / 2)
                        continue
                    _raise_for(response, file.file_id)
            except httpx.TransportError:
                if resumable and path.exists():
                    received = path.stat().st_size
                if attempt == DRIVE_ATTEMPTS:
                    log.warning("drive download failed", extra={"fields": {"file_id": file.file_id}})
                    raise UpstreamUnavailableError() from None
                log.info(
                    "drive download cut off, asking again",
                    extra={"fields": {"file_id": file.file_id, "resume_from": received}},
                )
                await asyncio.sleep(attempt / 2)
        if resumed and await asyncio.to_thread(_md5, path) != file.md5_checksum:
            # The pieces do not make the file (it changed on Drive in between): read it again later.
            log.warning(
                "resumed drive download does not match its md5", extra={"fields": {"file_id": file.file_id}}
            )
            path.unlink(missing_ok=True)
            raise UpstreamUnavailableError()

    async def _metadata(self, token: str, file_id: str) -> dict[str, Any]:
        params = {"fields": FILE_FIELDS, "supportsAllDrives": "true"}
        response = await self._send(
            "GET", f"{DRIVE_API}/files/{quote(file_id)}", params=params, headers=_auth(token)
        )
        if response.status_code != 200:
            _raise_for(response, file_id)
        return _json(response)

    async def _send(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """One request, retried while Google is busy or unreachable."""
        for attempt in range(1, DRIVE_ATTEMPTS + 1):
            try:
                response = await self._http.request(method, url, **kwargs)
            except httpx.TransportError:
                if attempt == DRIVE_ATTEMPTS:
                    log.warning("google unreachable", extra={"fields": {"method": method}})
                    raise UpstreamUnavailableError() from None
            else:
                if attempt == DRIVE_ATTEMPTS or not _retryable(response):
                    return response
            await asyncio.sleep(attempt / 2)
        raise AssertionError("unreachable")


def _raise_for(response: httpx.Response, file_id: str) -> None:
    """Turn a failed Drive response into the error the user sees."""
    status, reason = response.status_code, _reason(response)
    log.info(
        "drive request refused", extra={"fields": {"status": status, "reason": reason, "file_id": file_id}}
    )
    if status == 401:
        raise ConnectionRequiredError("Google Drive access has expired or was revoked.")
    if reason == "exportSizeLimitExceeded":
        raise FileTooLargeError("Google cannot export files this large (the limit is 10 MB).")
    if reason in ("cannotDownloadFile", "cannotExportFile"):
        raise PermissionDeniedError("The file's owner does not allow it to be downloaded.")
    if status in _RETRYABLE_STATUSES or reason in _RATE_LIMITED:
        raise UpstreamUnavailableError()
    raise NotFoundError(NOT_FOUND)  # 404, 403 (no access) and 400 (no such id) alike


def _retryable(response: httpx.Response) -> bool:
    return response.status_code in _RETRYABLE_STATUSES or (
        response.status_code == 403 and _reason(response) in _RATE_LIMITED
    )


def _reason(response: httpx.Response) -> str | None:
    error = _json(response).get("error")
    if not isinstance(error, dict):
        return None
    errors = error.get("errors") or [{}]
    reason = errors[0].get("reason") if isinstance(errors[0], dict) else None
    return str(reason) if reason else None


def _json(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _start(response: httpx.Response, received: int) -> int | None:
    """Where this response's body goes in the file: 0 for the whole file, `received` for the rest
    of it (206 from exactly there), None when it is not the content."""
    if response.status_code == 200:
        return 0
    content_range = response.headers.get("Content-Range", "")
    if response.status_code == 206 and received and content_range.startswith(f"bytes {received}-"):
        return received
    return None


async def _write_capped(response: httpx.Response, path: Path, max_bytes: int, start: int = 0) -> None:
    """Stream the body into `path` from byte `start` (0: replacing the file), refusing a file of
    more than `max_bytes`. Each part is written as it arrives, so a cut-off download keeps it."""
    total = start
    with path.open("r+b" if start else "wb") as out:
        out.seek(start)
        out.truncate()
        async for part in response.aiter_bytes():
            total += len(part)
            if total > max_bytes:
                raise FileTooLargeError(_too_large(max_bytes))
            out.write(part)


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as content:
        for block in iter(lambda: content.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _drive_file(body: dict[str, Any]) -> DriveFile:
    modified = body.get("modifiedTime")
    return DriveFile(
        file_id=str(body["id"]),
        name=str(body.get("name") or "Untitled"),
        mime_type=str(body.get("mimeType") or ""),
        md5_checksum=body.get("md5Checksum") or None,
        version=int(body["version"]) if body.get("version") else None,
        modified_time=datetime.fromisoformat(modified) if modified else None,
        size=int(body["size"]) if body.get("size") else None,
    )


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _too_large(max_bytes: int) -> str:
    return f"The file is larger than {max_bytes // (1024 * 1024)} MB."
