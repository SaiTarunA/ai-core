"""The Google client against a fake Google (httpx MockTransport): what is asked, and how Google's
answers become ai-core's errors."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest

from ai_core.errors import (
    ConnectionRequiredError,
    FileTooLargeError,
    NotFoundError,
    PermissionDeniedError,
    UpstreamUnavailableError,
)
from ai_core.features.drive import google as google_module
from ai_core.features.drive.constants import GOOGLE_DOC, GOOGLE_SHEET
from ai_core.features.drive.google import GoogleDrive, file_id_from_link
from ai_core.features.drive.models import DriveFile
from tests.features.drive.fakes import GOOGLE

Handler = Callable[[httpx.Request], httpx.Response]

PDF_META = {
    "id": "pdf_1234567890",
    "name": "Report.pdf",
    "mimeType": "application/pdf",
    "md5Checksum": "9e107d9d372bb6826bd81d3542a419d6",
    "version": "57",
    "modifiedTime": "2026-11-20T10:15:00.000Z",
    "size": "11",
}


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    async def instant(_: float) -> None:
        return None

    monkeypatch.setattr(google_module.asyncio, "sleep", instant)


def _client(handler: Handler, calls: list[httpx.Request] | None = None) -> GoogleDrive:
    def record(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request)
        return handler(request)

    return GoogleDrive(httpx.AsyncClient(transport=httpx.MockTransport(record)), GOOGLE)


def _error(status: int, reason: str = "") -> httpx.Response:
    body: dict[str, Any] = {"error": {"code": status, "errors": [{"reason": reason}] if reason else []}}
    return httpx.Response(status, json=body)


def _file(**values: Any) -> DriveFile:
    base: dict[str, Any] = {
        "file_id": "doc_1234567890",
        "name": "Handbook",
        "mime_type": GOOGLE_DOC,
        "md5_checksum": None,
        "version": 7,
        "modified_time": None,
        "size": None,
    }
    return DriveFile(**(base | values))


async def test_metadata_is_read_with_the_users_token_and_parsed() -> None:
    calls: list[httpx.Request] = []
    google = _client(lambda request: httpx.Response(200, json=PDF_META), calls)

    file = await google.get_file("token-alice", "pdf_1234567890")

    assert (file.md5_checksum, file.version, file.size) == ("9e107d9d372bb6826bd81d3542a419d6", 57, 11)
    assert file.revision == "md5:9e107d9d372bb6826bd81d3542a419d6" and file.modified_time is not None
    [request] = calls
    assert request.headers["Authorization"] == "Bearer token-alice"
    assert request.url.params["supportsAllDrives"] == "true"
    assert "md5Checksum" in request.url.params["fields"] and "version" in request.url.params["fields"]


async def test_a_shortcut_is_followed_to_the_file_it_points_to() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/shortcut_123456"):
            return httpx.Response(
                200,
                json={
                    "id": "shortcut_123456",
                    "mimeType": "application/vnd.google-apps.shortcut",
                    "shortcutDetails": {"targetId": "pdf_1234567890"},
                },
            )
        return httpx.Response(200, json=PDF_META)

    assert (await _client(handler).get_file("t", "shortcut_123456")).file_id == "pdf_1234567890"


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (_error(404, "notFound"), NotFoundError),
        (_error(403, "insufficientFilePermissions"), NotFoundError),  # no access: not found either
        (_error(400, "invalid"), NotFoundError),
        (_error(401, "authError"), ConnectionRequiredError),
        (_error(503), UpstreamUnavailableError),
        (_error(403, "userRateLimitExceeded"), UpstreamUnavailableError),
    ],
)
async def test_google_answers_become_ai_core_errors(response: httpx.Response, expected: type) -> None:
    with pytest.raises(expected):
        await _client(lambda request: response).get_file("t", "pdf_1234567890")


async def test_a_busy_google_is_asked_again() -> None:
    answers = [_error(503), _error(429), httpx.Response(200, json=PDF_META)]
    assert (await _client(lambda request: answers.pop(0)).get_file("t", "pdf_1234567890")).size == 11


async def test_downloads_stream_to_a_file(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    google = _client(lambda request: httpx.Response(200, content=b"%PDF report"), calls)
    file = _file(
        file_id="pdf_1234567890", name="Report.pdf", mime_type="application/pdf", md5_checksum="x", size=11
    )

    download = await google.download("t", file, tmp_path / "f", max_bytes=100)

    assert (tmp_path / "f").read_bytes() == b"%PDF report"
    assert (download.filename, download.partial) == ("Report.pdf", False)
    assert calls[0].url.params["alt"] == "media"


async def test_a_download_past_the_limit_is_refused(tmp_path: Path) -> None:
    google = _client(lambda request: httpx.Response(200, content=b"x" * 101))
    file = _file(
        file_id="big_1234567890", name="Big.pdf", mime_type="application/pdf", md5_checksum="x", size=None
    )
    with pytest.raises(FileTooLargeError):
        await google.download("t", file, tmp_path / "f", max_bytes=100)


async def test_a_file_known_to_be_too_large_is_not_downloaded(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    file = _file(
        file_id="big_1234567890", name="Big.pdf", mime_type="application/pdf", md5_checksum="x", size=500
    )
    with pytest.raises(FileTooLargeError):
        await _client(lambda request: httpx.Response(200), calls).download(
            "t", file, tmp_path / "f", max_bytes=100
        )
    assert calls == []


async def test_google_docs_are_exported_as_word(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    download = await _client(lambda request: httpx.Response(200, content=b"PK..."), calls).download(
        "t", _file(), tmp_path / "f", max_bytes=100
    )
    assert download.filename == "Handbook.docx"
    assert calls[0].url.path.endswith("/export") and "wordprocessingml" in calls[0].url.params["mimeType"]


async def test_past_googles_export_limit_a_doc_is_exported_as_markdown(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "wordprocessingml" in request.url.params["mimeType"]:
            return _error(403, "exportSizeLimitExceeded")
        return httpx.Response(200, content=b"# Leave\nEveryone gets 24 days.")

    download = await _client(handler).download("t", _file(), tmp_path / "f", max_bytes=100)

    assert (download.filename, download.partial) == ("Handbook.md", False)
    assert (tmp_path / "f").read_bytes().startswith(b"# Leave")


async def test_past_googles_export_limit_a_sheet_is_its_first_sheet_as_csv(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "spreadsheetml" in request.url.params["mimeType"]:
            return _error(403, "exportSizeLimitExceeded")
        return httpx.Response(200, content=b"a,b\n1,2\n")

    sheet = _file(name="Budget", mime_type=GOOGLE_SHEET)
    download = await _client(handler).download("t", sheet, tmp_path / "f", max_bytes=100)

    assert (download.filename, download.partial) == ("Budget.csv", True)


class _CutOff(httpx.AsyncByteStream):
    """A body that stops part way, as a dropped connection does."""

    def __init__(self, sent: bytes) -> None:
        self._sent = sent

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._sent
        raise httpx.ReadError("connection dropped")


CONTENT = b"%PDF the whole report"
UPLOADED = _file(
    file_id="pdf_1234567890",
    name="Report.pdf",
    mime_type="application/pdf",
    md5_checksum=hashlib.md5(CONTENT, usedforsecurity=False).hexdigest(),
    size=len(CONTENT),
)


def _ranged(request: httpx.Request, content: bytes = CONTENT) -> httpx.Response:
    """Google's answer to a Range request on alt=media."""
    start = int(request.headers["Range"].removeprefix("bytes=").rstrip("-"))
    content_range = f"bytes {start}-{len(content) - 1}/{len(content)}"
    return httpx.Response(206, content=content[start:], headers={"Content-Range": content_range})


async def test_a_cut_off_download_resumes_where_it_stopped(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "Range" not in request.headers:
            return httpx.Response(200, stream=_CutOff(CONTENT[:9]))
        return _ranged(request)

    await _client(handler, calls).download("t", UPLOADED, tmp_path / "f", max_bytes=100)

    assert (tmp_path / "f").read_bytes() == CONTENT
    assert [call.headers.get("Range") for call in calls] == [None, "bytes=9-"]
    assert calls[0].headers["Accept-Encoding"] == "identity"


async def test_a_range_google_does_not_serve_gets_the_whole_file_again(tmp_path: Path) -> None:
    answers = [httpx.Response(200, stream=_CutOff(CONTENT[:9])), httpx.Response(200, content=CONTENT)]
    await _client(lambda request: answers.pop(0)).download("t", UPLOADED, tmp_path / "f", max_bytes=100)
    assert (tmp_path / "f").read_bytes() == CONTENT


async def test_a_resumed_download_that_does_not_match_its_md5_is_dropped(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "Range" not in request.headers:
            return httpx.Response(200, stream=_CutOff(CONTENT[:9]))
        return _ranged(request, b"%PDF the file changed meanwhile")  # edited on Drive in between

    with pytest.raises(UpstreamUnavailableError):
        await _client(handler).download("t", UPLOADED, tmp_path / "f", max_bytes=100)
    assert not (tmp_path / "f").exists()


async def test_a_cut_off_export_starts_again_from_the_first_byte(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    answers = [httpx.Response(200, stream=_CutOff(b"PK..")), httpx.Response(200, content=b"PK.. whole")]

    await _client(lambda request: answers.pop(0), calls).download("t", _file(), tmp_path / "f", max_bytes=100)

    assert (tmp_path / "f").read_bytes() == b"PK.. whole"
    assert [call.headers.get("Range") for call in calls] == [None, None]


async def test_a_download_the_owner_disabled_is_refused(tmp_path: Path) -> None:
    file = _file(
        file_id="pdf_1234567890", name="Report.pdf", mime_type="application/pdf", md5_checksum="x", size=1
    )
    with pytest.raises(PermissionDeniedError):
        await _client(lambda request: _error(403, "cannotDownloadFile")).download(
            "t", file, tmp_path / "f", max_bytes=10
        )


async def test_the_refresh_token_is_exchanged_with_the_oauth_client() -> None:
    calls: list[httpx.Request] = []
    answer = httpx.Response(200, json={"access_token": "ya29.token", "expires_in": 3599})

    token, lifetime = await _client(lambda request: answer, calls).access_token("refresh-alice")

    assert (token, lifetime) == ("ya29.token", 3599)
    form = parse_qs(calls[0].content.decode())
    assert form["grant_type"] == ["refresh_token"] and form["refresh_token"] == ["refresh-alice"]
    assert form["client_id"] == ["client"] and form["client_secret"] == ["secret"]


async def test_a_revoked_refresh_token_means_connecting_again() -> None:
    revoked = httpx.Response(400, content=json.dumps({"error": "invalid_grant"}))
    with pytest.raises(ConnectionRequiredError):
        await _client(lambda request: revoked).access_token("refresh-alice")


@pytest.mark.parametrize(
    ("link", "expected"),
    [
        ("https://docs.google.com/document/d/1aBcD_efGhIjKlMn/edit?usp=sharing", "1aBcD_efGhIjKlMn"),
        ("https://docs.google.com/spreadsheets/d/1Sheet-Id_123456/edit#gid=0", "1Sheet-Id_123456"),
        ("https://docs.google.com/presentation/d/1Slides_Id_12345/edit", "1Slides_Id_12345"),
        ("https://docs.google.com/document/u/0/d/1aBcD_efGhIjKlMn/edit", "1aBcD_efGhIjKlMn"),
        ("https://drive.google.com/file/d/1xYz_pdfFileId00/view?usp=drive_link", "1xYz_pdfFileId00"),
        ("https://drive.google.com/open?id=1xYz_pdfFileId00", "1xYz_pdfFileId00"),
        ("https://drive.google.com/uc?id=1xYz_pdfFileId00&export=download", "1xYz_pdfFileId00"),
        ("  https://drive.google.com/file/d/1xYz_pdfFileId00  ", "1xYz_pdfFileId00"),
        ("https://drive.google.com/drive/folders/1Folder_Id_12345", None),  # a folder, not a file
        ("https://docs.google.com/document/d/e/2PACX-1vPublished/pub", None),  # a published copy
        ("https://evil.example/file/d/1xYz_pdfFileId00/view", None),  # not Google
        ("https://drive.google.com.evil.example/file/d/1xYz_pdfFileId00", None),
        ("ftp://drive.google.com/file/d/1xYz_pdfFileId00", None),
        ("1xYz_pdfFileId00", None),  # an id, not a link
        ("https://drive.google.com/file/d/short/view", None),
        ("https://[bad", None),
    ],
)
def test_the_file_id_is_read_from_a_link(link: str, expected: str | None) -> None:
    assert file_id_from_link(link) == expected
