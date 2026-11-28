"""The Drive REST routes: a token is required, lean 200 responses, errors as ai-core errors."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_core.api.errors import register_error_handlers
from ai_core.api.routes.drive import drive_service, router
from ai_core.context import RequestContext
from ai_core.errors import ConnectionRequiredError, NotFoundError
from ai_core.features.documents.models import Passage
from ai_core.features.drive.models import DriveFile, FileSearch, FileSummary
from tests.conftest import auth_header, user_token

FILE = DriveFile("1aBcD_efGhIjKlMn", "Handbook", "application/vnd.google-apps.document", None, 7, None, None)
BASE = "/v1/drive-files"
IDS = {"sid": "42", "file-id": FILE.file_id}


def _headers(**ids: str) -> dict[str, str]:
    """The user's token and the ids, as the frontend sends them."""
    return {**auth_header(user_token()), **IDS, **ids}


class StubService:
    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self.result, self.error = result, error
        self.calls: list[tuple[str, RequestContext, dict[str, Any]]] = []

    async def summary(self, ctx: RequestContext, **kwargs: Any) -> Any:
        self.calls.append(("summary", ctx, kwargs))
        if self.error:
            raise self.error
        return self.result

    async def search(self, ctx: RequestContext, **kwargs: Any) -> Any:
        self.calls.append(("search", ctx, kwargs))
        if self.error:
            raise self.error
        return self.result


def _client(service: StubService) -> TestClient:
    app = FastAPI()
    register_error_handlers(app)
    app.include_router(router)
    app.dependency_overrides[drive_service] = lambda: service
    return TestClient(app)


def test_a_token_is_required() -> None:
    service = StubService()
    assert _client(service).post(f"{BASE}/summary").status_code == 401
    assert service.calls == []


def test_summary_with_the_callers_identity_from_the_token() -> None:
    service = StubService(FileSummary(FILE, "- Leave is 24 days.", chats=3, partial=False))

    response = _client(service).post(f"{BASE}/summary", headers=_headers())

    assert response.status_code == 200
    assert response.json() == {
        "status": 200,
        "site_id": "site-1",
        "sid": 42,
        "file_id": FILE.file_id,
        "summary": "- Leave is 24 days.",
    }
    _, ctx, kwargs = service.calls[0]
    assert (ctx.site_id, ctx.archive_id) == ("site-1", "archive-1") and kwargs == {
        "chat_id": 42,
        "file_id": FILE.file_id,
    }


def test_search_returns_ranked_chunks() -> None:
    passages = [Passage(4, "Leave is 24 days.", "Handbook › Leave", (2,), 0.92)]
    service = StubService(FileSearch(FILE, passages, chats=1, partial=True))

    # The caller cannot choose how many chunks come back: a `top_k` sent anyway is ignored.
    response = _client(service).post(
        f"{BASE}/search", json={"query": " leave days ", "top_k": 3}, headers=_headers()
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": 200,
        "site_id": "site-1",
        "sid": 42,
        "file_id": FILE.file_id,
        "chunks": [{"rank": 1, "text": "Leave is 24 days.", "pages": [2], "score": 0.92}],
    }
    assert service.calls[0][2] == {"chat_id": 42, "file_id": FILE.file_id, "query": "leave days"}


def test_errors_keep_their_codes() -> None:
    not_member = _client(StubService(error=NotFoundError("The chat was not found."))).post(
        f"{BASE}/summary", headers=_headers()
    )
    assert not_member.status_code == 404 and not_member.json() == {
        "status": 404,
        "error": {"code": "not_found", "message": "The chat was not found.", "retryable": False},
    }

    reconnect = _client(StubService(error=ConnectionRequiredError())).post(
        f"{BASE}/summary", headers=_headers()
    )
    assert reconnect.status_code == 403 and reconnect.json()["error"]["code"] == "connection_required"


def test_bad_input_is_refused_before_the_service() -> None:
    service = StubService()
    client = _client(service)
    bad_id = client.post(f"{BASE}/summary", headers=_headers(**{"file-id": "short"}))
    assert bad_id.status_code == 422 and bad_id.json()["error"]["code"] == "invalid_input"
    no_sid = client.post(f"{BASE}/summary", headers=auth_header(user_token()) | {"file-id": FILE.file_id})
    assert no_sid.status_code == 422 and no_sid.json()["error"]["message"] == "sid: Field required"
    bad_sid = client.post(f"{BASE}/summary", headers=_headers(sid="0"))
    assert bad_sid.status_code == 422 and bad_sid.json()["error"]["message"].startswith("sid:")
    blank = client.post(f"{BASE}/search", json={"query": "   "}, headers=_headers())
    assert blank.status_code == 422 and blank.json() == {
        "status": 422,
        "error": {
            "code": "invalid_input",
            "message": "query: Value error, query must not be blank",
            "retryable": False,
        },
    }
    assert "   " not in blank.text and service.calls == []


def test_an_unknown_route_has_the_same_error_shape() -> None:
    response = _client(StubService()).get("/v1/nowhere", headers=_headers())
    assert response.status_code == 404 and response.json()["status"] == 404
    assert response.json()["error"]["code"] == "not_found"
