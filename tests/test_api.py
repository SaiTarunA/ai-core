"""The api process: every call carries a user token signed by the Node backend."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ai_core.entrypoints.api import app
from tests.conftest import auth_header, user_token


def test_health() -> None:
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_me_returns_the_identity_in_the_token() -> None:
    token = user_token(sub="12345", site_id="77", agent_id="alice", site_name="Acme Corp")
    with TestClient(app) as client:
        me = client.get("/v1/auth/me", headers=auth_header(token)).json()
    assert me == {
        "site_id": "77",
        "archive_id": "12345",
        "agent_id": "alice",
        "site_name": "Acme Corp",
        "client": "streams-node",
    }


def test_skeleton_routes_are_gone() -> None:
    with TestClient(app) as client:
        for path in ("/v1/agent/whoami", "/v1/agent/tools"):
            assert client.get(path, headers=auth_header(user_token())).status_code == 404


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="no-header"),
        pytest.param({"Authorization": "Bearer "}, id="empty-bearer"),
        pytest.param({"Authorization": f"Basic {user_token()}"}, id="not-bearer"),
        pytest.param(auth_header("not-a-jwt"), id="garbage"),
    ],
)
def test_missing_or_malformed_token_rejected(headers: dict[str, str]) -> None:
    with TestClient(app) as client:
        response = client.get("/v1/auth/me", headers=headers)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthenticated"


def test_token_in_query_string_is_ignored() -> None:
    with TestClient(app) as client:
        response = client.get("/v1/auth/me", params={"token": user_token(), "access_token": user_token()})
    assert response.status_code == 401


def test_rejection_does_not_say_why() -> None:
    """The reason goes to the logs, not to the caller."""
    with TestClient(app) as client:
        expired = client.get("/v1/auth/me", headers=auth_header(user_token(lifetime=-10)))
        unknown_key = client.get("/v1/auth/me", headers=auth_header(user_token(kid="other")))
    assert expired.json() == unknown_key.json()


def test_api_docs_disabled_by_default() -> None:
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
