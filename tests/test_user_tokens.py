"""Node-signed user tokens: exactly one way in, every deviation rejected (ARCHITECTURE §5)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import time

import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from ai_core.auth.user_tokens import verify_user_token
from ai_core.errors import AuthenticationError
from tests.conftest import (
    NODE_KEY,
    NODE_KEY_ID,
    NODE_NEXT_KEY,
    NODE_NEXT_KEY_ID,
    OTHER_CALLER,
    OTHER_CALLER_KEY,
    OTHER_CALLER_KEY_ID,
    public_pem,
    user_token,
)


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _hand_made(header: dict, claims: dict, signature: bytes = b"") -> str:
    return f"{_b64(json.dumps(header).encode())}.{_b64(json.dumps(claims).encode())}.{_b64(signature)}"


def _claims(**overrides: object) -> dict:
    now = int(time.time())
    base = {
        "iss": "streams-node",
        "aud": "ai-core",
        "sub": "archive-1",
        "site_id": "site-1",
        "agent_id": "alice",
        "site_name": "Acme Corp",
        "iat": now,
        "exp": now + 60,
        "jti": "j1",
    }
    return {**base, **overrides}


def test_valid_token() -> None:
    ctx = verify_user_token(user_token())
    assert (ctx.site_id, ctx.archive_id, ctx.agent_id) == ("site-1", "archive-1", "alice")
    assert ctx.site_name == "Acme Corp"
    assert ctx.client == "streams-node"  # the caller, from the issuer its key is bound to


def test_numeric_ids_travel_as_strings() -> None:
    ctx = verify_user_token(user_token(sub="900123", site_id="42"))
    assert (ctx.site_id, ctx.archive_id) == ("42", "900123")


def test_both_keys_work_during_rotation() -> None:
    assert verify_user_token(user_token(key=NODE_NEXT_KEY, kid=NODE_NEXT_KEY_ID)).client == "streams-node"
    assert verify_user_token(user_token()).client == "streams-node"


def test_another_trusted_caller() -> None:
    token = user_token(key=OTHER_CALLER_KEY, kid=OTHER_CALLER_KEY_ID, iss=OTHER_CALLER)
    assert verify_user_token(token).client == OTHER_CALLER


def _tampered_site() -> str:
    header, _, signature = user_token().split(".")
    return f"{header}.{_b64(json.dumps(_claims(site_id='site-2')).encode())}.{signature}"


def _hs256_with_public_key() -> str:
    """Algorithm confusion: an HMAC 'signed' with the public key, which anyone can have."""
    header = {"alg": "HS256", "kid": NODE_KEY_ID, "typ": "JWT"}
    signing_input = f"{_b64(json.dumps(header).encode())}.{_b64(json.dumps(_claims()).encode())}"
    mac = hmac.new(public_pem(NODE_KEY).encode(), signing_input.encode(), hashlib.sha256).digest()
    return f"{signing_input}.{_b64(mac)}"


OTHER_KEY = ec.generate_private_key(ec.SECP256R1())
NOW = int(time.time())


@pytest.mark.parametrize(
    "token",
    [
        pytest.param(lambda: "abc", id="garbage"),
        pytest.param(lambda: "a" * 5000, id="too-long"),
        pytest.param(lambda: user_token(lifetime=-10), id="expired"),
        pytest.param(lambda: user_token(lifetime=3600), id="lifetime-too-long"),
        pytest.param(lambda: user_token(iat=NOW + 120, exp=NOW + 150), id="issued-in-the-future"),
        pytest.param(lambda: user_token(iat=NOW, exp=NOW), id="zero-lifetime"),
        pytest.param(lambda: user_token(aud="ai-core-public"), id="wrong-audience"),
        pytest.param(lambda: user_token(aud=["ai-core", "other"]), id="audience-list"),
        pytest.param(lambda: user_token(iss="someone-else"), id="wrong-issuer"),
        pytest.param(lambda: user_token(kid="unknown"), id="unknown-key-id"),
        pytest.param(lambda: user_token(kid=None), id="no-key-id"),
        pytest.param(lambda: user_token(key=OTHER_KEY), id="signed-by-another-key"),
        pytest.param(
            lambda: user_token(key=OTHER_CALLER_KEY, kid=OTHER_CALLER_KEY_ID),
            id="other-caller-claims-to-be-node",
        ),
        pytest.param(lambda: user_token(iss=OTHER_CALLER), id="node-claims-to-be-other-caller"),
        pytest.param(
            lambda: user_token(key=OTHER_CALLER_KEY, kid=NODE_KEY_ID), id="key-id-of-another-caller"
        ),
        pytest.param(_tampered_site, id="tampered-claims"),
        pytest.param(_hs256_with_public_key, id="hs256-algorithm-confusion"),
        pytest.param(lambda: _hand_made({"alg": "none", "kid": NODE_KEY_ID}, _claims()), id="alg-none"),
        *[
            pytest.param(lambda claim=claim: user_token(**{claim: None}), id=f"missing-{claim}")
            for claim in ("sub", "site_id", "agent_id", "site_name", "iat", "exp", "jti", "iss", "aud")
        ],
        pytest.param(lambda: user_token(site_id=42), id="integer-id"),
        pytest.param(lambda: user_token(sub=900123), id="integer-sub"),
        pytest.param(lambda: user_token(site_id=True), id="boolean-id"),
        pytest.param(lambda: user_token(site_id={"$ne": 1}), id="object-id"),
        pytest.param(lambda: user_token(site_id=""), id="empty-id"),
        pytest.param(lambda: user_token(site_id="1 OR 1=1"), id="id-with-spaces"),
        pytest.param(lambda: user_token(agent_id="a" * 200), id="id-too-long"),
        pytest.param(lambda: user_token(jti=123), id="non-string-jti"),
        pytest.param(lambda: user_token(site_name=""), id="empty-site-name"),
        pytest.param(lambda: user_token(site_name="x" * 51), id="site-name-too-long"),
        pytest.param(lambda: user_token(site_name="Acme\nCorp"), id="site-name-with-newline"),
        pytest.param(lambda: user_token(site_name=42), id="site-name-not-a-string"),
        pytest.param(lambda: user_token(exp="soon"), id="non-numeric-exp"),
    ],
)
def test_rejected(token) -> None:
    with pytest.raises(AuthenticationError) as raised:
        verify_user_token(token())
    assert raised.value.message == "Invalid or expired token."


def test_rejection_reason_is_logged_without_the_token(caplog) -> None:
    token = user_token(lifetime=-10)
    with caplog.at_level(logging.WARNING, logger="ai_core.auth"), pytest.raises(AuthenticationError):
        verify_user_token(token)
    (record,) = caplog.records
    assert record.fields == {"reason": "expired"}
    assert token not in caplog.text
