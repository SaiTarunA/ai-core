"""Verifies user tokens: the short-lived JWT a trusted caller sends with every call (ARCHITECTURE §5).

A trusted caller (v1: the Node backend) checks the user's Streams session itself, then signs a
JWT for that user with its own private key (ES256). ai-core holds only the callers' public keys:
it can check a token, never create one. Each key is bound to one caller's issuer name, so a
valid signature proves which caller sent the request and which user it acts for. There is no
separate service credential.

Every check fails closed, and every failure returns the same generic error: the reason is
logged (never the token), not returned to the caller.
"""

from __future__ import annotations

import logging
import re
import time
from functools import lru_cache
from typing import Any

import jwt
from cryptography.hazmat.primitives.asymmetric import ec

from ai_core.config import get_api_settings, load_es256_public_key
from ai_core.context import RequestContext
from ai_core.errors import AuthenticationError

log = logging.getLogger("ai_core.auth")

ALGORITHM = "ES256"  # pinned: the token's own `alg` header is never trusted
MAX_TOKEN_LENGTH = 4096
REQUIRED_CLAIMS = ("iss", "aud", "sub", "iat", "exp", "jti", "site_id", "agent_id", "site_name")
_ID_PATTERN = re.compile(r"[A-Za-z0-9._@-]{1,128}")


class _Rejected(Exception):
    """Internal: why a token was rejected (logged, never returned)."""


@lru_cache
def _keys() -> dict[str, tuple[str, ec.EllipticCurvePublicKey]]:
    """Key id -> (the issuer that key belongs to, the public key)."""
    keys = get_api_settings().user_token_keys
    return {key_id: (entry.issuer, load_es256_public_key(entry.public_key)) for key_id, entry in keys.items()}


def verify_user_token(token: str) -> RequestContext:
    """The user and calling service from a user token. Raises AuthenticationError if anything is off."""
    try:
        claims = _verified_claims(token)
        return RequestContext(
            site_id=_identifier(claims["site_id"], "site_id"),
            archive_id=_identifier(claims["sub"], "sub"),
            agent_id=_identifier(claims["agent_id"], "agent_id"),
            site_name=_site_name(claims["site_name"]),
            client=claims["iss"],  # the caller; bound to the key that signed the token
        )
    except _Rejected as exc:
        log.warning("user token rejected", extra={"fields": {"reason": str(exc)}})
        raise AuthenticationError("Invalid or expired token.") from None


def _verified_claims(token: str) -> dict[str, Any]:
    settings = get_api_settings()
    if len(token) > MAX_TOKEN_LENGTH:
        raise _Rejected("token too long")
    try:
        header = jwt.get_unverified_header(token)
    except jwt.InvalidTokenError:
        raise _Rejected("malformed token") from None
    if header.get("alg") != ALGORITHM:
        raise _Rejected("wrong algorithm")
    entry = _keys().get(header.get("kid")) if isinstance(header.get("kid"), str) else None
    if entry is None:
        raise _Rejected("unknown key id")
    issuer, key = entry

    try:
        claims: dict[str, Any] = jwt.decode(
            token,
            key,
            algorithms=[ALGORITHM],
            issuer=issuer,  # only the issuer this key belongs to
            audience=settings.user_token_audience,
            leeway=settings.user_token_clock_skew_seconds,
            options={"require": list(REQUIRED_CLAIMS), "strict_aud": True},
        )
    except jwt.ExpiredSignatureError:
        raise _Rejected("expired") from None
    except jwt.InvalidTokenError as exc:
        raise _Rejected(f"invalid: {type(exc).__name__}") from None

    issued_at, expires_at = claims["iat"], claims["exp"]
    if not _is_number(issued_at) or not _is_number(expires_at):
        raise _Rejected("non-numeric iat or exp")
    if issued_at > time.time() + settings.user_token_clock_skew_seconds:
        raise _Rejected("issued in the future")
    if not 0 < expires_at - issued_at <= settings.user_token_max_lifetime_seconds:
        raise _Rejected("lifetime out of range")
    if not isinstance(claims["jti"], str) or not 0 < len(claims["jti"]) <= 128:
        raise _Rejected("bad jti")
    # TODO(datastores): reject a reused `jti` within its lifetime (Redis SET NX with expiry).
    return claims


def _identifier(value: Any, claim: str) -> str:
    """Ids are strings (JWT requires it for `sub`; the others follow), in a narrow alphabet."""
    if not isinstance(value, str) or not _ID_PATTERN.fullmatch(value):
        raise _Rejected(f"bad {claim}")
    return value


def _site_name(value: Any) -> str:
    """The site's unique name: a short printable string (ai_billing_info.sitename is 50 chars)."""
    if not isinstance(value, str) or not 0 < len(value) <= 50 or not value.isprintable():
        raise _Rejected("bad site_name")
    return value


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)
