"""Shared test setup. Settings are read at import, so the environment is set first."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

# Trusted callers' signing keys. ai-core is configured with their public keys only.
NODE_KEY = ec.generate_private_key(ec.SECP256R1())  # stands in for the Node backend's key
NODE_KEY_ID = "node-test-1"
NODE_NEXT_KEY = ec.generate_private_key(ec.SECP256R1())  # Node's second key, as during a rotation
NODE_NEXT_KEY_ID = "node-test-2"
OTHER_CALLER_KEY = ec.generate_private_key(ec.SECP256R1())  # another trusted service
OTHER_CALLER_KEY_ID = "other-test-1"
OTHER_CALLER = "other-service"


def public_pem(key: ec.EllipticCurvePrivateKey) -> str:
    return (
        key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )


os.environ.update(
    {
        # Point at a folder with no env files, so a developer's local .env files never leak in.
        "AI_CORE_CONFIG_DIR": str(Path(__file__).parent / "no-config-files"),
        "AI_CORE_ENVIRONMENT": "local",
        "AI_CORE_USER_TOKEN_KEYS": json.dumps(
            {
                NODE_KEY_ID: {"issuer": "streams-node", "public_key": public_pem(NODE_KEY)},
                NODE_NEXT_KEY_ID: {"issuer": "streams-node", "public_key": public_pem(NODE_NEXT_KEY)},
                OTHER_CALLER_KEY_ID: {"issuer": OTHER_CALLER, "public_key": public_pem(OTHER_CALLER_KEY)},
            }
        ),
    }
)


def user_token(
    *,
    lifetime: int = 60,
    key: ec.EllipticCurvePrivateKey = NODE_KEY,
    kid: str | None = NODE_KEY_ID,
    **overrides: Any,
) -> str:
    """A user token as a trusted caller (default: Node) signs it. Pass a claim as None to omit it."""
    now = int(time.time())
    claims: dict[str, Any] = {
        "iss": "streams-node",
        "aud": "ai-core",
        "sub": "archive-1",
        "site_id": "site-1",
        "agent_id": "alice",
        "site_name": "Acme Corp",
        "iat": now,
        "exp": now + lifetime,
        "jti": uuid.uuid4().hex,
    }
    claims.update(overrides)
    claims = {name: value for name, value in claims.items() if value is not None}
    headers = {"kid": kid} if kid is not None else {}
    return jwt.encode(claims, key, algorithm="ES256", headers=headers)


def auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def _isolated_operation_registry():
    """Operations declared by one test must not make another test's gateway startup check fail."""
    from ai_core.embeddings.embedder import DECLARED_EMBEDDING_OPERATIONS
    from ai_core.llm.gateway import DECLARED_OPERATIONS

    registries = (DECLARED_OPERATIONS, DECLARED_EMBEDDING_OPERATIONS)
    saved = [set(registry) for registry in registries]
    for registry in registries:
        registry.clear()
    yield
    for registry, before in zip(registries, saved, strict=True):
        registry.clear()
        registry.update(before)


CALLER_TOOL = "test_caller"


@pytest.fixture
def caller_tool(monkeypatch):
    """A test-only internal tool returning the caller it runs as. Registered for one test only,
    so production has no such tool; proves the in-process MCP path runs as the right user."""
    from fastmcp.dependencies import Depends

    from ai_core.context import RequestContext
    from ai_core.mcp.auth import current_context
    from ai_core.mcp.policy import TOOL_RULES, ToolRule
    from ai_core.mcp.providers import internal_only

    async def test_caller(ctx: RequestContext = Depends(current_context)) -> dict[str, str]:
        """Return the caller this tool call runs as."""
        return {
            "site_id": ctx.site_id,
            "archive_id": ctx.archive_id,
            "agent_id": ctx.agent_id,
            "client": ctx.client,
        }

    internal_only.tool(name=CALLER_TOOL)(test_caller)
    monkeypatch.setitem(TOOL_RULES, CALLER_TOOL, ToolRule())
    yield CALLER_TOOL
    internal_only.remove_tool(CALLER_TOOL)
