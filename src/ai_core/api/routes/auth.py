"""Who the caller is, from its verified user token.

For callers (the Node backend) to check their token integration: it returns only the identity
in the caller's own token, reads no data, and never goes through the agent or MCP.
"""

from __future__ import annotations

from fastapi import APIRouter

from ai_core.api.dependencies import RequestContextDep

router = APIRouter(prefix="/v1/auth", tags=["auth"])


@router.get("/me")
async def me(ctx: RequestContextDep) -> dict[str, str]:
    return {
        "site_id": ctx.site_id,
        "archive_id": ctx.archive_id,
        "agent_id": ctx.agent_id,
        "site_name": ctx.site_name,
        "client": ctx.client,
    }
