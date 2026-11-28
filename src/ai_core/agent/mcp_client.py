"""The in-app agent's access to tools: the internal MCP server, in-process, as the current user."""

from __future__ import annotations

from typing import Any

from ai_core.context import RequestContext
from ai_core.mcp.inprocess import internal_tools_session


async def call_tool(ctx: RequestContext, name: str, arguments: dict[str, Any] | None = None) -> Any:
    async with internal_tools_session(ctx) as client:
        return (await client.call_tool(name, arguments or {})).data
