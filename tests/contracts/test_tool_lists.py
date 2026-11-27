"""Contract: the exact tools the internal server exposes. Adding a tool is always a reviewed change."""

from __future__ import annotations

from fastmcp import Client

from ai_core.mcp.servers import internal_server

PUBLIC_TOOLS: set[str] = set()  # also offered to external clients in phase 2
INTERNAL_ONLY_TOOLS: set[str] = set()


async def test_internal_server_tools() -> None:
    async with Client(internal_server()) as client:
        assert {t.name for t in await client.list_tools()} == PUBLIC_TOOLS | INTERNAL_ONLY_TOOLS
