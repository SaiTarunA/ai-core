"""In-process access to the internal MCP server, used by the in-app agent."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import replace

from fastmcp import Client

from ai_core.context import IN_APP_AGENT_CLIENT, RequestContext
from ai_core.mcp.auth import bind_inprocess_context
from ai_core.mcp.servers import internal_server


@asynccontextmanager
async def internal_tools_session(ctx: RequestContext) -> AsyncGenerator[Client, None]:
    """An MCP client session whose tool calls all run as `ctx`'s user, with the agent as client.

    Same user, site and request id as the REST request; only `client` changes, so logs, audit
    records and limits can tell the agent's tool calls apart from the app's own calls.
    """
    with bind_inprocess_context(replace(ctx, client=IN_APP_AGENT_CLIENT)):
        async with Client(internal_server()) as client:
            yield client
