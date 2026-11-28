"""The agent's in-process tool calls run as the user from the REST request, and only that user."""

from __future__ import annotations

import asyncio
import json
import logging

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from ai_core.agent import mcp_client
from ai_core.context import RequestContext
from ai_core.mcp.servers import internal_server
from ai_core.observability.logging import TextFormatter


def _ctx(user: str, site: str) -> RequestContext:
    return RequestContext(
        site_id=site, archive_id=user, agent_id=f"agent-{user}", site_name="Acme", client="streams-node"
    )


async def test_tool_runs_as_bound_user(caller_tool: str) -> None:
    who = await mcp_client.call_tool(_ctx("alice", "t1"), caller_tool)
    assert who == {
        "site_id": "t1",
        "archive_id": "alice",
        "agent_id": "agent-alice",
        "client": "in-app-agent",
    }


async def test_concurrent_users_stay_isolated(caller_tool: str) -> None:
    users = [(f"user-{i}", f"site-{i % 3}") for i in range(20)]
    results = await asyncio.gather(*(mcp_client.call_tool(_ctx(u, t), caller_tool) for u, t in users))
    assert [(r["archive_id"], r["site_id"]) for r in results] == users


class _LineCapture(logging.Handler):
    """Formats at emit time, like the real handler, while the call's log context is bound."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.setFormatter(TextFormatter())
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


async def test_tool_call_logs_carry_the_caller(caller_tool: str) -> None:
    ctx = _ctx("alice", "t1")
    logger, capture = logging.getLogger("ai_core.mcp"), _LineCapture()
    previous_level = logger.level
    logger.addHandler(capture)
    logger.setLevel(logging.INFO)
    try:
        await mcp_client.call_tool(ctx, caller_tool)
    finally:
        logger.removeHandler(capture)
        logger.setLevel(previous_level)
    lines = [line for line in capture.lines if " - tool call | " in line]
    assert len(lines) == 1
    assert "archive_id=alice " in lines[0]
    assert "site_id=t1 " in lines[0]
    assert "client=in-app-agent" in lines[0]
    assert f"request_id={ctx.request_id} " in lines[0]  # same id as the REST request


async def test_no_bound_user_means_no_access(caller_tool: str) -> None:
    async with Client(internal_server()) as client:
        with pytest.raises(ToolError) as raised:
            await client.call_tool(caller_tool, {})
    assert json.loads(str(raised.value))["code"] == "unauthenticated"
