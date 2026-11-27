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
from ai_core.observability.logging import JsonFormatter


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


class _JsonCapture(logging.Handler):
    """Formats at emit time, like the real handler, while the call's log context is bound."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.setFormatter(JsonFormatter())
        self.lines: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(json.loads(self.format(record)))


async def test_tool_call_logs_carry_the_caller(caller_tool: str) -> None:
    ctx = _ctx("alice", "t1")
    logger, capture = logging.getLogger("ai_core.mcp"), _JsonCapture()
    previous_level = logger.level
    logger.addHandler(capture)
    logger.setLevel(logging.INFO)
    try:
        await mcp_client.call_tool(ctx, caller_tool)
    finally:
        logger.removeHandler(capture)
        logger.setLevel(previous_level)
    lines = [line for line in capture.lines if line["message"] == "tool call"]
    assert len(lines) == 1
    assert lines[0]["archive_id"] == "alice"
    assert lines[0]["site_id"] == "t1"
    assert lines[0]["client"] == "in-app-agent"
    assert lines[0]["request_id"] == ctx.request_id  # same id as the REST request


async def test_no_bound_user_means_no_access(caller_tool: str) -> None:
    async with Client(internal_server()) as client:
        with pytest.raises(ToolError) as raised:
            await client.call_tool(caller_tool, {})
    assert json.loads(str(raised.value))["code"] == "unauthenticated"
