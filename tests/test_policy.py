from __future__ import annotations

import pytest

from ai_core.context import RequestContext
from ai_core.errors import PermissionDeniedError
from ai_core.mcp.policy import TOOL_RULES, ToolRule, check_tool_call
from ai_core.mcp.servers import internal_server

IN_APP = RequestContext(site_id="s", archive_id="u", agent_id="a", site_name="Acme", client="streams-node")


def test_unknown_tool_denied() -> None:
    with pytest.raises(PermissionDeniedError):
        check_tool_call("not-a-tool", IN_APP)


def test_tool_with_a_rule_allowed(monkeypatch) -> None:
    monkeypatch.setitem(TOOL_RULES, "some_tool", ToolRule())
    check_tool_call("some_tool", IN_APP)


async def test_every_registered_tool_has_a_rule() -> None:
    tools = {tool.name for tool in await internal_server().list_tools()}
    assert tools <= TOOL_RULES.keys(), f"Tools without a policy rule: {tools - TOOL_RULES.keys()}"
