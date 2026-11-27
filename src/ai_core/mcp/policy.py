"""Deny-by-default tool policy, checked before every tool call.

Every tool must have a rule here, or it cannot run. Rules decide whether this caller may
run this tool right now; feature services still check channel/file permissions.

`external` and `write` are recorded for every tool now, so each tool's exposure is decided when
it is written: phase 2 lets external clients use only `external` tools (ARCHITECTURE §6), and
`write` tools will go through pending actions.

Planned additions: untrusted-content session flags (after a tool returns user content,
writes elsewhere need confirmation), pending-action approval for risky writes.
"""

from __future__ import annotations

from dataclasses import dataclass

from ai_core.context import RequestContext
from ai_core.errors import PermissionDeniedError


@dataclass(frozen=True, slots=True)
class ToolRule:
    external: bool = False  # could it ever be offered to external AI clients (phase 2)?
    write: bool = False  # does it change data?


# One entry per tool, added with the tool (see AGENTS.md, "Add a tool").
TOOL_RULES: dict[str, ToolRule] = {}


def check_tool_call(tool: str, ctx: RequestContext) -> None:
    if TOOL_RULES.get(tool) is None:
        raise PermissionDeniedError(f"Tool '{tool}' is not allowed.")
