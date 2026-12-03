"""The system context of scheduled jobs: one site, no user, named after the job."""

from __future__ import annotations

import pytest

from ai_core.context import system_context


def test_a_system_context_has_a_site_and_no_user() -> None:
    ctx = system_context("7", "drive-retention")
    assert (ctx.site_id, ctx.archive_id, ctx.agent_id) == ("7", "", "")
    assert ctx.client == "system:drive-retention"


def test_a_system_context_needs_a_site() -> None:
    with pytest.raises(ValueError):
        system_context("", "drive-retention")
