"""Billing: exact costs per provider, the row written to ai_billing_info, failures logged not raised."""

from __future__ import annotations

import json
import logging
from decimal import Decimal
from typing import Any

from ai_core.billing.repository import BillingRepository
from ai_core.billing.service import BillingRecorder, cost
from ai_core.context import RequestContext
from ai_core.datastores.mysql import ExecuteResult
from ai_core.errors import UpstreamUnavailableError
from ai_core.llm.catalog import get_model
from ai_core.llm.types import Usage

CTX = RequestContext(
    site_id="7", archive_id="1001", agent_id="alice", site_name="Acme", client="streams-node"
)


def test_openai_cost_matches_the_existing_formula() -> None:
    # 600 uncached x 0.40 + 400 cached x 0.10 + 100 output x 1.60, per 1M tokens
    bill = cost(
        get_model("gpt-4.1-mini"), Usage(input_tokens=1000, cached_input_tokens=400, output_tokens=100)
    )
    assert bill["non_cached_input_tokens"] == 600
    assert bill["bill_amount"] == Decimal("0.000440")  # 0.00024 + 0.00004 + 0.00016


def test_anthropic_cost_prices_cache_writes() -> None:
    usage = Usage(input_tokens=2600, cached_input_tokens=2000, cache_write_tokens=500, output_tokens=40)
    bill = cost(get_model("claude-sonnet-5-5"), usage)
    # 100 x 2.00 + 2000 x 0.10 + 500 x 2.50 + 40 x 10.00, per 1M tokens
    assert bill["billing_cache_write"] == Decimal("0.00125")
    assert bill["bill_amount"] == Decimal("0.002050")


def test_amount_rounds_to_the_column() -> None:
    bill = cost(get_model("gpt-4o-mini"), Usage(input_tokens=7, output_tokens=3))
    assert bill["bill_amount"] == Decimal("0.000003")  # 0.00000105 + 0.0000018, half up


class _RecordingMySQL:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.fail = fail

    async def execute(self, database: str, sql: str, params: dict[str, Any]) -> ExecuteResult:
        if self.fail:
            raise UpstreamUnavailableError()
        self.calls.append((database, sql, params))
        return ExecuteResult(rowcount=1, last_insert_id=1)


async def test_row_written_from_the_verified_context() -> None:
    mysql = _RecordingMySQL()
    recorder = BillingRecorder(BillingRepository(mysql))  # type: ignore[arg-type]
    usage = Usage(input_tokens=1000, cached_input_tokens=400, output_tokens=100)
    await recorder.record(
        CTX, operation="chat_summary", model=get_model("gpt-4.1-mini"), usage=usage, complete=True
    )
    database, sql, params = mysql.calls[0]
    assert database == "streams" and sql.startswith("INSERT INTO ai_billing_info")
    extra = json.loads(params.pop("extra_data"))
    assert params == {
        "site_id": "7",
        "agent_id": "alice",
        "site_name": "Acme",
        "model_id": "114",
        "model_name": "gpt-4.1-mini",
        "model_provider": "OpenAI",
        "operation": "chat_summary",
        "bill_amount": Decimal("0.000440"),
    }
    assert extra["cached_input_tokens"] == 400 and extra["complete"] is True


async def test_failed_insert_is_logged_with_the_full_record(caplog) -> None:
    recorder = BillingRecorder(BillingRepository(_RecordingMySQL(fail=True)))  # type: ignore[arg-type]
    with caplog.at_level(logging.ERROR, logger="ai_core.billing"):
        await recorder.record(
            CTX,
            operation="chat_summary",
            model=get_model("gpt-4.1-mini"),
            usage=Usage(1000, 0, 0, 100),
            complete=False,
        )
    # The repository also logs its failed query (without values); this test is about billing's line.
    (record,) = [r for r in caplog.records if r.name == "ai_core.billing"]
    assert record.getMessage() == "billing record not saved"
    assert record.fields["site_id"] == "7" and record.fields["bill_amount"] == Decimal("0.000560")
    assert record.fields["breakdown"]["complete"] is False
