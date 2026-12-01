"""Turns the usage of a model call (llm/) or an embedding call (embeddings/) into an `ai_billing_info` row.

Follows the existing projects' billing service (same table, columns and `extra_data` keys),
with these differences:

- Works for every provider: cached reads and Anthropic's cache writes are priced separately
  (OpenAI's input count includes cached tokens; Anthropic's does not, our Usage always does).
- Money is Decimal, rounded to the column's 6 decimals, never float.
- Site, user and site name come from the verified RequestContext, not request data.
- Hosted web searches are billed per search (`web_search_requests`, `billing_web_search`).
- A call cut off early (a cancelled stream) is still billed, marked `"complete": false`.
- A failed insert is never silent: the full record (no message content) is logged at ERROR so
  it can be reconciled. It never fails the user's request.
"""

from __future__ import annotations

import json
import logging
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from ai_core.billing.repository import BillingRepository
from ai_core.context import RequestContext
from ai_core.embeddings.catalog import EmbeddingModel
from ai_core.llm.catalog import ModelSpec, Prices
from ai_core.llm.types import Usage

log = logging.getLogger("ai_core.billing")

_PER_TOKEN = Decimal(1_000_000)
_SIX_PLACES = Decimal("0.000001")  # bill_amount is decimal(10,6)


def cost(model: ModelSpec, usage: Usage) -> dict[str, Any]:
    """The bill for one model call, with the breakdown stored in extra_data."""
    return _breakdown(
        model.prices_for(usage.input_tokens),
        model.web_search_price,
        usage,
        max_input_tokens=model.max_input_tokens,
        max_output_tokens=model.max_output_tokens,
    )


def embedding_cost(model: EmbeddingModel, input_tokens: int) -> dict[str, Any]:
    """The bill for one embedding call: input tokens only, in the same extra_data layout (no cache
    discount, no output, no web search)."""
    return _breakdown(
        Prices(model.price, model.price, model.price, Decimal(0)),
        Decimal(0),
        Usage(input_tokens=input_tokens),
        max_input_tokens=model.max_input_tokens,
        max_output_tokens=0,
    )


def _breakdown(
    prices: Prices, web_search_price: Decimal, usage: Usage, *, max_input_tokens: int, max_output_tokens: int
) -> dict[str, Any]:
    uncached = max(usage.input_tokens - usage.cached_input_tokens - usage.cache_write_tokens, 0)
    billing_prompt = uncached * prices.input / _PER_TOKEN
    billing_cached_prompt = usage.cached_input_tokens * prices.cached_input / _PER_TOKEN
    billing_cache_write = usage.cache_write_tokens * prices.cache_write / _PER_TOKEN
    billing_completion = usage.output_tokens * prices.output / _PER_TOKEN
    billing_web_search = usage.web_searches * web_search_price
    total = (
        billing_prompt + billing_cached_prompt + billing_cache_write + billing_completion + billing_web_search
    )
    return {
        "input_tokens": usage.input_tokens,
        "non_cached_input_tokens": uncached,
        "cached_input_tokens": usage.cached_input_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "output_tokens": usage.output_tokens,
        "web_search_requests": usage.web_searches,
        "input_token_price": prices.input,
        "cached_input_token_price": prices.cached_input,
        "cache_write_token_price": prices.cache_write,
        "output_token_price": prices.output,
        "web_search_price": web_search_price,
        "billing_prompt": billing_prompt,
        "billing_cached_prompt": billing_cached_prompt,
        "billing_cache_write": billing_cache_write,
        "billing_completion": billing_completion,
        "billing_web_search": billing_web_search,
        "bill_amount": total.quantize(_SIX_PLACES, rounding=ROUND_HALF_UP),
        "max_input_tokens": max_input_tokens,
        "max_output_tokens": max_output_tokens,
    }


class BillingRecorder:
    """The recorder of the LLM gateway and of the Embedder: one row per call."""

    def __init__(self, repository: BillingRepository) -> None:
        self._repository = repository

    async def record(
        self, ctx: RequestContext, *, operation: str, model: ModelSpec, usage: Usage, complete: bool
    ) -> None:
        """A model call (the LLM gateway)."""
        breakdown = {**cost(model, usage), "complete": complete}
        await self._insert(
            ctx, operation, model.billing_id, model.billing_name, model.billing_provider, breakdown
        )

    async def record_embedding(
        self, ctx: RequestContext, *, operation: str, model: EmbeddingModel, input_tokens: int
    ) -> None:
        """An embedding call (the Embedder). Always complete: embeddings are never streamed."""
        breakdown = {**embedding_cost(model, input_tokens), "complete": True}
        await self._insert(
            ctx, operation, model.billing_id, model.billing_name, model.billing_provider, breakdown
        )

    async def _insert(
        self,
        ctx: RequestContext,
        operation: str,
        model_id: str,
        model_name: str,
        model_provider: str,
        breakdown: dict[str, Any],
    ) -> None:
        record = {
            "model_id": model_id,
            "model_name": model_name,
            "model_provider": model_provider,
            "operation": operation,
            "bill_amount": breakdown["bill_amount"],
            "extra_data": json.dumps(breakdown, default=str, indent=2),
        }
        try:
            await self._repository.insert(ctx, record)
        except Exception:
            log.exception(
                "billing record not saved",
                extra={
                    "fields": {
                        "site_id": ctx.site_id,
                        "agent_id": ctx.agent_id,
                        "site_name": ctx.site_name,
                        **{k: v for k, v in record.items() if k != "extra_data"},
                        "breakdown": json.loads(record["extra_data"]),
                    }
                },
            )
