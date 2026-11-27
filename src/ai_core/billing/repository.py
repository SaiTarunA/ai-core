"""Writes billing records."""

from __future__ import annotations

from typing import Any

from ai_core.billing.queries import INSERT_BILLING_RECORD
from ai_core.context import RequestContext
from ai_core.datastores.tenant_repository import TenantRepository


class BillingRepository(TenantRepository):
    async def insert(self, ctx: RequestContext, record: dict[str, Any]) -> None:
        await self._execute(ctx, INSERT_BILLING_RECORD, site_name=ctx.site_name, **record)
