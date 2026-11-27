"""SQL for ai_billing_info (streams). Site and user come from RequestContext."""

from __future__ import annotations

from ai_core.datastores.tenant_repository import Query

INSERT_BILLING_RECORD = Query(
    "streams",
    "INSERT INTO ai_billing_info (siteid, agentid, sitename, model_id, modelname, model_provider, "
    "ai_operation_type, bill_amount, extra_data) VALUES (:site_id, :agent_id, :site_name, :model_id, "
    ":model_name, :model_provider, :operation, :bill_amount, :extra_data)",
)
