"""The per-request context every feature receives as its first argument."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

# RequestContext.client for tool calls made by the in-app agent, acting for the REST caller's user.
# (For REST calls, `client` is the calling service's issuer name, e.g. "streams-node".)
IN_APP_AGENT_CLIENT = "in-app-agent"
# RequestContext.client of a scheduled job is this prefix and the job's name (system_context).
SYSTEM_CLIENT_PREFIX = "system:"


def new_request_id() -> str:
    return uuid.uuid4().hex


@dataclass(frozen=True, slots=True)
class RequestContext:
    """Who is calling, and for which site.

    Built only by the auth layer from a verified token, or by `system_context` for a scheduled
    job. Never construct it from request arguments, query parameters, headers set by other
    services, or anything an LLM produced.

    Ids use the Streams names: `site_id` is the tenant (siteid); `archive_id` is the user
    (im_archiveid, globally unique, the id to key user data on); `agent_id` is the user's
    username, unique only within a site, so never use it on its own to find a user.
    `site_name` is the site's unique name (for billing records and display, never for access).

    `client` names the caller: the calling service's issuer (e.g. "streams-node") for REST
    calls, IN_APP_AGENT_CLIENT for the agent's tool calls. It never grants extra rights: the
    user's own permissions always apply.
    """

    site_id: str
    archive_id: str
    agent_id: str
    site_name: str
    client: str
    request_id: str = field(default_factory=new_request_id)


def system_context(site_id: str, job: str) -> RequestContext:
    """A site-only context for a scheduled job, never for a request (ARCHITECTURE §5 and §14,
    2026-12-02: the one exception to "only from a verified token"). `site_id` must come from
    ai-core's own stored rows, never from a caller or a model. It has no user: queries scoped to a
    user (`Scope.USER`) match nothing, and its `client` ("system:<job>") names the job in logs."""
    if not site_id:
        raise ValueError("A system context needs a site.")
    return RequestContext(
        site_id=site_id, archive_id="", agent_id="", site_name="", client=f"{SYSTEM_CLIENT_PREFIX}{job}"
    )
