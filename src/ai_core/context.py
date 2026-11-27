"""The per-request context every feature receives as its first argument."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

# RequestContext.client for tool calls made by the in-app agent, acting for the REST caller's user.
# (For REST calls, `client` is the calling service's issuer name, e.g. "streams-node".)
IN_APP_AGENT_CLIENT = "in-app-agent"


def new_request_id() -> str:
    return uuid.uuid4().hex


@dataclass(frozen=True, slots=True)
class RequestContext:
    """Who is calling, and for which site.

    Built only by the auth layer from a verified token. Never construct it from request
    arguments, query parameters, headers set by other services, or anything an LLM produced.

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
