# Streams AI: Architecture and Decisions (v1)

This is the source of truth for how the Streams AI system is designed and why. Read it before
changing anything structural. If a change would contradict a decision here, stop and ask.

Status: proposed v1 design. Expected to evolve as we build; the security rules do not.

**Phasing (decided 2026-11-26):** v1 ships the REST API (through the Node backend) and the
in-app agent with the internal MCP server. **External MCP is phase 2**: mcp-edge, the ai-core
public-tools process (:8001), OAuth 2.1 and token exchange need the auth service to build an
OAuth server first. Their design below stays the target. Their code was removed from ai-core
(2026-11-26) to keep v1 small; the mcp-edge repository is kept as it is, frozen. :8001 and the
edge stay closed until phase 2.

## 1. What we are building

Streams is a multi-tenant team chat platform (like Slack or Teams). Many companies (tenants)
share the infrastructure; each user belongs to exactly one tenant; within a tenant, users see
different channels and files.

The AI features (hybrid search, chat summaries, search answers with citations, document
intelligence, an in-app assistant) are exposed three ways:

1. **REST API** for the Streams web and mobile apps, always called through the existing
   Streams **Node.js backend**, never by the apps directly.
2. **Internal MCP server** for our own in-app AI agent: the full toolset, in-process.
3. **Public MCP tools** for external AI clients (ChatGPT, Claude and others) through a
   separate internet-facing **edge** service.

Security is the top priority. Assume fast, automated attackers: defences must be automatic,
and the exposed surface minimal.

## 2. System overview

```
 Internet
   │                                   │
 External AI apps (ChatGPT, Claude)    Streams web / mobile apps
   │ OAuth token (aud = mcp-edge)       │ Streams session
   ▼                                   ▼
 ┌─────────────┐   token exchange   ┌──────────────┐
 │  mcp-edge   │◄──────────────────►│ Auth service │        ┌──────────────┐
 │ (no creds)  │    (RFC 8693)      └──────────────┘        │ Node backend │ (existing)
 └──────┬──────┘                                            └──────┬───────┘
        │ exchanged JWT (aud = ai-core-public, ≤5 min)              │ Node-signed user JWT
        │                                                           │ (aud = ai-core, ≤60 s)
 ═══════╪════════════════ shared private network ══════════════════╪═══════════════
        ▼                                                           ▼
 ┌──────────────────────────── ai-core server ─────────────────────────────────────┐
 │  public-tools process :8001          api process :8000                          │
 │  /mcp/public (public tools only)     REST API + in-app agent                    │
 │  scoped DB grants                    + internal MCP server (in-process only)    │
 │                 features/ (business logic, authorization, tenant isolation)     │
 └─────────────────────────────────────────┬───────────────────────────────────────┘
                                           ▼
                     MySQL · OpenSearch · Redis (accept ai-core only) · OpenAI
                     Document parsing: sandboxed worker (no network, no credentials)
```

## 3. Services and processes

| Component | Repo | Reachable from | Holds |
|---|---|---|---|
| **mcp-edge** (phase 2) | `mcp-edge` | Internet (HTTPS) | No data credentials, no signing keys. Only its own private key for token exchange |
| **Node backend** (existing) | — | Internet (as today) | Its existing credentials + the private key that signs user tokens for ai-core |
| **ai-core api process** `:8000` | `ai-core` | Node backend only | Full application DB access |
| **ai-core public-tools process** `:8001` (phase 2) | `ai-core` | mcp-edge only | Scoped DB grants: only tables/writes public tools need |
| **Document parsing worker** | `ai-core` | ai-core only | Nothing: no network, no credentials |
| **Data servers** | — | ai-core only | — |

The two ai-core processes run from the same build as **separate OS users**, each with its
**own config file** readable only by that user (plus a shared common file that holds no
secrets), and **separate OpenAI keys** with separate
spending limits. Background workers (indexing, outbox, attachments) run as today.

There is no DMZ: all servers share one private network. Isolation relies on **host firewalls**
(see §7).

## 4. Request paths

**Streams apps (search, summaries, documents):** app → Node backend (checks the Streams
session as today) → ai-core `:8000` REST (Node-signed user JWT) → feature services → response
(streamed back through Node without buffering).

**In-app assistant:** app → Node → ai-core `:8000` agent endpoint → agent → MCP client →
internal MCP server, **all in-process** → tools run as the user (RequestContext bound from the
REST request) → answer streamed back through Node. Risky actions become pending actions the
user approves in the app (through Node).

**External AI clients (phase 2):** ChatGPT → mcp-edge `/mcp` (OAuth token issued for the edge) →
token exchange at the auth service → ai-core `:8001 /mcp/public` with the exchanged JWT →
policy + permission checks → public tools → result back through the edge.

## 5. Identity and tokens

- **The tenant and user always come from a verified token.** Never from tool arguments,
  query parameters, request bodies, headers set by other services, or anything an LLM produced.
  One exception (2026-12-02): a scheduled job with no caller (Drive retention) uses
  `context.system_context(site_id, job)`: one site, no user (user-scoped queries match nothing),
  the site taken only from ai-core's own rows; its client name `system:<job>` no caller may take.
- **api process: user tokens signed by a trusted caller.** In v1 the only caller is the Node
  backend (caller name `streams-node`). Node checks the user's Streams session (`xauthtoken` +
  `agentid` against `authkeys`) exactly as it does today, then signs a short-lived JWT for that
  user and sends it as `Authorization: Bearer <jwt>`, never in a query string. One fresh token
  per request. Integration guide for callers: `docs/USER_TOKENS.md` (in ai-core).
  - **Asymmetric keys (ES256, P-256).** Each private key exists only in its caller (Node: a file
    readable only by Node's OS user). ai-core holds only public keys (`AI_CORE_USER_TOKEN_KEYS`,
    by key id), so it can verify tokens but never create one. No shared secrets (HS256).
  - **Each key is bound to one caller name** (`issuer`): a key only verifies tokens whose `iss`
    is its own caller. A valid signature proves which caller sent the request and which user it
    acts for: there is no separate service credential. `RequestContext.client` is that caller
    name, so logs, audit and limits show which service called.
  - **Claims:**

    | Claim | Value |
    |---|---|
    | header `alg` / `kid` | `ES256` / the signing key's id (selects the public key; enables rotation) |
    | `iss` / `aud` | The caller name (Node: `streams-node`) / `ai-core` |
    | `sub` | The user's `im_archiveid` (string) |
    | `site_id` / `agent_id` | The user's `siteid` / `agentid` (strings) |
    | `site_name` | The site's unique name (≤ 50 chars), for billing records |
    | `iat`, `exp` | Lifetime ≤ 60 s (5 s clock skew allowed) |
    | `jti` | Unique token id (one-time use, enforced once Redis is in place) |

  - **ai-core checks**, every one failing closed with the same generic 401 (the reason is
    logged, never the token): size; `alg` pinned to ES256 (the header is never trusted);
    known `kid`; signature; `iss` equals the key's caller; `aud` (exact string); `exp` and `iat` (not in the future);
    lifetime ≤ 60 s; every claim present; ids are strings in a narrow alphabet.
  - **Key rotation:** add the caller's new public key under a new `kid`, switch the caller to
    the new private key, then remove the old public key. Key changes are reviewed config changes: whoever can
    replace a public key can sign as anyone.
  - ai-core no longer reads `authkeys` and never sees the `xauthtoken`. The user JWT is never
    logged, given to the LLM or tools, or forwarded anywhere.
  - Known risk, owned by the auth service: `xauthtoken`s carry no expiry and are removed by
    manual cleanup (reportedly about every 15 days). Node's check is the gate.
- **Identity model:** tenant = `siteid`. User = `im_archiveid` (archiveid), which is globally
  unique. `agentid` is unique only within a site, so a user is never looked up by `agentid`
  alone: always together with `siteid`, or through the archiveid. Streams tables use both ids.
  `RequestContext` uses the same names: `site_id`, `archive_id`, `agent_id`.
- **External clients (phase 2):** OAuth 2.1 access tokens issued by the auth service **for the edge**
  (audience `mcp-edge`). Write tools require separate write scopes approved by the user.
- **Edge → core (phase 2):** the edge never forwards the client's token (MCP specification). It
  exchanges it (RFC 8693, client authentication with `private_key_jwt`) for a JWT:

| Claim | Value |
|---|---|
| `iss` | The auth service |
| `aud` | `ai-core-public` |
| `sub`, `site_id`, `agent_id` | The user (`im_archiveid`), their site and `agentid` |
| `scope` | Only scopes the user consented to |
| `client_id` | The external AI client (e.g. `chatgpt`) |
| `act` | `{"sub": "mcp-edge"}`: the edge acts on the user's behalf |
| `iat`, `exp` | Lifetime ≤ 5 minutes |

  ai-core validates signature, issuer, audience, algorithm, expiry, lifetime, user, site,
  client and actor locally (public keys / JWKS). The auth service issues it only for a valid user
  token issued for the edge. The edge never holds a key that can sign core tokens.

## 6. MCP design

- **Two FastMCP servers built from shared components** (`LocalProvider`s):
  - `public` tools → on both servers; `internal_only` tools → internal server only.
  - Internal server: in-process only (agent). Never mounted or served over HTTP.
  - Later, not v1 (discussed 2026-11-26): internal agents in other projects may need these
    tools. They would get a **separate** network-served MCP process (own port and firewall
    rule, own OS user, own contract-tested tool list, own audience), authenticated with user
    tokens from their own caller keys. Not a mount on the `:8000` app. The in-app agent stays
    in-process. Open question before building it: do those agents always act for a logged-in
    user, or also on their own (needs a separate service-identity design)?
  - Public-tools server: `:8001 /mcp/public`, exchanged tokens only.
- **Tool tiers** (folders): `atomic/` (one operation), `composed/` (fixed chain of steps),
  `workflow/` (common multi-step intent). External clients mostly get composed/workflow tools.
- **Deny-by-default tool policy** (`mcp/policy.py`): every tool must have a rule, or it
  cannot run. Rules: available to external clients?, write?; phase 2 adds required scopes. Planned:
  untrusted-content session flag (after a tool returns user content, writing elsewhere needs
  confirmation), pending actions, tenant admin opt-in.
- **Middleware pipeline** (`mcp/middleware.py`): error mapping (outermost) → logging → tool
  policy → (planned: tenant policy, rate limits, audit) → tool.
- **Public write tools are allowed, with conditions:** separate write scopes; tenant admin
  opt-in (per tool); additive actions only (post, react, create; no edit/delete of existing
  content); only to places the user can already post; stricter rate limits; visible
  attribution ("posted by Priya via ChatGPT"); risky writes become **pending actions** the
  user approves inside Streams.
- **Tool outputs:** compact, citation-friendly (ids, channel, author, time, snippet, deep link),
  user content marked as untrusted, size-capped. Tool descriptions are written as prompts.
- **No** URL-fetching tools (one exception: the providers' hosted web search, opt-in per operation (`Operation(web_search=True)`, decided 2026-11-26)), **no** raw query tools, **no** auto-generation of tools from REST
  routes (`FastMCP.from_fastapi`).
- **Contract tests** fix the exact tool list of each server; exposing a tool publicly is
  always a reviewed change.
- Transport: Streamable HTTP (`transport="http"`, the default), `stateless_http=True`.
  Not legacy SSE, not stdio.

## 7. Network and firewall rules (shared network, no DMZ, no reverse proxy)

- **Edge server:** inbound HTTPS from the internet only. Outbound only to ai-core `:8001`,
  the auth service and DNS; everything else dropped (log drops and alert on them).
- **ai-core:** `:8001` accepts the edge's address only; `:8000` accepts the Node backend's
  addresses only. Nothing from the internet.
- **Data servers:** accept ai-core servers (and workers) only.
- Dedicated servers: never co-locate the edge with ai-core. Edge runs as its own
  unprivileged user with no SSH keys, deploy credentials or config for other servers.
- Firewall rules are kept in a reviewed file and tested after every change (from the edge,
  the data ports and ai-core `:8000` must be unreachable).
- Planned soon after v1: mutual TLS on every service-to-service connection (private CA),
  systemd hardening on every unit.

## 8. ai-core code structure

```
src/ai_core/
├─ config.py, constants.py, context.py, errors.py, container.py
├─ observability/   logging.py, tracing.py, metrics.py
├─ datastores/      mysql.py, tenant_repository.py, opensearch.py, tenant_index.py,
│                   redis.py, keys.py   (shared plumbing only)
├─ llm/             types.py, catalog.py (models, prices), tools.py, gateway.py,
│                   providers/{openai,anthropic}_provider.py (SDK imports)
├─ embeddings/      types.py, catalog.py (models, sizes, prices), choices.py, embedder.py,
│                   operations.toml, providers/openai_provider.py (SDK import; own API key)
├─ billing/         service.py, repository.py, queries.py   (ai_billing_info, every model and
│                   embedding call)
├─ auth/            user_tokens.py (user JWTs from trusted callers); phase 2: exchanged_tokens.py
├─ tenancy/         settings.py, quotas.py, repository.py, queries.py
├─ governance/      access.py, audit.py, approvals.py, repository.py, queries.py
├─ ratelimit/       token_bucket.py, limits.py
├─ features/        google_drive/, luna_chat/; planned: conversations/, search/, answers/, summaries/
│                   (models.py, service.py, repository.py, queries.py, constants.py, backends/)
│                   google_drive/: service, models, constants, prompts, queries, mysql_store (its
│                   MySQL), summary, background_jobs, retention; google_api/ (client, credentials:
│                   the only code that calls Google); documents/ (text_extraction, chunking,
│                   tokens, chunk_store: OpenSearch, service)
├─ api/             app.py, dependencies.py, errors.py, routes/, schemas/
├─ mcp/             servers.py, providers.py, auth.py, policy.py, middleware.py, inprocess.py,
│                   public_view.py, errors.py, schemas.py, tools/{atomic,composed,workflow}/, prompts/
├─ agent/           orchestrator.py, intent.py, mcp_client.py, prompts.py
├─ workers/         indexing.py, outbox.py, attachments.py, cleanup.py, document_parsing.py
└─ entrypoints/     api.py (:8000); phase 2: public_tools.py (:8001)
tests/              unit/, integration/, isolation/, contracts/, security/
```

- **Datastores:** `datastores/` knows how to connect to each data store (MySQL, Redis,
  OpenSearch) and how to enforce tenant scoping, and nothing about any table, index or
  feature: only shared plumbing (pools, clients, tenant-scoped base repository, tenant-scoped
  base index with the site filter, Redis keys). Each store has a connection module and a tenant
  module: `mysql.py` + `tenant_repository.py`, `opensearch.py` + `tenant_index.py`. Queries live with the area owning the data: `queries.py` holds SQL constants,
  `repository.py` runs them through the tenant-scoped base. Feature-only constants go in the
  feature's `constants.py`; only values shared across areas go in the top-level `constants.py`.
- **Prompts** live with the feature that uses them (`features/summaries/prompts.py`). MCP
  prompts (templates offered to clients) live in `mcp/prompts/`.

## 9. Dependency rules (enforced by Tach and ruff)

Tiers, each importing only from tiers below: entrypoints → transports and consumers (`api`,
`mcp`, `agent`, `workers`) → `features` → platform (`auth`, `tenancy`, `governance`,
`ratelimit`, `datastores`, `llm`, `observability`, `config`, `context`, `errors`).

- `api` and `mcp` never import each other. `api` reaches tools only through `agent`.
- `agent` reaches features only through the internal MCP server (in-process).
- `features` and the platform tier never import FastAPI, FastMCP or Starlette.
- Authorization lives in the feature service layer, shared by REST and MCP, never in routes or tools.
- A feature uses another feature only through its `service.py` / `models.py`.

## 10. Multi-tenancy and data access

- Every feature method takes `RequestContext` first.
- MySQL: shared schema; most tables carry the site id, some are scoped only through a join.
  Every query is a `Query` constant declaring its scope (site, user, or a reviewed unscoped
  exception) and runs through the tenant-scoped base repository, which binds `:site_id`,
  `:archive_id` and `:agent_id` from RequestContext and refuses them from anywhere else; a
  query that does not use its scope's id fails at startup. The client follows the existing
  Streams projects (same settings and defaults; reads on replicas, writes on primaries, each
  host tried up to 3 times; every attempt logged at INFO), except: a write is never retried once
  it may have reached the server; failures raise instead of returning empty results; query
  values, results and MySQL error text are never logged.
- OpenSearch: shared index routed by tenant, mandatory tenant filter in the query builder
  (large tenants may later move to dedicated indexes via the index resolver).
- Redis: every key built by `datastores/keys.py` with a tenant prefix.
- LLM batching never mixes tenants. Caches are keyed per user for user-specific results.
- Channel and file permissions are checked on every call; search results are filtered
  before they reach answers or summaries.
- Rate limits and LLM spending limits per user, tenant and external client.
- Tenant admins control AI settings: AI on/off, allowed external clients, excluded channels,
  external write tools opt-in.
- Cross-tenant isolation tests seed two tenants with similar data and call every tool and
  endpoint as one tenant, asserting nothing from the other appears.

## 11. In-app agent security

The agent's main risk is manipulation (prompt injection via content written by others), not
network exposure. Controls:

- It can never do more than the user: every tool runs with the user's RequestContext.
- Internal-only tools are not privileged tools: no admin, cross-tenant or beyond-user rights.
- No exfiltration channels (no URL fetch, no sending data outside Streams), except the
  providers' hosted web search where an operation opts in: the model writes the search queries,
  so text from the conversation can reach the search engine. Enable it only for operations that
  need it; every search is logged (count) and billed.
- Writes need user confirmation (pending actions); tool output marked untrusted.
- Iteration cap and time limit per turn.
- The Streams apps block remote images and unknown links in AI output.

## 12. Errors

All errors derive from `AICoreError` with `code`, `retryable`, `hint`. Features raise them;
`api/errors.py` maps them to HTTP, `mcp/middleware.py` to structured tool errors. Unexpected
exceptions are masked (`mask_error_details=True`).

## 13. v1 security checklist

- [ ] Tenant isolation in shared data-access code + automated cross-tenant tests
- [ ] Channel/file permission checks on every call; search filtered before answers/summaries
- [x] Strict validation of Node-signed user JWTs on the api port; tokens never logged or forwarded
- [ ] One-time `jti` (replay protection), once Redis is in place
- [ ] Node: private key only in a file readable by Node's OS user; key-rotation runbook
- [ ] Host firewalls as in §7; :8001 and the edge closed until phase 2
- [ ] Phase 2: strict exchanged-token validation on :8001; scoped DB user for public tools
- [ ] Separate OS users and config files for the two ai-core processes
- [ ] Rate limits and LLM spending limits per user, tenant, external client; kill switches
      (disable public MCP / a tenant / an external client instantly, without a deployment)
- [ ] Audit trail of every tool call (user, tenant, client, tool, outcome, trace id)
- [ ] Untrusted-content marking; remote images/unknown links blocked in AI output
- [x] No API docs, debug or skeleton endpoints in production
- [ ] Pinned, hash-checked dependencies; vulnerability alerts; emergency patch procedure
- [ ] Document parsing sandboxed (v1: a child process with time and memory limits and no secrets;
      network isolation still to do at deployment)
- [ ] Penetration test before public beta, including agent manipulation attempts

## 14. Decision log

| Decision | Why |
|---|---|
| FastAPI for REST, FastMCP 4.2.x (`~=4.2.6`) for MCP | FastMCP 4 is built on MCP Python SDK v2; pinned to a minor series to avoid surprise upgrades (moved 4.1 -> 4.2 on 2026-11-26, full suite passing). Dependencies use the newest versions that support Python 3.11 |
| Python ≥ 3.11 | Some target OSes max out at 3.11 (no 3.12+ syntax) |
| No LangChain/LangGraph in v1; our own thin LLM layer on the official `openai` and `anthropic` SDKs (confirmed 2026-11-26 when adding multi-provider support) | Two providers need ~500 lines of adapters; billing, prompt-injection controls and logging rules need full control of what is sent and counted; re-evaluated 2026-11-27: LangChain 1.5 / langchain-core 1.8 now install with our stack (MCP SDK 2.3, FastMCP 4.2) and normalise token usage like we do, but give no prices, no web-search counts, and no per-model handling of reasoning "none"; billing and those rules stay ours either way. `langchain-text-splitters` (standalone) may be used for document chunking. Revisit LangGraph for durable, approval-driven workflows |
| LLM gateway: features call `LLMGateway` with a named `Operation` (a name only). Everything about how an operation calls a model is in the committed `llm/operations.toml` (2026-11-27): `[defaults]` (one place for the default model, the planned single-model setup) plus `[operations.<name>]` with only the differences; every operation must have an entry (checked at startup). `AI_CORE_LLM__FORCE_MODEL` (env) is the only outside override: the model for every operation, for outages | No feature imports an SDK; every call is billed in one place; model choices are versioned and reviewed (they change cost and behaviour) and visible in one file |
| Billing: one `ai_billing_info` row per model or embedding call, priced from `llm/catalog.py` / `embeddings/catalog.py` (Decimal), cache reads/writes priced separately, cut-off streams billed, failed inserts logged in full, never failing the request | Same table and semantics as the existing projects, correct for both providers |
| Conversation history is ours (no OpenAI Conversations / `previous_response_id`, `store=False`) | History can move between providers; chat content does not stay with a provider |
| Exception (2026-11-28, decided by the feature's owner): Luna chat (`POST /v1/luna_sessions/send_message`, `features/luna_chat/`) keeps its history in OpenAI's Conversations API, as in the existing project. Only `LLMGateway.open_conversation` creates a conversation (metadata: the caller's `site_id` and `archive_id`) or accepts an id from a request, and only after checking that metadata against the caller (404 otherwise); such calls are stored at OpenAI. Its operations need an OpenAI model: Anthropic, or `FORCE_MODEL` to one, refuses conversation calls | Migrated as is, without a history store in ai-core (none decided yet); a conversation id from a request never reaches another site or user |
| Hosted web search (OpenAI `web_search`, Anthropic `web_search_2026...`) allowed, opt-in per operation, billed $10 per 1,000 searches (2026-11-26, as in the existing projects) | Needed for general questions and replies; the outbound channel is limited to the provider's search and to operations that enable it |
| Reasoning effort is generic (`none`, `minimal`, `low` ... `max`); each model maps it to what it accepts (`llm/catalog.py`), `none` = as little reasoning as the model allows | Features do not need to know each model's levels; switching models never breaks a request |
| Edge proxy + token exchange | Internet-facing component holds no credentials; matches MCP spec (no token passthrough) |
| Public tools on a separate process/port | Firewall alone keeps the edge off REST; separate OS user + narrower credentials |
| Internal MCP in-process | No network surface for internal tools; no extra hops for the agent |
| Node backend as the apps' only path | Core never internet-reachable; Node is the backend-for-frontend |
| Two repositories (ai-core, mcp-edge) | Separate access, CI secrets and deploy credentials for the internet-facing edge |
| Names: `ai-core` / `mcp-edge` | Core = protected centre with all logic; edge = exposed outer layer |
| src layout, package `ai_core` | Tests run against the installed package; unique namespace |
| Stateless Streamable HTTP | Horizontal scaling without sticky sessions |
| Tach for boundaries | Declares each module's dependencies and public interfaces |
| No Docker/Kubernetes | Company uses manual deployments |
| Servers (2026-11-27): systemd unit with a sandbox (unprivileged `ai-core` user, no capabilities, read-only system and code) running gunicorn with uvicorn workers (`lifespan="on"`, proxy headers ignored, gunicorn's control socket off); code in `/opt/ai-core` (one release, replaced in place, by any delivery tool: git or svn undecided), config in `/etc/ai-core`, logs in `/var/log/ai-core`; `deploy/deploy.sh` installs a release (`docs/DEPLOYMENT.md`) | systemd restarts crashed processes, starts on boot and confines the service; gunicorn replaces stuck or dead workers; deploys work the same whatever puts the files on the server |
| Logs (2026-11-27): plain-text lines in the existing projects' format, followed by the request's ids and the call's fields as `key=value`, one event per line; written to `/var/log/ai-core/ai-core.log` on servers (console locally, not both); rotated by the OS's `logrotate` (hourly timer: at day change or over 30 MiB, compressed, 10 days kept; `deploy/`). JSON lines deferred | Same format the team reads today; several gunicorn workers can safely share one file only if none of them rotates it, so no lock, signal or pidfile code in the app; `logrotate` is standard on Oracle Linux and Debian. Tested on Oracle Linux 8 (logrotate 3.14) with three writers: no line lost |
| External MCP (edge, :8001, OAuth 2.1, token exchange) deferred to phase 2 (2026-11-26); its ai-core code removed until then | The auth service needs an OAuth 2.1 server first; v1 app features must not wait on it. Dead code is extra surface and slows every change |
| v1 user auth = JWT signed by the Node backend (ES256, ≤60 s), verified by ai-core with Node's public key (2026-11-26; replaces the earlier plan to validate `xauthtoken` against `authkeys`). Generalised the same day to "user tokens from trusted callers": keys bound to a caller name, so other services can be added as callers | Node already checks the Streams session; ai-core needs no access to `authkeys` and never holds a reusable, non-expiring user credential. Asymmetric keys: a compromised ai-core cannot mint tokens. The signature also authenticates Node, replacing the `X-Service-Token`. The internal MCP needs no token: it runs in-process with the verified context |
| Tenant = `siteid`, user = `im_archiveid`; named `site_id`, `archive_id`, `agent_id` in code and tokens | archiveid is globally unique; `agentid` is unique only within a site; same names as the other Streams services |
| Google Drive files in chats (2026-11-27, decided with the Drive feature's owner; docs/google_drive/README.md): Node sends only the chat and Google's file id; ai-core reads the user's own Drive connection from the token store the Drive-connection team writes (MySQL, refresh token Fernet-encrypted) and gets access tokens itself. Access per request: chat membership, then Drive (2026-11-28: the chat membership check is disabled until the Streams membership table is confirmed; Drive alone decides meanwhile) (`files.get` with the user's token). Files, indexes, summaries keyed by site and Google's `file_id`; changes detected by md5 (`version` for Google Docs/Sheets/Slides) | Identity only from the verified token, no Google tokens passed between services, Drive stays the authority on who may read a file; a cached summary is never shown to someone Drive or the chat refuses |
| Embeddings apart from the LLM layer (2026-12-01; replaces `LLMGateway.embed`, 2026-11-27): `embeddings/` has its own catalog (key, provider, dimensions, max tokens per text, texts per request, price), its own `operations.toml` (each `EmbeddingOperation` names its model; no defaults, no `FORCE_MODEL`), its own providers and API key (`AI_CORE_EMBEDDINGS__OPENAI_API_KEY`), and an `Embedder` that features call with a purpose (`document` or `query`). Billed through the same `billing/` recorder (`record_embedding`). `llm` and `embeddings` never import each other. Today: OpenAI `text-embedding-3-small` for documents | The common split (LangChain, Spring AI, Vercel AI SDK, Haystack: separate embedding and chat interfaces): another interface (texts in, vectors out), other settings, and a model can never be switched on its own (stored vectors only match the same model, so a change means a new index). A separate key keeps embedding spend and rate limits apart. The purpose lets models that embed queries and documents differently (e5, bge) be added later without touching features; a local model (Hugging Face) is a new provider there, in-process or as a separate inference service |
| OpenSearch (2026-11-27, first user: documents): `datastores/tenant_index.py` (`TenantIndex`, the base class of every index store; split from `opensearch.py`, the connection, on 2026-11-28) writes the site into every document, prefixes every id with it, routes by it, adds the site filter to every query, and adds `site_id` (keyword) and required routing to every index's mapping; features pass equality filters, never query bodies, and own their index name, mapping and pipeline. Replicas come from config (`opensearch.py`). One shared index `ai-documents-v1` (hybrid BM25 + kNN, 32x-compressed vectors on disk) | The tenant filter cannot be forgotten or widened by a feature; one site can never overwrite another's documents |
| Drive v1 kept simple (2026-11-27, the feature's owner): light model-free readers (pypdfium2, python-docx, openpyxl, python-pptx; no Docling, no OCR) in a **child process** with time and memory limits and no secrets (the v1 form of "document parsing sandboxed": its network is a deployment setting); background work **in the api process** (the request waits for it, up to 2 minutes, then 504 `processing_timeout`; replaced 202 + poll on 2026-11-28; jobs held in the process, not in a database: two processes may read the same file at once, same result; resumable), no Redis or worker yet; only the first 20 MB of a file's text indexed (16.875 MB until 2026-11-28); bounded summaries (sampled parts past ~200k tokens) | RAG over one file at a time needs no ANN tuning, OCR models or queue; files up to 256 MB still work (measured: 6.8M tokens indexed in 34 s). Revisit: OCR for scans, a worker process if load grows, network isolation of the parser |
| Drive data retention and TLS (2026-12-02, Google API Services User Data Policy / CASA; docs/google_drive/README.md §5): a file's record, summary, text and embeddings are deleted `AI_CORE_DRIVE_RETENTION_DAYS` (30) after its last summary or search (`ai_drive_files.last_used_at`), by a cron job every 6 h (a systemd timer on every server, `entrypoints/drive_retention.py`, its own settings class `JobSettings`, read from `.env.api` (same servers and OS user, so one copy of each secret; since 2026-12-03), keeping MySQL and OpenSearch only; since 2026-12-03, replacing a claimed run in the api workers: ai-core keeps one MySQL table, `ai_drive_files`) (`features/google_drive/retention.py`, `run_retention`; two runs at once are harmless, a second delete matches nothing; the run's log line is the evidence for the review and something to alert on): an unscoped listing of expired ids (`TenantRepository._fetch_all_unscoped`), then each deleted through `system_context` of its site, text and embeddings before the record; deleted chunks then purged from the index's segments (`_forcemerge?only_expunge_deletes=true`, `expunge_deletes_allowed: 0`) 30 s after a run's deletes and after a disconnect, repeated every 15 s (at most 3 more times) while deleted chunks remain (OpenSearch keeps deleted documents until the shard copies' retention leases pass them, about 30 s, up to 12 h while a replica is offline) (`documents.service.RemovalPurge`), never in a request. Downloads on an encrypted disk in the service's private `/tmp`, deleted after reading. Outside local the api process refuses MySQL without TLS (`SSL_CA`, certificate and host name checked) and OpenSearch without `https://` and verified certificates | Google asks for a stated period enforced on a schedule, counted from last use so files in use are not read again; a timer needs no table and keeps the work out of the web workers; a failed run leaves the record, so nothing is left behind without one. Open: Drive content in Luna's OpenAI conversations outlives it |
| Drive disconnect (2026-12-02): `DELETE /v1/drive_data`, any trusted caller, with a user token for the user who disconnected (the Drive-connection service revokes the token at Google first). Every file whose stored copy that user's Google account downloaded (`ai_drive_files.read_by`, set when a file is read) is deleted for the whole site: text and embeddings, then the record; files the user only used stay; this process's cached access token is forgotten | Google's rule is about data obtained through the user's authorisation, and nothing read through a disconnected account stays; one column, no write per request; others re-read with their own account; idempotent (each record goes last), so a caller retries on error |
| Drive summaries on Claude through Anthropic's Files API (2026-12-02, the feature's owner): `drive_summary` uses Claude Haiku 5.5. PDFs and text files (.txt, .md, .csv) that fit the model in one call (up to 600 pages and ~1M tokens, any size up to 256 MB, estimated from the extracted text plus an image per PDF page) are uploaded and read whole (`LLMGateway.attach_file`: neutral file name, 1-hour expiry, deleted as soon as the call ends, also on failure or cancellation; the file id never leaves ai-core); every other format, larger or partial files, a refused file and any provider without file support (OpenAI) get the extracted text (`features/google_drive/documents/text_extraction.py`), bounded as before (single call up to ~70k tokens, under Haiku's 100k price step). OpenAI stays configured: switching back is one line in `llm/operations.toml`, and a server without the Anthropic key uses `fallback_model` (`gpt-6-luna`): one provider key is enough to start; an operation left with no usable model is listed at startup and answers 503. Luna chat and embeddings stay on OpenAI | The model sees page images (charts, tables, figures) and the file as written; Anthropic's Files API is not covered by Zero Data Retention, so nothing stays there longer than the call (or the expiry if a delete fails), and Anthropic is a named sub-processor (docs/google_drive/README.md §5). Cost: a PDF sent whole costs ~1.5-2x its text (page images), more past 100k tokens. Revisit: OpenAI file inputs, Anthropic workspaces per tenant if file ids are ever kept |
| Google Drive code in one folder (2026-12-03, the feature's owner): `features/drive/` and `features/documents/` became `features/google_drive/`, with the feature's standard files at its top and two subfolders: `google_api/` (the only code that calls Google) and `documents/` (text extraction, chunking, embeddings, the OpenSearch chunk index). Its MySQL access is `mysql_store.py` (`DriveMySQLStore`) and its OpenSearch index `documents/chunk_store.py` (`ChunkStore`), named for what they store. Tests mirror the layout; docs in `docs/google_drive/` | Everything Drive needs in one place, grouped by what it does. `documents/` holds no Drive code: when a second feature needs it, it moves back out to `features/documents/` unchanged |

## 15. Dependencies on other teams

- **Auth team:** v1: nothing new (Node keeps checking `xauthtoken`).
  Phase 2: OAuth 2.1 server for external clients (per-client consent, separate write scopes),
  token exchange issuing the JWT in §5, JWKS, refresh token rotation, connected-apps view and
  revocation (users and tenant admins).
- **Node backend team:** after its usual session check, sign a fresh user JWT per request
  (claims in §5, the `jose` package) and send it as a bearer token; generate and guard the
  ES256 key pair and give us the public key (step by step: `docs/USER_TOKENS.md` in
  ai-core); stream responses straight through; surface pending actions.
- **Infrastructure:** firewall rules, ai-core's own DB user, separate OS users; phase 2:
  edge server and the public-tools DB user.
- **Product:** final public tool list, especially write tools and which need approval.
