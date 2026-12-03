# Instructions for coding agents: ai-core

Read `docs/ARCHITECTURE.md` first. It records every design decision and why. Do not change
anything it decides without asking a human first. To add a feature, follow
`docs/FEATURE_GUIDE.md`: a complete worked example, running as
`tests/examples/test_feature_example.py` (keep the two in step). Shared test fakes:
`tests/fakes.py`.

ai-core is the Streams AI core: business logic, the REST API (called only by the Streams Node
backend), and the in-app agent with its in-process internal MCP server.

The features (search, answers, summaries, documents, access rules) and their workers already
exist in another project and are being MIGRATED here, not designed from scratch. A human hands
over each piece of that code when its turn comes; do not go looking in other repositories.

**Phase:** v1 is the REST API + in-app agent (internal MCP). External MCP (a public-tools
process, mcp-edge, OAuth, token exchange) is phase 2: its code was removed from ai-core on
2026-11-26 and its design lives in ARCHITECTURE. Do not add any of it back unless asked. Keep
the seams it needs: the `public` / `internal_only` providers and the `external` flag on every
tool rule.

## Commands

```bash
uv sync                                   # install (Python 3.11+, managed by uv)
uv run pytest                             # tests
uv run ruff check . && uv run ruff format --check .
uv run tach check                         # module boundaries
uv run uvicorn ai_core.entrypoints.api:app --port 8000 --reload
uv run python -m ai_core.entrypoints.drive_retention  # one Drive retention run (servers: a timer)
uv run python scripts/dev_user_token.py keygen   # once: local key pair standing in for Node
uv run python scripts/dev_user_token.py mint     # a 60 s user token for local calls
```

All four checks must pass before you consider a change done.

## Non-negotiable rules

Security:
- The tenant and user come ONLY from a verified token (`RequestContext`). Never accept a user,
  tenant or permission from tool arguments, query parameters, request bodies, headers set by
  other services, or LLM output. On the api process that token is a user JWT signed by a
  trusted caller (v1: Node), verified in `auth/user_tokens.py` (ARCHITECTURE §5); ai-core never
  holds a key that can sign one.
  Only exception: a scheduled job with no caller uses `context.system_context` (one site, no
  user, the site from ai-core's own rows; ARCHITECTURE §5). Never use it for a request.
- Identity names: `site_id` (tenant, Streams `siteid`), `archive_id` (user, `im_archiveid`,
  globally unique: key user data on it), `agent_id` (username, unique only within a site:
  never use it alone to find a user).
- Every feature method takes `ctx: RequestContext` as its first argument and enforces channel
  and file permissions itself (via `governance/access.py`). Never rely on the caller to check.
- Every MySQL query goes through the tenant-scoped base repository. Every OpenSearch request
  goes through the tenant-scoped base index (`datastores/tenant_index.py`), which adds the site. Every Redis key is built by
  `datastores/keys.py`.
- Never mount or serve the internal MCP server over HTTP. It is in-process only.
- Never forward a token received from one party to another.
- No URL-fetching tools, no raw query tools, no tools that send data outside Streams. One
  exception: the providers' hosted web search, only where an `Operation` sets `web_search=True`
  (it sends model-written search queries out; never enable it by default).
- Internal-only tools must never be more privileged than the user.
- No secrets in code or logs. No API docs/debug endpoints outside local.
- Settings: one class per process in `config.py` (v1: `ApiSettings`, and `JobSettings` for the
  scheduled jobs). A process reads only its own class. Secrets go in that process's own env file
  (`.env.api`; the jobs run on the api servers and read it too, keeping only their fields), never
  in the common `.env`.

Architecture (enforced by Tach and ruff):
- `features/` and the platform tier never import FastAPI, FastMCP or Starlette.
- `api/` and `mcp/` never import each other. `agent/` reaches features only through the
  internal MCP server (`agent/mcp_client.py`).
- Authorization lives in feature services, not routes or tools.
- A feature uses another feature only through its `service.py` / `models.py`.

Code:
- Must run on Python 3.11: no `type X = ...` statements, no PEP 695 generics (`def f[T]()`),
  import `override` from `typing_extensions`, no `itertools.batched`, no reused quotes inside
  f-strings.
- `@contextmanager` / `@asynccontextmanager` functions and yield dependencies return
  `Generator[X, None, None]` / `AsyncGenerator[X, None]` (full form: the one-argument form
  needs Python 3.13), never `Iterator` / `AsyncIterator`.
- Raise `AICoreError` subclasses from `errors.py` (code, retryable, hint). Do not build HTTP
  responses or MCP errors in features.
- Use `logging.getLogger(...)` with `extra={"fields": {...}}`; never `print`. Never log user
  content (file contents or names, messages, queries, replies, model output): ids, counts, sizes
  and timings only. `AICoreError` messages are logged and returned to users: never put user content
  in them. Library loggers that log bodies are held at WARNING (`observability/logging.py`); add a
  new library there if it logs requests.
- Type-annotate everything; `from __future__ import annotations` at the top of modules.

## How to…

**Add a tool**
1. Put the implementation in `mcp/tools/{atomic|composed|workflow}/<name>.py`, registered with
   `@public.tool(...)` or `@internal_only.tool(...)`. Get the caller with
   `ctx: RequestContext = Depends(current_context)` (hidden from the AI client). Call feature
   services; keep tools thin. Set `annotations={"readOnlyHint": True}` for read-only tools.
2. Import it in that folder's `__init__.py`.
3. Add a rule in `mcp/policy.py` (`TOOL_RULES`). Without a rule it is denied.
4. Update `tests/contracts/test_tool_lists.py`.
5. Add isolation tests (another tenant's data must never appear) and permission tests.
6. Public write tools: required write scope, `write=True`, attribution, pending action for risky writes.

**Add a REST endpoint**: a router in `api/routes/`, request/response models in `api/schemas/`,
auth via `RequestContextDep` (signed user JWT), logic in a feature service.

**Add a feature**: follow `docs/FEATURE_GUIDE.md`. `features/<name>/` with `service.py`, and
only when needed `queries.py` + `repository.py`, `models.py`, `prompts.py`, `constants.py`,
`backends/`; routes in `api/routes/<name>.py`, registered in `api/app.py`. Declare it in
`tach.toml` only if it needs new dependencies.

**Call a model**: declare `NAME = Operation("name")` in the feature (lowercase, at most 30
chars; it is the billing `ai_operation_type`) and add `[operations.name]` to
`llm/operations.toml`, listing only what differs from `[defaults]` (model, fallback_model,
max_output_tokens, temperature, effort, web_search). Code passes nothing else; startup fails if an
operation has no entry. `fallback_model`: used on a server without the model's provider key (one key
is enough to start; an operation with no usable model answers 503). Then call
`gateway.generate(ctx, operation, messages, system=..., tools=...)` or
`gateway.stream(...)` on the `LLMGateway` passed in. Never import `openai`/`anthropic` or
`llm/providers/`; never call a model any other way (the gateway bills every call). Tools are
`ToolSpec(name, description, PydanticModel)`; validate every call with `spec.parse(call)`. Check
`stop_reason` (`max_tokens`, `refusal`) before using the output. Mark content written by other
users or documents as untrusted data in the prompt. Before sending large user content (chats,
documents), call `gateway.check_input_size(operation, content)`: 422 "Insufficient Text found"
under 30 tokens, "Too much Text found" above the model's limit (OpenAI counts locally with
tiktoken, which downloads its tokenizer files once: pre-fill `TIKTOKEN_CACHE_DIR` on servers
without internet; Claude uses Anthropic's token-counting endpoint). Claude models think and count that against
`max_output_tokens`, and accept no `temperature`. A file the model should read whole (PDF or plain
text; only providers with `supports_files`, today Anthropic): check `gateway.accepts_files(operation)`,
then `async with gateway.attach_file(operation, path, media_type=...) as file:` and send
`Message.user(text, files=(file,))`; the upload is deleted when the block ends. Otherwise send the
file's extracted text (`features/google_drive/documents/text_extraction.py`).

**Embed text** (embeddings/, separate from llm/): declare `NAME = EmbeddingOperation("name")` in
the feature and add `[operations.name]` with its `model` to `embeddings/operations.toml` (no
defaults: changing an embedding model needs a new index). Call
`embedder.embed(ctx, operation, texts, purpose="document" | "query")` on the `Embedder` passed in
(at most the model's `max_texts` per call; billed like model calls). Check an index against
`embedder.model(operation)` (key and dimensions) at startup. Never import `embeddings/providers/`.

**Add a query**: a `Query(database, sql, scope)` constant in the area's `queries.py`
(`datastores/tenant_repository.py`). Scope `SITE` (default) must use `:site_id`, `USER` must use
`:archive_id`, `UNSCOPED` needs a written reason (reviewed). Never pass `site_id`, `archive_id`
or `agent_id` yourself: the repository binds them from `RequestContext`. Run it from a
`TenantRepository` subclass (`_fetch_all`, `_fetch_one`, `_execute`); `from_primary=True` only
to read your own write. Repositories get the `MySQL` instance passed in (from
`container.resources()` in the transport layer), never import it.

## Current state

Working and tested: per-process settings (common + own env file), RequestContext, errors,
logging (text lines with the request's ids; a file in `AI_CORE_LOG_DIR` on servers, rotated by
logrotate: `docs/DEPLOYMENT.md`), user JWT verification (ES256, keys bound to a caller name, pinned claims,
rotation by `kid`, every rejection case tested; `scripts/dev_user_token.py` for local use),
the internal MCP server, in-process agent tool access bound to the user (client
`in-app-agent`), one caller context per tool call (bound to its logs), deny-by-default tool
policy, error mapping, the api entrypoint, MySQL (`datastores/mysql.py`: same settings, defaults
and routing as the existing Streams projects, except writes are never retried once sent,
failures raise, and query values/results are never logged; `datastores/tenant_repository.py`: scoped `Query` constants, ids
bound from RequestContext; opened in the lifespan via `container.py`). LLM layer (`llm/`: OpenAI and
Anthropic adapters, model catalog with prices, strict tools, `LLMGateway` with per-operation model
choice and streaming) and billing (`billing/`: one `ai_billing_info` row per call, also for
cut-off streams; failures logged, never failing the request); the user token carries `site_name`. Routes: `GET /health` (liveness, no
auth) and `GET /v1/auth/me` (the caller's identity from its token, for integration checks). No
MCP tools yet: tests use a test-only tool (`caller_tool` fixture in `tests/conftest.py`).

Google Drive (2026-11-27, docs/google_drive/README.md): file summary and search (`features/google_drive/`), reached
only through the Luna session endpoint since 2026-11-28 (below; `/v1/drive-files/*` removed), on
`features/google_drive/documents/` (text extraction in a child process, `text_extraction.py`: text only, no
images; chunking, embedding, hybrid search); embeddings in `embeddings/` (`Embedder`, own key and
catalog); OpenSearch
(`datastores/opensearch.py`: the connection; `datastores/tenant_index.py`: `TenantIndex`, the base of
every index store: site in every document, id, query and mapping, features pass filters only).
MySQL tables proposed in docs/google_drive/schema.sql. Integration tests (`tests/integration/`) run
against a local MySQL (with docs/google_drive/schema.sql) and OpenSearch when `AI_CORE_TEST_MYSQL_HOST` and
`AI_CORE_TEST_OPENSEARCH_URL` are set; they are skipped otherwise. The local test page and its
stack live outside this repository (`vectorstore_poc/testui`).

Google user data (2026-12-02, docs/google_drive/README.md §5, for Google's CASA review): Drive data deleted 30
days after a file's last use (`features/google_drive/retention.py`, run every 6 hours by a systemd timer:
`entrypoints/drive_retention.py`, `JobSettings` from `.env.api`) and, for the whole site, when the
user whose account downloaded it
(`read_by`) disconnects (`DELETE /v1/drive_data`); TLS to MySQL and
OpenSearch required outside local; file contents, names, messages and replies never logged
(`tests/test_content_not_logged.py`); a full `/tmp` answers 503 `server_busy`.

Drive summaries on Claude (2026-12-02, ARCHITECTURE §14, docs/google_drive/README.md §3): `drive_summary` uses
Claude Haiku 5.5; PDFs and text files that fit one call go whole through Anthropic's Files API
(`LLMGateway.attach_file`, deleted right after the call, 1-hour expiry as a backstop); other formats,
larger files and OpenAI get the extracted text. Luna chat and embeddings stay on OpenAI.

Luna chat (2026-11-28): `POST /v1/luna_sessions/send_message` (`features/luna_chat/`, contract
docs/google_drive/FRONTEND_API.md), the only Luna endpoint: a function named by `reqtype` runs directly,
otherwise intent detection picks one: a drafted message (`upgrade_user_chat`), an answer with web
search (`general_query`), an out-of-scope reply, or, when the session sends a Drive file
(`sid` + `params`), `drive_file_summary` / `drive_file_search`. New functions: one handler and one
`_FUNCTIONS` entry in its service. Instructions copied verbatim in `prompts.py` (no
database). History in OpenAI's Conversations API, an exception recorded in ARCHITECTURE §14
(`LLMGateway.open_conversation` checks a request's conversation id belongs to the caller).

## Planned work

Features are migrated by their owners; **Google Drive** comes first. Platform pieces still to
build, each when the first feature needs it:

- **governance/access.py**: which channels/files a user can see. Most security-critical code:
  exhaustive tests. Until it exists, a feature checks access in its own service with scoped
  queries and says so in its pull request (see FEATURE_GUIDE.md, section 5).
- **Redis** (`datastores/redis.py`, `keys.py`, then one-time `jti` in `auth/user_tokens.py`): with
  the first feature that needs it. (OpenSearch exists since the Drive feature; the search feature
  adds its own index as a `TenantIndex` subclass, `datastores/tenant_index.py`.)
- **mcp middleware**: tenant AI policy, Redis rate limits and LLM budgets, audit records, kill
  switches.
- **agent/orchestrator.py**: tool loop with iteration cap and turn deadline, streaming chat
  endpoint, pending actions (`governance/approvals.py`); conversation history (undecided).

## Ask a human, do not guess

- Phase 2: the auth service's OAuth 2.1 / token exchange contract (issuer, JWKS URL).
- Database schema and how channel/file access works today.
- The OpenSearch index mapping and whether it stores the tenant.
- The final list of public tools and which writes need approval.
- `ai_billing_info.model_id` for models not yet in `opensips.ai_model_details` (ids 100 and up
  in `llm/catalog.py` are placeholders) and any model price change.
