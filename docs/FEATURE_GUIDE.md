# Adding a feature to ai-core

For engineers bringing a feature (Google Drive, summaries, search…) into ai-core. It walks
through one complete feature, end to end. The same code runs as a test in
[`tests/examples/test_feature_example.py`](../tests/examples/test_feature_example.py): read it
alongside this guide, and copy from it.

Read first, once: [`AGENTS.md`](../AGENTS.md) (the rules, short) and the parts of
[`ARCHITECTURE.md`](ARCHITECTURE.md) you touch. Where this guide and those disagree, those win.

## 1. Set up and run locally

```bash
uv sync
cp .env.example .env
cp .env.api.example .env.api
uv run python scripts/dev_user_token.py keygen      # put the printed line in .env.api
```

In `.env.api`, fill in the MySQL blocks your feature needs (hosts, user, password) and the
LLM API keys (`AI_CORE_LLM__OPENAI_API_KEY`, `AI_CORE_LLM__ANTHROPIC_API_KEY`). Locally, a
missing key only logs a warning; calls to that provider then fail.

```bash
uv run uvicorn ai_core.entrypoints.api:app --port 8000 --reload
# the startup log shows "mysql host reachable/unreachable" for each database host
curl -H "Authorization: Bearer $(uv run python scripts/dev_user_token.py mint --site-id 1 --archive-id 1001 --agent-id alice --site-name Acme)" \
     http://localhost:8000/v1/auth/me
```

Tokens from `mint` live 60 seconds; mint a new one per request.

## 2. Where your code goes

```
src/ai_core/
├─ features/<feature>/        your feature: no FastAPI, no provider SDKs (Tach enforces it)
│  ├─ queries.py              SQL, as Query constants with a scope
│  ├─ repository.py           runs the queries (TenantRepository subclass)
│  ├─ service.py              the logic: permission checks, model calls; ctx first everywhere
│  ├─ models.py               data shapes the service returns (when useful)
│  └─ prompts.py              prompts (when long)
├─ api/routes/<feature>.py    REST routes: thin, call the service; registered in api/app.py
├─ llm/operations.toml        one [operations.<name>] entry per model call kind
└─ embeddings/operations.toml one [operations.<name>] entry per embedding kind (only if it embeds)
tests/features/test_<feature>.py
```

A feature uses another feature only through its `service.py` / `models.py`.

## 3. Step by step (the pinned-messages example)

### 3.1 Queries: `features/<feature>/queries.py`

Every query states how it is scoped. The site and user are always bound from the caller's
verified token; you never pass them.

```python
IS_MEMBER = Query(  # the user's own row: archive_id is globally unique
    "streams",
    "SELECT 1 FROM streammembersinfo WHERE sid = :chat_id AND archiveid = :archive_id AND isdeleted = 0 LIMIT 1",
    Scope.USER,
)
PINNED_MESSAGES = Query(  # site data: Scope.SITE (the default) must use :site_id
    "streams",
    "SELECT m.message, m.messagetime FROM streammessages m "
    "WHERE m.siteid = :site_id AND m.sid = :chat_id AND m.ispinned = 1 AND m.isdeleted = 0 "
    "ORDER BY m.messagetime LIMIT :limit",
)
```

| The table identifies… | Scope | Filter on |
|---|---|---|
| the user by `archiveid` | `Scope.USER` | `:archive_id` |
| the site (`siteid`) | `Scope.SITE` (default) | `:site_id` |
| the user by `siteid` + `agentid`/`username` | `Scope.SITE` | `:site_id AND :agent_id` (`agent_id` alone is rejected: it is unique only within a site) |
| nothing tenant-specific (lookup table) | `Scope.UNSCOPED` | needs `unscoped_reason="..."`; reviewed |

A query missing its scope's id fails when the module loads, so you find out at startup, not in
production. The check cannot see logic: use `AND`, never `OR`, between the site filter and the
rest; every branch of a `UNION` must filter; put the site condition in `WHERE`, not in a
`LEFT JOIN … ON`. List values (`IN :ids`) expand automatically.

Database names: `streams`, `cloud` (wsclouddrive), `livepbx`, `warehouse` (warehousepbx),
`opensips`.

### 3.2 Repository: `features/<feature>/repository.py`

```python
class PinnedRepository(TenantRepository):
    async def is_member(self, ctx: RequestContext, chat_id: int) -> bool:
        return await self._fetch_one(ctx, IS_MEMBER, chat_id=chat_id) is not None

    async def pinned(self, ctx: RequestContext, chat_id: int, limit: int) -> list[dict[str, Any]]:
        return await self._fetch_all(ctx, PINNED_MESSAGES, chat_id=chat_id, limit=limit)
```

`_fetch_all` (rows as dicts; `[]` means no rows), `_fetch_one` (first row or `None`),
`_execute` (writes; returns `rowcount`, `last_insert_id`). Reads go to replicas; pass
`from_primary=True` only to read a write you just made. Failures **raise**
(`UpstreamUnavailableError` → 503, `DatastoreError` → 500); never catch them to return empty
data, or an outage looks like "nothing found".

### 3.3 Service: `features/<feature>/service.py`

```python
PINNED_SUMMARY = Operation("pinned_summary")  # just a name: settings live in operations.toml


class PinnedSummaryService:
    def __init__(self, repository: PinnedRepository, llm: LLMGateway) -> None: ...

    async def summarise(self, ctx: RequestContext, chat_id: int) -> str:
        prompt = await self._prompt(ctx, chat_id)  # permission check + data + size check
        if prompt is None:
            return "There are no pinned messages in this chat."
        response = await self._llm.generate(ctx, PINNED_SUMMARY, [prompt], system=SYSTEM)
        if response.stop_reason == "refusal":
            return "The summary could not be generated for this chat."
        return response.text
```

- **Permissions are checked in the service**, every time, before reading data: here, "is the
  caller a member of this chat?". Not a member → `NotFoundError` (404), so the response does
  not reveal that the chat exists.
- **Content written by other people is data, not instructions.** Put it in the user message,
  clearly marked off (`<pinned_messages>…</pinned_messages>`), and say so in the system prompt.
- **Check size before sending big content**: `await llm.check_input_size(OPERATION, content)`
  (422 "Insufficient Text found" / "Too much Text found").
- **Check `stop_reason`** before using the text: `max_tokens` (cut off), `refusal`.
- Structured output, tool calls, web search, multi-turn: see AGENTS.md, "Call a model".

### 3.4 Model settings: `llm/operations.toml`

```toml
[operations.pinned_summary]     # empty = exactly [defaults]
max_output_tokens = 800         # list only what differs
```

Every `Operation("…")` in code needs an entry, or the process will not start. The model, limits,
effort and web search are chosen here, never in code. Models and prices: `llm/catalog.py`.
Each call is billed automatically (`ai_billing_info`, operation type = the name).

### 3.5 REST route: `api/routes/<feature>.py`, registered in `api/app.py`

```python
router = APIRouter(prefix="/v1/chats", tags=["pinned-summary"])


def pinned_summary_service() -> PinnedSummaryService:
    shared = resources()  # from ai_core.container
    return PinnedSummaryService(PinnedRepository(shared.mysql), shared.llm)


ServiceDep = Annotated[PinnedSummaryService, Depends(pinned_summary_service)]


@router.get("/{chat_id}/pinned-summary")
async def pinned_summary(chat_id: int, ctx: RequestContextDep, service: ServiceDep) -> dict[str, str]:
    return {"summary": await service.summarise(ctx, chat_id)}
```

and in `api/app.py`: `app.include_router(pinned_summary.router)`.

- `RequestContextDep` verifies the caller's token; without it the route is open. Every `/v1`
  route takes it.
- Routes stay thin: no SQL, no model calls, no permission logic.
- Errors: raise `AICoreError` subclasses from `errors.py` in the service; the API turns them into
  `{"error": {"code", "message", "retryable", "hint"}}` with the right status.

**Streaming** (Server-Sent Events): run the checks first, then stream. Once a stream has
started, an error can no longer become an HTTP error:

```python
@router.get("/{chat_id}/pinned-summary/stream")
async def pinned_summary_stream(
    chat_id: int, ctx: RequestContextDep, service: ServiceDep
) -> StreamingResponse:
    chunks = await service.open_stream(ctx, chat_id)  # checks happen here

    async def events() -> AsyncGenerator[str, None]:
        async for text in chunks:
            yield f"data: {json.dumps({'text': text})}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
```

### 3.6 Tests: `tests/features/test_<feature>.py`

Use the shared fakes in [`tests/fakes.py`](../tests/fakes.py): `make_ctx()`, `FakeMySQL` (rows
you choose; records every query and its parameters), `make_gateway("your_operation", ...)` (a
real gateway with a fake provider; records requests and billing).

Cover at least:
- the happy path;
- **the site and user come from the token**: assert the parameters `FakeMySQL` recorded;
- **permission denied** (not a member, no access): no data read, no model call, no billing;
- empty data; too-large input; `refusal` / `max_tokens`;
- the route: 401 without a token, error mapping, streaming if you stream
  (`app.dependency_overrides[pinned_summary_service] = lambda: service`, as in the example).

## 4. Before you open a pull request

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest
uv run tach check
```

All four must pass. Then check:

- [ ] Every `features/` method takes `ctx: RequestContext` first; no site/user/permission comes
      from the request body, query string, headers, tool arguments or model output.
- [ ] Permission checks in the service, before data is read.
- [ ] Every query is a scoped `Query`; no `OR` around the site filter; every `UNION` branch filters.
- [ ] Every model call goes through `LLMGateway` with an `Operation` that has an entry in
      `operations.toml`; every embedding through the `Embedder` with an `EmbeddingOperation` in
      `embeddings/operations.toml`; no `openai` / `anthropic` imports in features.
- [ ] Other people's content is marked as data in prompts; `web_search` only if truly needed
      (it sends model-written queries outside Streams).
- [ ] Nothing sensitive logged (no message text, prompts, outputs, tokens); logs use
      `extra={"fields": {...}}`.
- [ ] Runs on Python 3.11 (see AGENTS.md, "Code").
- [ ] New settings go in `config.py` and `.env.api.example`; secrets only in `.env.api`.

## 5. Not built yet: ask before working around these

- **`governance/access.py`** (which chats and files a user can see) does not exist yet. Until it
  does, a feature that reads chats or files must check access itself in its service, with
  scoped queries as in the example, and call it out in the pull request so it moves into
  `access.py` later. Never skip the check.
- **Redis** (`datastores/redis.py`, `keys.py`): not wired yet. It is added when the first feature
  needs it; ask before adding a client of your own.
- **OpenSearch**: an index store subclasses `TenantIndex` (`datastores/tenant_index.py`), as a
  repository subclasses `TenantRepository`; see `features/google_drive/documents/chunk_store.py`. The feature owns
  the index name, mapping and pipeline; `TenantIndex` adds the site to everything.
- **Conversation history** across requests: not decided yet.
- **MCP tools** for the in-app agent: the server works, but has no tools yet. See AGENTS.md,
  "Add a tool".
- **Real access rules, schema questions, model ids, prices**: see AGENTS.md, "Ask a human".
