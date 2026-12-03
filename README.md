# ai-core

The Streams AI core: business logic, the REST API (called only by the Streams Node backend), and
the in-app agent with its in-process internal MCP server.

**New here? Start with [`docs/FEATURE_GUIDE.md`](docs/FEATURE_GUIDE.md)**: setting up, and adding a
feature end to end (queries, permissions, model calls, REST routes, streaming, tests).

- Rules for contributors and coding agents: [`AGENTS.md`](AGENTS.md)
- Architecture and decisions: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- How a service (v1: the Node backend) authenticates to ai-core: [`docs/USER_TOKENS.md`](docs/USER_TOKENS.md)
- Deploying to a server (layout, logs): [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)
- Google Drive files in chats (summary, custom prompt): [`docs/google_drive/README.md`](docs/google_drive/README.md); the
  frontend contract: [`docs/google_drive/FRONTEND_API.md`](docs/google_drive/FRONTEND_API.md)

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

    uv sync
    cp .env.example .env                              # common to every process, no secrets
    cp .env.api.example .env.api                      # api process and scheduled jobs
    uv run python scripts/dev_user_token.py keygen    # local key pair standing in for Node;
                                                      # put the printed line in .env.api

## Run

    uv run uvicorn ai_core.entrypoints.api:app --port 8000 --reload

The process reads `.env` (common, no secrets) and then its own file, `.env.api`, which
overrides it. In deployments, `.env.api` is readable only by the process's OS user. Set
`AI_CORE_CONFIG_DIR` to read the files from another folder.

Every REST call needs a user token signed by a trusted caller (v1: the Node backend; see
ARCHITECTURE §5). Locally, the script plays Node's part:

    curl -H "Authorization: Bearer $(uv run python scripts/dev_user_token.py mint)" \
         http://localhost:8000/v1/auth/me

`mint` takes `--site-id`, `--archive-id`, `--agent-id` and `--site-name`; tokens are valid for 60
seconds.

## Checks (before every push, and in CI)

    uv run ruff check . && uv run ruff format --check .
    uv run pytest
    uv run tach check

## Configuration at a glance

| What | Where |
|---|---|
| Secrets, hosts, API keys | `.env.api` (never committed; see `.env.api.example`) |
| Which model each operation uses, limits, effort, web search | `src/ai_core/llm/operations.toml` (committed, reviewed) |
| Models and prices | `src/ai_core/llm/catalog.py` |
| Which embedding model each embedding operation uses | `src/ai_core/embeddings/operations.toml` (committed, reviewed) |
| Embedding models, sizes and prices | `src/ai_core/embeddings/catalog.py` |
| Emergency: one model for everything | `AI_CORE_LLM__FORCE_MODEL` in `.env.api` |
| Log file folder (unset: console) | `AI_CORE_LOG_DIR` in `.env` |
| OpenSearch, Google Drive (required outside local) | `AI_CORE_OPENSEARCH__...`, `AI_CORE_GOOGLE__...` in `.env.api` |
| Document reading, chunking and search tuning; Drive limits | `src/ai_core/features/google_drive/documents/constants.py`, `src/ai_core/features/google_drive/constants.py` |
