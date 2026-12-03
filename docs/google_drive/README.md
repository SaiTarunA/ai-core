# Google Drive files in chats

**For:** the Node backend team (calling ai-core), the team that connects users' Google Drive (the
token store ai-core reads), and ai-core developers. Code: `src/ai_core/features/google_drive/` (Drive,
access, summaries) on `src/ai_core/features/google_drive/documents/` (reading, chunking, embedding, search).
Decisions: ARCHITECTURE §14, 2026-11-27.

A user shares a Drive file in a chat and picks **Summary** or **Custom prompt**. ai-core returns
the file's summary, or an answer to the prompt that the model writes from the 5 parts of the file
that best match it. Each file is read, indexed and summarised once per site, then reused by every chat it is
shared in, until its content changes.

## 1. The REST contract

Full contract, with examples: docs/google_drive/FRONTEND_API.md. In short:

- Since 2026-11-28 through the Luna session endpoint only: `POST /v1/luna_sessions/send_message`
  with `reqtype` `drive_file_summary` / `drive_file_search` (or intent detection choosing them on a
  follow-up), with the user token (`Authorization: Bearer <user JWT>`, docs/USER_TOKENS.md).
  `/v1/drive-files/summary` and `/search` were removed.
- The caller sends **only** the chat id (`sid`, Streams `sid`) and the file: Google's file
  id (`params.file_id`) or its link (`params.file_link`; ai-core reads the id out of it and never
  fetches it). Never file metadata, contents or Google tokens. ai-core reads the file with the user's own Drive connection.
- The file id is Google's id of the file (Google Picker `doc.id`, or from its link). It stays the
  same through edits, renames and moves, and for every user and chat.
- A file seen for the first time (or changed since) is read before the request answers: it waits up
  to `MAX_WAIT_SECONDS` (features/google_drive/constants.py, 2 minutes), then answers 504
  `processing_timeout` (retryable; the work goes on). A search answers as soon as the file is
  indexed; the summary waits for the summary.
- Search finds the best 5 chunks (`TOP_K` in features/google_drive/documents/constants.py); the model
  (`drive_file_search` in llm/operations.toml, gpt-6-luna, no web search) answers the question from
  them alone, in the session's conversation. The reply is that answer, with the 5 chunks as `chunks`.
- Every response has `status` (the HTTP status); errors are
  `{"status", "error": {"code", "message", "retryable", "hint"?}}`.

## 2. For the team that connects Drive: the token store

Every value ai-core assumes from another team is marked `TODO(external)` in the code
(`grep -rn "TODO(external)" src .env.api.example`).

ai-core never receives Google tokens from a caller. It reads the user's connection from MySQL, by
the user in the verified token, and turns the refresh token into short-lived access tokens itself.
The table is theirs, not ai-core's (its name and columns are to be agreed; ai-core uses the
placeholder `ai_google_drive_connections`). ai-core needs, per user:

- the user (`archiveid`, with `siteid`), and a marker when they disconnect (`revoked_at`);
- `refresh_token` encrypted with **Fernet**; ai-core decrypts with the keys in
  `AI_CORE_GOOGLE__TOKEN_ENCRYPTION_KEYS` (newest first; any of them decrypts, for rotation);
- issued to the **same OAuth client** ai-core uses (`AI_CORE_GOOGLE__CLIENT_ID` / `CLIENT_SECRET`):
  a refresh token only works with the client it was issued to;
- scope `drive.readonly` (any file the user can open), or `drive.file` (only files picked through
  the app's Google Picker, enough for this feature).

**When a user disconnects Drive**, that team: (1) revokes the token at Google
(`https://oauth2.googleapis.com/revoke`), which also ends the access tokens ai-core holds;
(2) calls `DELETE /v1/drive_data` with a user token for that user, signed with its own key
(docs/USER_TOKENS.md; any trusted caller may call it). ai-core deletes every file whose stored copy
that user's Google account downloaded (`ai_drive_files.read_by`), for the whole site (record,
summary, text, embeddings); others who use one get it read again with their own account. Files the
user only used, read by another account, stay. Answer: `{"status": 200, "deleted_files": n}`.
Idempotent: after an error, call again.

## 3. How it works

```
caller ─(user JWT)─► ai-core   POST /v1/luna_sessions/send_message  (drive_file_summary / _search)
   1. the caller is a member of the chat (DISABLED for now: TODO)   else 404, nothing read
   2. the caller's Drive connection → access token                  else 403 connection_required
   3. Drive files.get with it: the user can open the file, and      else 404
      which content it holds (md5Checksum, or version for Google Docs/Sheets/Slides)
   4. stored revision = current?  yes → answer from the index / the stored summary
                                  no  → background job (one per file, in the process):
          download (streamed to a temp file, §5) → read and chunk (child process) →
          embed only changed chunks → write the new revision → switch → summarise if the text changed
```

- **Identity of a file**: `file_id` (unique, stable). **Change detection**: `revision` = `md5:<md5>`
  for uploaded files; Google Docs, Sheets and Slides have no md5, so `v:<version>` (Drive's
  version grows with every change, renames and shares too).
- **Re-indexing only what changed**: chunks are cut per section; each chunk's hash (of its text and
  context) is stored with its vector. A new revision reuses the vector of every unchanged chunk and
  embeds only new text, so an edit re-embeds the sections it touched. The whole file is still
  downloaded and read: Drive gives whole files.
- **Summary**: written again only when the text changed (`text_hash`): a Google Doc renamed or
  shared again (new version, same text) keeps its summary. Model: `drive_summary` in
  llm/operations.toml (Claude Haiku 5.5 since 2026-12-02; gpt-6-luna before, and back with one
  line). Two ways (features/google_drive/summary.py):
  - **The file itself**, for PDFs and text files (.txt, .md, .csv) that fit the model in one call
    (up to 600 pages and ~1M tokens, estimated from the extracted text plus an image per PDF
    page; any size up to our 256 MB, as the Files API takes 500 MB):
    uploaded to Anthropic's Files API and read whole, a PDF with an image of each page (charts,
    tables, figures). The upload is deleted as soon as the summary is written (§5). If Claude refuses
    the upload or the file (too large, too many pages, too long), its extracted text is summarised
    instead.
  - **The extracted text** (features/google_drive/documents/text_extraction.py: text only, no images) for every
    other format (Word, Excel, PowerPoint, HTML, Google Docs, Sheets, Slides), for larger or partly
    read files, and whenever the model takes no files (OpenAI). Bounded: the whole text up to ~70k
    tokens; up to ~200k in parts; beyond, evenly spaced parts, and the summary says it rests on parts
    of the file.
- **Access** is checked on every request, before anything is read: a summary or index stored for
  one user is never shown to another whom Drive or the chat refuses.
- **Sites never share** files, indexes, summaries or jobs: everything is keyed by site.

## 4. Files and limits

| | |
|---|---|
| Read | PDF (text layer), Word .docx, Excel .xlsx, PowerPoint .pptx, CSV, text, Markdown, HTML; Google Docs, Sheets, Slides (exported as .docx, .xlsx, .pptx) |
| Not yet | Scans and images (no OCR), legacy .doc/.xls/.ppt, other Google types (forms, drawings) |
| File size | Up to 256 MB |
| Text | The first **20 MB** of a file's text is indexed; beyond, the file is marked partly indexed |
| Google exports | Google refuses exports over 10 MB: then a Doc is read as Markdown, Slides as text, a Sheet as CSV of its first sheet (marked partly indexed) |
| Measured | 25 MB CSV: cut at 6.8M tokens, 17,124 chunks, indexed in 34 s (8 s read, 26 s embed and write); embedding ~$0.14 |

## 5. Google user data

What ai-core keeps of a Drive file, for Google's API Services User Data Policy (CASA review):

| | |
|---|---|
| Downloaded file | Only in the service's private `/tmp` (on an encrypted disk, docs/DEPLOYMENT.md) while it is read; deleted when reading ends, also on failure, and `/tmp` is wiped on every restart. Never stored. A full `/tmp`: 503 `server_busy` |
| Text and embeddings | OpenSearch `ai-documents-v1`, in chunks; only the latest revision (older ones deleted after re-indexing). A delete only marks chunks: a merge (`_forcemerge?only_expunge_deletes=true`, with `index.merge.policy.expunge_deletes_allowed: 0`) then removes them from the index's disk and memory, 30 s after a disconnect and after every retention run, repeated every 15 s (at most 3 more times) while deleted chunks remain (OpenSearch keeps deleted documents until its shard copies' retention leases pass them, about 30 s; up to 12 h while a replica is offline) |
| Revision (Drive's md5 and version), text hash, page count, summary | MySQL `ai_drive_files`, ai-core's one table (docs/google_drive/schema.sql). No file name or type |
| Sent to Anthropic for a summary | PDFs and text files that fit in one call (§3): uploaded through Anthropic's Files API under a neutral name (`document.pdf`), read by one summary call, then deleted at once (also when the call fails or the request is cancelled). If that delete fails, Anthropic deletes it at its expiry, one hour after the upload (the shortest it allows), and the log names the file id (never the name or content) to delete by hand. The id never leaves ai-core. Anthropic's Files API is not covered by Zero Data Retention: after a delete, Anthropic may keep the content for a limited time under its data retention policy. Other formats are sent as text in the call itself |
| Luna chat history | The summary, and for a search the 5 passages sent to the model with the answer it wrote, are also kept in the session's OpenAI conversation (ARCHITECTURE §14): kept at OpenAI until deleted |
| Logs | Never file contents, file names, messages or replies: ids, sizes and timings only. Libraries that log bodies or rows below WARNING (the OpenAI and Anthropic SDKs, httpx, OpenSearch, SQLAlchemy, MCP) are held at WARNING whatever `AI_CORE_LOG_LEVEL` says; tracebacks keep frames and exception types but drop library messages (which can hold values); SQL parameters are hidden (observability/logging.py, datastores/mysql.py; tests/test_content_not_logged.py, tests/test_logging.py) |
| Who reads it | Only callers whose own Google account can open the file, checked on every request; never another site |
| How long | Everything above, in ai-core: `AI_CORE_DRIVE_RETENTION_DAYS` (30) after the file's last summary or search, then deleted by a cron job every 6 hours (a systemd timer; features/google_drive/retention.py, `run_retention`; its run is logged as "drive retention run"). At once, for the whole site, when the user whose account downloaded the file (`read_by`) disconnects Drive (§2). Backups: docs/DEPLOYMENT.md |
| In transit | TLS to MySQL, OpenSearch, Google and the model providers; required outside local |

Sub-processors: Anthropic (Drive summaries, through its API: the Files API for PDFs and text files,
deleted after the call), OpenAI (embeddings and Luna chat, through its API; `store=False` except
Luna conversations), and OpenAI's hosted web search (Luna `general_query` only: model-written
queries). Commercial APIs only: under the providers' API terms, inputs are not used for training.
The DPAs and Zero Data Retention confirmations are kept outside this repository; Anthropic's Files
API is not eligible for Zero Data Retention (row above), so the privacy policy names Anthropic.

Not done yet (decisions pending): keeping Drive content out of OpenAI conversations (until then
they keep it past the retention period and a disconnect, and it can reach a later web search),
per-user rate limits.
Encrypted disks for `/tmp`, OpenSearch and MySQL are required by docs/DEPLOYMENT.md; setting them
up is the servers' owners'.

## 6. Configuration

`.env.api` (secrets): `AI_CORE_EMBEDDINGS__OPENAI_API_KEY` (embeddings, separate from the
language models' key), `AI_CORE_OPENSEARCH__HOSTS` (+ `USERNAME`, `PASSWORD`, `CA_CERTS`,
`NUMBER_OF_REPLICAS`), `AI_CORE_GOOGLE__CLIENT_ID`, `AI_CORE_GOOGLE__CLIENT_SECRET`,
`AI_CORE_GOOGLE__TOKEN_ENCRYPTION_KEYS`, the MySQL `streams` database (with `SSL_CA`), and for
summaries `AI_CORE_LLM__ANTHROPIC_API_KEY` (Claude) or `AI_CORE_LLM__OPENAI_API_KEY` (without the
Anthropic key they use `gpt-6-luna`, `fallback_model`). Outside local the api process does not start
without the OpenSearch, Google and MySQL settings or without any model key; without the embeddings
key it starts, but Drive answers 503 (it cannot index or search). `AI_CORE_DRIVE_RETENTION_DAYS`
(default 30). Tuning, committed: features/google_drive/documents/constants.py, features/google_drive/constants.py,
embeddings/operations.toml (`document_embedding`), llm/operations.toml (`drive_summary`).

Storage: MySQL tables in docs/google_drive/schema.sql (proposed); one OpenSearch index `ai-documents-v1`
for every site (routed and filtered by site; 32x-compressed vectors on disk), created at startup.

## 7. Open points

- The token store's table and encryption, with the team that connects Drive (§2).
- Chat membership uses `streammembersinfo` as in FEATURE_GUIDE; it moves to `governance/access.py`
  when that exists.
- Parsing runs in a child process (time and memory limits, no secrets); removing its network access
  is a deployment setting (ARCHITECTURE asks for a sandboxed parser).
- Background jobs run in the api process; a separate worker can take them over if load grows.
- OCR for scans, and legacy Office formats.

## 8. Trying it locally

A local Streamlit test page that plays Node and the Drive-connection team, with its MySQL and
OpenSearch stack, lives outside this repository (`vectorstore_poc/testui`, see its README).
It connects Drive through its own Google sign-in and writes the connection table as the
Drive-connection team will.
