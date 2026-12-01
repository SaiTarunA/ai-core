# Google Drive files in chats

**For:** the Node backend team (calling ai-core), the team that connects users' Google Drive (the
token store ai-core reads), and ai-core developers. Code: `src/ai_core/features/drive/` (Drive,
access, summaries) on `src/ai_core/features/documents/` (reading, chunking, embedding, search).
Decisions: ARCHITECTURE §14, 2026-11-27.

A user shares a Drive file in a chat and picks **Summary** or **Custom prompt**. ai-core returns
the file's summary, or the parts of the file that best match the prompt (no answer is written
yet). Each file is read, indexed and summarised once per site, then reused by every chat it is
shared in, until its content changes.

## 1. The REST contract

Full contract, with examples: docs/drive/FRONTEND_API.md. In short:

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
  to `MAX_WAIT_SECONDS` (features/drive/constants.py, 2 minutes), then answers 504
  `processing_timeout` (retryable; the work goes on). A search answers as soon as the file is
  indexed; the summary waits for the summary.
- Search returns the best 2 chunks (`TOP_K` in features/documents/constants.py).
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

## 3. How it works

```
<<<<<<< Updated upstream
caller ─(user JWT)─► ai-core   POST /v1/drive-files/summary  or  /search
   1. the caller is a member of the chat (DISABLED for now: TODO)   else 404, nothing read
=======
caller ─(user JWT)─► ai-core   POST /v1/luna_sessions/send_message  (drive_file_summary / _search)
   1. the caller is a member of the chat (streammembersinfo)        else 404, nothing read
>>>>>>> Stashed changes
   2. the caller's Drive connection → access token                  else 403 connection_required
   3. Drive files.get with it: the user can open the file, and      else 404
      which content it holds (md5Checksum, or version for Google Docs/Sheets/Slides)
   4. stored revision = current?  yes → answer from the index / the stored summary
                                  no  → background job (one per file, in the process):
          download (streamed to a temp file) → read and chunk (child process) →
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
  llm/operations.toml (gpt-6-luna). Bounded: the whole text up to ~100k tokens; up to ~200k in parts;
  beyond, evenly spaced parts, and the summary says it rests on parts of the file.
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

## 5. Configuration

`.env.api` (secrets): `AI_CORE_EMBEDDINGS__OPENAI_API_KEY` (embeddings, separate from the
language models' key), `AI_CORE_OPENSEARCH__HOSTS` (+ `USERNAME`, `PASSWORD`, `CA_CERTS`,
`NUMBER_OF_REPLICAS`), `AI_CORE_GOOGLE__CLIENT_ID`, `AI_CORE_GOOGLE__CLIENT_SECRET`,
`AI_CORE_GOOGLE__TOKEN_ENCRYPTION_KEYS`, and the MySQL `streams` database. Both sections are required
outside local. Tuning, committed: features/documents/constants.py, features/drive/constants.py,
embeddings/operations.toml (`document_embedding`), llm/operations.toml (`drive_summary`).

Storage: MySQL tables in docs/drive/schema.sql (proposed); one OpenSearch index `ai-documents-v1`
for every site (routed and filtered by site; 32x-compressed vectors on disk), created at startup.

## 6. Open points

- The token store's table and encryption, with the team that connects Drive (§2).
- Chat membership uses `streammembersinfo` as in FEATURE_GUIDE; it moves to `governance/access.py`
  when that exists.
- Parsing runs in a child process (time and memory limits, no secrets); removing its network access
  is a deployment setting (ARCHITECTURE asks for a sandboxed parser).
- Background jobs run in the api process; a separate worker can take them over if load grows.
- OCR for scans, and legacy Office formats.

## 7. Trying it locally

A local Streamlit test page that plays Node and the Drive-connection team, with its MySQL and
OpenSearch stack, lives outside this repository (`vectorstore_poc/testui`, see its README).
It connects Drive through its own Google sign-in and writes the connection table as the
Drive-connection team will.
