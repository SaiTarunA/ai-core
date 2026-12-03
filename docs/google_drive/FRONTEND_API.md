# Luna session API

One endpoint for every Luna message in a chat's Luna session, including messages about a Google
Drive file shared in the chat (its **summary** and **search**). It replaced
`/v1/drive-files/summary` and `/search` on 2026-11-28.

## Basics

- **Base URL:** `{AI_CORE_URL}` (one per environment)
- **Auth:** every request sends `Authorization: Bearer <user token>`. The site and the user come
  from the token. A token is valid for at most 60 seconds: use a fresh one for each request.
- **Timeout:** most messages answer in seconds; the first summary or search of a large new or
  changed file can take up to 2 minutes. Set the client timeout to at least 150 seconds.

## 1. Send a message

```
POST /v1/luna_sessions/send_message
Authorization: Bearer <user token>
Content-Type: application/json

{
  "user_query": "What is this?",
  "conversation_id": "conv_6a1f…",
  "reqtype": "drive_file_summary",
  "sid": 42,
  "params": {
    "file_id": "1aBcD_efGhIjKlMn",
    "file_link": "https://docs.google.com/document/d/1aBcD_efGhIjKlMn/edit",
    "file_name": "Q3 plan"
  }
}
```

| Field | Required | Value |
|---|---|---|
| `user_query` | Yes | The user's message, at least 1 character |
| `conversation_id` | No | The `conversation_id` of the session's previous reply. Absent on the session's first message |
| `reqtype` | No | Run this directly, without intent detection (below). Unknown values: intent detection |
| `sid` | With a file | The Streams chat id (integer > 0). The user must be a member |
| `params.file_id` / `params.file_link` | With a file: one of them, or both naming the same file | Google's file id (Picker `doc.id`), or the file's Docs or Drive link |
| `params.file_name` | No | The file's name, as shown (up to 255 characters) |

**Session.** One session per chat. The reply's `conversation_id` carries the history: send it back
with every following message. A session about a Drive file sends `sid` and `params` with **every**
message, so Luna knows the file (for follow-ups like "what does it say about pricing?"). Another
file in the same session: send its `params` with the same `conversation_id`.

**`reqtype`** (when the app already knows what the user wants):

| `reqtype` | Needs | Does |
|---|---|---|
| `drive_file_summary` | `sid` and a file | "What is this?": the file's summary |
| `drive_file_search` | `sid` and a file | A question about the file: an answer written from its best-matching passages |
| `upgrade_user_chat` | | Draft or polish a message to send |
| `general_query` | | Answer a question |

Without `reqtype`, Luna picks one of these itself (the Drive ones only when a file is sent), or
answers `out_of_scope`.

Response `200`:

```json
{
  "status": 200,
  "type": "drive_file_summary",
  "message": "## Q3 plan\n\nThe plan sets three goals...",
  "conversation_id": "conv_6a1f…",
  "citations": [],
  "file_id": "1aBcD_efGhIjKlMn",
  "chunks": []
}
```

- `type`: `chat_formatter` (a message drafted for the user to send), `general_reply`, `out_of_scope`,
  `drive_file_summary` or `drive_file_search`.
- `message`: the reply, in Markdown. For `drive_file_search`: the answer, written by the model from
  the file's 5 best-matching passages only (it says so when they do not answer the question).
- `conversation_id`: send it with the next message (absent only if no history could be kept).
- `citations`: web sources of a `general_reply` (`url`, `title`).
- `file_id`: the file answered about (`drive_file_*`).
- `chunks`: `drive_file_search` only: the passages the answer was written from (its sources), up to
  3: `rank` (1 = best), `text` (word for word from the file: show as plain text), `pages` (PDF
  pages or slides; may be empty).

## 2. Errors

Every error has the same shape:

```json
{
  "status": 403,
  "error": {
    "code": "connection_required",
    "message": "Google Drive is not connected.",
    "retryable": false,
    "hint": "Connect the account again in Streams."
  }
}
```

| Status | `code` | Meaning |
|---|---|---|
| 401 | `unauthenticated` | Missing, invalid or expired token |
| 403 | `connection_required` | The user has not connected Google Drive, or the connection expired |
| 403 | `permission_denied` | The file's owner has disabled downloads |
| 404 | `not_found` | Chat or file not found or not accessible, or a `conversation_id` that is not this user's |
| 413 | `file_too_large` | File is over 256 MB |
| 415 | `unsupported_file_type` | File type not supported |
| 422 | `unreadable_document` | File is corrupt, password-protected or a scan with no text |
| 422 | `invalid_input` | Invalid request: empty `user_query`; bad `conversation_id`, `reqtype`, `sid`, `file_id` or link; a Drive `reqtype` without `sid` and a file; `file_id` and `file_link` naming different files |
| 422 | `invalid_input` ("Too much Text found") | The message is longer than the model accepts |
| 500 | `internal_error` | Unexpected error |
| 503 | `upstream_unavailable` | Google or the AI service is busy, or Drive is not configured; try again later |
| 503 | `server_busy` | ai-core has no room to read the file now; try again in a few minutes (`retryable`) |
| 504 | `processing_timeout` | The file took over 2 minutes to process; try again in a minute (`retryable`) |

## 3. Delete a user's Drive data

`DELETE /v1/drive_data` (no body), with the token of the user who disconnected Google Drive. Normally
called by the service that connects Drive (docs/google_drive/README.md §2); Node may call it too. Answers
`{"status": 200, "deleted_files": 2}`; errors as above. Safe to call again.

## 4. Supported files

PDF, Word (.docx), Excel (.xlsx), PowerPoint (.pptx), CSV, TXT, Markdown, HTML, Google Docs, Sheets
and Slides. Up to 256 MB. Scanned PDFs and images are not supported.
