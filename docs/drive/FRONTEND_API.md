# Document chat and summary API

Two endpoints for a Google Drive file shared in a chat: **summary** and **ask a question**.

## Basics

- **Base URL:** `{AI_CORE_URL}` (one per environment)
- **Auth:** every request sends `Authorization: Bearer <user token>`. The site and the user come
  from the token. A token is valid for at most 60 seconds: use a fresh one for each request.
- **Headers** (both endpoints):

  | Header | Required | Value |
  |---|---|---|
  | `Authorization` | Yes | `Bearer <user token>` |
  | `sid` | Yes | The Streams chat id, an integer greater than 0 |
  | `file-id` | One of these two | The Google Drive file id, e.g. from the Google Picker (`doc.id`) |
  | `file-link` | One of these two | The file's link, e.g. `https://docs.google.com/document/d/<id>/edit` or `https://drive.google.com/file/d/<id>/view` (any file type) |

- **Timeout:** the response comes once the file is processed. Most requests answer in seconds; the
  first request for a large new or changed file can take up to 2 minutes. Set the client timeout to
  at least 150 seconds.

## 1. Summary

```
POST /v1/drive-files/summary
Authorization: Bearer <user token>
sid: 42
file-link: https://docs.google.com/document/d/1aBcD_efGhIjKlMn/edit
```

No body. Response `200`:

```json
{
  "status": 200,
  "site_id": "1001",
  "sid": 42,
  "file_id": "1aBcD_efGhIjKlMn",
  "summary": "## Q3 plan\n\nThe plan sets three goals...\n\n- Launch X by Sept\n- Hire 4"
}
```

- `status`: the HTTP status code.
- `site_id`: the user's site, from the token.
- `sid`: the chat id from the `sid` header.
- `file_id`: the file id, from `file-id` or taken from `file-link`.
- `summary`: the file's summary, in Markdown.

## 2. Ask a question

```
POST /v1/drive-files/search
Authorization: Bearer <user token>
sid: 42
file-link: https://docs.google.com/document/d/1aBcD_efGhIjKlMn/edit
Content-Type: application/json

{"query": "What is the travel budget?"}
```

- `query`: required, 1 to 4,000 characters, not blank.

Response `200`: the 2 passages of the file that best match the question, best first. They are the
file's own text, not a generated answer.

```json
{
  "status": 200,
  "site_id": "1001",
  "sid": 42,
  "file_id": "1aBcD_efGhIjKlMn",
  "chunks": [
    {
      "rank": 1,
      "text": "Travel budget: $40k for Q3.",
      "score": 0.92
    }
  ]
}
```

`status`, `site_id`, `sid` and `file_id` are as in the summary. Each item of `chunks`:

- `rank`: its position, 1 = the best match.
- `text`: the passage, word for word from the file. Show it as plain text.
- `score`: how well it matches, used to order the chunks (higher is better). Not a percentage: don't
  show it.

## 3. Errors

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

- `status`: the HTTP status code.
- `error.code`: what went wrong (table below). Use it to decide what to show.
- `error.message`: a plain-English description.
- `error.retryable`: `true` if the same request may work later.
- `error.hint`: what the user can do, when there is something (optional).

| Status | `code` | Meaning |
|---|---|---|
| 401 | `unauthenticated` | Missing, invalid or expired token |
| 403 | `connection_required` | The user has not connected Google Drive, or the connection expired |
| 403 | `permission_denied` | The file's owner has disabled downloads |
| 404 | `not_found` | Chat or file not found, or the user has no access to it |
| 413 | `file_too_large` | File is over 256 MB |
| 415 | `unsupported_file_type` | File type not supported |
| 422 | `unreadable_document` | File is corrupt, password-protected or a scan with no text |
| 422 | `invalid_input` | Invalid request: blank or too long `query`; missing or bad `sid`; neither `file-id` nor `file-link`; a link that is not a Drive file (e.g. a folder); or `file-id` and `file-link` naming different files |
| 500 | `internal_error` | Unexpected error |
| 503 | `upstream_unavailable` | Google or the AI service is busy; try again later (`retryable`) |
| 504 | `processing_timeout` | The file took over 2 minutes to process; try again in a minute (`retryable`) |

## 4. Supported files

PDF, Word (.docx), Excel (.xlsx), PowerPoint (.pptx), CSV, TXT, Markdown, HTML, Google Docs, Sheets
and Slides. Up to 256 MB. Scanned PDFs and images are not supported.
