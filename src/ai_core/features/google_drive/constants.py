"""Google Drive: API endpoints, file types and limits. Reviewed with the code."""

from __future__ import annotations

DRIVE_API = "https://www.googleapis.com/drive/v3"
TOKEN_URL = "https://oauth2.googleapis.com/token"

# Google's file ids, and the links a file id can be read from (only read, never fetched).
FILE_ID_PATTERN = r"[A-Za-z0-9_-]{10,200}"
LINK_HOSTS = frozenset({"docs.google.com", "drive.google.com"})

# What files.get returns: the stable file id, and what tells whether the content changed. Binary
# files have an md5Checksum of their bytes; Google Docs, Sheets and Slides have none, only a
# `version` that grows with every change (even a rename or a new share).
FILE_FIELDS = "id,name,mimeType,md5Checksum,version,modifiedTime,size,shortcutDetails(targetId)"

GOOGLE_DOC = "application/vnd.google-apps.document"
GOOGLE_SHEET = "application/vnd.google-apps.spreadsheet"
GOOGLE_SLIDES = "application/vnd.google-apps.presentation"
SHORTCUT = "application/vnd.google-apps.shortcut"
GOOGLE_PREFIX = "application/vnd.google-apps."

# Google Docs, Sheets and Slides have no bytes of their own: they are exported, in formats that
# keep their structure (headings, every sheet, every slide). Google refuses exports over 10 MB.
EXPORTS = {
    GOOGLE_DOC: ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".docx"),
    GOOGLE_SHEET: ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", ".xlsx"),
    GOOGLE_SLIDES: ("application/vnd.openxmlformats-officedocument.presentationml.presentation", ".pptx"),
}
MAX_EXPORT_BYTES = 10 * 1024 * 1024
# Past that limit, lighter exports of the same text, tried in order: no images, so far smaller. A
# Sheet as CSV holds only its first sheet, so that file is marked partly indexed.
EXPORT_FALLBACKS = {
    GOOGLE_DOC: (("text/markdown", ".md"), ("text/plain", ".txt")),
    GOOGLE_SHEET: (("text/csv", ".csv"),),
    GOOGLE_SLIDES: (("text/plain", ".txt"),),
}
PARTIAL_EXPORTS = frozenset({"text/csv"})

# The extension a stored file is read as, by MIME type; a file whose name already ends in a
# supported extension is read by its name.
EXTENSIONS = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "text/csv": ".csv",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/x-markdown": ".md",
    "text/html": ".html",
}

# Access tokens are refreshed this long before Google says they expire.
TOKEN_EXPIRY_MARGIN_SECONDS = 120
DRIVE_ATTEMPTS = 3  # per Drive request, while Google answers 429/5xx or the network fails

# Reading a file runs in the background (in the api process) and the request waits for it: up to
# INLINE_WAIT_SECONDS at a time on the work, then it checks again (access included) every
# POLL_SECONDS. Past MAX_WAIT_SECONDS it answers 504 processing_timeout; the work goes on.
INLINE_WAIT_SECONDS = 15
POLL_SECONDS = 5
MAX_WAIT_SECONDS = 120  # a 100 MB file took ~90 s
MAX_JOBS_PER_PROCESS = 2  # files read at once by one process (each in a child of up to 3 GB)
MAX_REMEMBERED_FAILURES = 10_000  # unreadable files remembered per process (not read again)

# Summaries are bounded: a document up to SUMMARY_INPUT_TOKENS in one call; up to
# SUMMARY_MAX_TOKENS in parts of SUMMARY_PART_TOKENS, then the parts' notes together; beyond that,
# SUMMARY_SAMPLES evenly spaced parts (start to end), and the summary says it rests on samples.
# 70k of OpenAI's tokens is at most ~95k of Claude's: under 100k, past which Claude Haiku costs 5x.
SUMMARY_INPUT_TOKENS = 70_000
SUMMARY_PART_TOKENS = 50_000
SUMMARY_MAX_TOKENS = 200_000
SUMMARY_SAMPLES = 4
SUMMARY_CONCURRENCY = 4  # part summaries in flight

# Summaries from the file itself (summary.py; 2026-12-02): a PDF or plain-text file goes to the model
# whole, through the provider's Files API, while it fits in one call. Estimated before sending: its
# text's tokens (counted with OpenAI's tokenizer; Claude's counts up to ~1.35x as many) plus, for a
# PDF, an image of each page (at most 1,568 tokens each). Past FILE_MAX_PAGES pages or the model's
# input limit (less FILE_HEADROOM_TOKENS for the prompt and the reply), when only part of its text
# could be read, and for every other format, the extracted text is summarised instead (above).
FILE_TOKEN_RATIO = 1.35
PAGE_IMAGE_TOKENS = 1_600
FILE_MAX_PAGES = 600  # Anthropic's limit per request (models with a 1M-token window)
FILE_HEADROOM_TOKENS = 20_000
FILE_MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/plain",
    ".csv": "text/plain",
}

# Retention (features/google_drive/retention.py; the period is AI_CORE_DRIVE_RETENTION_DAYS): files listed
# per query.
RETENTION_BATCH = 500
DELETE_BATCH = 500  # files per delete: one OpenSearch delete-by-query and one MySQL DELETE
