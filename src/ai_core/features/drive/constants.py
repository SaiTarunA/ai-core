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
# One process works on a file at a time: it holds a lease in MySQL, renewed while it works. If the
# process dies, the lease runs out and the next request starts the work again (resuming it).
JOB_LEASE_SECONDS = 120
PROGRESS_EVERY_SECONDS = 2.0  # how often progress is saved
MAX_JOBS_PER_PROCESS = 2  # files read at once by one process (each in a child of up to 3 GB)
# A failure retrying may fix (Google or OpenAI busy) is retried by the next request after this;
# others (unreadable file) only when the file changes.
RETRY_FAILED_AFTER_SECONDS = 60

# Summaries are bounded: a document up to SUMMARY_INPUT_TOKENS in one call; up to
# SUMMARY_MAX_TOKENS in parts of SUMMARY_PART_TOKENS, then the parts' notes together; beyond that,
# SUMMARY_SAMPLES evenly spaced parts (start to end), and the summary says it rests on samples.
SUMMARY_INPUT_TOKENS = 100_000
SUMMARY_PART_TOKENS = 50_000
SUMMARY_MAX_TOKENS = 200_000
SUMMARY_SAMPLES = 4
SUMMARY_CONCURRENCY = 4  # part summaries in flight
