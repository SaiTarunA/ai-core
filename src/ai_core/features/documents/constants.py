"""Tuning of the documents feature: committed and reviewed with the code (a change here changes
what is read, indexed or found).

Chunk sizes and search weights were tuned for text-embedding-3-small. They do not carry over
between embedding models: change them together with the model (llm/operations.toml,
`document_embedding`) and a new INDEX_NAME.
"""

from __future__ import annotations

from typing import Literal

# --- Reading files -------------------------------------------------------------------------
# Light, model-free readers (features/documents/parsing.py). No OCR: scanned PDFs and images
# have no text to read.
SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".xlsx", ".pptx", ".csv", ".txt", ".md", ".html", ".htm"})
# Files up to this size are read (large files are mostly images; their text is what counts).
MAX_FILE_BYTES = 256 * 1024 * 1024
# Only the first 16.875 MB of a file's text (UTF-8) is indexed (~4M tokens of prose, up to ~7M of
# tabular data). Readers stop there and the file is marked partly indexed.
MAX_TEXT_BYTES = int(16.875 * 1024 * 1024)
# Office files are zip containers; past these they are zip bombs.
MAX_UNZIPPED_BYTES = 1024 * 1024 * 1024
MAX_COMPRESSION_RATIO = 200
# Parsing runs in a child process killed past these limits (a hostile or broken file): a minute,
# plus 2 s per MB of file, at most 15 minutes; and 3 GB of memory.
PARSE_TIMEOUT_SECONDS = 60
PARSE_SECONDS_PER_MB = 2
MAX_PARSE_SECONDS = 900
PARSE_MEMORY_BYTES = 3 * 1024 * 1024 * 1024

# --- Chunking (features/documents/chunking.py), in tokens (OpenAI's o200k encoding) ----------
CHUNK_TOKENS = 400  # most tokens of a chunk's text
OVERLAP_TOKENS = 50  # shared by consecutive pieces of one long passage
WHOLE_DOCUMENT_TOKENS = 800  # a document up to this size is a single chunk

# --- Index -----------------------------------------------------------------------------------
# One index for every site's documents, routed by site (ARCHITECTURE §10). A new name is needed
# whenever the mapping, the embedding model or a setting fixed at creation changes: the api process
# refuses to start on an index built differently.
INDEX_NAME = "ai-documents-v1"
SEARCH_PIPELINE = f"{INDEX_NAME}-hybrid"
SCHEMA_VERSION = 1
NUMBER_OF_SHARDS = 1
KNN_ENGINE = "faiss"
# The HNSW graph holds 32x-compressed vectors (1 bit per dimension) and searches rescore their
# candidates with the full-precision vectors on disk: ~10x less memory, so large files do not fill
# the cluster's memory.
KNN_MODE = "on_disk"
COMPRESSION_LEVEL = "32x"
RESCORE_OVERSAMPLE = 3.0  # candidates per result rescored at full precision
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 128
HNSW_EF_SEARCH = 100
EMBEDDING_BATCH = 100  # texts per embedding request (and chunks per write)
# Embedding requests in flight per document (~14M tokens/min at 10,000 requests/min).
EMBEDDING_CONCURRENCY = 8

# --- Search ----------------------------------------------------------------------------------
TOP_K = 2  # chunks returned per question; callers cannot change it
MAX_TOP_K = 20
# Chunks searched; keyword and vector scores are normalised over this window before they are
# combined, so a wider one reorders results, not just lengthens them.
CANDIDATES = 10
# Keyword (BM25) and vector scores are each normalised (z_score: one outlying keyword score
# distorts the others less), then averaged with these weights.
NORMALIZATION: Literal["min_max", "z_score", "l2"] = "z_score"
VECTOR_WEIGHT = 0.5
