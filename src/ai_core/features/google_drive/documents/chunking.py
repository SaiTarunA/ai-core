"""Chunks for search, cut from a document's sections.

- A document up to WHOLE_DOCUMENT_TOKENS is a single chunk.
- Otherwise text is split at paragraphs, then lines, sentences and words, up to CHUNK_TOKENS,
  consecutive pieces of one passage overlapping by OVERLAP_TOKENS; small consecutive sections under
  the same headings (short PDF pages) are packed together first.
- A table becomes groups of rows, each under the table's repeated header row; a slide is a chunk.
- A chunk never spans two headings, so its context ("title › heading › subheading") is exact.

Sizes are in tokens (OpenAI's o200k encoding).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace
from functools import cache

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ai_core.features.google_drive.documents.constants import (
    CHUNK_TOKENS,
    OVERLAP_TOKENS,
    WHOLE_DOCUMENT_TOKENS,
)
from ai_core.features.google_drive.documents.models import (
    CONTEXT_SEPARATOR,
    Chunk,
    ParsedDocument,
    Section,
    SectionKind,
)
from ai_core.features.google_drive.documents.tokens import count_tokens

# Coarsest first: paragraphs, lines, sentences, clauses, words, and finally characters.
SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]
# A table piece still larger than this (one huge row) is split like text: embedding models accept
# at most 8,191 tokens per text.
_MAX_PIECE_TOKENS = 4 * CHUNK_TOKENS


def chunk_document(document: ParsedDocument) -> list[Chunk]:
    sections = _packed(document.sections)
    if sum(count_tokens(_rendered(section)) for section in sections) <= WHOLE_DOCUMENT_TOKENS:
        text = "\n\n".join(_rendered(section) for section in sections)
        pages = tuple(sorted({page for section in sections for page in section.pages}))
        return [_chunk(0, text, document.title, pages)]
    chunks: list[Chunk] = []
    for section in sections:
        context = CONTEXT_SEPARATOR.join((document.title, *section.headings))
        for piece in _pieces(section):
            chunks.append(_chunk(len(chunks), piece, context, section.pages))
    return chunks


def text_hash(chunks: Sequence[Chunk]) -> str:
    """Of the document's text, chunk by chunk (not of names or contexts): equal hashes, equal text."""
    return hashlib.sha256("\x1e".join(chunk.text for chunk in chunks).encode()).hexdigest()


def split_text(text: str, max_tokens: int, overlap: int) -> list[str]:
    """`text` if it fits, else pieces split at paragraphs, then lines, sentences and words."""
    if count_tokens(text) <= max_tokens:
        return [text]
    return [piece.strip() for piece in _splitter(max_tokens, overlap).split_text(text) if piece.strip()]


@cache
def _splitter(max_tokens: int, overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=max_tokens,
        chunk_overlap=overlap,
        length_function=count_tokens,
        separators=SEPARATORS,
        keep_separator="end",  # sentences keep their punctuation; no chunk starts with ". "
    )


def _packed(sections: Sequence[Section]) -> list[Section]:
    """Consecutive text sections under the same headings, merged while they fit in one chunk."""
    packed: list[Section] = []
    for section in sections:
        last = packed[-1] if packed else None
        if (
            last is not None
            and section.kind is last.kind is SectionKind.TEXT
            and section.headings == last.headings
            and count_tokens(last.text) + count_tokens(section.text) <= CHUNK_TOKENS
        ):
            pages = tuple(sorted({*last.pages, *section.pages}))
            packed[-1] = replace(last, text=f"{last.text}\n\n{section.text}", pages=pages)
        else:
            packed.append(section)
    return packed


def _pieces(section: Section) -> list[str]:
    if section.kind is SectionKind.TABLE:
        return _table_pieces(section)
    return split_text(section.text, CHUNK_TOKENS, OVERLAP_TOKENS)


def _table_pieces(section: Section) -> list[str]:
    """Groups of rows that fit in a chunk with the header row on top of each."""
    budget = max(CHUNK_TOKENS - count_tokens(section.header), CHUNK_TOKENS // 2)
    groups: list[list[str]] = []
    used = 0
    for row in section.text.split("\n"):
        tokens = count_tokens(row)
        if groups and used + tokens <= budget:
            groups[-1].append(row)
            used += tokens
        else:
            groups.append([row])
            used = tokens
    pieces: list[str] = []
    for rows in groups:
        text = "\n".join([section.header, *rows]) if section.header else "\n".join(rows)
        pieces += split_text(text, _MAX_PIECE_TOKENS, 0)
    return pieces


def _rendered(section: Section) -> str:
    """The section as one text, its headings and table header included."""
    body = f"{section.header}\n{section.text}" if section.header else section.text
    heading = CONTEXT_SEPARATOR.join(section.headings)
    return f"{heading}\n{body}" if heading else body


def _chunk(number: int, text: str, context: str, pages: tuple[int, ...]) -> Chunk:
    chunk = Chunk(number=number, text=text, context=context, pages=pages, tokens=count_tokens(text))
    return replace(chunk, content_hash=hashlib.sha256(chunk.embedding_text.encode()).hexdigest()[:32])
