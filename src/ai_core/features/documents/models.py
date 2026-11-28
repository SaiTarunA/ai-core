"""Data shapes of the documents feature: a document as read (sections), as indexed (chunks), and as
found (passages)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

# Limits other features need (they import this module and service.py, never constants.py):
# `X as X` marks each as re-exported on purpose.
from ai_core.features.documents.constants import MAX_FILE_BYTES as MAX_FILE_BYTES
from ai_core.features.documents.constants import SUPPORTED_EXTENSIONS as SUPPORTED_EXTENSIONS
from ai_core.features.documents.constants import TOP_K as TOP_K

# Between the parts of a chunk's context: "Q3 plan › Budget › Travel".
CONTEXT_SEPARATOR = " \N{SINGLE RIGHT-POINTING ANGLE QUOTATION MARK} "


class SectionKind(StrEnum):
    TEXT = "text"  # paragraphs under their headings (or one PDF page)
    TABLE = "table"  # rows, one per line, cells joined by " | "; `header` is the header row
    SLIDE = "slide"  # one slide: its text and speaker notes


@dataclass(frozen=True, slots=True)
class Section:
    """A part of a document as its reader found it."""

    kind: SectionKind
    text: str
    headings: tuple[str, ...] = ()  # where it sits: heading path, ("Sheet: 2025",), ("Slide 3: Pricing",)
    pages: tuple[int, ...] = ()  # for paginated formats (PDF pages, slide numbers)
    header: str = ""  # TABLE only: repeated at the top of every chunk of the table


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    title: str  # the file name without its extension
    sections: tuple[Section, ...]
    num_pages: int | None = None
    truncated: bool = False  # only the first MAX_TEXT_BYTES of the text were read

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "num_pages": self.num_pages,
            "truncated": self.truncated,
            "sections": [
                {
                    "kind": s.kind.value,
                    "text": s.text,
                    "headings": list(s.headings),
                    "pages": list(s.pages),
                    "header": s.header,
                }
                for s in self.sections
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParsedDocument:
        return cls(
            title=str(data["title"]),
            num_pages=None if data.get("num_pages") is None else int(data["num_pages"]),
            truncated=bool(data.get("truncated")),
            sections=tuple(
                Section(
                    kind=SectionKind(s["kind"]),
                    text=str(s["text"]),
                    headings=tuple(str(h) for h in s.get("headings") or ()),
                    pages=tuple(int(p) for p in s.get("pages") or ()),
                    header=str(s.get("header") or ""),
                )
                for s in data["sections"]
            ),
        )


@dataclass(frozen=True, slots=True)
class Chunk:
    """A searchable piece of a document."""

    number: int  # position in the document, from 0
    text: str
    context: str  # where it sits: "Q3 plan › Budget › Travel"
    pages: tuple[int, ...] = ()
    tokens: int = 0
    # Of what is embedded (context and text): a chunk whose hash is unchanged keeps its vector when
    # the document is indexed again.
    content_hash: str = ""

    @property
    def embedding_text(self) -> str:
        """What is embedded: the context too, which ranks answers better than the text alone."""
        return f"{self.context}\n\n{self.text}" if self.context else self.text


@dataclass(frozen=True, slots=True)
class ReadDocument:
    """A document read and chunked (in the parsing child process), ready to embed."""

    title: str
    chunks: tuple[Chunk, ...]
    num_pages: int | None = None
    truncated: bool = False  # only the first MAX_TEXT_BYTES of the text were read

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "num_pages": self.num_pages,
            "truncated": self.truncated,
            "chunks": [
                {
                    "number": c.number,
                    "text": c.text,
                    "context": c.context,
                    "pages": list(c.pages),
                    "tokens": c.tokens,
                    "content_hash": c.content_hash,
                }
                for c in self.chunks
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReadDocument:
        return cls(
            title=str(data["title"]),
            num_pages=None if data.get("num_pages") is None else int(data["num_pages"]),
            truncated=bool(data.get("truncated")),
            chunks=tuple(
                Chunk(
                    number=int(c["number"]),
                    text=str(c["text"]),
                    context=str(c["context"]),
                    pages=tuple(int(p) for p in c.get("pages") or ()),
                    tokens=int(c.get("tokens") or 0),
                    content_hash=str(c["content_hash"]),
                )
                for c in data["chunks"]
            ),
        )


@dataclass(frozen=True, slots=True)
class Passage:
    """A chunk that matched a search."""

    number: int
    text: str
    context: str
    pages: tuple[int, ...]
    score: float


@dataclass(frozen=True, slots=True)
class IndexResult:
    chunks: tuple[Chunk, ...]
    num_pages: int | None
    embedded: int  # chunks embedded now
    reused: int  # chunks that kept the vector of the previous revision (or of an interrupted run)
    # Of the document's text, chunk by chunk: equal hashes mean equal text (a summary of one is a
    # summary of the other), whatever happened to the file's name or metadata.
    text_hash: str
    truncated: bool = False  # only the first MAX_TEXT_BYTES of the text were indexed


# Called as `await progress(stage, done, total)` while a document is processed.
Progress = Callable[[str, int, int], Awaitable[None]]
