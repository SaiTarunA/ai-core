"""Summaries of Drive files.

From the file itself, when it is a PDF or plain text (FILE_MEDIA_TYPES), the operation's model
takes files (Claude, through the Files API) and the file fits in one call (at most FILE_MAX_PAGES
pages, and its estimated tokens within the model's limit; see constants.py): the model reads it
whole, a PDF with an image of each page (charts, tables, scans in a text PDF). The
upload is deleted as soon as the call is done (LLMGateway.attach_file). If the provider refuses the
upload or the file, its extracted text is summarised instead.

From the file's extracted text (features/google_drive/documents/text_extraction.py) otherwise: other formats,
files too large, partial exports, a model that takes no files. Bounded in cost whatever the size:
- up to SUMMARY_INPUT_TOKENS: one model call over the whole text;
- up to SUMMARY_MAX_TOKENS: notes on each part (SUMMARY_PART_TOKENS), then one summary of the notes;
- beyond: notes on SUMMARY_SAMPLES parts spread evenly from start to end, and the summary says it
  rests on parts of the document. At most ~200k input tokens (about $0.02 with Claude Haiku 5.5).

Every call goes through the LLM gateway (operation `drive_summary`), billed to the caller.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePath

from ai_core.context import RequestContext
from ai_core.errors import InputSizeError, LLMError, UnreadableDocumentError
from ai_core.features.google_drive.constants import (
    FILE_HEADROOM_TOKENS,
    FILE_MAX_PAGES,
    FILE_MEDIA_TYPES,
    FILE_TOKEN_RATIO,
    PAGE_IMAGE_TOKENS,
    SUMMARY_CONCURRENCY,
    SUMMARY_INPUT_TOKENS,
    SUMMARY_MAX_TOKENS,
    SUMMARY_PART_TOKENS,
    SUMMARY_SAMPLES,
)
from ai_core.features.google_drive.documents.models import Chunk
from ai_core.features.google_drive.prompts import (
    COMBINE_SAMPLES_SYSTEM,
    COMBINE_SYSTEM,
    FILE_SUMMARY_SYSTEM,
    PART_SYSTEM,
    SUMMARY_SYSTEM,
    document_message,
    file_message,
    notes_message,
)
from ai_core.llm.gateway import MIN_INPUT_TOKENS, LLMGateway, Operation
from ai_core.llm.types import Message

log = logging.getLogger("ai_core.drive.summary")

DRIVE_SUMMARY = Operation("drive_summary")


@dataclass(frozen=True, slots=True)
class SourceFile:
    """The downloaded file, on disk while the summary is written, when it may be sent as it is."""

    path: Path
    media_type: str  # one of FILE_MEDIA_TYPES
    num_pages: int | None  # PDF pages


def file_media_type(filename: str | None) -> str | None:
    """What a file is sent as, or None for a format summarised from its extracted text only."""
    return FILE_MEDIA_TYPES.get(PurePath(filename).suffix.lower()) if filename else None


def may_send_file(llm: LLMGateway, filename: str | None, *, partial: bool, num_pages: int | None) -> bool:
    """Whether the summary may read the file itself, so the caller keeps (or downloads again) the
    file: a PDF or text file, all of its text read, at most FILE_MAX_PAGES pages, and a model that
    takes files. Whether it fits the model is checked when summarising."""
    return (
        file_media_type(filename) is not None
        and not partial
        and (num_pages or 0) <= FILE_MAX_PAGES
        and llm.accepts_files(DRIVE_SUMMARY)
    )


async def summarize(
    llm: LLMGateway,
    ctx: RequestContext,
    title: str,
    chunks: Sequence[Chunk],
    *,
    source: SourceFile | None = None,
) -> str:
    """The file's summary: from `source` itself (see `may_send_file`) when it fits the model in one
    call, else from its text (`chunks`, the extracted text in order)."""
    if source is not None and _fits_as_file(llm, chunks, source):
        try:
            return await _summarize_file(llm, ctx, title, source)
        except (LLMError, InputSizeError) as exc:  # the provider refused the file (not a busy service)
            log.warning(
                "file not summarised as a file; summarising its text",
                extra={"fields": {"error": type(exc).__name__, "pages": source.num_pages}},
            )
    return await _summarize_text(llm, ctx, title, chunks)


def _fits_as_file(llm: LLMGateway, chunks: Sequence[Chunk], source: SourceFile) -> bool:
    text_tokens = sum(chunk.tokens for chunk in chunks)
    if text_tokens < MIN_INPUT_TOKENS:  # too little to summarise (the text path handles it)
        return False
    estimate = math.ceil(text_tokens * FILE_TOKEN_RATIO) + (source.num_pages or 0) * PAGE_IMAGE_TOKENS
    return estimate <= llm.max_input_tokens(DRIVE_SUMMARY) - FILE_HEADROOM_TOKENS


async def _summarize_file(llm: LLMGateway, ctx: RequestContext, title: str, source: SourceFile) -> str:
    async with llm.attach_file(DRIVE_SUMMARY, source.path, media_type=source.media_type) as attached:
        message = Message.user(file_message(title), files=(attached,))
        summary = await _complete(llm, ctx, FILE_SUMMARY_SYSTEM, message)
    log.info("file summarised from the file itself", extra={"fields": {"pages": source.num_pages}})
    return summary


async def _summarize_text(llm: LLMGateway, ctx: RequestContext, title: str, chunks: Sequence[Chunk]) -> str:
    """The summary of a document's extracted text, bounded in cost (see the module docstring)."""
    tokens = sum(chunk.tokens for chunk in chunks)
    if tokens <= SUMMARY_INPUT_TOKENS:
        text = _document_text(chunks)
        try:
            return await _generate(llm, ctx, SUMMARY_SYSTEM, document_message(title, text))
        except InputSizeError:
            if len(text.split()) < MIN_INPUT_TOKENS:  # too little to summarise: the text is its own summary
                return text
            raise
    parts = _parts(chunks)
    sampled = tokens > SUMMARY_MAX_TOKENS
    chosen = _spread(len(parts), SUMMARY_SAMPLES) if sampled else list(range(len(parts)))
    slots = asyncio.Semaphore(SUMMARY_CONCURRENCY)

    async def note(index: int) -> str:
        async with slots:
            message = document_message(
                f"{title}, part {index + 1} of {len(parts)}", _document_text(parts[index])
            )
            return await _generate(llm, ctx, PART_SYSTEM, message)

    notes = await asyncio.gather(*(note(index) for index in chosen))
    log.info(
        "long document summarised in parts",
        extra={"fields": {"parts": len(parts), "summarised": len(chosen), "tokens": tokens}},
    )
    system = COMBINE_SAMPLES_SYSTEM if sampled else COMBINE_SYSTEM
    return await _generate(
        llm, ctx, system, notes_message(title, [(i + 1, n) for i, n in zip(chosen, notes, strict=True)])
    )


async def _generate(llm: LLMGateway, ctx: RequestContext, system: str, message: str) -> str:
    await llm.check_input_size(DRIVE_SUMMARY, message)
    return await _complete(llm, ctx, system, Message.user(message))


async def _complete(llm: LLMGateway, ctx: RequestContext, system: str, message: Message) -> str:
    response = await llm.generate(ctx, DRIVE_SUMMARY, [message], system=system)
    if response.stop_reason == "refusal" or not response.text.strip():
        raise UnreadableDocumentError("A summary could not be written for this file.")
    if response.stop_reason == "max_tokens":
        log.warning("summary cut short", extra={"fields": {"operation": DRIVE_SUMMARY.name}})
    return response.text.strip()


def _document_text(chunks: Sequence[Chunk]) -> str:
    """The chunks in order, each section's context written once as a heading."""
    lines: list[str] = []
    context = None
    for chunk in chunks:
        if chunk.context != context:
            context = chunk.context
            lines.append(f"## {context}")
        lines.append(chunk.text)
    return "\n\n".join(lines)


def _parts(chunks: Sequence[Chunk]) -> list[list[Chunk]]:
    parts: list[list[Chunk]] = [[]]
    used = 0
    for chunk in chunks:
        if parts[-1] and used + chunk.tokens > SUMMARY_PART_TOKENS:
            parts.append([])
            used = 0
        parts[-1].append(chunk)
        used += chunk.tokens
    return parts


def _spread(count: int, samples: int) -> list[int]:
    """`samples` indexes spread evenly over `count`, the first and the last included."""
    if count <= samples:
        return list(range(count))
    return sorted({round(n * (count - 1) / (samples - 1)) for n in range(samples)})
