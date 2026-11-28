"""Summaries of Drive files, bounded in cost whatever the file's size:

- up to SUMMARY_INPUT_TOKENS: one model call over the whole text;
- up to SUMMARY_MAX_TOKENS: notes on each part (SUMMARY_PART_TOKENS), then one summary of the notes;
- beyond: notes on SUMMARY_SAMPLES parts spread evenly from start to end, and the summary says it
  rests on parts of the document. At most ~200k input tokens (about $0.02 with gpt-6-luna).

Every call goes through the LLM gateway (operation `drive_summary`), billed to the caller.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence

from ai_core.context import RequestContext
from ai_core.errors import InputSizeError, UnreadableDocumentError
from ai_core.features.documents.models import Chunk
from ai_core.features.drive.constants import (
    SUMMARY_CONCURRENCY,
    SUMMARY_INPUT_TOKENS,
    SUMMARY_MAX_TOKENS,
    SUMMARY_PART_TOKENS,
    SUMMARY_SAMPLES,
)
from ai_core.features.drive.prompts import (
    COMBINE_SAMPLES_SYSTEM,
    COMBINE_SYSTEM,
    PART_SYSTEM,
    SUMMARY_SYSTEM,
    document_message,
    notes_message,
)
from ai_core.llm.gateway import LLMGateway, Operation
from ai_core.llm.types import Message

log = logging.getLogger("ai_core.drive.summary")

DRIVE_SUMMARY = Operation("drive_summary")


async def summarize(llm: LLMGateway, ctx: RequestContext, title: str, chunks: Sequence[Chunk]) -> str:
    tokens = sum(chunk.tokens for chunk in chunks)
    if tokens <= SUMMARY_INPUT_TOKENS:
        text = _document_text(chunks)
        try:
            return await _generate(llm, ctx, SUMMARY_SYSTEM, document_message(title, text))
        except InputSizeError:
            if len(text.split()) < 30:  # too little to summarise: the text is its own summary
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
    response = await llm.generate(ctx, DRIVE_SUMMARY, [Message.user(message)], system=system)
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
