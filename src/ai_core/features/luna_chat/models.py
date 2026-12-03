"""What a Luna chat message takes and returns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ai_core.features.google_drive.documents.models import Passage
from ai_core.llm.types import Citation

# chat_formatter: a message drafted or polished for the user to send (upgrade_user_chat).
# general_reply: an answer to the user's question (general_query).
# out_of_scope: why the request cannot be done here, and the closest alternative.
# drive_file_summary: the attached Drive file's summary.
# drive_file_search: an answer about the attached Drive file, written from its best-matching passages.
ReplyType = Literal[
    "chat_formatter", "general_reply", "out_of_scope", "drive_file_summary", "drive_file_search"
]


@dataclass(frozen=True, slots=True)
class AttachedFile:
    """The Google Drive file the session is about (sent with every message of the session)."""

    file_id: str  # Google's id of the file
    name: str | None = None


@dataclass(frozen=True, slots=True)
class LunaRequest:
    user_query: str
    conversation_id: str | None = None  # from a previous reply; checked to belong to the caller
    # A function to run directly, skipping intent detection (e.g. "drive_file_summary"). Unknown
    # names fall back to intent detection.
    reqtype: str | None = None
    sid: int | None = None  # the chat the session is in (Drive files: membership is checked)
    file: AttachedFile | None = None


@dataclass(frozen=True, slots=True)
class ChatReply:
    type: ReplyType
    message: str  # Markdown
    conversation_id: str | None = None  # the OpenAI conversation holding the history, if any
    citations: tuple[Citation, ...] = ()  # web sources (general_query with web search)
    file_id: str | None = None  # drive_file_*: the file answered about
    passages: tuple[Passage, ...] = ()  # drive_file_search: the parts the answer is from, best first
