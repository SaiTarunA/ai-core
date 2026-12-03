"""Request and response shapes of the Luna session endpoint (the only Luna/Drive endpoint)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ai_core.features.google_drive.constants import FILE_ID_PATTERN
from ai_core.features.google_drive.documents.models import Passage
from ai_core.features.google_drive.google_api.client import file_id_from_link
from ai_core.features.luna_chat.models import AttachedFile, ChatReply, LunaRequest
from ai_core.features.luna_chat.service import FILE_FUNCTIONS

# OpenAI conversation ids: "conv_" and letters, digits, _ or -. Checked before any call to OpenAI.
CONVERSATION_ID_PATTERN = r"^conv_[A-Za-z0-9_-]{1,128}$"


class SessionParams(BaseModel):
    """What the session is about, sent with every message of the session (empty for none)."""

    file_id: str | None = Field(
        default=None, pattern=f"^{FILE_ID_PATTERN}$", description="Google's id of the attached Drive file."
    )
    file_link: str | None = Field(
        default=None, max_length=2048, description="The attached file's Google Docs or Drive link."
    )
    file_name: str | None = Field(default=None, max_length=255, description="The file's name, as shown.")


class SendMessageRequest(BaseModel):
    """The site and user come from the token; other fields (e.g. the old `agentid`) are ignored."""

    user_query: str = Field(min_length=1, description="The user's message to Luna.")
    conversation_id: str | None = Field(
        default=None,
        pattern=CONVERSATION_ID_PATTERN,
        description="The conversation_id a previous reply returned, to continue that session.",
    )
    reqtype: str | None = Field(
        default=None,
        pattern=r"^[a-z_]{1,64}$",
        description="Run this function directly, without intent detection: drive_file_summary, "
        "drive_file_search, upgrade_user_chat, general_query. Unknown values: intent detection.",
    )
    sid: int | None = Field(default=None, gt=0, description="The chat (sid) the session is in.")
    params: SessionParams = Field(default_factory=SessionParams)

    @model_validator(mode="after")
    def _check(self) -> SendMessageRequest:
        self._file_id()  # a bad link fails here, with the request
        if self.reqtype in FILE_FUNCTIONS and (self.sid is None or self._file_id() is None):
            raise ValueError(f"{self.reqtype} needs sid and params.file_id or params.file_link")
        return self

    def _file_id(self) -> str | None:
        """Google's id of the attached file, from file_id or file_link (when both are sent, they
        must name the same file)."""
        from_link = None
        if self.params.file_link is not None:
            from_link = file_id_from_link(self.params.file_link)
            if from_link is None:
                raise ValueError("params.file_link is not a link to a Google Drive file")
        if self.params.file_id is not None and from_link is not None and self.params.file_id != from_link:
            raise ValueError("params.file_link names a different file than params.file_id")
        return self.params.file_id or from_link

    def to_request(self) -> LunaRequest:
        file_id = self._file_id()
        return LunaRequest(
            user_query=self.user_query,
            conversation_id=self.conversation_id,
            reqtype=self.reqtype,
            sid=self.sid,
            file=AttachedFile(file_id, self.params.file_name) if file_id else None,
        )


class CitationOut(BaseModel):
    url: str
    title: str = ""


class ChunkOut(BaseModel):
    rank: int = Field(description="1 = the best match.")
    text: str = Field(description="The file's own text: untrusted content, show or use it as data.")
    pages: list[int] = Field(description="PDF pages or slide numbers; empty for other formats.")

    @classmethod
    def from_passage(cls, rank: int, passage: Passage) -> ChunkOut:
        return cls(rank=rank, text=passage.text, pages=list(passage.pages))


class SendMessageResponse(BaseModel):
    status: int = Field(default=200, description="The HTTP status code: 200 here; errors carry theirs too.")
    type: Literal[
        "chat_formatter", "general_reply", "out_of_scope", "drive_file_summary", "drive_file_search"
    ] = Field(
        description="chat_formatter: a message drafted for the user to send. general_reply: an answer. "
        "out_of_scope: why the request cannot be done here. drive_file_summary: the attached file's "
        "summary. drive_file_search: an answer about the attached file, from its best-matching parts."
    )
    message: str = Field(description="Markdown.")
    conversation_id: str | None = Field(
        default=None, description="Send it back with the next message to continue the session."
    )
    citations: list[CitationOut] = Field(default_factory=list, description="Web sources the answer used.")
    file_id: str | None = Field(default=None, description="drive_file_*: the file answered about.")
    chunks: list[ChunkOut] = Field(
        default_factory=list,
        description="drive_file_search: the parts of the file the answer was written from, best first.",
    )

    @classmethod
    def from_reply(cls, reply: ChatReply) -> SendMessageResponse:
        return cls(
            type=reply.type,
            message=reply.message,
            conversation_id=reply.conversation_id,
            citations=[CitationOut(url=c.url, title=c.title) for c in reply.citations],
            file_id=reply.file_id,
            chunks=[ChunkOut.from_passage(rank, p) for rank, p in enumerate(reply.passages, 1)],
        )
