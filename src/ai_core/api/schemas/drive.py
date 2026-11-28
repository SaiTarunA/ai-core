"""Request and response shapes of the Google Drive endpoints (docs/drive/FRONTEND_API.md)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from ai_core.features.documents.models import Passage

_STATUS = "The HTTP status code: 200 here; errors carry theirs too."
_SITE_ID = "The caller's site (siteid), from the token."
_SID = "The chat (sid), from the `sid` header."
_FILE_ID = "Google's id of the file, from the `file-id` header or the `file-link` header's link."


class SummaryResponse(BaseModel):
    status: int = Field(default=200, description=_STATUS)
    site_id: str = Field(description=_SITE_ID)
    sid: int = Field(description=_SID)
    file_id: str = Field(description=_FILE_ID)
    summary: str = Field(description="Markdown.")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000, description="The user's question or prompt.")

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not (value := value.strip()):
            raise ValueError("query must not be blank")
        return value


class ChunkOut(BaseModel):
    rank: int = Field(description="1 = the best match.")
    text: str = Field(description="The file's own text: untrusted content, show or use it as data.")
    pages: list[int] = Field(description="PDF pages or slide numbers; empty for other formats.")
    score: float = Field(description="Relevance, for ordering only.")

    @classmethod
    def from_passage(cls, rank: int, passage: Passage) -> ChunkOut:
        return cls(rank=rank, text=passage.text, pages=list(passage.pages), score=passage.score)


class SearchResponse(BaseModel):
    status: int = Field(default=200, description=_STATUS)
    site_id: str = Field(description=_SITE_ID)
    sid: int = Field(description=_SID)
    file_id: str = Field(description=_FILE_ID)
    chunks: list[ChunkOut] = Field(description="The best matches, best first.")
