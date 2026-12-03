"""Data shapes of the Google Drive feature."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePath

from ai_core.features.google_drive.constants import EXPORTS, EXTENSIONS, GOOGLE_PREFIX
from ai_core.features.google_drive.documents.models import SUPPORTED_EXTENSIONS, Passage


@dataclass(frozen=True, slots=True)
class DriveFile:
    """A Drive file as files.get describes it now.

    `file_id` is Google's id of the file: the same for everyone, in every chat, and through every
    edit, rename and move. `revision` says which content it holds: Drive's md5 of the bytes, or,
    for Google Docs, Sheets and Slides (which have no md5), Drive's version number.
    """

    file_id: str
    name: str
    mime_type: str
    md5_checksum: str | None
    version: int | None
    modified_time: datetime | None
    size: int | None  # bytes; None for Google Docs, Sheets and Slides

    @property
    def revision(self) -> str:
        return f"md5:{self.md5_checksum}" if self.md5_checksum else f"v:{self.version}"

    @property
    def is_google_file(self) -> bool:
        """A Google Doc, Sheet or Slides: exported, not downloaded."""
        return self.mime_type.startswith(GOOGLE_PREFIX)

    @property
    def document_id(self) -> str:
        """Its name in the documents feature's index."""
        return document_id(self.file_id)

    @property
    def filename(self) -> str | None:
        """The name it is read as (its extension chooses the reader), or None when unsupported."""
        if self.mime_type in EXPORTS:
            return f"{self.name}{EXPORTS[self.mime_type][1]}"
        if self.is_google_file:
            return None  # forms, drawings, sites, ...
        if PurePath(self.name).suffix.lower() in SUPPORTED_EXTENSIONS:
            return self.name
        extension = EXTENSIONS.get(self.mime_type)
        return f"{self.name}{extension}" if extension else None


@dataclass(frozen=True, slots=True)
class Download:
    """A file's content, saved to a temporary file."""

    filename: str  # what it is read as: an export past Google's limit may be .md, .csv or .txt
    partial: bool  # only part of the file could be exported (a Sheet as CSV: its first sheet)


@dataclass(frozen=True, slots=True)
class FileRecord:
    """What ai-core stored about a file (`ai_drive_files`, per site)."""

    revision: str  # the revision indexed
    text_hash: str  # of the text indexed
    summary: str | None
    summary_text_hash: str | None  # of the text the summary was written from
    num_pages: int | None = None  # PDF pages or slides
    partial: bool = False  # only part of the file's text was indexed


@dataclass(frozen=True, slots=True)
class FileSummary:
    file: DriveFile
    summary: str


@dataclass(frozen=True, slots=True)
class FileSearch:
    file: DriveFile
    passages: list[Passage]


def document_id(file_id: str) -> str:
    """A Drive file's name in the documents feature's index."""
    return f"gdrive:{file_id}"
