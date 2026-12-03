"""Text extraction: a document's text, by section (text under its headings, tables with their
header row, slides), without its images, charts or other non-text content.

Light, model-free extractors, no OCR, one per format (`extract_<format>_text`, chosen by the file's
extension in `extract_text`): pypdfium2 (a PDF's text layer), python-docx, openpyxl, python-pptx, and
the standard library for CSV, text, Markdown and HTML. A scanned PDF has no text layer and is refused
as unreadable. Google Docs, Sheets and Slides arrive exported as .docx, .xlsx and .pptx (or, past
Google's 10 MB export limit, as Markdown, CSV or plain text).

Only the first MAX_TEXT_BYTES of a document's text are extracted: extractors stop there (a
1,000-page PDF or a million-row sheet is not read to the end) and the document is marked truncated.

Uses: indexing (`extract_and_chunk`) and, wherever a model should get only a file's text (a file too
large, or in a format, the model cannot take whole), that text instead of the file.

Files come from users, so `extract_and_chunk_in_child` extracts and chunks them in a child process
with a time and memory limit and no secrets in its environment: a hostile or broken file can only
take down that process, and the CPU-heavy work (extraction, counting millions of tokens) never blocks
the api process. (This child process is the v1 form of ARCHITECTURE's sandboxed parsing worker;
taking its network away is a deployment setting.) `extract_text` and `extract_and_chunk` are the
work itself: the child runs them, tests call them directly.
"""

from __future__ import annotations

import asyncio
import codecs
import csv
import io
import json
import logging
import os
import re
import sys
import time
import zipfile
from collections.abc import Callable, Iterable
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path, PurePath
from typing import Any

from ai_core.errors import AICoreError, FileTooLargeError, UnreadableDocumentError, UnsupportedFileTypeError
from ai_core.features.google_drive.documents.constants import (
    MAX_COMPRESSION_RATIO,
    MAX_FILE_BYTES,
    MAX_PARSE_SECONDS,
    MAX_TEXT_BYTES,
    MAX_UNZIPPED_BYTES,
    PARSE_MEMORY_BYTES,
    PARSE_SECONDS_PER_MB,
    PARSE_TIMEOUT_SECONDS,
    SUPPORTED_EXTENSIONS,
)
from ai_core.features.google_drive.documents.models import ParsedDocument, ReadDocument, Section, SectionKind

log = logging.getLogger("ai_core.documents.text_extraction")

Sections = tuple[list[Section], int | None]  # the sections, and the page count where there are pages

# A PDF none of whose pages has this much text is a scan (or images only).
_MIN_PAGE_CHARS = 20
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ERRORS: dict[str, type[AICoreError]] = {
    error.code: error for error in (UnsupportedFileTypeError, FileTooLargeError, UnreadableDocumentError)
}


class TextBudget:
    """How much more text a document may have: readers stop once it is spent (`spent`), and the
    document is then marked truncated."""

    def __init__(self, limit: int = MAX_TEXT_BYTES) -> None:
        self._left = limit
        self.truncated = False

    @property
    def spent(self) -> bool:
        return self._left <= 0

    def take(self, text: str) -> str:
        """`text`, or as much of it as is left (cut at a character, in UTF-8 bytes)."""
        if not text:
            return text
        if self._left <= 0:
            self.truncated = True
            return ""
        data = text.encode("utf-8")
        if len(data) < self._left:
            self._left -= len(data) + 1  # and the separator that joins it to the next text
            return text
        self.truncated = True
        kept = data[: self._left].decode("utf-8", errors="ignore")
        self._left = 0
        return kept


def extract_text(filename: str, data: bytes, *, budget: TextBudget | None = None) -> ParsedDocument:
    """The document's sections. Raises UnsupportedFileTypeError, FileTooLargeError or
    UnreadableDocumentError, with a message fit for the user."""
    suffix = PurePath(filename).suffix.lower()
    extract = _EXTRACTORS.get(suffix)
    if extract is None or suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(f"{suffix or 'Files without an extension'} files are not supported.")
    if not data:
        raise UnreadableDocumentError("The file is empty.")
    budget = budget or TextBudget()
    try:
        sections, num_pages = extract(data, budget)
    except AICoreError:
        raise
    except Exception as exc:  # a broken or hostile file: its details are not for the user
        log.warning(
            "document unreadable", extra={"fields": {"extension": suffix, "error_type": type(exc).__name__}}
        )
        raise UnreadableDocumentError("The file could not be read.") from None
    sections = [section for section in sections if section.text.strip()]
    if not sections:
        raise UnreadableDocumentError("No text could be read from this file.")
    title = PurePath(filename).stem or "Untitled"
    return ParsedDocument(title, tuple(sections), num_pages, truncated=budget.truncated)


def extract_and_chunk(filename: str, data: bytes) -> ReadDocument:
    """`extract_text`, then chunk: everything CPU-heavy, so the child process does all of it."""
    from ai_core.features.google_drive.documents.chunking import chunk_document

    document = extract_text(filename, data)
    chunks = chunk_document(document)
    return ReadDocument(document.title, tuple(chunks), document.num_pages, document.truncated)


async def extract_and_chunk_in_child(filename: str, path: Path) -> ReadDocument:
    """`extract_and_chunk` of the file at `path`, in a child process killed past its time or memory limit."""
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise FileTooLargeError(f"The file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    timeout = min(PARSE_TIMEOUT_SECONDS + PARSE_SECONDS_PER_MB * size / (1024 * 1024), MAX_PARSE_SECONDS)
    started = time.perf_counter()
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        __name__,
        filename,
        str(path),
        str(PARSE_MEMORY_BYTES),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=_child_environment(),
    )
    try:
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout)
    except TimeoutError:
        process.kill()
        await process.wait()
        log.warning("document parsing timed out", extra={"fields": {"bytes": size, "timeout_s": timeout}})
        raise UnreadableDocumentError("Reading the file took too long.") from None
    try:
        reply = json.loads(stdout)
    except ValueError:
        reply = None
    if not isinstance(reply, dict):
        log.warning("document parser failed", extra={"fields": {"returncode": process.returncode}})
        raise UnreadableDocumentError("The file could not be read.")
    if not reply.get("ok"):
        error = reply.get("error") or {}
        error_type = _ERRORS.get(str(error.get("code")), UnreadableDocumentError)
        raise error_type(str(error.get("message") or error_type.default_message))
    document = ReadDocument.from_dict(reply["document"])
    log.info(
        "document read",
        extra={
            "fields": {
                "extension": PurePath(filename).suffix.lower(),
                "bytes": size,
                "chunks": len(document.chunks),
                "pages": document.num_pages,
                "truncated": document.truncated,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        },
    )
    return document


def _child_environment() -> dict[str, str]:
    """Only what Python needs to start, and where tiktoken keeps its tokenizer file (the child
    needs no network): the parent's environment holds secrets."""
    names = ("PATH", "LANG", "LC_ALL", "PYTHONPATH", "SYSTEMROOT", "TMPDIR", "TIKTOKEN_CACHE_DIR")
    return {name: os.environ[name] for name in names if name in os.environ} | {"PYTHONDONTWRITEBYTECODE": "1"}


def main() -> None:
    """The child process (`python -m <this module> <filename> <path> <memory>`); a JSON reply on
    stdout."""
    filename, path, memory = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    except (ImportError, ValueError, OSError):  # not Linux, or a lower hard limit already
        pass
    try:
        document = extract_and_chunk(filename, path.read_bytes())
        reply: dict[str, Any] = {"ok": True, "document": document.to_dict()}
    except AICoreError as exc:
        reply = {"ok": False, "error": {"code": exc.code, "message": exc.message}}
    except MemoryError:
        reply = {
            "ok": False,
            "error": {"code": UnreadableDocumentError.code, "message": "The file is too large to read."},
        }
    sys.stdout.write(json.dumps(reply))
    sys.stdout.flush()


# --- PDF -----------------------------------------------------------------------------------------


def extract_pdf_text(data: bytes, budget: TextBudget) -> Sections:
    """Each page's text layer, a section per page (pages stand in for sections: PDFs have no
    reliable headings without a layout model)."""
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        if exc.err_code == pdfium.raw.FPDF_ERR_PASSWORD:
            raise UnreadableDocumentError("The PDF is password-protected.") from None
        raise UnreadableDocumentError("The PDF could not be read.") from None
    try:
        count = len(pdf)
        sections: list[Section] = []
        for index in range(count):
            page = pdf[index]
            textpage = page.get_textpage()
            try:
                text = budget.take(_clean(textpage.get_text_range()))
            finally:
                textpage.close()
                page.close()
            if text:
                sections.append(Section(SectionKind.TEXT, text, pages=(index + 1,)))
            if budget.spent:
                break
    finally:
        pdf.close()
    if not any(len(section.text) >= _MIN_PAGE_CHARS for section in sections):
        raise UnreadableDocumentError(
            "No text could be read from this PDF: it may be a scan, and scans are not supported yet."
        )
    return sections, count


# --- Word ----------------------------------------------------------------------------------------

_HEADING_STYLE = re.compile(r"^heading (\d)$", re.IGNORECASE)


def extract_docx_text(data: bytes, budget: TextBudget) -> Sections:
    """Paragraphs under their headings (Word's "Heading N" styles, which Google Docs keep in their
    .docx export), and each table in its place, with its first row as the header."""
    _check_zip(data)
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(io.BytesIO(data))
    sections: list[Section] = []
    headings: list[str] = []
    paragraphs: list[str] = []

    def flush() -> None:
        if paragraphs:
            sections.append(Section(SectionKind.TEXT, "\n\n".join(paragraphs), tuple(headings)))
            paragraphs.clear()

    for block in document.iter_inner_content():
        if budget.spent:
            budget.truncated = True  # there is more: the document is cut here
            break
        if isinstance(block, Paragraph):
            text = " ".join(block.text.split())
            if not text:
                continue
            style = block.style.name if block.style is not None else ""
            match = _HEADING_STYLE.match(style or "")
            if match:
                flush()
                level = max(int(match.group(1)), 1)
                del headings[level - 1 :]
                headings.append(budget.take(text))
            elif text := budget.take(text):
                paragraphs.append(text)
        elif isinstance(block, Table):
            flush()
            rows: list[list[str]] = []
            for row in block.rows:
                seen: set[int] = set()
                cells: list[str] = []
                for cell in row.cells:  # a merged cell appears once per column it spans
                    if id(cell._tc) not in seen:
                        seen.add(id(cell._tc))
                        cells.append(" ".join(cell.text.split()))
                if any(cells) and _fits(cells, budget):
                    rows.append(cells)
                if budget.spent:
                    break
            sections += _table_sections(rows, tuple(headings))
    flush()
    return sections, None


# --- Spreadsheets --------------------------------------------------------------------------------


def extract_xlsx_text(data: bytes, budget: TextBudget) -> Sections:
    """Each sheet's rows under its header row (the first row with two or more values), values as
    last computed (not formulas)."""
    _check_zip(data)
    from openpyxl import load_workbook

    book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        sections: list[Section] = []
        for sheet in book.worksheets:
            if budget.spent:
                budget.truncated = True
                break
            rows = _rows(
                (_trimmed([_cell(v) for v in values]) for values in sheet.iter_rows(values_only=True)), budget
            )
            sections += _table_sections(rows, (f"Sheet: {sheet.title}",))
        return sections, None
    finally:
        book.close()


def extract_csv_text(data: bytes, budget: TextBudget) -> Sections:
    text = _decode(data)
    try:
        dialect: Any = csv.Sniffer().sniff(text[: 64 * 1024], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    lines = csv.reader(io.StringIO(text), dialect)
    return _table_sections(
        _rows((_trimmed([" ".join(c.split()) for c in row]) for row in lines), budget), ()
    ), None


def _rows(rows: Iterable[list[str]], budget: TextBudget) -> list[list[str]]:
    """The non-empty rows, until the text budget is spent (a row that does not fit is left out)."""
    kept: list[list[str]] = []
    for cells in rows:
        if cells and _fits(cells, budget):
            kept.append(cells)
        if budget.spent:
            break
    return kept


def _fits(cells: list[str], budget: TextBudget) -> bool:
    line = " | ".join(cells)
    return budget.take(line) == line


def _table_sections(rows: list[list[str]], headings: tuple[str, ...]) -> list[Section]:
    """Rows above the header row (titles, notes) as text, then the table under its header row."""
    header_at = next((n for n, row in enumerate(rows) if sum(1 for cell in row if cell) >= 2), None)
    if header_at is None or header_at == len(rows) - 1:  # no table: a list of values, or one row
        text = "\n".join(" | ".join(row) for row in rows)
        return [Section(SectionKind.TEXT, text, headings)] if text else []
    sections: list[Section] = []
    if header_at:
        sections.append(
            Section(SectionKind.TEXT, "\n".join(" | ".join(row) for row in rows[:header_at]), headings)
        )
    body = "\n".join(" | ".join(row) for row in rows[header_at + 1 :])
    sections.append(Section(SectionKind.TABLE, body, headings, header=" | ".join(rows[header_at])))
    return sections


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == datetime.min.time() else value.isoformat(" ")
    if isinstance(value, date):
        return value.isoformat()
    return " ".join(str(value).split())


def _trimmed(cells: list[str]) -> list[str]:
    """Without trailing empty cells: inner empty cells stay, so values keep their columns."""
    while cells and not cells[-1]:
        cells.pop()
    return cells


# --- PowerPoint ----------------------------------------------------------------------------------


def extract_pptx_text(data: bytes, budget: TextBudget) -> Sections:
    """A section per slide: its title, text, tables and speaker notes."""
    _check_zip(data)
    from pptx import Presentation

    deck = Presentation(io.BytesIO(data))
    sections: list[Section] = []
    for number, slide in enumerate(deck.slides, 1):
        if budget.spent:
            budget.truncated = True
            break
        title_shape = slide.shapes.title
        title = " ".join(title_shape.text_frame.text.split()) if title_shape is not None else ""
        lines = [title] if title else []
        for shape in slide.shapes:
            if title_shape is None or shape.shape_id != title_shape.shape_id:
                _shape_lines(shape, lines)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            if notes := slide.notes_slide.notes_text_frame.text.strip():
                lines.append(f"Notes: {notes}")
        label = f"Slide {number}: {title}" if title else f"Slide {number}"
        text = budget.take(_clean("\n".join(lines)))
        sections.append(Section(SectionKind.SLIDE, text, (label,), pages=(number,)))
    return sections, len(deck.slides)


def _shape_lines(shape: Any, lines: list[str]) -> None:
    if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
        lines.append(shape.text_frame.text.strip())
    if getattr(shape, "has_table", False):
        for row in shape.table.rows:
            if line := " | ".join(" ".join(cell.text.split()) for cell in row.cells):
                lines.append(line)
    for child in getattr(shape, "shapes", ()):  # a group
        _shape_lines(child, lines)


# --- Text, Markdown, HTML ------------------------------------------------------------------------


def extract_plain_text(data: bytes, budget: TextBudget) -> Sections:
    return [Section(SectionKind.TEXT, budget.take(_clean(_decode(data))))], None


_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def extract_markdown_text(data: bytes, budget: TextBudget) -> Sections:
    """Text under its "#" headings (ignoring "#" lines inside code blocks)."""
    sections: list[Section] = []
    headings: list[str] = []
    lines: list[str] = []
    fenced = False

    def flush() -> None:
        if text := budget.take(_clean("\n".join(lines))):
            sections.append(Section(SectionKind.TEXT, text, tuple(headings)))
        lines.clear()

    for line in _decode(data).splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        match = None if fenced else _MD_HEADING.match(line)
        if match:
            flush()
            if budget.spent:
                budget.truncated = True
                break
            del headings[len(match.group(1)) - 1 :]
            headings.append(match.group(2))
        else:
            lines.append(line)
    flush()
    return sections, None


class _HtmlReader(HTMLParser):
    """Visible text under its <h1>-<h6> headings. Scripts, styles and page chrome (nav, header,
    footer) are left out; table cells are joined with " | ", a row per line."""

    _SKIPPED = frozenset(
        {"script", "style", "noscript", "template", "svg", "nav", "header", "footer", "head"}
    )
    # Paragraph-like elements: a blank line around them. A table row ends its line, a <br> breaks one.
    _BLOCKS = frozenset(
        {"p", "div", "li", "section", "article", "ul", "ol", "table", "blockquote", "pre", "dd", "dt"}
    )

    def __init__(self, budget: TextBudget) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[Section] = []
        self._budget = budget
        self._headings: list[str] = []
        self._parts: list[str] = []
        self._skipping = 0
        self._heading_level = 0
        self._heading: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIPPED:
            self._skipping += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self.flush()
            self._heading_level, self._heading = int(tag[1]), []
        elif tag in ("td", "th"):
            self._parts.append(" | ")
        elif tag == "br":
            self._parts.append("\n")
        elif tag in self._BLOCKS:
            self._parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIPPED:
            self._skipping = max(self._skipping - 1, 0)
        elif re.fullmatch(r"h[1-6]", tag) and self._heading_level:
            if text := " ".join("".join(self._heading).split()):
                del self._headings[self._heading_level - 1 :]
                self._headings.append(text)
            self._heading_level = 0
        elif tag == "tr":
            self._parts.append("\n")
        elif tag in self._BLOCKS:
            self._parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skipping:
            return
        (self._heading if self._heading_level else self._parts).append(data)

    def flush(self) -> None:
        text = _clean("\n".join(line.strip(" |") for line in "".join(self._parts).split("\n")))
        if text := self._budget.take(text):
            self.sections.append(Section(SectionKind.TEXT, text, tuple(self._headings)))
        self._parts.clear()


def extract_html_text(data: bytes, budget: TextBudget) -> Sections:
    reader = _HtmlReader(budget)
    reader.feed(_decode(data))
    reader.close()
    reader.flush()
    return reader.sections, None


# --- Helpers -------------------------------------------------------------------------------------


def _decode(data: bytes) -> str:
    """UTF-8 (with or without a byte-order mark), UTF-16 with one, else Windows-1252."""
    if data.startswith(codecs.BOM_UTF8):
        return data[len(codecs.BOM_UTF8) :].decode("utf-8", errors="replace")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _clean(text: str) -> str:
    text = _CONTROL.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _check_zip(data: bytes) -> None:
    """Refuse an Office file (a zip container) that unpacks far larger than it is: a zip bomb."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            total = 0
            for info in archive.infolist():
                total += info.file_size
                if info.compress_size and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO:
                    raise UnreadableDocumentError("The file looks malformed and was not read.")
            if total > MAX_UNZIPPED_BYTES:
                raise UnreadableDocumentError("The file looks malformed and was not read.")
    except zipfile.BadZipFile:
        raise UnreadableDocumentError("The file could not be read.") from None


_EXTRACTORS: dict[str, Callable[[bytes, TextBudget], Sections]] = {
    ".pdf": extract_pdf_text,
    ".docx": extract_docx_text,
    ".xlsx": extract_xlsx_text,
    ".pptx": extract_pptx_text,
    ".csv": extract_csv_text,
    ".txt": extract_plain_text,
    ".md": extract_markdown_text,
    ".html": extract_html_text,
    ".htm": extract_html_text,
}


if __name__ == "__main__":
    main()
