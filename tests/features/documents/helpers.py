"""Documents of every supported format, generated in code, so tests cover the cases the readers
must handle rather than a few sample files."""

from __future__ import annotations

import io
from collections.abc import Sequence
from datetime import date

from docx import Document
from openpyxl import Workbook
from pptx import Presentation
from pptx.util import Inches


def make_pdf(pages: Sequence[str]) -> bytes:
    """A minimal valid PDF with one line of text per page ("" = a page without text)."""
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    page_ids = []
    for i, text in enumerate(pages):
        content_id, page_id = 4 + 2 * i, 5 + 2 * i
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode()
        objects[content_id] = b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream)
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 3 0 R >> >> >>"
        ).encode()
        page_ids.append(page_id)
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[2] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()
    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for object_id in sorted(objects):
        offsets[object_id] = len(out)
        out += b"%d 0 obj\n%s\nendobj\n" % (object_id, objects[object_id])
    xref_at, size = len(out), max(objects) + 1
    out += b"xref\n0 %d\n0000000000 65535 f \n" % size
    for object_id in range(1, size):
        out += b"%010d 00000 n \n" % offsets[object_id]
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (size, xref_at)
    return bytes(out)


def make_docx(blocks: Sequence[tuple[str, object]]) -> bytes:
    """`("h1", "Title")`, `("p", "text")` or `("table", [["Grade", "Days"], ["Junior", "22"]])`."""
    document = Document()
    for kind, value in blocks:
        if kind.startswith("h"):
            document.add_heading(str(value), int(kind[1]))
        elif kind == "p":
            document.add_paragraph(str(value))
        elif kind == "table":
            rows = value
            assert isinstance(rows, list)
            table = document.add_table(rows=len(rows), cols=len(rows[0]))
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    table.cell(r, c).text = cell
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_xlsx(sheets: dict[str, list[list[object]]]) -> bytes:
    book = Workbook()
    book.remove(book.active)
    for title, rows in sheets.items():
        sheet = book.create_sheet(title)
        for row in rows:
            sheet.append(row)
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def make_pptx(slides: Sequence[tuple[str, str, str]]) -> bytes:
    """(title, body, speaker notes) per slide."""
    deck = Presentation()
    for title, body, notes in slides:
        slide = deck.slides.add_slide(deck.slide_layouts[1])  # title and content
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
        if notes:
            slide.notes_slide.notes_text_frame.text = notes
    extra = deck.slides.add_slide(deck.slide_layouts[6])  # blank: a text box only
    extra.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1)).text_frame.text = "Thank you"
    buffer = io.BytesIO()
    deck.save(buffer)
    return buffer.getvalue()


HANDBOOK_ROWS: list[list[object]] = [
    ["Leave allowance 2026"],
    ["Grade", "Days", "Since"],
    ["Junior", 22.0, date(2024, 1, 1)],
    ["Senior", 26, date(2025, 4, 1)],
]
