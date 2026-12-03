"""Extracting the text of every supported format into sections, refusing what cannot be read, and the child
process that reads untrusted files."""

from __future__ import annotations

import codecs
import io
import zipfile
from pathlib import Path

import pytest

from ai_core.errors import FileTooLargeError, UnreadableDocumentError, UnsupportedFileTypeError
from ai_core.features.google_drive.documents import text_extraction
from ai_core.features.google_drive.documents.models import Section, SectionKind
from ai_core.features.google_drive.documents.text_extraction import (
    TextBudget,
    extract_and_chunk,
    extract_and_chunk_in_child,
    extract_text,
)
from tests.features.google_drive.documents.helpers import (
    HANDBOOK_ROWS,
    make_docx,
    make_pdf,
    make_pptx,
    make_xlsx,
)


def test_pdf_reads_each_page_as_a_section() -> None:
    document = extract_text(
        "Report Q3.pdf", make_pdf(["Revenue grew 12 percent this quarter.", "", "Costs fell."])
    )

    assert document.title == "Report Q3" and document.num_pages == 3
    assert [(s.text, s.pages) for s in document.sections] == [
        ("Revenue grew 12 percent this quarter.", (1,)),
        ("Costs fell.", (3,)),  # the empty page has no section
    ]


def test_pdf_without_any_text_is_a_scan_and_refused() -> None:
    with pytest.raises(UnreadableDocumentError, match="scan"):
        extract_text("scan.pdf", make_pdf(["", ""]))


def test_only_the_first_text_is_read_and_the_document_is_marked_truncated() -> None:
    pages = [f"Page {n} " + "word " * 50 for n in range(1, 101)]

    document = extract_text("long.pdf", make_pdf(pages), budget=TextBudget(1000))

    assert document.truncated and document.num_pages == 100
    assert sum(len(s.text.encode()) for s in document.sections) <= 1000
    assert document.sections[0].pages == (1,)


def test_a_document_within_the_budget_is_not_truncated() -> None:
    assert not extract_text("short.pdf", make_pdf(["Revenue grew 12 percent this quarter."])).truncated


def test_broken_pdf_is_unreadable() -> None:
    with pytest.raises(UnreadableDocumentError):
        extract_text("broken.pdf", b"%PDF-1.4 not really")


def test_word_keeps_headings_paragraphs_and_tables_in_order() -> None:
    data = make_docx(
        [
            ("h1", "Leave"),
            ("p", "Everyone gets annual leave."),
            ("h2", "Allowance"),
            ("table", [["Grade", "Days"], ["Junior", "22"], ["Senior", "26"]]),
            ("p", "Ask HR for exceptions."),
            ("h1", "Sick pay"),
            ("p", "Sick pay starts on day one."),
        ]
    )

    sections = extract_text("handbook.docx", data).sections

    assert sections == (
        Section(SectionKind.TEXT, "Everyone gets annual leave.", ("Leave",)),
        Section(SectionKind.TABLE, "Junior | 22\nSenior | 26", ("Leave", "Allowance"), header="Grade | Days"),
        Section(SectionKind.TEXT, "Ask HR for exceptions.", ("Leave", "Allowance")),
        Section(SectionKind.TEXT, "Sick pay starts on day one.", ("Sick pay",)),
    )


def test_spreadsheet_rows_sit_under_their_header_with_title_rows_kept() -> None:
    data = make_xlsx({"2026": HANDBOOK_ROWS, "Notes": [["Approved by HR"]]})

    sections = extract_text("leave.xlsx", data).sections

    assert sections == (
        Section(SectionKind.TEXT, "Leave allowance 2026", ("Sheet: 2026",)),
        Section(
            SectionKind.TABLE,
            # whole floats and dates as people write them
            "Junior | 22 | 2024-01-01\nSenior | 26 | 2025-04-01",
            ("Sheet: 2026",),
            header="Grade | Days | Since",
        ),
        Section(SectionKind.TEXT, "Approved by HR", ("Sheet: Notes",)),
    )


def test_spreadsheet_reading_stops_at_the_text_budget() -> None:
    rows: list[list[object]] = [["n", "square"]] + [[n, n * n] for n in range(10_000)]

    document = extract_text("big.xlsx", make_xlsx({"Data": rows}), budget=TextBudget(2000))

    [table] = document.sections
    assert document.truncated and table.header == "n | square"
    assert 0 < table.text.count("\n") < 1000 and table.text.startswith("0 | 0\n1 | 1")


def test_slides_are_sections_with_title_and_notes() -> None:
    data = make_pptx(
        [("Pricing", "Pro plan costs 20 dollars", "Mention the discount"), ("Roadmap", "Q1: search", "")]
    )

    sections = extract_text("deck.pptx", data).sections

    assert [(s.kind, s.headings, s.pages) for s in sections] == [
        (SectionKind.SLIDE, ("Slide 1: Pricing",), (1,)),
        (SectionKind.SLIDE, ("Slide 2: Roadmap",), (2,)),
        (SectionKind.SLIDE, ("Slide 3",), (3,)),
    ]
    assert sections[0].text == "Pricing\nPro plan costs 20 dollars\nNotes: Mention the discount"
    assert sections[2].text == "Thank you"


def test_csv_dialect_is_detected() -> None:
    [table] = extract_text("people.csv", b"name;team\nAsha;Search\nRavi;Infra\n").sections
    assert table.header == "name | team" and table.text == "Asha | Search\nRavi | Infra"


def test_markdown_sections_follow_headings_outside_code_blocks() -> None:
    text = b"# Setup\nInstall it.\n```\n# not a heading\n```\n## Linux\nUse apt.\n# Usage\nRun it.\n"

    sections = extract_text("README.md", text).sections

    assert [(s.headings, s.text) for s in sections] == [
        (("Setup",), "Install it.\n```\n# not a heading\n```"),
        (("Setup", "Linux"), "Use apt."),
        (("Usage",), "Run it."),
    ]


def test_html_keeps_visible_text_under_headings_without_scripts_or_menus() -> None:
    html = (
        b"<html><head><title>x</title><script>var secret=1</script></head><body>"
        b"<nav>Home | About</nav><h1>Prices</h1><p>Plans per seat.</p>"
        b"<table><tr><th>Plan</th><th>Cost</th></tr><tr><td>Pro</td><td>20</td></tr></table>"
        b"<h2>Discounts</h2><p>Ask sales.</p><footer>(c) 2026</footer></body></html>"
    )

    sections = extract_text("prices.html", html).sections

    assert [(s.headings, s.text) for s in sections] == [
        (("Prices",), "Plans per seat.\n\nPlan | Cost\nPro | 20"),
        (("Prices", "Discounts"), "Ask sales."),
    ]


@pytest.mark.parametrize(
    "data",
    [
        codecs.BOM_UTF16_LE + "Café über".encode("utf-16-le"),
        "Café über".encode("cp1252"),
        codecs.BOM_UTF8 + "Café über".encode(),
    ],
    ids=["utf-16", "windows-1252", "utf-8-bom"],
)
def test_text_encodings(data: bytes) -> None:
    assert extract_text("note.txt", data).sections[0].text == "Café über"


@pytest.mark.parametrize("filename", ["photo.png", "archive.zip", "noextension"])
def test_unsupported_types_are_refused(filename: str) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        extract_text(filename, b"data")


def test_empty_and_textless_files_are_unreadable() -> None:
    with pytest.raises(UnreadableDocumentError):
        extract_text("empty.txt", b"")
    with pytest.raises(UnreadableDocumentError):
        extract_text("blank.md", b"\n\n   \n")


def test_zip_bombs_are_refused() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"0" * 5_000_000)  # compresses ~1000x
    with pytest.raises(UnreadableDocumentError, match="malformed"):
        extract_text("bomb.docx", buffer.getvalue())


# --- the child process -----------------------------------------------------------------------


def _file(tmp_path: Path, name: str, data: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


async def test_child_process_reads_and_chunks_like_read(tmp_path: Path) -> None:
    data = make_docx([("h1", "Leave"), ("p", "Everyone gets annual leave.")])
    assert await extract_and_chunk_in_child("handbook.docx", _file(tmp_path, "f", data)) == extract_and_chunk(
        "handbook.docx", data
    )


async def test_child_process_reports_the_same_errors(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        await extract_and_chunk_in_child("photo.png", _file(tmp_path, "a", b"data"))
    with pytest.raises(UnreadableDocumentError):
        await extract_and_chunk_in_child("broken.docx", _file(tmp_path, "b", b"PK not a zip"))


async def test_child_process_is_killed_when_it_takes_too_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(text_extraction, "PARSE_TIMEOUT_SECONDS", 0.001)
    monkeypatch.setattr(text_extraction, "PARSE_SECONDS_PER_MB", 0)
    with pytest.raises(UnreadableDocumentError, match="too long"):
        await extract_and_chunk_in_child("note.txt", _file(tmp_path, "n", b"hello"))


def test_child_process_environment_holds_no_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_CORE_LLM__OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("AI_CORE_GOOGLE__CLIENT_SECRET", "secret")
    environment = text_extraction._child_environment()
    assert not any(
        "SECRET" in name or "API_KEY" in name or name.startswith("AI_CORE") for name in environment
    )


async def test_files_over_the_size_limit_never_reach_the_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(text_extraction, "MAX_FILE_BYTES", 10)
    with pytest.raises(FileTooLargeError):
        await extract_and_chunk_in_child("note.txt", _file(tmp_path, "n", b"x" * 11))
