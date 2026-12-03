"""Chunking: sizes, contexts, tables under their header, and hashes that change only with text."""

from __future__ import annotations

from ai_core.features.google_drive.documents.chunking import chunk_document, text_hash
from ai_core.features.google_drive.documents.constants import CHUNK_TOKENS, WHOLE_DOCUMENT_TOKENS
from ai_core.features.google_drive.documents.models import CONTEXT_SEPARATOR as SEP
from ai_core.features.google_drive.documents.models import ParsedDocument, Section, SectionKind
from ai_core.features.google_drive.documents.tokens import count_tokens


def _sentences(topic: str, count: int) -> str:
    return " ".join(f"{topic} rule {n} applies to every team in the company." for n in range(count))


def _doc(*sections: Section, title: str = "Handbook") -> ParsedDocument:
    return ParsedDocument(title, tuple(sections))


LEAVE = Section(SectionKind.TEXT, _sentences("Leave", 120), ("Leave",))
TRAVEL = Section(SectionKind.TEXT, _sentences("Travel", 120), ("Expenses", "Travel"))
LARGE = _doc(LEAVE, TRAVEL)


def test_a_small_document_is_one_chunk_with_its_headings_in_the_text() -> None:
    document = _doc(
        Section(SectionKind.TEXT, "Everyone gets 24 days.", ("Leave",)),
        Section(SectionKind.TABLE, "Junior | 22", ("Leave",), header="Grade | Days"),
    )

    [chunk] = chunk_document(document)

    assert chunk.context == "Handbook"
    assert chunk.text == "Leave\nEveryone gets 24 days.\n\nLeave\nGrade | Days\nJunior | 22"


def test_a_large_document_is_chunked_by_section_within_the_size() -> None:
    assert count_tokens(LEAVE.text) + count_tokens(TRAVEL.text) > WHOLE_DOCUMENT_TOKENS

    chunks = chunk_document(LARGE)

    assert [c.number for c in chunks] == list(range(len(chunks)))
    assert {c.context for c in chunks} == {f"Handbook{SEP}Leave", f"Handbook{SEP}Expenses{SEP}Travel"}
    assert all(c.tokens <= CHUNK_TOKENS for c in chunks)
    assert not any("Leave" in c.text and "Travel" in c.text for c in chunks)  # never across headings


def test_tables_repeat_their_header_and_keep_every_row() -> None:
    rows = [f"Employee {n} | Team {n % 7} | {1000 + n}" for n in range(300)]
    table = Section(SectionKind.TABLE, "\n".join(rows), ("Sheet: Staff",), header="Name | Team | Code")

    chunks = chunk_document(_doc(table, LEAVE))
    table_chunks = [c for c in chunks if c.context.endswith("Sheet: Staff")]

    assert len(table_chunks) > 1
    assert all(c.text.startswith("Name | Team | Code\n") for c in table_chunks)
    assert [row for c in table_chunks for row in c.text.split("\n")[1:]] == rows


def test_short_pages_are_packed_together_and_keep_their_page_numbers() -> None:
    pages = [Section(SectionKind.TEXT, f"Page {n} says hello.", pages=(n,)) for n in range(1, 4)]
    document = _doc(*pages, LEAVE, title="Report")

    first = chunk_document(document)[0]

    assert first.text == "Page 1 says hello.\n\nPage 2 says hello.\n\nPage 3 says hello."
    assert first.pages == (1, 2, 3) and first.context == "Report"


def test_editing_one_section_changes_only_its_chunks() -> None:
    before = chunk_document(LARGE)
    edited = Section(SectionKind.TEXT, TRAVEL.text.replace("rule 3 ", "rule three "), TRAVEL.headings)
    after = chunk_document(_doc(LEAVE, edited))

    unchanged = {c.content_hash for c in before} & {c.content_hash for c in after}
    leave_chunks = [c for c in before if c.context.endswith("Leave")]
    assert {c.content_hash for c in leave_chunks} <= unchanged  # the untouched section keeps its hashes
    assert len(unchanged) < len(after)  # the edited part does not


def test_text_hash_follows_the_text_not_the_title() -> None:
    renamed = chunk_document(_doc(LEAVE, TRAVEL, title="Handbook (final)"))
    original = chunk_document(LARGE)
    assert text_hash(renamed) == text_hash(original)
    assert renamed[0].content_hash != original[0].content_hash  # the context, hence the vector, differs
