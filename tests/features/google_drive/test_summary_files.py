"""Drive summaries from the file itself (Claude's Files API): which files go whole, which as their
extracted text, falling back to the text when the model refuses the file, and the upload and the
download deleted once the summary is written."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from ai_core.errors import LLMError, UpstreamUnavailableError
from ai_core.features.google_drive import summary as summary_module
from ai_core.features.google_drive.constants import FILE_MEDIA_TYPES, GOOGLE_DOC, GOOGLE_SHEET
from ai_core.features.google_drive.prompts import FILE_SUMMARY_SYSTEM, SUMMARY_SYSTEM
from ai_core.llm.gateway import ATTACHABLE_MEDIA_TYPES
from tests.features.google_drive.documents.helpers import make_docx, make_pdf
from tests.features.google_drive.helpers import FILE_ID, Setup

SUMMARY = "- The minutes record three decisions."
PAGES = [f"Page {n}: the board approved budget line {n} for the coming quarter." for n in range(1, 4)]
NOTES = ("# Minutes\n" + " ".join(f"Decision {n} was approved by the board." for n in range(40))).encode()


def _downloads_into(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Drive's temporary download folders go into `folder` (checked empty afterwards)."""
    real = tempfile.TemporaryDirectory
    monkeypatch.setattr(tempfile, "TemporaryDirectory", lambda **kwargs: real(dir=folder, **kwargs))


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Setup:
    _downloads_into(tmp_path, monkeypatch)
    return Setup(model="claude-haiku-5-5", provider="anthropic", supports_files=True, summary=SUMMARY)


async def test_a_pdf_is_summarised_from_the_file_itself_and_the_upload_deleted(
    setup: Setup, tmp_path: Path
) -> None:
    setup.google.put(FILE_ID, "Board minutes.pdf", "application/pdf", make_pdf(PAGES), md5="aaa")

    result = await setup.summary()

    assert result.summary == SUMMARY
    assert setup.provider.uploads == 1 and setup.attached == ["application/pdf"]
    assert setup.systems == [FILE_SUMMARY_SYSTEM]
    assert setup.provider.files == {} and setup.provider.deleted == ["file_1"]  # gone from Claude
    assert list(tmp_path.iterdir()) == []  # and the download from disk
    record = setup.repository.records[("1", FILE_ID)]
    assert record.summary == SUMMARY and record.num_pages == 3
    assert {r["operation"] for r in setup.billing.records} == {"document_embedding", "drive_summary"}


async def test_text_files_go_whole_as_plain_text(setup: Setup) -> None:
    setup.google.put(FILE_ID, "Minutes.md", "text/markdown", NOTES, md5="aaa")

    await setup.summary()

    assert setup.attached == ["text/plain"] and setup.provider.files == {}


async def test_other_formats_are_summarised_from_their_extracted_text(setup: Setup) -> None:
    docx = make_docx([("h1", "Minutes"), ("p", " ".join(f"Decision {n} was approved." for n in range(40)))])
    setup.google.put(FILE_ID, "Minutes", GOOGLE_DOC, docx, version=3)

    await setup.summary()

    assert setup.provider.uploads == 0 and setup.systems == [SUMMARY_SYSTEM]


async def test_a_partial_export_is_summarised_from_its_text(setup: Setup) -> None:
    rows = "\n".join(f"row {n},approved,{n * 10}" for n in range(60))
    setup.google.put(FILE_ID, "Budget", GOOGLE_SHEET, f"item,status,amount\n{rows}\n".encode(), version=1)
    setup.google.partial_exports.add(FILE_ID)  # arrives as the first sheet's CSV only

    await setup.summary()

    assert setup.provider.uploads == 0 and setup.systems == [SUMMARY_SYSTEM]


@pytest.mark.parametrize(
    ("limit", "value"),
    [("FILE_MAX_PAGES", 2), ("FILE_HEADROOM_TOKENS", 1_000_000)],
)
async def test_a_file_too_large_for_one_call_is_summarised_from_its_text(
    setup: Setup, monkeypatch: pytest.MonkeyPatch, limit: str, value: int
) -> None:
    monkeypatch.setattr(summary_module, limit, value)
    setup.google.put(FILE_ID, "Board minutes.pdf", "application/pdf", make_pdf(PAGES), md5="aaa")

    await setup.summary()

    assert setup.provider.uploads == 0 and setup.systems == [SUMMARY_SYSTEM]


async def test_a_file_the_model_refuses_is_summarised_from_its_text(setup: Setup) -> None:
    setup.provider.fail_generate_with = LLMError()  # e.g. Claude rejects the PDF
    setup.google.put(FILE_ID, "Board minutes.pdf", "application/pdf", make_pdf(PAGES), md5="aaa")

    result = await setup.summary()

    assert result.summary == SUMMARY
    assert setup.systems == [FILE_SUMMARY_SYSTEM, SUMMARY_SYSTEM]
    assert setup.provider.files == {} and setup.provider.deleted == ["file_1"]


async def test_a_file_claude_refuses_to_take_is_summarised_from_its_text(setup: Setup) -> None:
    setup.provider.fail_upload_with = LLMError()  # e.g. 413: too large for Anthropic
    setup.google.put(FILE_ID, "Board minutes.pdf", "application/pdf", make_pdf(PAGES), md5="aaa")

    result = await setup.summary()

    assert result.summary == SUMMARY and setup.systems == [SUMMARY_SYSTEM]


async def test_a_busy_model_fails_the_request_deletes_the_upload_and_the_next_one_sends_it_again(
    setup: Setup, tmp_path: Path
) -> None:
    setup.provider.fail_generate_with = UpstreamUnavailableError()
    setup.google.put(FILE_ID, "Board minutes.pdf", "application/pdf", make_pdf(PAGES), md5="aaa")

    with pytest.raises(UpstreamUnavailableError):
        await setup.summary()
    assert setup.provider.files == {} and list(tmp_path.iterdir()) == []
    assert setup.repository.records[("1", FILE_ID)].summary is None  # indexed, not summarised

    setup.provider.fail_generate_with = None
    result = await setup.summary()

    assert result.summary == SUMMARY
    assert setup.google.downloads == 2  # downloaded again: the summary reads the file
    assert setup.attached == ["application/pdf", "application/pdf"] and setup.provider.files == {}


async def test_openai_summaries_never_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _downloads_into(tmp_path, monkeypatch)
    setup = Setup(summary=SUMMARY)  # gpt-6-luna: OpenAI takes no files here
    setup.google.put(FILE_ID, "Board minutes.pdf", "application/pdf", make_pdf(PAGES), md5="aaa")

    await setup.summary()

    assert setup.provider.uploads == 0 and setup.systems == [SUMMARY_SYSTEM]
    assert setup.google.downloads == 1


async def test_an_indexed_file_that_cannot_be_sent_is_not_downloaded_again(setup: Setup) -> None:
    rows = "\n".join(f"row {n},approved,{n * 10}" for n in range(60))
    setup.google.put(FILE_ID, "Budget", GOOGLE_SHEET, f"item,status,amount\n{rows}\n".encode(), version=1)
    setup.google.partial_exports.add(FILE_ID)  # read partly: summarised from its text
    setup.provider.fail_generate_with = None
    failing = UpstreamUnavailableError()

    async def busy(*args: object, **kwargs: object) -> None:
        raise failing

    original = setup.service._summarize
    setup.service._summarize = busy  # type: ignore[method-assign]
    with pytest.raises(UpstreamUnavailableError):
        await setup.summary()  # indexed, summary failed
    setup.service._summarize = original  # type: ignore[method-assign]

    await setup.summary()

    assert setup.google.downloads == 1 and setup.provider.uploads == 0  # its text, from the index


def test_drive_sends_only_what_the_gateway_can_attach() -> None:
    assert set(FILE_MEDIA_TYPES.values()) <= ATTACHABLE_MEDIA_TYPES
