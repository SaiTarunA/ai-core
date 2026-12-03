"""Files sent to a model (LLMGateway.attach_file): uploaded under a neutral name with an expiry,
deleted as soon as the block ends (also on failure and cancellation), refused where the provider
takes no files."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from ai_core.errors import LLMError
from ai_core.llm.gateway import FILE_EXPIRY_SECONDS, LLMGateway, Operation
from ai_core.llm.types import Message
from tests.fakes import FakeLLMProvider, make_ctx, make_gateway

OPERATION = Operation("file_test")
CTX = make_ctx()


def _claude(**provider_options: bool) -> tuple[LLMGateway, FakeLLMProvider]:
    provider = FakeLLMProvider(name="anthropic", supports_files=True)
    provider.fail_delete = provider_options.get("fail_delete", False)
    gateway, _, _ = make_gateway(OPERATION.name, provider=provider, model="claude-haiku-5-5")
    return gateway, provider


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    path = tmp_path / "Board minutes March.pdf"
    path.write_bytes(b"%PDF-1.4 minutes")
    return path


async def test_a_file_is_uploaded_for_the_call_and_deleted_after(pdf: Path) -> None:
    gateway, provider = _claude()

    async with gateway.attach_file(OPERATION, pdf, media_type="application/pdf") as file:
        [upload] = provider.files.values()
        await gateway.generate(CTX, OPERATION, [Message.user("Summarise it.", files=(file,))])

    # Never the user's file name; expires at the provider even if the delete had failed.
    assert upload == {
        "filename": "document.pdf",
        "media_type": "application/pdf",
        "data": b"%PDF-1.4 minutes",
        "expires_in_seconds": FILE_EXPIRY_SECONDS,
    }
    assert FILE_EXPIRY_SECONDS == 3600
    assert provider.requests[0].messages[0].files == (file,)
    assert provider.files == {} and provider.deleted == [file.file_id]


async def test_the_file_is_deleted_when_the_call_fails(pdf: Path) -> None:
    gateway, provider = _claude()
    provider.fail_generate_with = LLMError()

    with pytest.raises(LLMError):
        async with gateway.attach_file(OPERATION, pdf, media_type="application/pdf") as file:
            await gateway.generate(CTX, OPERATION, [Message.user("Summarise it.", files=(file,))])

    assert provider.files == {} and provider.deleted == ["file_1"]


async def test_the_file_is_deleted_when_the_request_is_cancelled(pdf: Path) -> None:
    gateway, provider = _claude()
    inside = asyncio.Event()

    async def work() -> None:
        async with gateway.attach_file(OPERATION, pdf, media_type="application/pdf"):
            inside.set()
            await asyncio.sleep(60)

    task = asyncio.create_task(work())
    await inside.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert provider.files == {} and provider.deleted == ["file_1"]


async def test_a_failed_delete_is_logged_and_does_not_fail_the_call(
    pdf: Path, caplog: pytest.LogCaptureFixture
) -> None:
    gateway, provider = _claude(fail_delete=True)

    with caplog.at_level(logging.WARNING, logger="ai_core.llm"):
        async with gateway.attach_file(OPERATION, pdf, media_type="text/plain"):
            pass

    [record] = [r for r in caplog.records if "not deleted" in r.getMessage()]
    assert record.fields["file_id"] == "file_1"  # type: ignore[attr-defined]  # to delete by hand
    assert "Board minutes" not in caplog.text  # never the file's name or content
    assert provider.files["file_1"]["filename"] == "document.txt"


async def test_providers_without_files_are_refused(pdf: Path) -> None:
    gateway, provider, _ = make_gateway(OPERATION.name, model="gpt-6-luna")  # OpenAI: no file support here

    assert gateway.accepts_files(OPERATION) is False
    with pytest.raises(LLMError):
        async with gateway.attach_file(OPERATION, pdf, media_type="application/pdf"):
            pass
    assert provider.uploads == 0


async def test_only_pdf_and_plain_text_can_be_attached(pdf: Path) -> None:
    gateway, provider = _claude()

    assert gateway.accepts_files(OPERATION) is True
    assert gateway.max_input_tokens(OPERATION) == 1_000_000
    with pytest.raises(ValueError):
        async with gateway.attach_file(OPERATION, pdf, media_type="application/zip"):
            pass
    assert provider.uploads == 0
