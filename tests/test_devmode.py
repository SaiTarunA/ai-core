"""No-db mode (local testing): refused outside local, and the whole Drive flow runs on in-memory
stores: real credentials (the local dev token), real Google client (Drive API mocked), real reading
in a child process, real chunking, fake model."""

from __future__ import annotations

import hashlib
import json

import httpx
import pytest
from pydantic import ValidationError

from ai_core import devmode
from ai_core.config import ApiSettings, GoogleSettings
from ai_core.errors import ConnectionRequiredError
from ai_core.features.documents.models import Chunk
from ai_core.features.drive.credentials import AccessTokenCache
from ai_core.features.drive.jobs import FileJobs
from tests.conftest import NODE_KEY, public_pem
from tests.fakes import FakeLLMProvider, make_ctx, make_gateway
from tests.features.drive.fakes import FERNET_KEY

CTX = make_ctx(site_id="1")
OTHER_SITE = make_ctx(site_id="2")
FILE_ID = "1aBcD_efGhIjKlMn"
TEXT = (  # over 30 words: shorter texts are their own summary
    b"# Leave\n\nEmployees get 24 days of paid leave each year, plus public holidays, and may carry "
    b"up to five unused days into the next year with their manager's approval.\n\n"
    b"# Travel\n\nBook flights through the travel desk at least two weeks ahead.\n"
)
TOKEN = "ya29.dev-token"


def test_no_db_is_refused_outside_local(monkeypatch) -> None:
    monkeypatch.delenv("AI_CORE_USER_TOKEN_KEYS")
    valid = {
        "user_token_keys": {"k1": {"issuer": "streams-node", "public_key": public_pem(NODE_KEY)}},
        "opensearch": {"hosts": ["https://search-1:9200"]},
        "google": {"client_id": "id", "client_secret": "s", "token_encryption_keys": ["k"]},
    }
    ApiSettings(environment="production", **valid)
    with pytest.raises(ValidationError):
        ApiSettings(environment="production", dev_no_db=True, **valid)
    ApiSettings(environment="local", dev_no_db=True, **valid)


def _drive_api(request: httpx.Request) -> httpx.Response:
    """Google Drive for one Markdown file, readable with TOKEN only."""
    if request.headers.get("authorization") != f"Bearer {TOKEN}":
        return httpx.Response(401, json={"error": {"code": 401}})
    if request.url.path != f"/drive/v3/files/{FILE_ID}":
        return httpx.Response(404, json={"error": {"code": 404}})
    if request.url.params.get("alt") == "media":
        return httpx.Response(200, content=TEXT)
    md5 = hashlib.md5(TEXT).hexdigest()
    body = {"id": FILE_ID, "name": "Handbook.md", "mimeType": "text/markdown", "md5Checksum": md5}
    return httpx.Response(200, json={**body, "version": "3", "size": str(len(TEXT))})


@pytest.fixture
def fresh_stores(monkeypatch) -> None:
    monkeypatch.setattr(devmode, "DRIVE_RECORDS", devmode.MemoryDriveRepository())
    monkeypatch.setattr(devmode, "CHUNKS", devmode.MemoryChunkStore())


def _google(**dev: str) -> GoogleSettings:
    return GoogleSettings(
        client_id="client", client_secret="secret", token_encryption_keys=[FERNET_KEY.decode()], **dev
    )


async def test_the_whole_drive_flow_runs_without_databases(fresh_stores: None) -> None:
    llm, provider, billing = make_gateway(
        "drive_summary",
        provider=FakeLLMProvider(text="- 24 days of leave; book travel early."),
        embedding_operations=["document_embedding"],
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_drive_api)) as http:
        service = devmode.drive_service(
            http, llm, _google(dev_access_token=TOKEN), AccessTokenCache(), FileJobs()
        )
        summary = await service.summary(CTX, chat_id=42, file_id=FILE_ID)
        found = await service.search(CTX, chat_id=42, file_id=FILE_ID, query="flights travel desk")

    assert summary.summary == "- 24 days of leave; book travel early."
    assert "travel desk" in found.passages[0].text
    record = devmode.DRIVE_RECORDS.records[("1", FILE_ID)]
    assert record.revision == f"md5:{hashlib.md5(TEXT).hexdigest()}" and record.summary
    assert {key[0] for key in devmode.CHUNKS.rows} == {"1"}  # stored under the caller's site only
    assert await devmode.CHUNKS.chunks(OTHER_SITE, f"gdrive:{FILE_ID}", record.revision) == []
    assert {r["operation"] for r in billing.records} == {"document_embedding", "drive_summary"}


async def test_without_a_dev_google_token_drive_is_not_connected(fresh_stores: None) -> None:
    llm, _, _ = make_gateway("drive_summary", embedding_operations=["document_embedding"])
    async with httpx.AsyncClient(transport=httpx.MockTransport(_drive_api)) as http:
        service = devmode.drive_service(http, llm, _google(), AccessTokenCache(), FileJobs())
        with pytest.raises(ConnectionRequiredError):
            await service.summary(CTX, chat_id=42, file_id=FILE_ID)


async def test_hybrid_search_ranks_keyword_and_meaning_matches_first() -> None:
    store = devmode.MemoryChunkStore()
    chunks = [
        Chunk(0, "Paid leave is 24 days.", "Handbook › Leave", content_hash="a"),
        Chunk(1, "Flights go through the travel desk.", "Handbook › Travel", content_hash="b"),
        Chunk(2, "The office opens at nine.", "Handbook › Office", content_hash="c"),
    ]
    vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    await store.write(CTX, "doc", "r1", chunks, vectors)

    found = await store.search(CTX, "doc", "r1", text="travel desk", vector=[0.1, 0.9, 0.0], top_k=2)

    assert [p.number for p in found] == [1, 0]
    assert await store.search(OTHER_SITE, "doc", "r1", text="travel", vector=[0, 1, 0], top_k=2) == []


async def test_billing_rows_are_logged_not_written(caplog) -> None:
    caplog.set_level("INFO", logger="ai_core.devmode")
    extra = json.dumps({"input_tokens": 10, "output_tokens": 2, "complete": True})
    await devmode.LoggedBillingRepository().insert(
        CTX, {"operation": "drive_summary", "bill_amount": "0.000010", "extra_data": extra}
    )
    assert any(r.getMessage() == "billing record (dev: not saved)" for r in caplog.records)
