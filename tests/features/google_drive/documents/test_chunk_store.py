"""The chunk index in OpenSearch: its definition, startup check and queries (fake client)."""

from __future__ import annotations

import pytest

from ai_core.features.google_drive.documents.chunk_store import ChunkStore, IndexMismatchError
from ai_core.features.google_drive.documents.constants import CANDIDATES, INDEX_NAME, SEARCH_PIPELINE
from ai_core.features.google_drive.documents.models import Chunk
from tests.fakes import FakeOpenSearchClient, fake_opensearch, make_ctx

CTX = make_ctx(site_id="site-a")


async def test_startup_creates_the_index_routed_by_site_and_the_hybrid_pipeline() -> None:
    client = FakeOpenSearchClient()

    await ChunkStore(fake_opensearch(client)).ensure_ready("text-embedding-3-small", 1536)

    [(index, body)] = client.indices.created
    mappings = body["mappings"]
    assert index == INDEX_NAME and mappings["_routing"] == {"required": True}
    assert mappings["_meta"] == {
        "schema_version": 1,
        "embedding_model": "text-embedding-3-small",
        "dimensions": 1536,
        "knn_mode": "on_disk",
        "compression_level": "32x",
    }
    embedding = mappings["properties"]["embedding"]
    assert embedding["dimension"] == 1536 and embedding["mode"] == "on_disk"
    assert embedding["compression_level"] == "32x"  # large files must not fill the cluster's memory
    assert body["settings"]["index"]["number_of_replicas"] == 0  # from the settings
    [(pipeline, definition)] = client.search_pipeline.put_calls
    processor = definition["phase_results_processors"][0]["normalization-processor"]
    assert pipeline == SEARCH_PIPELINE and processor["normalization"] == {"technique": "z_score"}
    assert processor["combination"]["parameters"] == {"weights": [0.5, 0.5]}
    # an expunge rewrites every segment holding a deleted chunk, not only those past 10% deleted
    assert client.indices.settings == [(INDEX_NAME, {"index.merge.policy.expunge_deletes_allowed": 0})]


async def test_expunging_purges_the_deleted_chunks_of_the_whole_index() -> None:
    client = FakeOpenSearchClient()

    await ChunkStore(fake_opensearch(client)).expunge_deleted()

    [(index, params)] = client.indices.merges
    assert index == INDEX_NAME and params["only_expunge_deletes"] is True
    assert params["request_timeout"] >= 300  # a merge takes long; past it, it goes on in the cluster


async def test_startup_refuses_an_index_built_for_another_embedding_model() -> None:
    client = FakeOpenSearchClient()
    meta = {"schema_version": 1, "embedding_model": "text-embedding-3-large", "dimensions": 3072}
    client.indices.existing[INDEX_NAME] = {"mappings": {"_meta": meta}}

    with pytest.raises(IndexMismatchError, match="new INDEX_NAME"):
        await ChunkStore(fake_opensearch(client)).ensure_ready("text-embedding-3-small", 1536)


async def test_chunks_are_written_under_their_document_and_revision() -> None:
    client = FakeOpenSearchClient()
    chunk = Chunk(
        number=4, text="Leave is 24 days.", context="Handbook", pages=(2,), tokens=6, content_hash="h4"
    )

    await ChunkStore(fake_opensearch(client)).write(CTX, "gdrive:abc", "md5:1", [chunk], [[0.1, 0.2]])

    action, document = client.bulks[0]
    assert action["index"]["_id"] == "site-a:gdrive:abc:md5:1:4"
    assert document["document_id"] == "gdrive:abc" and document["revision"] == "md5:1"
    assert document["embedding"] == [0.1, 0.2] and document["content_hash"] == "h4"


async def test_search_is_hybrid_within_one_revision_of_one_document() -> None:
    hit = {
        "_id": "site-a:gdrive:abc:md5:1:4",
        "_score": 0.9,
        "_source": {"number": 4, "text": "Leave is 24 days.", "context": "Handbook", "pages": [2]},
    }
    client = FakeOpenSearchClient([hit])

    passages = await ChunkStore(fake_opensearch(client)).search(
        CTX, "gdrive:abc", "md5:1", text="leave days", vector=[0.1, 0.2], top_k=3
    )

    [sent] = client.searches
    keyword, vector = sent["body"]["query"]["hybrid"]["queries"]
    scope = [
        {"term": {"site_id": "site-a"}},
        {"term": {"document_id": "gdrive:abc"}},
        {"term": {"revision": "md5:1"}},
    ]
    assert keyword["bool"]["filter"] == scope and keyword["bool"]["must"] == [
        {"match": {"keywords": "leave days"}}
    ]
    assert vector["knn"]["embedding"]["k"] == CANDIDATES
    assert sent["params"]["search_pipeline"] == SEARCH_PIPELINE
    assert passages[0].text == "Leave is 24 days." and passages[0].pages == (2,) and passages[0].score == 0.9


async def test_stored_vectors_are_read_for_the_chunks_asked_for() -> None:
    hit = {"_id": "site-a:x", "_score": None, "_source": {"number": 4, "embedding": [0.5, 0.5]}}
    client = FakeOpenSearchClient([hit])

    vectors = await ChunkStore(fake_opensearch(client)).vectors(CTX, "gdrive:abc", "md5:1", [4, 9])

    assert vectors == {4: [0.5, 0.5]}
    body = client.searches[0]["body"]
    assert {"terms": {"number": [4, 9]}} in body["query"]["bool"]["filter"]
    assert body["_source"] == ["number", "embedding"] and body["size"] == 2


async def test_fingerprints_page_through_every_chunk_of_a_revision() -> None:
    hits = [
        {
            "_id": f"site-a:c{n}",
            "_score": None,
            "_source": {"number": n, "content_hash": f"h{n}"},
            "sort": [n],
        }
        for n in range(3)
    ]
    client = FakeOpenSearchClient(hits)

    fingerprints = await ChunkStore(fake_opensearch(client)).fingerprints(CTX, "gdrive:abc", "md5:1")

    assert fingerprints == {0: "h0", 1: "h1", 2: "h2"}
    body = client.searches[0]["body"]
    assert body["sort"] == [{"number": "asc"}] and "search_after" not in body  # one short page: done


async def test_search_rescores_compressed_vectors_at_full_precision() -> None:
    client = FakeOpenSearchClient()
    await ChunkStore(fake_opensearch(client)).search(CTX, "d", "r", text="q", vector=[0.1], top_k=3)
    knn = client.searches[0]["body"]["query"]["hybrid"]["queries"][1]["knn"]["embedding"]
    assert knn["rescore"] == {"oversample_factor": 3.0}


async def test_old_revisions_are_deleted_and_the_current_one_kept() -> None:
    client = FakeOpenSearchClient()
    await ChunkStore(fake_opensearch(client)).delete_other_revisions(CTX, "gdrive:abc", "md5:2")
    query = client.deletes[0]["body"]["query"]["bool"]
    assert query["must_not"] == [{"term": {"revision": "md5:2"}}]
    assert {"term": {"document_id": "gdrive:abc"}} in query["filter"]
