import uuid
from unittest.mock import MagicMock, patch

import pytest

from app import create_app
from app.config import Config
from app.services.bm25_service import Bm25IndexService, tokenize_processed_text
from app.services.keyword_search_service import run_keyword_search
from app.utils.errors import AppError


def _make_bm25_record(
    chunk_id,
    doc_id,
    processed_text,
    page_start=1,
    page_end=1,
    chunk_index=0,
    category_id=None,
):
    return {
        "chunk_id": chunk_id,
        "document_id": doc_id,
        "chunk_index": chunk_index,
        "page_start": page_start,
        "page_end": page_end,
        "category_id": category_id,
        "processed_text": processed_text,
    }


@pytest.fixture
def bm25_dir(tmp_path):
    Bm25IndexService.clear_instances()
    yield str(tmp_path / "indexes")
    Bm25IndexService.clear_instances()


# -----------------------------------------------------------------------------
# 1. Tokenization & Index Build / Strict Use of processed_text
# -----------------------------------------------------------------------------
def test_tokenize_processed_text_handles_empty_and_spacing():
    assert tokenize_processed_text("") == []
    assert tokenize_processed_text(None) == []
    assert tokenize_processed_text("  tf-idf   cs.lg  bm25 ") == ["tf-idf", "cs.lg", "bm25"]


def test_bm25_uses_processed_text_not_content(bm25_dir):
    d1, d2, d3 = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
    c1, c2, c3 = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())

    svc = Bm25IndexService(index_dir=bm25_dir)
    # Include decoy `content` fields to guarantee BM25 ignores `content` completely
    rec1 = {
        **_make_bm25_record(c1, d1, "bm25 keyword retrieval scoring"),
        "content": "decoytokenonlyincontent",
    }
    rec2 = {
        **_make_bm25_record(c2, d2, "quantum qubit surface code error"),
        "content": "anotherdecoyword",
    }
    rec3 = {
        **_make_bm25_record(c3, d3, "database index storage btree query"),
        "content": "thirddecoyword",
    }

    stats = svc.build_from_records([rec1, rec2, rec3], persist=True)
    assert stats["indexed_chunks"] == 3
    assert stats["indexed_documents"] == 3
    assert stats["algorithm"] == "BM25Okapi"

    # Searching decoy word from `content` MUST return zero hits
    assert svc.search(["decoytokenonlyincontent"], top_k=5) == []

    # Searching terms from `processed_text` hits exact chunk UUID with positive BM25 score
    hits = svc.search(["bm25", "keyword"], top_k=5)
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == c1
    assert hits[0]["document_id"] == d1
    assert hits[0]["bm25_score"] > 0
    assert set(hits[0]["matched_terms"]) == {"bm25", "keyword"}


def test_bm25_ranking_prefers_higher_term_frequency(bm25_dir):
    d1 = str(uuid.uuid4())
    c_high, c_low, c_none = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())

    svc = Bm25IndexService(index_dir=bm25_dir)
    svc.build_from_records(
        [
            _make_bm25_record(c_low, d1, "neural model architecture survey paper"),
            _make_bm25_record(c_high, d1, "transformer transformer attention transformer model"),
            _make_bm25_record(c_none, d1, "database btree storage engine query"),
        ]
    )

    hits = svc.search(["transformer"], top_k=3)
    assert [h["chunk_id"] for h in hits] == [c_high]


def test_bm25_persistence_and_reload(bm25_dir):
    c1 = str(uuid.uuid4())
    d1 = str(uuid.uuid4())
    svc1 = Bm25IndexService(index_dir=bm25_dir)
    svc1.build_from_records(
        [_make_bm25_record(c1, d1, "federated privacy differential noise", page_start=8, page_end=9)],
        persist=True,
    )
    assert svc1.files_exist() is True

    svc2 = Bm25IndexService(index_dir=bm25_dir)
    assert svc2.load() is True
    assert svc2.chunk_count == 1
    hits = svc2.search(["federated"], top_k=1)
    assert hits[0]["chunk_id"] == c1
    assert hits[0]["page_start"] == 8
    assert hits[0]["page_end"] == 9


def test_bm25_duplicate_prevention_on_build_and_add(bm25_dir):
    d1 = str(uuid.uuid4())
    c1, c2 = str(uuid.uuid4()), str(uuid.uuid4())

    svc = Bm25IndexService(index_dir=bm25_dir)
    stats = svc.build_from_records(
        [
            _make_bm25_record(c1, d1, "alpha beta gamma"),
            _make_bm25_record(c1, d1, "delta epsilon zeta"),  # duplicate ID
        ]
    )
    assert stats["indexed_chunks"] == 1
    assert stats["duplicates_skipped"] == 1

    # Add c1 (replaced) + c2 (added) -> total 2, no duplicate
    add_res = svc.add_chunks(
        [
            _make_bm25_record(c1, d1, "robotics lidar odometry"),
            _make_bm25_record(c2, d1, "database sql index"),
        ]
    )
    assert add_res["total_chunks"] == 2
    assert add_res["replaced"] == 1
    assert add_res["added"] == 1
    assert svc.search(["alpha"], top_k=5) == []
    assert svc.search(["lidar"], top_k=5)[0]["chunk_id"] == c1


def test_bm25_document_and_category_filtering(bm25_dir):
    cat_a, cat_b = str(uuid.uuid4()), str(uuid.uuid4())
    d1, d2 = str(uuid.uuid4()), str(uuid.uuid4())
    c1, c2 = str(uuid.uuid4()), str(uuid.uuid4())

    svc = Bm25IndexService(index_dir=bm25_dir)
    svc.build_from_records(
        [
            _make_bm25_record(c1, d1, "neural network neural neural classification", category_id=cat_a),
            _make_bm25_record(c2, d2, "neural robotics trajectory planning", category_id=cat_b),
        ]
    )

    assert [h["chunk_id"] for h in svc.search(["neural"], top_k=5, document_id=d2)] == [c2]
    assert [h["chunk_id"] for h in svc.search(["neural"], top_k=5, category_id=cat_b)] == [c2]


def test_bm25_remove_document_and_empty_corpus_handling(bm25_dir):
    d1, d2 = str(uuid.uuid4()), str(uuid.uuid4())
    c1, c2 = str(uuid.uuid4()), str(uuid.uuid4())

    svc = Bm25IndexService(index_dir=bm25_dir)
    with pytest.raises(AppError) as e_uninit:
        svc.search(["test"], top_k=3)
    assert e_uninit.value.code == "BM25_INDEX_NOT_INITIALIZED"

    empty_stats = svc.build_from_records([], persist=True)
    assert empty_stats["indexed_chunks"] == 0
    with pytest.raises(AppError) as e_empty:
        svc.search(["test"], top_k=3)
    assert e_empty.value.code == "BM25_INDEX_EMPTY"

    svc.build_from_records(
        [
            _make_bm25_record(c1, d1, "alpha search document"),
            _make_bm25_record(c2, d2, "beta search document"),
        ]
    )
    rem = svc.remove_document(d1, persist=True)
    assert rem["removed"] == 1
    assert rem["total_chunks"] == 1
    assert [h["chunk_id"] for h in svc.search(["search"], top_k=5)] == [c2]


def test_bm25_stale_index_detection(bm25_dir):
    svc = Bm25IndexService(index_dir=bm25_dir)
    svc.build_from_records([_make_bm25_record(str(uuid.uuid4()), str(uuid.uuid4()), "quantum code")])
    assert svc.get_status(db_chunk_count=1)["stale"] is False
    assert svc.get_status(db_chunk_count=5)["stale"] is True


# -----------------------------------------------------------------------------
# 2. Keyword Search Service (NLTK Query Preprocessing + Readable Content + Deleted Docs)
# -----------------------------------------------------------------------------
def test_keyword_search_preprocesses_query_and_returns_readable_content(bm25_dir):
    d_live, d_deleted = str(uuid.uuid4()), str(uuid.uuid4())
    c_live, c_deleted = str(uuid.uuid4()), str(uuid.uuid4())

    bm25_svc = Bm25IndexService(index_dir=bm25_dir)
    bm25_svc.build_from_records(
        [
            _make_bm25_record(c_deleted, d_deleted, "transformer model attention"),
            _make_bm25_record(c_live, d_live, "transformer not require recurrent layer tf-idf", page_start=3, page_end=4),
        ]
    )

    supa_mock = MagicMock()
    # Only c_live exists in DB (d_deleted removed)
    supa_mock.get_chunks_with_documents_by_ids.return_value = {
        c_live: {
            "id": c_live,
            "document_id": d_live,
            "chunk_index": 1,
            "content": "Transformers do NOT require recurrent layers when paired with TF-IDF baselines.",
            "page_start": 3,
            "page_end": 4,
            "word_count": 12,
            "document": {
                "id": d_live,
                "filename": "transformers.pdf",
                "title": "Transformer Notes",
                "author": "Research Team",
                "predicted_category_id": None,
                "processing_status": "ready",
                "category": None,
            },
        }
    }

    # Natural-language query with plural/stopwords/punctuation — must be lemmatized & match!
    resp = run_keyword_search(
        query="What about the transformers NOT using TF-IDF?!",
        supabase_service=supa_mock,
        bm25_service=bm25_svc,
        top_k=5,
    )

    assert resp["mode"] == "keyword"
    assert "transformer" in resp["query_tokens"]
    assert "not" in resp["query_tokens"]
    assert "tf-idf" in resp["query_tokens"]
    assert "the" not in resp["query_tokens"]

    assert resp["result_count"] == 1
    assert resp["skipped_unavailable"] == 1
    hit = resp["results"][0]
    assert hit["chunk_id"] == c_live
    assert hit["document_title"] == "Transformer Notes"
    assert hit["page_start"] == 3
    assert hit["page_end"] == 4
    # Returned excerpt MUST be original readable `content`, NOT `processed_text`
    assert hit["content"] == "Transformers do NOT require recurrent layers when paired with TF-IDF baselines."


# -----------------------------------------------------------------------------
# 3. Flask API Endpoint Tests (Mocked Supabase)
# -----------------------------------------------------------------------------
def test_bm25_endpoints_full_flow_and_validation(bm25_dir):
    class Phase6TestConfig(Config):
        TESTING = True
        SUPABASE_URL = "https://example.supabase.co"
        SUPABASE_SERVICE_ROLE_KEY = "test-service-role-key"
        BM25_INDEX_DIR = bm25_dir
        FAISS_INDEX_DIR = bm25_dir

    app = create_app(Phase6TestConfig)
    client = app.test_client()

    doc_id = str(uuid.uuid4())
    chunk_id = str(uuid.uuid4())
    mock_supa = MagicMock()
    mock_supa.count_bm25_chunks.return_value = 1
    mock_supa.fetch_all_chunks_for_bm25.return_value = [
        _make_bm25_record(chunk_id, doc_id, "bm25 lexical scoring ranking precision", page_start=2, page_end=2)
    ]
    mock_supa.get_chunks_with_documents_by_ids.return_value = {
        chunk_id: {
            "id": chunk_id,
            "document_id": doc_id,
            "chunk_index": 0,
            "content": "BM25 lexical scoring ranks exact keyword matches effectively.",
            "page_start": 2,
            "page_end": 2,
            "word_count": 8,
            "document": {
                "id": doc_id,
                "filename": "bm25_notes.pdf",
                "title": "BM25 Notes",
                "author": "Lab",
                "predicted_category_id": None,
                "processing_status": "ready",
                "category": None,
            },
        }
    }

    with patch("app.routes.search_routes.SupabaseService", return_value=mock_supa):
        # Status before build
        st1 = client.get("/api/search/bm25-index-status")
        assert st1.status_code == 200
        assert st1.get_json()["data"]["initialized"] is False

        # Search before build -> 404
        s_uninit = client.post("/api/search/keyword", json={"query": "bm25"})
        assert s_uninit.status_code == 404
        assert s_uninit.get_json()["error"]["code"] == "BM25_INDEX_NOT_INITIALIZED"

        # Validation checks
        assert client.post("/api/search/keyword", json={"query": "   "}).status_code == 400
        assert client.post("/api/search/keyword", json={"query": "ok", "top_k": 0}).status_code == 400
        assert client.post("/api/search/keyword", json={"query": "ok", "top_k": 100}).status_code == 400

        # Rebuild BM25 index
        reb = client.post("/api/search/rebuild-bm25-index")
        assert reb.status_code == 200
        assert reb.get_json()["data"]["indexed_chunks"] == 1

        # Status after build
        st2 = client.get("/api/search/bm25-index-status")
        assert st2.status_code == 200
        assert st2.get_json()["data"]["initialized"] is True
        assert st2.get_json()["data"]["stale"] is False

        # Keyword search succeeds
        s_ok = client.post("/api/search/keyword", json={"query": "BM25 lexical scoring", "top_k": 5})
        assert s_ok.status_code == 200
        data = s_ok.get_json()["data"]
        assert data["mode"] == "keyword"
        assert data["result_count"] == 1
        assert data["results"][0]["chunk_id"] == chunk_id
        assert "BM25 lexical scoring ranks" in data["results"][0]["content"]
