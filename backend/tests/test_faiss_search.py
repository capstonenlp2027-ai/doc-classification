import json
import uuid
from unittest.mock import MagicMock, patch

import faiss
import numpy as np
import pytest

from app import create_app
from app.config import Config
from app.services.faiss_service import (
    FaissIndexService,
    parse_pgvector,
    validate_and_normalize_vector,
)
from app.services.semantic_search_service import (
    rebuild_faiss_index,
    run_semantic_search,
)
from app.utils.errors import AppError


def _unit_vec(seed_idx, dim=384):
    """Create a deterministic L2-normalized basis-like vector."""
    v = np.zeros(dim, dtype=np.float32)
    v[seed_idx % dim] = 1.0
    return v


def _blended_unit_vec(weights, dim=384):
    """Build a normalized linear combination from {axis: weight}."""
    v = np.zeros(dim, dtype=np.float32)
    for axis, w in weights.items():
        v[axis % dim] = float(w)
    norm = np.linalg.norm(v)
    return v / norm


def _make_record(chunk_id, doc_id, vec, page_start=1, page_end=1, chunk_index=0, category_id=None):
    return {
        "chunk_id": chunk_id,
        "document_id": doc_id,
        "chunk_index": chunk_index,
        "page_start": page_start,
        "page_end": page_end,
        "category_id": category_id,
        "embedding": vec.tolist() if isinstance(vec, np.ndarray) else vec,
        "embedding_model": "intfloat/e5-small-v2",
    }


@pytest.fixture
def faiss_dir(tmp_path):
    FaissIndexService.clear_instances()
    yield str(tmp_path / "indexes")
    FaissIndexService.clear_instances()


class FakeEmbeddingService:
    def __init__(self, query_vec):
        self.model_name = "intfloat/e5-small-v2"
        self.expected_dim = 384
        self.query_vec = query_vec
        self.seen_queries = []

    def embed_query(self, query_text):
        self.seen_queries.append(query_text)
        return self.query_vec.tolist()


# -----------------------------------------------------------------------------
# 1. Vector Parsing & Validation Tests
# -----------------------------------------------------------------------------
def test_parse_pgvector_handles_string_and_list():
    vec = [0.1, -0.2, 0.3]
    assert parse_pgvector(json.dumps(vec)) == pytest.approx(vec)
    assert parse_pgvector(vec) == pytest.approx(vec)
    assert parse_pgvector(None) is None


def test_vector_validation_rejects_wrong_dim_zero_and_nan():
    with pytest.raises(AppError) as e_dim:
        validate_and_normalize_vector([1.0, 2.0, 3.0], expected_dim=384)
    assert e_dim.value.code == "VECTOR_DIM_MISMATCH"

    with pytest.raises(AppError) as e_zero:
        validate_and_normalize_vector(np.zeros(384, dtype=np.float32), expected_dim=384)
    assert e_zero.value.code == "ZERO_NORM_VECTOR"

    bad = np.ones(384, dtype=np.float32)
    bad[5] = np.nan
    with pytest.raises(AppError) as e_nan:
        validate_and_normalize_vector(bad, expected_dim=384)
    assert e_nan.value.code == "INVALID_VECTOR_VALUES"

    valid = validate_and_normalize_vector(np.ones(384, dtype=np.float32) * 3.0)
    assert valid.shape == (384,)
    assert np.isclose(np.linalg.norm(valid), 1.0, atol=1e-6)


# -----------------------------------------------------------------------------
# 2. FAISS Index Build, Mapping, Ranking, Persistence & Deduplication
# -----------------------------------------------------------------------------
def test_build_index_uses_index_flat_ip_and_ranks_correctly(faiss_dir):
    svc = FaissIndexService(index_dir=faiss_dir, dimension=384)

    c1, c2, c3 = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
    d1, d2 = str(uuid.uuid4()), str(uuid.uuid4())

    records = [
        _make_record(c1, d1, _blended_unit_vec({0: 0.9, 1: 0.1}), page_start=2, page_end=3),
        _make_record(c2, d1, _blended_unit_vec({0: 0.5, 1: 0.5}), page_start=4, page_end=4),
        _make_record(c3, d2, _blended_unit_vec({0: 0.0, 2: 1.0}), page_start=1, page_end=1),
    ]

    stats = svc.build_from_records(records, persist=True)
    assert stats["indexed_chunks"] == 3
    assert stats["indexed_documents"] == 2
    assert stats["dimension"] == 384
    assert isinstance(svc._index, faiss.IndexFlatIP)

    # Search along axis 0 -> c1 should rank #1, c2 #2, c3 #3
    hits = svc.search(_unit_vec(0), top_k=3)
    assert [h["chunk_id"] for h in hits] == [c1, c2, c3]
    assert hits[0]["similarity_score"] > hits[1]["similarity_score"] > hits[2]["similarity_score"]
    assert hits[0]["document_id"] == d1
    assert hits[0]["page_start"] == 2
    assert hits[0]["page_end"] == 3


def test_index_persistence_and_reload(faiss_dir):
    c1 = str(uuid.uuid4())
    d1 = str(uuid.uuid4())
    svc1 = FaissIndexService(index_dir=faiss_dir, dimension=384)
    svc1.build_from_records([_make_record(c1, d1, _unit_vec(7))], persist=True)
    assert svc1.files_exist() is True

    # Fresh service instance must reload exact vectors & mapping from disk
    svc2 = FaissIndexService(index_dir=faiss_dir, dimension=384)
    assert svc2.load() is True
    assert svc2.vector_count == 1

    hits = svc2.search(_unit_vec(7), top_k=1)
    assert hits[0]["chunk_id"] == c1
    assert np.isclose(hits[0]["similarity_score"], 1.0, atol=1e-5)


def test_duplicate_prevention_on_build_and_add(faiss_dir):
    c1, c2 = str(uuid.uuid4()), str(uuid.uuid4())
    d1 = str(uuid.uuid4())

    svc = FaissIndexService(index_dir=faiss_dir, dimension=384)
    stats = svc.build_from_records(
        [
            _make_record(c1, d1, _unit_vec(0)),
            _make_record(c1, d1, _unit_vec(1)),  # duplicate chunk_id
        ]
    )
    assert stats["indexed_chunks"] == 1
    assert stats["duplicates_skipped"] == 1

    # Add same c1 with updated vector + new c2 -> replaces c1 without duplicating
    add_res = svc.add_embeddings(
        [
            _make_record(c1, d1, _unit_vec(2)),
            _make_record(c2, d1, _unit_vec(3)),
        ]
    )
    assert add_res["total_vectors"] == 2
    assert add_res["replaced"] == 1
    assert add_res["added"] == 1

    hits = svc.search(_unit_vec(2), top_k=2)
    assert hits[0]["chunk_id"] == c1
    assert np.isclose(hits[0]["similarity_score"], 1.0, atol=1e-5)


def test_document_and_category_filtering_never_drops_matches(faiss_dir):
    cat_a, cat_b = str(uuid.uuid4()), str(uuid.uuid4())
    d1, d2 = str(uuid.uuid4()), str(uuid.uuid4())
    c1, c2, c3 = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())

    svc = FaissIndexService(index_dir=faiss_dir, dimension=384)
    svc.build_from_records(
        [
            _make_record(c1, d1, _blended_unit_vec({0: 0.99, 1: 0.01}), category_id=cat_a),
            _make_record(c2, d1, _blended_unit_vec({0: 0.95, 1: 0.05}), category_id=cat_a),
            _make_record(c3, d2, _blended_unit_vec({0: 0.60, 1: 0.80}), category_id=cat_b),
        ]
    )

    # Filter strictly to d2 even though d1 chunks score higher
    doc_hits = svc.search(_unit_vec(0), top_k=1, document_id=d2)
    assert len(doc_hits) == 1
    assert doc_hits[0]["chunk_id"] == c3

    # Filter strictly to category B
    cat_hits = svc.search(_unit_vec(0), top_k=5, category_id=cat_b)
    assert [h["chunk_id"] for h in cat_hits] == [c3]


def test_remove_document_deletes_vectors_cleanly(faiss_dir):
    d1, d2 = str(uuid.uuid4()), str(uuid.uuid4())
    c1, c2 = str(uuid.uuid4()), str(uuid.uuid4())

    svc = FaissIndexService(index_dir=faiss_dir, dimension=384)
    svc.build_from_records(
        [
            _make_record(c1, d1, _unit_vec(0)),
            _make_record(c2, d2, _unit_vec(1)),
        ]
    )
    removed = svc.remove_document(d1, persist=True)
    assert removed["removed"] == 1
    assert removed["total_vectors"] == 1

    hits = svc.search(_unit_vec(0), top_k=5)
    assert [h["chunk_id"] for h in hits] == [c2]


def test_uninitialized_and_empty_index_errors(faiss_dir):
    svc = FaissIndexService(index_dir=faiss_dir, dimension=384)
    with pytest.raises(AppError) as e_uninit:
        svc.search(_unit_vec(0), top_k=3)
    assert e_uninit.value.code == "INDEX_NOT_INITIALIZED"

    svc.build_from_records([], persist=True)
    with pytest.raises(AppError) as e_empty:
        svc.search(_unit_vec(0), top_k=3)
    assert e_empty.value.code == "INDEX_EMPTY"


def test_stale_index_detection_via_db_count(faiss_dir):
    svc = FaissIndexService(index_dir=faiss_dir, dimension=384)
    svc.build_from_records([_make_record(str(uuid.uuid4()), str(uuid.uuid4()), _unit_vec(0))])

    fresh = svc.get_status(db_embedded_chunk_count=1)
    assert fresh["stale"] is False

    stale = svc.get_status(db_embedded_chunk_count=4)
    assert stale["stale"] is True
    assert len(stale["stale_reasons"]) >= 1


# -----------------------------------------------------------------------------
# 3. Semantic Search Service Integration (Mocked Supabase + Mocked E5)
# -----------------------------------------------------------------------------
def test_semantic_search_returns_readable_content_and_skips_deleted_docs(faiss_dir):
    d_live, d_deleted = str(uuid.uuid4()), str(uuid.uuid4())
    c_live, c_deleted = str(uuid.uuid4()), str(uuid.uuid4())

    faiss_svc = FaissIndexService(index_dir=faiss_dir, dimension=384)
    faiss_svc.build_from_records(
        [
            # Deleted doc has higher similarity — MUST be excluded during hydration!
            _make_record(c_deleted, d_deleted, _unit_vec(0)),
            _make_record(c_live, d_live, _blended_unit_vec({0: 0.8, 1: 0.2}), page_start=5, page_end=6),
        ]
    )

    supa_mock = MagicMock()
    # Only c_live exists in PostgreSQL (d_deleted was deleted)
    supa_mock.get_chunks_with_documents_by_ids.return_value = {
        c_live: {
            "id": c_live,
            "document_id": d_live,
            "chunk_index": 2,
            "content": "Transformers do NOT require recurrent layers for sequence modeling.",
            "page_start": 5,
            "page_end": 6,
            "word_count": 9,
            "embedding_model": "intfloat/e5-small-v2",
            "document": {
                "id": d_live,
                "filename": "attention.pdf",
                "title": "Attention Is All You Need",
                "author": "Vaswani et al.",
                "predicted_category_id": None,
                "processing_status": "ready",
                "category": None,
            },
        }
    }

    emb_svc = FakeEmbeddingService(query_vec=_unit_vec(0))
    resp = run_semantic_search(
        query="attention without recurrence",
        supabase_service=supa_mock,
        embedding_service=emb_svc,
        faiss_service=faiss_svc,
        top_k=5,
    )

    assert emb_svc.seen_queries == ["attention without recurrence"]
    assert resp["result_count"] == 1
    assert resp["skipped_unavailable"] == 1
    item = resp["results"][0]
    assert item["rank"] == 1
    assert item["chunk_id"] == c_live
    assert item["document_id"] == d_live
    assert item["document_title"] == "Attention Is All You Need"
    assert item["content"] == "Transformers do NOT require recurrent layers for sequence modeling."
    assert item["page_start"] == 5
    assert item["page_end"] == 6
    assert item["similarity_score"] > 0.9


# -----------------------------------------------------------------------------
# 4. Flask API Endpoint Tests (Mocked Supabase + Mocked E5)
# -----------------------------------------------------------------------------
def test_search_endpoints_full_flow_and_error_cases(faiss_dir):
    class Phase5TestConfig(Config):
        TESTING = True
        SUPABASE_URL = "https://example.supabase.co"
        SUPABASE_SERVICE_ROLE_KEY = "test-service-role-key"
        FAISS_INDEX_DIR = faiss_dir

    app = create_app(Phase5TestConfig)
    client = app.test_client()

    doc_id = str(uuid.uuid4())
    chunk_id = str(uuid.uuid4())
    mock_supa = MagicMock()
    mock_supa.count_embedded_chunks.return_value = 1
    mock_supa.fetch_all_embedded_chunks.return_value = [
        _make_record(chunk_id, doc_id, _unit_vec(0), page_start=3, page_end=3)
    ]
    mock_supa.get_chunks_with_documents_by_ids.return_value = {
        chunk_id: {
            "id": chunk_id,
            "document_id": doc_id,
            "chunk_index": 0,
            "content": "FAISS enables fast exact cosine similarity search over normalized vectors.",
            "page_start": 3,
            "page_end": 3,
            "word_count": 10,
            "embedding_model": "intfloat/e5-small-v2",
            "document": {
                "id": doc_id,
                "filename": "faiss_guide.pdf",
                "title": "FAISS Guide",
                "author": "Lab",
                "predicted_category_id": None,
                "processing_status": "ready",
                "category": None,
            },
        }
    }

    with (
        patch("app.routes.search_routes.SupabaseService", return_value=mock_supa),
        patch("app.routes.search_routes.EmbeddingService") as mock_emb_cls,
    ):
        mock_emb_cls.from_config.return_value = FakeEmbeddingService(_unit_vec(0))

        # 1. Index status before build -> uninitialized
        st1 = client.get("/api/search/index-status")
        assert st1.status_code == 200
        assert st1.get_json()["data"]["initialized"] is False

        # 2. Search before build -> 404 INDEX_NOT_INITIALIZED
        s_uninit = client.post("/api/search/semantic", json={"query": "faiss vectors"})
        assert s_uninit.status_code == 404
        assert s_uninit.get_json()["error"]["code"] == "INDEX_NOT_INITIALIZED"

        # 3. Validation errors: empty query & bad top_k
        assert client.post("/api/search/semantic", json={"query": "   "}).status_code == 400
        assert client.post("/api/search/semantic", json={"query": "ok", "top_k": 0}).status_code == 400
        assert client.post("/api/search/semantic", json={"query": "ok", "top_k": 999}).status_code == 400

        # 4. Rebuild index from Supabase
        reb = client.post("/api/search/rebuild-index")
        assert reb.status_code == 200
        assert reb.get_json()["data"]["indexed_chunks"] == 1

        # 5. Index status after build -> initialized, not stale
        st2 = client.get("/api/search/index-status")
        assert st2.status_code == 200
        assert st2.get_json()["data"]["initialized"] is True
        assert st2.get_json()["data"]["stale"] is False

        # 6. Semantic search succeeds
        s_ok = client.post("/api/search/semantic", json={"query": "cosine search", "top_k": 5})
        assert s_ok.status_code == 200
        data = s_ok.get_json()["data"]
        assert data["result_count"] == 1
        assert data["results"][0]["chunk_id"] == chunk_id
        assert "FAISS enables" in data["results"][0]["content"]
