import uuid
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app import create_app
from app.config import Config
from app.services.bm25_service import Bm25IndexService
from app.services.faiss_service import FaissIndexService
from app.services.hybrid_search_service import (
    fuse_rrf,
    fuse_weighted,
    min_max_normalize_scores,
    normalize_weights,
    run_hybrid_search,
)
from app.utils.errors import AppError


def _unit_vec(axis, dim=384):
    v = np.zeros(dim, dtype=np.float32)
    v[axis % dim] = 1.0
    return v


def _blended_unit_vec(weights, dim=384):
    v = np.zeros(dim, dtype=np.float32)
    for axis, w in weights.items():
        v[axis % dim] = float(w)
    return v / np.linalg.norm(v)


def _hydrated_row(chunk_id, doc_id, content, filename="paper.pdf", category_id=None):
    return {
        "id": chunk_id,
        "document_id": doc_id,
        "chunk_index": 0,
        "content": content,
        "page_start": 2,
        "page_end": 3,
        "word_count": len(content.split()),
        "document": {
            "id": doc_id,
            "filename": filename,
            "title": filename.replace(".pdf", "").title(),
            "author": "Author",
            "predicted_category_id": category_id,
            "processing_status": "ready",
            "category": None,
        },
    }


class FakeEmbeddingService:
    def __init__(self, vec):
        self.model_name = "intfloat/e5-small-v2"
        self.expected_dim = 384
        self._vec = vec

    def embed_query(self, _text):
        return self._vec.tolist()


@pytest.fixture
def index_dir(tmp_path):
    FaissIndexService.clear_instances()
    Bm25IndexService.clear_instances()
    yield str(tmp_path / "indexes")
    FaissIndexService.clear_instances()
    Bm25IndexService.clear_instances()


# -----------------------------------------------------------------------------
# 1. RRF Formula & Merging Unit Tests
# -----------------------------------------------------------------------------
def test_rrf_formula_exact_scores_and_merging():
    c_both, c_sem_only, c_kw_only = "c-both", "c-sem", "c-kw"

    semantic_hits = [
        {"chunk_id": c_sem_only, "similarity_score": 0.95},  # rank 1
        {"chunk_id": c_both, "similarity_score": 0.80},      # rank 2
    ]
    keyword_hits = [
        {"chunk_id": c_both, "bm25_score": 12.5, "matched_terms": ["medical"]},  # rank 1
        {"chunk_id": c_kw_only, "bm25_score": 7.0, "matched_terms": ["image"]},  # rank 2
    ]

    fused = fuse_rrf(semantic_hits, keyword_hits, k=60)
    # No duplicates
    assert len(fused) == 3
    assert [f["chunk_id"] for f in fused] == [c_both, c_sem_only, c_kw_only]

    # Exact RRF math verification (k=60)
    assert fused[0]["rrf_score"] == pytest.approx(round(1 / 62 + 1 / 61, 6))
    assert fused[0]["sources"] == "both"
    assert fused[0]["semantic_rank"] == 2
    assert fused[0]["keyword_rank"] == 1

    assert fused[1]["rrf_score"] == pytest.approx(round(1 / 61, 6))
    assert fused[1]["sources"] == "semantic"
    assert fused[1]["keyword_rank"] is None

    assert fused[2]["rrf_score"] == pytest.approx(round(1 / 62, 6))
    assert fused[2]["sources"] == "keyword"
    assert fused[2]["semantic_rank"] is None


# -----------------------------------------------------------------------------
# 2. Weight Validation & Min-Max Normalization Tests
# -----------------------------------------------------------------------------
def test_weight_validation_and_normalization():
    assert normalize_weights(None, None) == (0.5, 0.5)
    assert normalize_weights(0.7, 0.3) == (0.7, 0.3)
    assert normalize_weights(3, 1) == (0.75, 0.25)
    assert normalize_weights(0.8, None) == (0.8, 0.2)
    assert normalize_weights(None, 0.3) == (0.7, 0.3)

    with pytest.raises(AppError):
        normalize_weights(-0.1, 1.1)
    with pytest.raises(AppError):
        normalize_weights(0.0, 0.0)
    with pytest.raises(AppError):
        normalize_weights(True, 0.5)
    with pytest.raises(AppError):
        normalize_weights(1.5, None)


def test_min_max_normalization_and_weighted_fusion():
    # Equal values -> 1.0 (no division by zero)
    assert min_max_normalize_scores({"a": 5.0, "b": 5.0}) == {"a": 1.0, "b": 1.0}
    # Distinct values -> [0, 1]
    normed = min_max_normalize_scores({"low": 2.0, "mid": 6.0, "high": 10.0})
    assert normed["low"] == pytest.approx(0.0)
    assert normed["mid"] == pytest.approx(0.5)
    assert normed["high"] == pytest.approx(1.0)

    # Notice BM25 scores are huge (100, 20) while cosine is tiny (0.9, 0.5)
    sem = [
        {"chunk_id": "a", "similarity_score": 0.9},
        {"chunk_id": "b", "similarity_score": 0.5},
    ]
    kw = [
        {"chunk_id": "b", "bm25_score": 100.0, "matched_terms": ["x"]},
        {"chunk_id": "a", "bm25_score": 20.0, "matched_terms": ["x"]},
    ]
    # Heavy semantic weight -> "a" wins; heavy keyword weight -> "b" wins
    sem_heavy, w_s, w_k = fuse_weighted(sem, kw, semantic_weight=0.8, keyword_weight=0.2)
    assert (w_s, w_k) == (0.8, 0.2)
    assert sem_heavy[0]["chunk_id"] == "a"
    assert sem_heavy[0]["weighted_score"] == pytest.approx(0.8)

    kw_heavy, _, _ = fuse_weighted(sem, kw, semantic_weight=0.2, keyword_weight=0.8)
    assert kw_heavy[0]["chunk_id"] == "b"
    assert kw_heavy[0]["weighted_score"] == pytest.approx(0.8)


# -----------------------------------------------------------------------------
# 3. Full Hybrid Service (Single Hydration, Deleted Docs, Filters, Partial Fallback)
# -----------------------------------------------------------------------------
def test_hybrid_search_merges_once_hydrates_once_and_filters_deleted(index_dir):
    d_live, d_del = str(uuid.uuid4()), str(uuid.uuid4())
    c_both, c_sem, c_kw, c_del = (
        str(uuid.uuid4()),
        str(uuid.uuid4()),
        str(uuid.uuid4()),
        str(uuid.uuid4()),
    )

    faiss_svc = FaissIndexService(index_dir=index_dir, dimension=384)
    faiss_svc.build_from_records(
        [
            {"chunk_id": c_del, "document_id": d_del, "embedding": _unit_vec(0).tolist()},
            {"chunk_id": c_both, "document_id": d_live, "embedding": _blended_unit_vec({0: 0.9, 1: 0.1}).tolist()},
            {"chunk_id": c_sem, "document_id": d_live, "embedding": _blended_unit_vec({0: 0.7, 1: 0.3}).tolist()},
        ]
    )

    bm25_svc = Bm25IndexService(index_dir=index_dir)
    bm25_svc.build_from_records(
        [
            {"chunk_id": c_both, "document_id": d_live, "processed_text": "medical image analysis deep learning"},
            {"chunk_id": c_kw, "document_id": d_live, "processed_text": "medical medical image segmentation"},
            {"chunk_id": c_del, "document_id": d_del, "processed_text": "medical image deleted"},
            {"chunk_id": str(uuid.uuid4()), "document_id": d_live, "processed_text": "unrelated quantum physics"},
        ]
    )

    supa_mock = MagicMock()
    supa_mock.get_chunks_with_documents_by_ids.return_value = {
        c_both: _hydrated_row(c_both, d_live, "Deep learning enables medical image analysis."),
        c_sem: _hydrated_row(c_sem, d_live, "Neural architectures assist diagnostic radiology."),
        c_kw: _hydrated_row(c_kw, d_live, "Medical image segmentation uses convolutional layers."),
    }

    resp = run_hybrid_search(
        query="medical image analysis",
        supabase_service=supa_mock,
        embedding_service=FakeEmbeddingService(_unit_vec(0)),
        faiss_service=faiss_svc,
        bm25_service=bm25_svc,
        top_k=5,
        strategy="rrf",
    )

    # Single batched hydration call only!
    supa_mock.get_chunks_with_documents_by_ids.assert_called_once()
    assert resp["mode"] == "hybrid"
    assert resp["strategy"] == "rrf"
    assert resp["partial_result"] is False
    assert resp["retrieval_availability"]["semantic"]["available"] is True
    assert resp["retrieval_availability"]["keyword"]["available"] is True

    # c_del excluded; c_both ranked #1 because it appears in BOTH lists!
    returned_ids = [r["chunk_id"] for r in resp["results"]]
    assert c_del not in returned_ids
    assert returned_ids[0] == c_both
    assert resp["results"][0]["sources"] == "both"
    assert resp["results"][0]["semantic_rank"] == 1
    assert resp["results"][0]["keyword_rank"] in (1, 2)
    assert "Deep learning enables medical image analysis." == resp["results"][0]["content"]


def test_hybrid_partial_availability_and_both_unavailable(index_dir):
    d1, c1 = str(uuid.uuid4()), str(uuid.uuid4())
    bm25_svc = Bm25IndexService(index_dir=index_dir)
    faiss_svc = FaissIndexService(index_dir=index_dir, dimension=384)
    supa_mock = MagicMock()

    # Neither index built -> 503 HYBRID_SEARCH_UNAVAILABLE
    with pytest.raises(AppError) as exc_both:
        run_hybrid_search(
            query="medical image",
            supabase_service=supa_mock,
            embedding_service=FakeEmbeddingService(_unit_vec(0)),
            faiss_service=faiss_svc,
            bm25_service=bm25_svc,
        )
    assert exc_both.value.code == "HYBRID_SEARCH_UNAVAILABLE"

    # Build ONLY BM25 -> MUST explicitly flag partial_result=True (never silent!)
    bm25_svc.build_from_records(
        [
            {"chunk_id": c1, "document_id": d1, "processed_text": "medical image analysis"},
            {"chunk_id": str(uuid.uuid4()), "document_id": d1, "processed_text": "database query"},
            {"chunk_id": str(uuid.uuid4()), "document_id": d1, "processed_text": "quantum physics"},
        ]
    )
    supa_mock.get_chunks_with_documents_by_ids.return_value = {
        c1: _hydrated_row(c1, d1, "Readable medical image content.")
    }

    partial = run_hybrid_search(
        query="medical image",
        supabase_service=supa_mock,
        embedding_service=FakeEmbeddingService(_unit_vec(0)),
        faiss_service=faiss_svc,
        bm25_service=bm25_svc,
        top_k=5,
    )
    assert partial["partial_result"] is True
    assert partial["retrieval_availability"]["semantic"]["available"] is False
    assert partial["retrieval_availability"]["keyword"]["available"] is True
    assert "Semantic retrieval unavailable" in partial["fallback_reason"]
    assert partial["result_count"] == 1
    assert partial["results"][0]["sources"] == "keyword"


def test_hybrid_endpoint_rrf_weighted_filters_and_validation(index_dir):
    class Phase7Config(Config):
        TESTING = True
        SUPABASE_URL = "https://example.supabase.co"
        SUPABASE_SERVICE_ROLE_KEY = "test-service-role-key"
        FAISS_INDEX_DIR = index_dir
        BM25_INDEX_DIR = index_dir

    app = create_app(Phase7Config)
    client = app.test_client()

    cat_a, cat_b = str(uuid.uuid4()), str(uuid.uuid4())
    d1, d2 = str(uuid.uuid4()), str(uuid.uuid4())
    c1, c2 = str(uuid.uuid4()), str(uuid.uuid4())

    faiss_svc = FaissIndexService.from_config(app.config)
    faiss_svc.build_from_records(
        [
            {"chunk_id": c1, "document_id": d1, "category_id": cat_a, "embedding": _unit_vec(0).tolist()},
            {"chunk_id": c2, "document_id": d2, "category_id": cat_b, "embedding": _blended_unit_vec({0: 0.6, 1: 0.8}).tolist()},
        ]
    )

    bm25_svc = Bm25IndexService.from_config(app.config)
    bm25_svc.build_from_records(
        [
            {"chunk_id": c1, "document_id": d1, "category_id": cat_a, "processed_text": "deep learning medical image"},
            {"chunk_id": c2, "document_id": d2, "category_id": cat_b, "processed_text": "medical image segmentation"},
            {"chunk_id": str(uuid.uuid4()), "document_id": d1, "category_id": cat_a, "processed_text": "sql storage engine"},
        ]
    )

    mock_supa = MagicMock()
    mock_supa.get_chunks_with_documents_by_ids.return_value = {
        c1: _hydrated_row(c1, d1, "Deep learning for medical image analysis.", "doc1.pdf", category_id=cat_a),
        c2: _hydrated_row(c2, d2, "Medical image segmentation pipeline.", "doc2.pdf", category_id=cat_b),
    }

    with (
        patch("app.routes.search_routes.SupabaseService", return_value=mock_supa),
        patch("app.routes.search_routes.EmbeddingService") as mock_emb_cls,
    ):
        mock_emb_cls.from_config.return_value = FakeEmbeddingService(_unit_vec(0))

        # Validation errors
        assert client.post("/api/search/hybrid", json={"query": ""}).status_code == 400
        assert client.post("/api/search/hybrid", json={"query": "ok", "strategy": "invalid"}).status_code == 400
        assert client.post("/api/search/hybrid", json={"query": "ok", "top_k": 99}).status_code == 400
        assert (
            client.post(
                "/api/search/hybrid",
                json={"query": "ok", "strategy": "weighted", "semantic_weight": 0, "keyword_weight": 0},
            ).status_code
            == 400
        )

        # RRF default
        r_rrf = client.post(
            "/api/search/hybrid",
            json={"query": "deep learning for medical image analysis", "top_k": 5, "strategy": "rrf"},
        )
        assert r_rrf.status_code == 200
        body = r_rrf.get_json()["data"]
        assert body["strategy"] == "rrf"
        assert body["rrf_k"] == 60
        assert body["results"][0]["chunk_id"] == c1
        assert "rrf_score" in body["results"][0]

        # Weighted with category filter
        r_wt = client.post(
            "/api/search/hybrid",
            json={
                "query": "medical image",
                "top_k": 5,
                "strategy": "weighted",
                "semantic_weight": 0.6,
                "keyword_weight": 0.4,
                "category_id": cat_b,
            },
        )
        assert r_wt.status_code == 200
        wt_body = r_wt.get_json()["data"]
        assert wt_body["strategy"] == "weighted"
        assert wt_body["weights"] == {"semantic_weight": 0.6, "keyword_weight": 0.4}
        assert [r["chunk_id"] for r in wt_body["results"]] == [c2]
        assert "weighted_score" in wt_body["results"][0]
