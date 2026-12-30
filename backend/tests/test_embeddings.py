import uuid
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app import create_app
from app.config import Config
from app.services.embedding_pipeline import generate_document_embeddings
from app.services.embedding_service import (
    DEFAULT_EMBEDDING_DIM,
    EmbeddingError,
    EmbeddingService,
    format_passage,
    format_query,
    l2_normalize_vectors,
)
from app.utils.errors import AppError


class Phase4TestConfig(Config):
    TESTING = True
    SUPABASE_URL = "https://example.supabase.co"
    SUPABASE_SERVICE_ROLE_KEY = "test-service-role-key"
    EMBEDDING_MODEL = "intfloat/e5-small-v2"
    EMBEDDING_DIM = 384
    EMBEDDING_BATCH_SIZE = 2
    EMBEDDING_DEVICE = "cpu"


class FakeSentenceTransformer:
    """Deterministic stand-in for intfloat/e5-small-v2 used in mocked unit tests."""

    def __init__(self, model_name, device="cpu"):
        self.model_name = model_name
        self.device = device
        self.calls = []

    def get_sentence_embedding_dimension(self):
        return 384

    def encode(
        self,
        texts,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ):
        self.calls.append({"texts": list(texts), "batch_size": batch_size})
        rows = []
        for idx, text in enumerate(texts):
            # Non-normalized deterministic vector so normalization test is meaningful
            vec = np.linspace(1.0, 2.0 + idx, 384, dtype=np.float32)
            rows.append(vec)
        arr = np.vstack(rows)
        if normalize_embeddings:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / norms
        return arr


class InMemoryEmbeddingStore:
    """Simulates Supabase document & document_chunks rows for in-place embedding updates."""

    def __init__(self, doc_id, chunks):
        self.doc_id = doc_id
        self.doc = {
            "id": doc_id,
            "filename": "embeddings_test.pdf",
            "processing_status": "ready",
            "chunk_count": len(chunks),
            "embedding_status": "not_generated",
            "embedded_chunk_count": 0,
            "embedding_model": None,
            "embedding_error": None,
            "embedded_at": None,
        }
        self.chunks = [dict(c) for c in chunks]
        self.pdf_deleted = False

    def get_document(self, doc_id, user_id=None):
        return dict(self.doc)

    def list_document_chunks(self, doc_id):
        return [dict(c) for c in self.chunks]

    def update_document(self, doc_id, updates, user_id=None):
        self.doc.update(updates)
        return dict(self.doc)

    def save_chunk_embeddings(self, doc_id, embedding_updates):
        by_id = {c["id"]: c for c in self.chunks}
        for item in embedding_updates:
            assert item["id"] in by_id
            # Update IN PLACE — never append duplicates or alter content/processed_text
            by_id[item["id"]]["embedding"] = item["embedding"]
            by_id[item["id"]]["embedding_model"] = item["embedding_model"]
            by_id[item["id"]]["embedding_dim"] = item["embedding_dim"]
            by_id[item["id"]]["embedded_at"] = item["embedded_at"]


@pytest.fixture(autouse=True)
def clean_model_cache():
    EmbeddingService.clear_cache()
    yield
    EmbeddingService.clear_cache()


# -----------------------------------------------------------------------------
# 1. Prefix Formatting & Normalization Tests
# -----------------------------------------------------------------------------
def test_e5_passage_and_query_prefixes():
    assert format_passage("  Neural retrieval paper.  ") == "passage: Neural retrieval paper."
    assert format_query("  transformer attention  ") == "query: transformer attention"

    with pytest.raises(EmbeddingError):
        format_passage("   ")
    with pytest.raises(EmbeddingError):
        format_query("")


def test_l2_normalization_unit_length_and_zero_safe():
    raw = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize_vectors(raw)

    assert np.isclose(np.linalg.norm(normed[0]), 1.0, atol=1e-6)
    assert np.isclose(np.linalg.norm(normed[1]), 0.0, atol=1e-6)


# -----------------------------------------------------------------------------
# 2. Model Singleton, Batching, Dimension & Query Embedding Tests (Mocked Model)
# -----------------------------------------------------------------------------
def test_model_loads_once_and_outputs_normalized_384_vectors():
    fake_model = FakeSentenceTransformer("intfloat/e5-small-v2", device="cpu")
    constructor_mock = MagicMock(return_value=fake_model)

    with patch("sentence_transformers.SentenceTransformer", constructor_mock):
        svc = EmbeddingService(batch_size=2, device="cpu")
        assert svc.is_loaded() is False

        passages = [
            "First readable chunk about self-attention.",
            "Second readable chunk about hybrid BM25 search.",
            "Third readable chunk about TF-IDF baselines.",
        ]
        vecs = svc.embed_passages(passages)
        q_vec = svc.embed_query("how does attention work")

        # Singleton check: loaded ONCE across multiple calls
        constructor_mock.assert_called_once_with("intfloat/e5-small-v2", device="cpu")
        assert svc.is_loaded() is True

        # Prefix check
        assert fake_model.calls[0]["texts"] == [
            "passage: First readable chunk about self-attention.",
            "passage: Second readable chunk about hybrid BM25 search.",
            "passage: Third readable chunk about TF-IDF baselines.",
        ]
        assert fake_model.calls[0]["batch_size"] == 2
        assert fake_model.calls[1]["texts"] == ["query: how does attention work"]
        assert not fake_model.calls[1]["texts"][0].startswith("passage:")

        # Shape & normalization check
        assert len(vecs) == 3
        for v in vecs:
            assert len(v) == DEFAULT_EMBEDDING_DIM
            assert np.isclose(np.linalg.norm(v), 1.0, atol=1e-5)

        assert len(q_vec) == DEFAULT_EMBEDDING_DIM
        assert np.isclose(np.linalg.norm(q_vec), 1.0, atol=1e-5)


def test_model_load_failure_handled_gracefully():
    with patch(
        "sentence_transformers.SentenceTransformer",
        side_effect=RuntimeError("Download blocked"),
    ):
        svc = EmbeddingService()
        with pytest.raises(EmbeddingError) as exc_info:
            svc.embed_query("test query")
        assert exc_info.value.code == "MODEL_LOAD_FAILED"
        assert exc_info.value.status_code == 503


# -----------------------------------------------------------------------------
# 3. Embedding Pipeline & Regeneration Tests (Mocked DB + Model)
# -----------------------------------------------------------------------------
def test_pipeline_uses_original_content_and_regenerates_without_duplicates():
    doc_id = str(uuid.uuid4())
    chunks = [
        {
            "id": str(uuid.uuid4()),
            "chunk_index": 0,
            "content": "Transformers do NOT require recurrent layers.",
            "processed_text": "transformer not require recurrent layer",
        },
        {
            "id": str(uuid.uuid4()),
            "chunk_index": 1,
            "content": "BM25 complements dense E5 vectors effectively.",
            "processed_text": "bm25 complement dense e5 vector effectively",
        },
    ]
    store = InMemoryEmbeddingStore(doc_id, chunks)
    fake_model = FakeSentenceTransformer("intfloat/e5-small-v2")

    with patch("sentence_transformers.SentenceTransformer", return_value=fake_model):
        emb_svc = EmbeddingService(batch_size=2)

        # First generation
        res1 = generate_document_embeddings(store, doc_id, emb_svc)
        assert res1["regenerated"] is False
        assert res1["embedded_chunk_count"] == 2
        assert store.doc["embedding_status"] == "completed"
        assert store.doc["embedded_chunk_count"] == 2
        assert len(store.chunks) == 2

        # Must have used ORIGINAL `content` (NOT `processed_text`)
        encoded = fake_model.calls[0]["texts"]
        assert encoded[0] == "passage: Transformers do NOT require recurrent layers."
        assert encoded[1] == "passage: BM25 complements dense E5 vectors effectively."

        # Original columns strictly untouched
        assert store.chunks[0]["content"] == "Transformers do NOT require recurrent layers."
        assert store.chunks[0]["processed_text"] == "transformer not require recurrent layer"
        assert len(store.chunks[0]["embedding"]) == 384

        # Second run (regeneration) -> ZERO duplicate chunk rows!
        res2 = generate_document_embeddings(store, doc_id, emb_svc)
        assert res2["regenerated"] is True
        assert len(store.chunks) == 2
        assert store.doc["embedding_status"] == "completed"


def test_pipeline_empty_document_rejected():
    doc_id = str(uuid.uuid4())
    store = InMemoryEmbeddingStore(doc_id, chunks=[])
    emb_svc = EmbeddingService()

    with pytest.raises(AppError) as exc_info:
        generate_document_embeddings(store, doc_id, emb_svc)
    assert exc_info.value.code == "NO_CHUNKS_TO_EMBED"
    assert store.doc["embedding_status"] == "not_generated"


def test_pipeline_model_failure_keeps_chunks_and_marks_failed():
    doc_id = str(uuid.uuid4())
    chunks = [
        {
            "id": str(uuid.uuid4()),
            "chunk_index": 0,
            "content": "Valid chunk content preserved on error.",
            "processed_text": "valid chunk content preserved error",
        }
    ]
    store = InMemoryEmbeddingStore(doc_id, chunks)

    with patch(
        "sentence_transformers.SentenceTransformer",
        side_effect=RuntimeError("Out of memory"),
    ):
        emb_svc = EmbeddingService()
        with pytest.raises(EmbeddingError):
            generate_document_embeddings(store, doc_id, emb_svc)

    assert store.doc["embedding_status"] == "failed"
    assert "Out of memory" in store.doc["embedding_error"]
    # Existing chunk intact!
    assert len(store.chunks) == 1
    assert store.chunks[0]["content"] == "Valid chunk content preserved on error."
    assert store.pdf_deleted is False


def test_pipeline_db_failure_marks_failed_without_losing_chunks():
    doc_id = str(uuid.uuid4())
    chunks = [
        {
            "id": str(uuid.uuid4()),
            "chunk_index": 0,
            "content": "Chunk stays safe if DB save fails.",
            "processed_text": "chunk stay safe db save fails",
        }
    ]
    store = InMemoryEmbeddingStore(doc_id, chunks)
    store.save_chunk_embeddings = MagicMock(
        side_effect=AppError("pgvector error", status_code=502, code="EMBEDDING_DB_SAVE_FAILED")
    )
    fake_model = FakeSentenceTransformer("intfloat/e5-small-v2")

    with patch("sentence_transformers.SentenceTransformer", return_value=fake_model):
        emb_svc = EmbeddingService()
        with pytest.raises(AppError) as exc_info:
            generate_document_embeddings(store, doc_id, emb_svc)

    assert exc_info.value.code == "EMBEDDING_DB_SAVE_FAILED"
    assert store.doc["embedding_status"] == "failed"
    assert len(store.chunks) == 1


# -----------------------------------------------------------------------------
# 4. Flask API Endpoint Tests (Mocked Supabase + Model)
# -----------------------------------------------------------------------------
@patch("app.routes.document_routes.SupabaseService")
def test_generate_and_status_endpoints(mock_service_cls):
    doc_id = str(uuid.uuid4())
    chunks = [
        {
            "id": str(uuid.uuid4()),
            "chunk_index": 0,
            "content": "Dense embeddings capture semantic similarity.",
            "processed_text": "dense embedding capture semantic similarity",
        }
    ]
    store = InMemoryEmbeddingStore(doc_id, chunks)
    mock_service_cls.return_value = store
    fake_model = FakeSentenceTransformer("intfloat/e5-small-v2")

    client = create_app(Phase4TestConfig).test_client()

    # Check status BEFORE generation
    r1 = client.get(f"/api/documents/{doc_id}/embedding-status")
    assert r1.status_code == 200
    assert r1.get_json()["data"]["embedding_status"] == "not_generated"
    assert r1.get_json()["data"]["embedded_chunk_count"] == 0

    # Generate embeddings
    with patch("sentence_transformers.SentenceTransformer", return_value=fake_model):
        r2 = client.post(f"/api/documents/{doc_id}/generate-embeddings")
    assert r2.status_code == 200
    body = r2.get_json()["data"]
    assert body["embedded_chunk_count"] == 1
    assert body["embedding_dim"] == 384
    assert body["embedding_model"] == "intfloat/e5-small-v2"

    # Check status AFTER generation
    r3 = client.get(f"/api/documents/{doc_id}/embedding-status")
    assert r3.status_code == 200
    assert r3.get_json()["data"]["embedding_status"] == "completed"
    assert r3.get_json()["data"]["embedded_chunk_count"] == 1
    assert r3.get_json()["data"]["model_loaded"] is True


def test_health_reports_phase4_embeddings_ready():
    client = create_app(Phase4TestConfig).test_client()
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()["data"]
    assert data["config"]["embedding_dim"] == 384
    assert data["integrations"]["embeddings_e5"] == "ready"
    assert data["integrations"]["vector_search_faiss"] == "ready"
