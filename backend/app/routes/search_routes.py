from flask import Blueprint, current_app, request

from app.services.bm25_service import Bm25IndexService
from app.services.embedding_service import EmbeddingService
from app.services.faiss_service import FaissIndexService
from app.services.hybrid_search_service import (
    DEFAULT_RRF_K,
    DEFAULT_STRATEGY,
    run_hybrid_search,
)
from app.services.keyword_search_service import (
    rebuild_bm25_index,
    run_keyword_search,
)
from app.services.semantic_search_service import (
    DEFAULT_TOP_K,
    rebuild_faiss_index,
    run_semantic_search,
)
from app.services.supabase_service import SupabaseService, is_supabase_configured
from app.utils.errors import AppError, success_response
from app.utils.validators import validate_uuid

search_bp = Blueprint("search", __name__)


def _get_supabase():
    return SupabaseService(current_app.config)


def _get_faiss():
    return FaissIndexService.from_config(current_app.config)


def _get_embeddings():
    return EmbeddingService.from_config(current_app.config)


def _get_bm25():
    return Bm25IndexService.from_config(current_app.config)


@search_bp.get("/search/index-status")
def get_index_status():
    """Return local FAISS index readiness, counts, and staleness diagnostics."""
    faiss_service = _get_faiss()
    db_count = None
    db_error = None

    if is_supabase_configured(current_app.config):
        try:
            db_count = _get_supabase().count_embedded_chunks()
        except AppError as exc:
            db_error = exc.message

    status = faiss_service.get_status(db_embedded_chunk_count=db_count)
    if db_error:
        status["database_check_error"] = db_error
    return success_response(status)


@search_bp.post("/search/rebuild-index")
def rebuild_index():
    """Rebuild the local FAISS IndexFlatIP cleanly from Supabase embeddings."""
    supabase_service = _get_supabase()
    faiss_service = _get_faiss()

    stats = rebuild_faiss_index(
        supabase_service=supabase_service,
        faiss_service=faiss_service,
        model_name=current_app.config.get("EMBEDDING_MODEL"),
    )
    return success_response(stats, status_code=200)


@search_bp.post("/search/semantic")
def semantic_search():
    """Execute FAISS cosine-similarity search using E5 query embeddings."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise AppError(
            "Request body must be valid JSON containing a 'query' field.",
            status_code=400,
            code="INVALID_JSON",
        )

    query = payload.get("query")
    top_k = payload.get("top_k", DEFAULT_TOP_K)
    document_id = payload.get("document_id") or None
    category_id = payload.get("category_id") or None

    if document_id:
        document_id = validate_uuid(document_id, field_name="document_id")
    if category_id:
        category_id = validate_uuid(category_id, field_name="category_id")

    result = run_semantic_search(
        query=query,
        supabase_service=_get_supabase(),
        embedding_service=_get_embeddings(),
        faiss_service=_get_faiss(),
        top_k=top_k,
        document_id=document_id,
        category_id=category_id,
    )
    return success_response(result, status_code=200)


# ------------------------------------------------------------------
# Phase 6: BM25 Keyword Search Endpoints
# ------------------------------------------------------------------
@search_bp.get("/search/bm25-index-status")
def get_bm25_index_status():
    """Return local BM25Okapi index readiness, counts, and staleness diagnostics."""
    bm25_service = _get_bm25()
    db_count = None
    db_error = None

    if is_supabase_configured(current_app.config):
        try:
            db_count = _get_supabase().count_bm25_chunks()
        except AppError as exc:
            db_error = exc.message

    status = bm25_service.get_status(db_chunk_count=db_count)
    if db_error:
        status["database_check_error"] = db_error
    return success_response(status)


@search_bp.post("/search/rebuild-bm25-index")
def rebuild_bm25():
    """Rebuild the local BM25Okapi index cleanly from Supabase `processed_text`."""
    stats = rebuild_bm25_index(
        supabase_service=_get_supabase(),
        bm25_service=_get_bm25(),
    )
    return success_response(stats, status_code=200)


@search_bp.post("/search/keyword")
def keyword_search():
    """Execute BM25 keyword search using NLTK-preprocessed queries."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise AppError(
            "Request body must be valid JSON containing a 'query' field.",
            status_code=400,
            code="INVALID_JSON",
        )

    query = payload.get("query")
    top_k = payload.get("top_k", DEFAULT_TOP_K)
    document_id = payload.get("document_id") or None
    category_id = payload.get("category_id") or None

    if document_id:
        document_id = validate_uuid(document_id, field_name="document_id")
    if category_id:
        category_id = validate_uuid(category_id, field_name="category_id")

    result = run_keyword_search(
        query=query,
        supabase_service=_get_supabase(),
        bm25_service=_get_bm25(),
        top_k=top_k,
        document_id=document_id,
        category_id=category_id,
    )
    return success_response(result, status_code=200)


# ------------------------------------------------------------------
# Phase 7: Hybrid Search & Ranking (RRF + Optional Weighted Fusion)
# ------------------------------------------------------------------
@search_bp.post("/search/hybrid")
def hybrid_search():
    """Combine E5+FAISS semantic and NLTK+BM25 keyword retrieval via RRF or weighted fusion."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise AppError(
            "Request body must be valid JSON containing a 'query' field.",
            status_code=400,
            code="INVALID_JSON",
        )

    query = payload.get("query")
    top_k = payload.get("top_k", DEFAULT_TOP_K)
    strategy = payload.get("strategy", DEFAULT_STRATEGY)
    semantic_weight = payload.get("semantic_weight")
    keyword_weight = payload.get("keyword_weight")
    rrf_k = payload.get("rrf_k", DEFAULT_RRF_K)
    document_id = payload.get("document_id") or None
    category_id = payload.get("category_id") or None

    if document_id:
        document_id = validate_uuid(document_id, field_name="document_id")
    if category_id:
        category_id = validate_uuid(category_id, field_name="category_id")

    result = run_hybrid_search(
        query=query,
        supabase_service=_get_supabase(),
        embedding_service=_get_embeddings(),
        faiss_service=_get_faiss(),
        bm25_service=_get_bm25(),
        top_k=top_k,
        strategy=strategy,
        semantic_weight=semantic_weight,
        keyword_weight=keyword_weight,
        rrf_k=rrf_k,
        document_id=document_id,
        category_id=category_id,
    )
    return success_response(result, status_code=200)
