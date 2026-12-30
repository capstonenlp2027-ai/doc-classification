from flask import Blueprint, current_app, request

from app.services.bm25_service import Bm25IndexService
from app.services.embedding_service import EmbeddingService
from app.services.faiss_service import FaissIndexService
from app.services.groq_service import (
    GroqService,
    is_groq_configured,
    is_groq_sdk_installed,
)
from app.services.rag_service import (
    DEFAULT_RAG_TOP_K,
    DEFAULT_RETRIEVAL_METHOD,
    answer_question_with_rag,
)
from app.services.supabase_service import SupabaseService, is_supabase_configured
from app.utils.errors import AppError, success_response

assistant_bp = Blueprint("assistant", __name__)


def _get_supabase():
    return SupabaseService(current_app.config)


def _get_embeddings():
    return EmbeddingService.from_config(current_app.config)


def _get_faiss():
    return FaissIndexService.from_config(current_app.config)


def _get_bm25():
    return Bm25IndexService.from_config(current_app.config)


def _get_groq():
    return GroqService.from_config(current_app.config)


@assistant_bp.get("/assistant/status")
def get_assistant_status():
    """Return safe public readiness details for the Groq RAG Research Assistant.

    Never exposes API keys, environment values, filesystem paths, or raw errors.
    """
    groq_configured = is_groq_configured(current_app.config)
    sdk_installed = is_groq_sdk_installed()
    supabase_configured = is_supabase_configured(current_app.config)

    faiss_initialized = False
    faiss_vector_count = 0
    try:
        fs = _get_faiss().get_status()
        faiss_initialized = bool(fs.get("initialized") and not fs.get("empty"))
        faiss_vector_count = int(fs.get("vector_count") or 0)
    except Exception:
        faiss_initialized = False

    bm25_initialized = False
    bm25_chunk_count = 0
    try:
        bs = _get_bm25().get_status()
        bm25_initialized = bool(bs.get("initialized") and not bs.get("empty"))
        bm25_chunk_count = int(bs.get("chunk_count") or 0)
    except Exception:
        bm25_initialized = False

    embeddings_loaded = False
    try:
        embeddings_loaded = bool(_get_embeddings().is_loaded())
    except Exception:
        embeddings_loaded = False

    retrieval_ready = bool(
        supabase_configured and (faiss_initialized or bm25_initialized)
    )
    rag_available = bool(groq_configured and sdk_installed and retrieval_ready)

    if rag_available:
        overall_status = "ready"
    elif not groq_configured:
        overall_status = "groq_not_configured"
    elif not sdk_installed:
        overall_status = "groq_sdk_missing"
    elif not retrieval_ready:
        overall_status = "retrieval_unavailable"
    else:
        overall_status = "unavailable"

    return success_response(
        {
            "groq_configured": groq_configured,
            "groq_sdk_installed": sdk_installed,
            "rag_available": rag_available,
            "retrieval_method": DEFAULT_RETRIEVAL_METHOD,
            "model_name": current_app.config["GROQ_MODEL"],
            "single_turn_only": True,
            "status": overall_status,
            "retrieval_dependencies": {
                "supabase_configured": supabase_configured,
                "faiss_ready": faiss_initialized,
                "faiss_vector_count": faiss_vector_count,
                "bm25_ready": bm25_initialized,
                "bm25_chunk_count": bm25_chunk_count,
                "embeddings_model_loaded": embeddings_loaded,
                "retrieval_ready": retrieval_ready,
            },
        },
        status_code=200,
    )


@assistant_bp.post("/assistant/ask")
def ask_research_assistant():
    """Single-turn RAG question answering using Hybrid Search (RRF) + Groq."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise AppError(
            "Request body must be valid JSON containing a 'question' field.",
            status_code=400,
            code="INVALID_JSON",
        )

    if "question" not in payload:
        raise AppError(
            "Request must include a 'question' field.",
            status_code=400,
            code="MISSING_QUESTION",
        )

    result = answer_question_with_rag(
        question=payload.get("question"),
        supabase_service=_get_supabase(),
        embedding_service=_get_embeddings(),
        faiss_service=_get_faiss(),
        bm25_service=_get_bm25(),
        groq_service=_get_groq(),
        top_k=payload.get("top_k", current_app.config.get("RAG_DEFAULT_TOP_K", DEFAULT_RAG_TOP_K)),
        filters=payload.get("filters"),
        max_question_chars=current_app.config.get("RAG_MAX_QUESTION_CHARS", 2000),
        max_context_chars=current_app.config.get("RAG_MAX_CONTEXT_CHARS", 12000),
        max_top_k=current_app.config.get("RAG_MAX_TOP_K", 10),
    )
    return success_response(result, status_code=200)
