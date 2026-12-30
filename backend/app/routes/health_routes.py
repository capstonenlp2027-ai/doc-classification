from datetime import datetime, timezone
from flask import Blueprint, current_app, jsonify

from app.services.supabase_service import (
    check_supabase_connection,
    is_supabase_configured,
)
from app.utils.errors import success_response

health_bp = Blueprint("health", __name__)


@health_bp.get("/health")
def health_check():
    """Return backend status and module readiness."""
    supabase_configured = is_supabase_configured(current_app.config)
    groq_configured = bool(current_app.config.get("GROQ_API_KEY"))

    return success_response(
        {
            "status": "ok",
            "service": "document-classification-api",
            "phase": "Phase 7 - Hybrid Search & Ranking (RRF + Weighted)",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config": {
                "environment": current_app.config["FLASK_ENV"],
                "max_upload_size_mb": current_app.config["MAX_UPLOAD_SIZE_MB"],
                "storage_bucket": current_app.config["SUPABASE_STORAGE_BUCKET"],
                "processing_mode": "synchronous",
                "embedding_model": current_app.config["EMBEDDING_MODEL"],
                "embedding_dim": current_app.config["EMBEDDING_DIM"],
                "embedding_device": current_app.config["EMBEDDING_DEVICE"],
                "groq_model": current_app.config["GROQ_MODEL"],
            },
            "integrations": {
                "flask_api": "ready",
                "supabase_db_storage": (
                    "configured" if supabase_configured else "pending_setup"
                ),
                "pdf_extraction_pymupdf": "ready",
                "nlp_preprocessing_nltk": "ready",
                "embeddings_e5": "ready",
                "vector_search_faiss": "ready",
                "keyword_search_bm25": "ready",
                "hybrid_search": "ready",
                "classifier_tfidf_logreg": "ready",
                "rag_groq": (
                    "ready" if groq_configured else "pending_setup"
                ),
                "auth_supabase": "deferred_final_phase",
            },
        }
    )


@health_bp.get("/health/supabase")
def supabase_health_check():
    """Verify Supabase configuration, database, Storage, and bucket safely.

    Never exposes SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, or raw exceptions.
    """
    result = check_supabase_connection(current_app.config)
    result["timestamp"] = datetime.now(timezone.utc).isoformat()

    if result["status"] == "ready":
        return success_response(result, status_code=200)

    error_code_map = {
        "not_configured": "SUPABASE_NOT_CONFIGURED",
        "invalid_config": "SUPABASE_INVALID_CONFIG",
        "missing_bucket": "BUCKET_NOT_FOUND",
        "degraded": "SUPABASE_DEGRADED",
        "unavailable": "SUPABASE_UNAVAILABLE",
    }
    code = error_code_map.get(result["status"], "SUPABASE_UNAVAILABLE")
    message = (
        result["storage"]["message"]
        if result["status"] == "missing_bucket"
        else result["database"]["message"]
        if not result["database"]["connected"]
        else result["storage"]["message"]
    )
    return (
        jsonify(
            {
                "success": False,
                "data": result,
                "error": {
                    "code": code,
                    "message": message,
                },
            }
        ),
        503,
    )
