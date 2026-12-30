import os

from flask import Flask
from flask_cors import CORS

from app.config import Config
from app.routes.assistant_routes import assistant_bp
from app.routes.classification_routes import classification_bp
from app.routes.dataset_routes import dataset_bp
from app.routes.document_routes import documents_bp
from app.routes.health_routes import health_bp
from app.routes.openalex_classification_routes import openalex_classification_bp
from app.routes.search_routes import search_bp
from app.services.bm25_service import Bm25IndexService
from app.services.faiss_service import FaissIndexService
from app.services.keyword_search_service import rebuild_bm25_index
from app.services.semantic_search_service import rebuild_faiss_index
from app.services.supabase_service import SupabaseService, is_supabase_configured
from app.utils.errors import AppError, error_response, success_response


def _sync_search_indexes_on_startup(app):
    """Ensure local FAISS and BM25 indexes are populated from Supabase on startup."""
    if app.config.get("TESTING") or os.environ.get("PYTEST_CURRENT_TEST"):
        return
    if not is_supabase_configured(app.config):
        return

    try:
        supabase_service = SupabaseService(app.config)
        faiss_service = FaissIndexService.from_config(app.config)
        faiss_status = faiss_service.get_status()
        if not faiss_status.get("initialized") or faiss_status.get("empty"):
            rebuild_faiss_index(
                supabase_service=supabase_service,
                faiss_service=faiss_service,
                model_name=app.config.get("EMBEDDING_MODEL"),
            )
    except Exception as exc:
        app.logger.warning("Startup FAISS index sync skipped: %s", exc)

    try:
        supabase_service = SupabaseService(app.config)
        bm25_service = Bm25IndexService.from_config(app.config)
        bm25_status = bm25_service.get_status()
        if not bm25_status.get("initialized") or bm25_status.get("empty"):
            rebuild_bm25_index(
                supabase_service=supabase_service,
                bm25_service=bm25_service,
            )
    except Exception as exc:
        app.logger.warning("Startup BM25 index sync skipped: %s", exc)


def _resolve_cors_origins(app):
    """Resolve CORS origins dynamically from CORS_ORIGINS env var or app config."""
    raw = os.environ.get("CORS_ORIGINS")
    if raw is None:
        raw = app.config.get("CORS_ORIGINS", "*")

    if isinstance(raw, (list, tuple, set)):
        cleaned = [str(o).strip().rstrip("/") for o in raw if str(o).strip()]
        if not cleaned or cleaned == ["*"]:
            return "*"
        return cleaned

    text = str(raw or "").strip()
    if not text or text == "*":
        return "*"

    origins = [origin.strip().rstrip("/") for origin in text.split(",") if origin.strip()]
    if not origins or origins == ["*"]:
        return "*"
    return origins


def create_app(config_class=Config):
    """Flask application factory."""
    app = Flask(__name__)
    app.config.from_object(config_class)

    cors_origins = _resolve_cors_origins(app)
    CORS(
        app,
        resources={
            r"/api/*": {
                "origins": cors_origins,
                "methods": ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                "allow_headers": ["Content-Type", "Authorization"],
            }
        },
        supports_credentials=(cors_origins != "*"),
    )

    # Register blueprints
    app.register_blueprint(health_bp, url_prefix="/api")
    app.register_blueprint(documents_bp, url_prefix="/api")
    app.register_blueprint(search_bp, url_prefix="/api")
    app.register_blueprint(dataset_bp, url_prefix="/api")
    app.register_blueprint(classification_bp, url_prefix="/api")
    app.register_blueprint(openalex_classification_bp, url_prefix="/api")
    app.register_blueprint(assistant_bp, url_prefix="/api")

    # Root route for quick browser check
    @app.get("/")
    def root():
        return success_response(
            {
                "message": "NLP-Based Semantic Search & Document Classification API",
                "health_endpoint": "/api/health",
            }
        )

    # Structured application errors
    @app.errorhandler(AppError)
    def handle_app_error(err):
        return error_response(err.message, status_code=err.status_code, code=err.code)

    @app.errorhandler(404)
    def not_found(_error):
        return error_response(
            "The requested API endpoint does not exist.",
            status_code=404,
            code="NOT_FOUND",
        )

    @app.errorhandler(413)
    def file_too_large(_error):
        return error_response(
            f"File exceeds the {app.config['MAX_UPLOAD_SIZE_MB']} MB limit.",
            status_code=413,
            code="PAYLOAD_TOO_LARGE",
        )

    @app.errorhandler(500)
    def internal_error(_error):
        return error_response(
            "An unexpected server error occurred.",
            status_code=500,
            code="INTERNAL_SERVER_ERROR",
        )

    _sync_search_indexes_on_startup(app)

    return app
