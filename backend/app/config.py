import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Centralized configuration loaded from backend/.env."""

    FLASK_ENV = os.getenv("FLASK_ENV", "development")
    DEBUG = os.getenv("FLASK_DEBUG", "1") == "1"
    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", "5000"))

    # Comma-separated list of allowed frontend origins (defaults to '*' when unset)
    _raw_cors = os.getenv("CORS_ORIGINS", "*").strip()
    CORS_ORIGINS = (
        "*"
        if not _raw_cors or _raw_cors == "*"
        else [
            origin.strip().rstrip("/")
            for origin in _raw_cors.split(",")
            if origin.strip()
        ]
    )

    # File upload limit (20 MB)
    MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "20"))
    MAX_CONTENT_LENGTH = MAX_UPLOAD_SIZE_MB * 1024 * 1024

    # Supabase configuration (backend-only — NEVER expose service_role key to React)
    SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
    SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    SUPABASE_STORAGE_BUCKET = os.getenv("SUPABASE_STORAGE_BUCKET", "documents").strip()
    SUPABASE_SIGNED_URL_EXPIRES_IN = int(
        os.getenv("SUPABASE_SIGNED_URL_EXPIRES_IN", "300")
    )

    # Phase 4: E5 Semantic Embeddings (pretrained, CPU-friendly)
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/e5-small-v2").strip()
    EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))
    EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))
    EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu").strip()

    # Phase 5 & 6: Local Search Indexes (kept strictly outside frontend public/)
    FAISS_INDEX_DIR = os.getenv(
        "FAISS_INDEX_DIR",
        os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "data", "indexes")
        ),
    ).strip()
    BM25_INDEX_DIR = os.getenv(
        "BM25_INDEX_DIR",
        FAISS_INDEX_DIR,
    ).strip()

    # Phase 8: Local Classification Dataset Report (no server paths exposed via API)
    CLASSIFICATION_REPORT_PATH = os.getenv(
        "CLASSIFICATION_REPORT_PATH",
        os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "classification",
                "processed",
                "dataset_report.json",
            )
        ),
    ).strip()

    # Phase 11: Local Trained Classifier Artifacts & Mapping (never exposed via API)
    CLASSIFICATION_MODELS_DIR = os.getenv(
        "CLASSIFICATION_MODELS_DIR",
        os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "classification",
                "models",
            )
        ),
    ).strip()
    CLASSIFICATION_MAPPING_PATH = os.getenv(
        "CLASSIFICATION_MAPPING_PATH",
        os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "classification",
                "category_mapping.json",
            )
        ),
    ).strip()
    CLASSIFICATION_MAX_ABSTRACT_CHARS = int(
        os.getenv("CLASSIFICATION_MAX_ABSTRACT_CHARS", "20000")
    )
    CLASSIFICATION_EVAL_DIR = os.getenv(
        "CLASSIFICATION_EVAL_DIR",
        os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "classification",
                "evaluation",
            )
        ),
    ).strip()

    # OpenAlex 26-Field LinearSVC Classifier — Active Model Selection ('v2' default, 'v1' fallback)
    OPENALEX_ACTIVE_MODEL = os.getenv("OPENALEX_ACTIVE_MODEL", "v2").strip().lower()

    # OpenAlex Version 1 (preserved fallback artifacts; read-only)
    OPENALEX_MODELS_DIR = os.getenv(
        "OPENALEX_MODELS_DIR",
        os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "openalex_classification",
                "experiments",
                "selected_model",
            )
        ),
    ).strip()
    OPENALEX_MAPPING_PATH = os.getenv(
        "OPENALEX_MAPPING_PATH",
        os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "openalex_classification",
                "field_mapping.json",
            )
        ),
    ).strip()
    OPENALEX_EVAL_DIR = os.getenv(
        "OPENALEX_EVAL_DIR",
        os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "openalex_classification",
                "experiments",
                "final_test_evaluation",
            )
        ),
    ).strip()

    # OpenAlex Version 2 (default active model artifacts; read-only)
    OPENALEX_V2_MODELS_DIR = os.getenv(
        "OPENALEX_V2_MODELS_DIR",
        os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "openalex_classification_v2",
                "experiments",
                "selected_model",
            )
        ),
    ).strip()
    OPENALEX_V2_EVAL_DIR = os.getenv(
        "OPENALEX_V2_EVAL_DIR",
        os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "openalex_classification_v2",
                "experiments",
                "final_test_evaluation",
            )
        ),
    ).strip()
    OPENALEX_V2_EXPERIMENTS_DIR = os.getenv(
        "OPENALEX_V2_EXPERIMENTS_DIR",
        os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "openalex_classification_v2",
                "experiments",
            )
        ),
    ).strip()
    OPENALEX_V2_EXPECTED_VOCAB_SIZE = int(
        os.getenv("OPENALEX_V2_EXPECTED_VOCAB_SIZE", "30000")
    )
    OPENALEX_MAX_ABSTRACT_CHARS = int(
        os.getenv("OPENALEX_MAX_ABSTRACT_CHARS", "20000")
    )

    # Phase 13: Groq API & RAG Research Assistant configuration (backend-only!)
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()
    GROQ_TIMEOUT_SECONDS = float(os.getenv("GROQ_TIMEOUT_SECONDS", "30"))
    GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "2048"))
    GROQ_TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0.2"))
    GROQ_REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low").strip()
    GROQ_REASONING_FORMAT = os.getenv("GROQ_REASONING_FORMAT", "hidden").strip()

    RAG_MAX_QUESTION_CHARS = int(os.getenv("RAG_MAX_QUESTION_CHARS", "2000"))
    RAG_MAX_CONTEXT_CHARS = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "12000"))
    RAG_DEFAULT_TOP_K = int(os.getenv("RAG_DEFAULT_TOP_K", "5"))
    RAG_MAX_TOP_K = int(os.getenv("RAG_MAX_TOP_K", "10"))
