import threading

import numpy as np

from app.utils.errors import AppError

DEFAULT_MODEL_NAME = "intfloat/e5-small-v2"
DEFAULT_EMBEDDING_DIM = 384
DEFAULT_BATCH_SIZE = 16
DEFAULT_DEVICE = "cpu"


class EmbeddingError(AppError):
    """Raised when E5 embedding model loading or encoding fails."""

    def __init__(self, message, status_code=500, code="EMBEDDING_ERROR"):
        super().__init__(message, status_code=status_code, code=code)


def format_passage(text):
    """Format a document chunk using the prefix required by E5 models."""
    if not text or not isinstance(text, str) or not text.strip():
        raise EmbeddingError(
            "Cannot format an empty passage for embedding.",
            status_code=400,
            code="EMPTY_PASSAGE",
        )
    return f"passage: {text.strip()}"


def format_query(query_text):
    """Format a user search query using the prefix required by E5 models."""
    if not query_text or not isinstance(query_text, str) or not query_text.strip():
        raise EmbeddingError(
            "Search query text cannot be empty.",
            status_code=400,
            code="EMPTY_QUERY",
        )
    return f"query: {query_text.strip()}"


def l2_normalize_vectors(vectors):
    """L2-normalize a 2D array of vectors so dot product equals cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    # Guard against division by zero on degenerate zero vectors
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return arr / safe_norms


class EmbeddingService:
    """Reusable singleton wrapper around pretrained `intfloat/e5-small-v2`.

    - Loads the model once per process (thread-safe lazy singleton).
    - Runs on CPU by default for laptop compatibility.
    - Always outputs L2-normalized 384-dimensional float vectors.
    - Enforces correct E5 prefixes: `passage:` for chunks, `query:` for queries.
    - Never trains or fine-tunes the model.
    """

    _lock = threading.Lock()
    _model_cache = {}

    def __init__(
        self,
        model_name=DEFAULT_MODEL_NAME,
        expected_dim=DEFAULT_EMBEDDING_DIM,
        batch_size=DEFAULT_BATCH_SIZE,
        device=DEFAULT_DEVICE,
    ):
        self.model_name = model_name
        self.expected_dim = int(expected_dim)
        self.batch_size = max(1, int(batch_size))
        self.device = device

    @classmethod
    def from_config(cls, config):
        return cls(
            model_name=config.get("EMBEDDING_MODEL", DEFAULT_MODEL_NAME),
            expected_dim=config.get("EMBEDDING_DIM", DEFAULT_EMBEDDING_DIM),
            batch_size=config.get("EMBEDDING_BATCH_SIZE", DEFAULT_BATCH_SIZE),
            device=config.get("EMBEDDING_DEVICE", DEFAULT_DEVICE),
        )

    @classmethod
    def clear_cache(cls):
        """Clear cached model instances (primarily for automated tests)."""
        with cls._lock:
            cls._model_cache.clear()

    def is_loaded(self):
        cache_key = (self.model_name, self.device)
        return cache_key in self._model_cache

    def load_model(self):
        """Load the pretrained SentenceTransformer once and reuse across requests."""
        cache_key = (self.model_name, self.device)
        if cache_key in self._model_cache:
            return self._model_cache[cache_key]

        with self._lock:
            if cache_key in self._model_cache:
                return self._model_cache[cache_key]

            try:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(self.model_name, device=self.device)
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self.model_name}' on {self.device}: {exc}",
                    status_code=503,
                    code="MODEL_LOAD_FAILED",
                ) from exc

            # Verify dimension matches our PostgreSQL vector(384) column
            get_dim = getattr(model, "get_embedding_dimension", None) or getattr(
                model, "get_sentence_embedding_dimension", None
            )
            if callable(get_dim):
                actual_dim = get_dim()
                if actual_dim != self.expected_dim:
                    raise EmbeddingError(
                        f"Model '{self.model_name}' outputs {actual_dim} dimensions, "
                        f"expected {self.expected_dim}.",
                        status_code=500,
                        code="EMBEDDING_DIM_MISMATCH",
                    )

            self._model_cache[cache_key] = model
            return model

    def _encode_formatted(self, formatted_texts, batch_size=None):
        """Encode already-prefixed texts in batches and return normalized float lists."""
        if not formatted_texts:
            return []

        model = self.load_model()
        effective_batch_size = max(1, int(batch_size or self.batch_size))

        try:
            raw_vectors = model.encode(
                formatted_texts,
                batch_size=effective_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to generate embeddings: {exc}",
                status_code=500,
                code="EMBEDDING_ENCODE_FAILED",
            ) from exc

        normalized = l2_normalize_vectors(raw_vectors)

        if normalized.shape != (len(formatted_texts), self.expected_dim):
            raise EmbeddingError(
                f"Unexpected embedding shape {normalized.shape}; expected "
                f"({len(formatted_texts)}, {self.expected_dim}).",
                status_code=500,
                code="EMBEDDING_DIM_MISMATCH",
            )

        return normalized.astype(np.float32).tolist()

    def embed_passages(self, chunk_contents, batch_size=None):
        """Generate normalized 384-dim embeddings for readable document chunks.

        Automatically prepends `passage: ` to every chunk text.
        """
        if not chunk_contents:
            return []
        formatted = [format_passage(text) for text in chunk_contents]
        return self._encode_formatted(formatted, batch_size=batch_size)

    def embed_query(self, query_text):
        """Generate a single normalized 384-dim embedding for a user search query.

        Reusable by the upcoming semantic/hybrid search phase.
        Automatically prepends `query: ` (never `passage:`).
        """
        formatted = [format_query(query_text)]
        return self._encode_formatted(formatted, batch_size=1)[0]
