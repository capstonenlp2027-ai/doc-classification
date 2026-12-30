from datetime import datetime, timezone
import json
import os
import threading

import faiss
import numpy as np

from app.services.embedding_service import DEFAULT_EMBEDDING_DIM, DEFAULT_MODEL_NAME
from app.utils.errors import AppError

INDEX_FILENAME = "faiss.index"
METADATA_FILENAME = "faiss_metadata.json"


def parse_pgvector(raw_value):
    """Parse a pgvector column returned by Supabase into a Python float list.

    Supabase/PostgREST returns `vector(384)` as either a JSON-like string
    (e.g. `"[0.01,-0.02,...]"`) or a list of floats.
    """
    if raw_value is None:
        return None
    if isinstance(raw_value, np.ndarray):
        return raw_value.astype(np.float32).tolist()
    if isinstance(raw_value, (list, tuple)):
        return [float(x) for x in raw_value]
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [float(x) for x in parsed]
        except Exception:
            pass
        # Fallback for bracketed comma-separated format
        if text.startswith("[") and text.endswith("]"):
            inner = text[1:-1].strip()
            if not inner:
                return []
            return [float(part.strip()) for part in inner.split(",")]
    return None


def validate_and_normalize_vector(vector, expected_dim=DEFAULT_EMBEDDING_DIM):
    """Validate dimension and return an L2-normalized 1D float32 numpy array."""
    if vector is None:
        raise AppError(
            "Embedding vector cannot be None.",
            status_code=400,
            code="INVALID_VECTOR",
        )
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.shape != (expected_dim,):
        raise AppError(
            f"Vector dimension mismatch: got {arr.shape[0]}, expected {expected_dim}.",
            status_code=400,
            code="VECTOR_DIM_MISMATCH",
        )
    if not np.all(np.isfinite(arr)):
        raise AppError(
            "Embedding vector contains NaN or infinite values.",
            status_code=400,
            code="INVALID_VECTOR_VALUES",
        )
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise AppError(
            "Embedding vector has zero norm and cannot be used for cosine similarity.",
            status_code=400,
            code="ZERO_NORM_VECTOR",
        )
    return (arr / norm).astype(np.float32)


class FaissIndexService:
    """Persistent FAISS IndexFlatIP service for exact cosine similarity search.

    - Uses `faiss.IndexFlatIP(384)` (inner product == cosine similarity for
      L2-normalized E5 vectors).
    - Persists `faiss.index` and `faiss_metadata.json` strictly inside
      `backend/data/indexes/` (never exposed to the frontend).
    - Maintains explicit position-to-chunk_id mapping (`chunk_ids[pos]`),
      never assuming FAISS positions match database row IDs.
    - Supabase PostgreSQL remains the single persistent source of truth; the
      index can be rebuilt at any time.
    """

    _global_lock = threading.Lock()
    _instances = {}

    def __init__(
        self,
        index_dir,
        dimension=DEFAULT_EMBEDDING_DIM,
        model_name=DEFAULT_MODEL_NAME,
    ):
        self.index_dir = os.path.abspath(index_dir)
        self.index_path = os.path.join(self.index_dir, INDEX_FILENAME)
        self.metadata_path = os.path.join(self.index_dir, METADATA_FILENAME)
        self.dimension = int(dimension)
        self.model_name = model_name

        self._lock = threading.RLock()
        self._index = None
        self._chunk_ids = []  # FAISS vector position i -> chunk UUID
        self._entries = {}    # chunk_id -> { chunk_id, document_id, chunk_index, page_start, page_end, category_id }
        self._built_at = None
        self._loaded_mtime = None

    @classmethod
    def from_config(cls, config):
        """Return a shared singleton instance keyed by index directory & dimension."""
        index_dir = os.path.abspath(config["FAISS_INDEX_DIR"])
        dim = int(config.get("EMBEDDING_DIM", DEFAULT_EMBEDDING_DIM))
        model_name = config.get("EMBEDDING_MODEL", DEFAULT_MODEL_NAME)
        cache_key = (index_dir, dim)

        with cls._global_lock:
            if cache_key not in cls._instances:
                cls._instances[cache_key] = cls(
                    index_dir=index_dir,
                    dimension=dim,
                    model_name=model_name,
                )
            else:
                cls._instances[cache_key].model_name = model_name
            return cls._instances[cache_key]

    @classmethod
    def clear_instances(cls):
        """Clear cached service singletons (primarily for tests)."""
        with cls._global_lock:
            cls._instances.clear()

    # ------------------------------------------------------------------
    # Persistence & Loading
    # ------------------------------------------------------------------
    def files_exist(self):
        return os.path.isfile(self.index_path) and os.path.isfile(self.metadata_path)

    def _current_file_mtime(self):
        if not self.files_exist():
            return None
        return (
            os.path.getmtime(self.index_path),
            os.path.getmtime(self.metadata_path),
        )

    def _ensure_loaded(self):
        """Load persisted index into memory, reloading if modified on disk."""
        with self._lock:
            if not self.files_exist():
                return False

            mtime = self._current_file_mtime()
            if self._index is not None and self._loaded_mtime == mtime:
                return True

            return self.load()

    def load(self):
        """Explicitly load `faiss.index` and `faiss_metadata.json` from disk."""
        with self._lock:
            if not self.files_exist():
                self._index = None
                self._chunk_ids = []
                self._entries = {}
                self._built_at = None
                self._loaded_mtime = None
                return False

            try:
                index = faiss.read_index(self.index_path)
                with open(self.metadata_path, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)
            except Exception as exc:
                raise AppError(
                    f"Failed to load persisted FAISS index: {exc}. "
                    "Please rebuild the index.",
                    status_code=500,
                    code="INDEX_CORRUPTED",
                ) from exc

            if index.d != self.dimension:
                raise AppError(
                    f"FAISS index dimension ({index.d}) does not match configured "
                    f"embedding dimension ({self.dimension}). Please rebuild the index.",
                    status_code=500,
                    code="INDEX_DIM_MISMATCH",
                )

            chunk_ids = meta.get("chunk_ids") or []
            if len(chunk_ids) != index.ntotal:
                raise AppError(
                    "FAISS index vector count does not match metadata mapping. "
                    "Please rebuild the index.",
                    status_code=500,
                    code="INDEX_METADATA_MISMATCH",
                )

            self._index = index
            self._chunk_ids = list(chunk_ids)
            self._entries = dict(meta.get("entries") or {})
            self._built_at = meta.get("built_at")
            if meta.get("model_name"):
                self._stored_model_name = meta["model_name"]
            self._loaded_mtime = self._current_file_mtime()
            return True

    def save(self):
        """Atomically persist the FAISS index and metadata mapping to disk."""
        with self._lock:
            if self._index is None:
                return

            os.makedirs(self.index_dir, exist_ok=True)
            tmp_index_path = self.index_path + ".tmp"
            tmp_meta_path = self.metadata_path + ".tmp"

            meta = {
                "dimension": self.dimension,
                "model_name": getattr(self, "_stored_model_name", self.model_name),
                "built_at": self._built_at or datetime.now(timezone.utc).isoformat(),
                "vector_count": int(self._index.ntotal),
                "chunk_ids": self._chunk_ids,
                "entries": self._entries,
            }

            faiss.write_index(self._index, tmp_index_path)
            with open(tmp_meta_path, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)

            os.replace(tmp_index_path, self.index_path)
            os.replace(tmp_meta_path, self.metadata_path)
            self._loaded_mtime = self._current_file_mtime()

    # ------------------------------------------------------------------
    # Build / Rebuild / Add / Remove
    # ------------------------------------------------------------------
    def _create_empty_index(self):
        return faiss.IndexFlatIP(self.dimension)

    def _normalize_entry(self, record):
        return {
            "chunk_id": str(record["chunk_id"]),
            "document_id": str(record["document_id"]),
            "chunk_index": int(record.get("chunk_index") or 0),
            "page_start": int(record.get("page_start") or 1),
            "page_end": int(record.get("page_end") or record.get("page_start") or 1),
            "category_id": (
                str(record["category_id"]) if record.get("category_id") else None
            ),
        }

    def build_from_records(self, records, model_name=None, persist=True):
        """Build a brand-new IndexFlatIP from Supabase chunk embedding records.

        Deduplicates by `chunk_id` and skips records with missing/invalid vectors,
        returning detailed counts.
        """
        with self._lock:
            index = self._create_empty_index()
            chunk_ids = []
            entries = {}
            seen = set()
            vectors_list = []
            skipped_invalid = 0
            duplicates_skipped = 0

            for rec in records or []:
                chunk_id = rec.get("chunk_id")
                doc_id = rec.get("document_id")
                if not chunk_id or not doc_id:
                    skipped_invalid += 1
                    continue

                chunk_id = str(chunk_id)
                if chunk_id in seen:
                    duplicates_skipped += 1
                    continue

                raw_vec = parse_pgvector(rec.get("embedding"))
                try:
                    norm_vec = validate_and_normalize_vector(
                        raw_vec, expected_dim=self.dimension
                    )
                except AppError:
                    skipped_invalid += 1
                    continue

                seen.add(chunk_id)
                vectors_list.append(norm_vec)
                chunk_ids.append(chunk_id)
                entries[chunk_id] = self._normalize_entry(rec)

            if vectors_list:
                matrix = np.vstack(vectors_list).astype(np.float32)
                index.add(matrix)

            self._index = index
            self._chunk_ids = chunk_ids
            self._entries = entries
            self._built_at = datetime.now(timezone.utc).isoformat()
            self._stored_model_name = model_name or self.model_name

            if persist:
                self.save()

            unique_docs = {e["document_id"] for e in entries.values()}
            return {
                "indexed_chunks": int(index.ntotal),
                "indexed_documents": len(unique_docs),
                "skipped_invalid": skipped_invalid,
                "duplicates_skipped": duplicates_skipped,
                "dimension": self.dimension,
                "model_name": self._stored_model_name,
                "built_at": self._built_at,
            }

    def add_embeddings(self, records, persist=True):
        """Add new chunk embeddings (or replace existing chunk IDs without duplicates)."""
        if not records:
            return {"added": 0, "replaced": 0, "total_vectors": self.vector_count}

        with self._lock:
            if self._index is None:
                if not self._ensure_loaded():
                    self._index = self._create_empty_index()
                    self._chunk_ids = []
                    self._entries = {}
                    self._built_at = datetime.now(timezone.utc).isoformat()
                    self._stored_model_name = self.model_name

            existing_set = set(self._chunk_ids)
            incoming_ids = {str(r["chunk_id"]) for r in records if r.get("chunk_id")}
            has_overlap = bool(existing_set.intersection(incoming_ids))

            if has_overlap:
                # Reconstruct existing vectors we are keeping, then append fresh incoming ones
                kept_records = []
                for pos, cid in enumerate(self._chunk_ids):
                    if cid in incoming_ids:
                        continue
                    vec = self._index.reconstruct(pos)
                    entry = dict(self._entries[cid])
                    entry["embedding"] = vec
                    kept_records.append(entry)

                merged = kept_records + list(records)
                replaced_count = len(existing_set.intersection(incoming_ids))
                self.build_from_records(
                    merged,
                    model_name=getattr(self, "_stored_model_name", self.model_name),
                    persist=persist,
                )
                return {
                    "added": len(incoming_ids) - replaced_count,
                    "replaced": replaced_count,
                    "total_vectors": int(self._index.ntotal),
                }

            # Pure append path (fast)
            vectors_list = []
            new_ids = []
            new_entries = {}
            seen_batch = set()

            for rec in records:
                cid = rec.get("chunk_id")
                doc_id = rec.get("document_id")
                if not cid or not doc_id:
                    continue
                cid = str(cid)
                if cid in seen_batch:
                    continue
                raw_vec = parse_pgvector(rec.get("embedding"))
                norm_vec = validate_and_normalize_vector(
                    raw_vec, expected_dim=self.dimension
                )
                seen_batch.add(cid)
                vectors_list.append(norm_vec)
                new_ids.append(cid)
                new_entries[cid] = self._normalize_entry(rec)

            if vectors_list:
                matrix = np.vstack(vectors_list).astype(np.float32)
                self._index.add(matrix)
                self._chunk_ids.extend(new_ids)
                self._entries.update(new_entries)
                self._built_at = datetime.now(timezone.utc).isoformat()
                if persist:
                    self.save()

            return {
                "added": len(new_ids),
                "replaced": 0,
                "total_vectors": int(self._index.ntotal),
            }

    def remove_document(self, document_id, persist=True):
        """Remove all vectors belonging to a deleted/reprocessed document."""
        doc_id_str = str(document_id)
        with self._lock:
            if self._index is None and not self._ensure_loaded():
                return {"removed": 0, "total_vectors": 0}

            kept_records = []
            removed = 0
            for pos, cid in enumerate(self._chunk_ids):
                entry = self._entries.get(cid)
                if not entry or entry.get("document_id") == doc_id_str:
                    removed += 1
                    continue
                vec = self._index.reconstruct(pos)
                rec = dict(entry)
                rec["embedding"] = vec
                kept_records.append(rec)

            if removed > 0:
                self.build_from_records(
                    kept_records,
                    model_name=getattr(self, "_stored_model_name", self.model_name),
                    persist=persist,
                )

            return {"removed": removed, "total_vectors": int(self._index.ntotal)}

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    @property
    def vector_count(self):
        with self._lock:
            if self._index is None:
                return 0
            return int(self._index.ntotal)

    def search(
        self,
        query_vector,
        top_k=5,
        document_id=None,
        category_id=None,
    ):
        """Search IndexFlatIP for top-k semantically similar chunks.

        When filters are supplied, expands the candidate pool across the index
        so filtering never produces artificially missing or misranked results.
        """
        if not isinstance(top_k, int) or top_k < 1:
            raise AppError(
                "top_k must be a positive integer.",
                status_code=400,
                code="INVALID_TOP_K",
            )

        norm_query = validate_and_normalize_vector(
            query_vector, expected_dim=self.dimension
        ).reshape(1, -1)

        with self._lock:
            if not self._ensure_loaded() and self._index is None:
                raise AppError(
                    "FAISS search index is not initialized yet. "
                    "Rebuild the index after generating document embeddings.",
                    status_code=404,
                    code="INDEX_NOT_INITIALIZED",
                )

            total = int(self._index.ntotal)
            if total == 0:
                raise AppError(
                    "FAISS search index is empty. Generate E5 embeddings for at least "
                    "one document and rebuild the index.",
                    status_code=422,
                    code="INDEX_EMPTY",
                )

            doc_filter = str(document_id) if document_id else None
            cat_filter = str(category_id) if category_id else None
            has_filter = bool(doc_filter or cat_filter)

            # With filters active, scan full index so no valid match is missed
            candidate_k = total if has_filter else min(total, top_k)

            scores, indices = self._index.search(norm_query, candidate_k)

            results = []
            for score, pos in zip(scores[0], indices[0]):
                if pos < 0 or pos >= len(self._chunk_ids):
                    continue
                chunk_id = self._chunk_ids[int(pos)]
                entry = self._entries.get(chunk_id)
                if not entry:
                    continue
                if doc_filter and entry.get("document_id") != doc_filter:
                    continue
                if cat_filter and entry.get("category_id") != cat_filter:
                    continue

                results.append(
                    {
                        "faiss_position": int(pos),
                        "chunk_id": chunk_id,
                        "document_id": entry["document_id"],
                        "page_start": entry.get("page_start"),
                        "page_end": entry.get("page_end"),
                        "category_id": entry.get("category_id"),
                        "similarity_score": round(float(score), 6),
                    }
                )
                if len(results) >= top_k:
                    break

            return results

    # ------------------------------------------------------------------
    # Status / Staleness Check
    # ------------------------------------------------------------------
    def get_status(self, db_embedded_chunk_count=None):
        """Return index initialization status, counts, and staleness diagnostics."""
        with self._lock:
            exists = self.files_exist()
            loaded = self._index is not None
            corrupted_error = None

            if exists and not loaded:
                try:
                    self.load()
                    loaded = self._index is not None
                except AppError as exc:
                    corrupted_error = exc.message

            vector_count = int(self._index.ntotal) if self._index is not None else 0
            doc_count = len({e["document_id"] for e in self._entries.values()})
            stored_model = getattr(self, "_stored_model_name", None)

            stale_reasons = []
            if corrupted_error:
                stale_reasons.append(corrupted_error)
            if not exists and not loaded:
                stale_reasons.append("Index files have not been built yet.")
            if stored_model and stored_model != self.model_name:
                stale_reasons.append(
                    f"Index model '{stored_model}' differs from configured '{self.model_name}'."
                )
            if (
                db_embedded_chunk_count is not None
                and db_embedded_chunk_count != vector_count
            ):
                stale_reasons.append(
                    f"Index has {vector_count} vector(s), while database has "
                    f"{db_embedded_chunk_count} embedded chunk(s)."
                )

            return {
                "initialized": bool(exists or loaded),
                "loaded": loaded,
                "empty": vector_count == 0,
                "stale": bool(stale_reasons),
                "stale_reasons": stale_reasons,
                "index_type": "IndexFlatIP",
                "metric": "cosine_similarity (inner product on L2-normalized vectors)",
                "dimension": self.dimension,
                "model_name": stored_model or self.model_name,
                "vector_count": vector_count,
                "document_count": doc_count,
                "db_embedded_chunk_count": db_embedded_chunk_count,
                "built_at": self._built_at,
                "index_location": "backend/data/indexes (private server storage)",
            }
