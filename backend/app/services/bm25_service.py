from datetime import datetime, timezone
import json
import os
import threading

from rank_bm25 import BM25Okapi

from app.utils.errors import AppError

BM25_STORE_FILENAME = "bm25_store.json"


def tokenize_processed_text(processed_text):
    """Split already-preprocessed NLTK text into clean BM25 tokens.

    Note: Does NOT re-run NLTK preprocessing — expects `document_chunks.processed_text`
    or the output of `text_preprocessor.preprocess_text()`.
    """
    if not processed_text or not isinstance(processed_text, str):
        return []
    return [tok for tok in processed_text.lower().split() if tok.strip()]


class Bm25IndexService:
    """Persistent BM25Okapi keyword search index built from `processed_text`.

    - Never uses original readable `content` for indexing.
    - Never regenerates NLTK preprocessing for stored chunks.
    - Maps BM25 corpus position `i` explicitly to Supabase `chunk_ids[i]`.
    - Persists safely as JSON (`bm25_store.json`, no unsafe pickle deserialization)
      inside `backend/data/indexes/` (private server folder, never exposed to browser).
    - Supabase PostgreSQL remains the single persistent source of truth.
    """

    _global_lock = threading.Lock()
    _instances = {}

    def __init__(self, index_dir):
        self.index_dir = os.path.abspath(index_dir)
        self.store_path = os.path.join(self.index_dir, BM25_STORE_FILENAME)

        self._lock = threading.RLock()
        self._bm25 = None
        self._tokenized_corpus = []  # Position i -> list[str]
        self._chunk_ids = []         # Position i -> Supabase chunk UUID
        self._entries = {}           # chunk_id -> lightweight metadata
        self._built_at = None
        self._loaded_mtime = None

    @classmethod
    def from_config(cls, config):
        """Return a shared singleton instance keyed by BM25 index directory."""
        index_dir = os.path.abspath(
            config.get("BM25_INDEX_DIR") or config["FAISS_INDEX_DIR"]
        )
        with cls._global_lock:
            if index_dir not in cls._instances:
                cls._instances[index_dir] = cls(index_dir=index_dir)
            return cls._instances[index_dir]

    @classmethod
    def clear_instances(cls):
        """Clear cached service singletons (primarily for automated tests)."""
        with cls._global_lock:
            cls._instances.clear()

    # ------------------------------------------------------------------
    # Persistence & Loading
    # ------------------------------------------------------------------
    def files_exist(self):
        return os.path.isfile(self.store_path)

    def _current_file_mtime(self):
        return os.path.getmtime(self.store_path) if self.files_exist() else None

    def _rebuild_bm25_object(self):
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def _ensure_loaded(self):
        with self._lock:
            if not self.files_exist():
                return False
            mtime = self._current_file_mtime()
            if self._loaded_mtime == mtime and self._chunk_ids is not None:
                return True
            return self.load()

    def load(self):
        """Load persisted BM25 store JSON and rebuild BM25Okapi in memory."""
        with self._lock:
            if not self.files_exist():
                self._bm25 = None
                self._tokenized_corpus = []
                self._chunk_ids = []
                self._entries = {}
                self._built_at = None
                self._loaded_mtime = None
                return False

            try:
                with open(self.store_path, "r", encoding="utf-8") as fh:
                    payload = json.load(fh)
            except Exception as exc:
                raise AppError(
                    f"Failed to load persisted BM25 index: {exc}. "
                    "Please rebuild the BM25 index.",
                    status_code=500,
                    code="BM25_INDEX_CORRUPTED",
                ) from exc

            chunk_ids = payload.get("chunk_ids") or []
            tokenized_corpus = payload.get("tokenized_corpus") or []
            if len(chunk_ids) != len(tokenized_corpus):
                raise AppError(
                    "BM25 index metadata mismatch: chunk_ids and corpus lengths differ. "
                    "Please rebuild the BM25 index.",
                    status_code=500,
                    code="BM25_METADATA_MISMATCH",
                )

            self._chunk_ids = list(chunk_ids)
            self._tokenized_corpus = [list(tokens) for tokens in tokenized_corpus]
            self._entries = dict(payload.get("entries") or {})
            self._built_at = payload.get("built_at")
            self._rebuild_bm25_object()
            self._loaded_mtime = self._current_file_mtime()
            return True

    def save(self):
        """Atomically persist BM25 corpus, chunk ID mapping, and metadata."""
        with self._lock:
            os.makedirs(self.index_dir, exist_ok=True)
            tmp_path = self.store_path + ".tmp"
            unique_docs = {e["document_id"] for e in self._entries.values()}

            payload = {
                "algorithm": "BM25Okapi",
                "built_at": self._built_at or datetime.now(timezone.utc).isoformat(),
                "chunk_count": len(self._chunk_ids),
                "document_count": len(unique_docs),
                "chunk_ids": self._chunk_ids,
                "tokenized_corpus": self._tokenized_corpus,
                "entries": self._entries,
            }

            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)

            os.replace(tmp_path, self.store_path)
            self._loaded_mtime = self._current_file_mtime()

    # ------------------------------------------------------------------
    # Build / Rebuild / Add / Remove
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_entry(record):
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

    def build_from_records(self, records, persist=True):
        """Build a fresh BM25Okapi index strictly from `processed_text` fields.

        Deduplicates by `chunk_id` and skips records with empty `processed_text`.
        """
        with self._lock:
            chunk_ids = []
            tokenized_corpus = []
            entries = {}
            seen = set()
            skipped_empty = 0
            duplicates_skipped = 0

            for rec in records or []:
                chunk_id = rec.get("chunk_id")
                doc_id = rec.get("document_id")
                if not chunk_id or not doc_id:
                    skipped_empty += 1
                    continue

                chunk_id = str(chunk_id)
                if chunk_id in seen:
                    duplicates_skipped += 1
                    continue

                tokens = tokenize_processed_text(rec.get("processed_text"))
                if not tokens:
                    skipped_empty += 1
                    continue

                seen.add(chunk_id)
                chunk_ids.append(chunk_id)
                tokenized_corpus.append(tokens)
                entries[chunk_id] = self._normalize_entry(rec)

            self._chunk_ids = chunk_ids
            self._tokenized_corpus = tokenized_corpus
            self._entries = entries
            self._built_at = datetime.now(timezone.utc).isoformat()
            self._rebuild_bm25_object()

            if persist:
                self.save()

            unique_docs = {e["document_id"] for e in entries.values()}
            return {
                "indexed_chunks": len(chunk_ids),
                "indexed_documents": len(unique_docs),
                "skipped_empty": skipped_empty,
                "duplicates_skipped": duplicates_skipped,
                "algorithm": "BM25Okapi",
                "built_at": self._built_at,
            }

    def add_chunks(self, records, persist=True):
        """Add new chunks or replace existing chunk IDs without duplicates."""
        if not records:
            return {
                "added": 0,
                "replaced": 0,
                "total_chunks": self.chunk_count,
            }

        with self._lock:
            if not self.files_exist() and self._bm25 is None and not self._chunk_ids:
                self._built_at = datetime.now(timezone.utc).isoformat()
            elif self._bm25 is None and self.files_exist():
                self._ensure_loaded()

            existing_map = {
                cid: (self._entries[cid], self._tokenized_corpus[pos])
                for pos, cid in enumerate(self._chunk_ids)
            }

            added = 0
            replaced = 0
            for rec in records:
                cid = rec.get("chunk_id")
                doc_id = rec.get("document_id")
                tokens = tokenize_processed_text(rec.get("processed_text"))
                if not cid or not doc_id or not tokens:
                    continue
                cid = str(cid)
                if cid in existing_map:
                    replaced += 1
                else:
                    added += 1
                existing_map[cid] = (self._normalize_entry(rec), tokens)

            self._chunk_ids = list(existing_map.keys())
            self._entries = {cid: pair[0] for cid, pair in existing_map.items()}
            self._tokenized_corpus = [existing_map[cid][1] for cid in self._chunk_ids]
            self._built_at = datetime.now(timezone.utc).isoformat()
            self._rebuild_bm25_object()

            if persist:
                self.save()

            return {
                "added": added,
                "replaced": replaced,
                "total_chunks": len(self._chunk_ids),
            }

    def remove_document(self, document_id, persist=True):
        """Remove all BM25 entries belonging to a deleted/reprocessed document."""
        doc_id_str = str(document_id)
        with self._lock:
            if not self._chunk_ids and not self._ensure_loaded():
                return {"removed": 0, "total_chunks": 0}

            new_ids = []
            new_corpus = []
            new_entries = {}
            removed = 0

            for pos, cid in enumerate(self._chunk_ids):
                entry = self._entries.get(cid)
                if not entry or entry.get("document_id") == doc_id_str:
                    removed += 1
                    continue
                new_ids.append(cid)
                new_corpus.append(self._tokenized_corpus[pos])
                new_entries[cid] = entry

            if removed > 0:
                self._chunk_ids = new_ids
                self._tokenized_corpus = new_corpus
                self._entries = new_entries
                self._built_at = datetime.now(timezone.utc).isoformat()
                self._rebuild_bm25_object()
                if persist:
                    self.save()

            return {"removed": removed, "total_chunks": len(self._chunk_ids)}

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    @property
    def chunk_count(self):
        with self._lock:
            return len(self._chunk_ids)

    def search(
        self,
        query_tokens,
        top_k=5,
        document_id=None,
        category_id=None,
    ):
        """Score corpus against preprocessed query tokens using BM25Okapi."""
        if not isinstance(top_k, int) or top_k < 1:
            raise AppError(
                "top_k must be a positive integer.",
                status_code=400,
                code="INVALID_TOP_K",
            )

        clean_tokens = [tok for tok in (query_tokens or []) if tok and tok.strip()]
        if not clean_tokens:
            return []

        with self._lock:
            if not self._ensure_loaded() and not self._chunk_ids and self._bm25 is None:
                raise AppError(
                    "BM25 keyword index is not initialized yet. "
                    "Click 'Rebuild BM25 Index' after processing your PDFs.",
                    status_code=404,
                    code="BM25_INDEX_NOT_INITIALIZED",
                )

            if self._bm25 is None or len(self._chunk_ids) == 0:
                raise AppError(
                    "BM25 keyword index is empty. Upload and process at least "
                    "one text PDF, then rebuild the BM25 index.",
                    status_code=422,
                    code="BM25_INDEX_EMPTY",
                )

            doc_filter = str(document_id) if document_id else None
            cat_filter = str(category_id) if category_id else None
            query_set = list(dict.fromkeys(clean_tokens))

            scores = self._bm25.get_scores(clean_tokens)

            candidates = []
            for pos, score in enumerate(scores):
                chunk_id = self._chunk_ids[pos]
                entry = self._entries.get(chunk_id)
                if not entry:
                    continue
                if doc_filter and entry.get("document_id") != doc_filter:
                    continue
                if cat_filter and entry.get("category_id") != cat_filter:
                    continue

                doc_token_set = set(self._tokenized_corpus[pos])
                matched_terms = [t for t in query_set if t in doc_token_set]
                if not matched_terms:
                    continue

                candidates.append(
                    {
                        "bm25_position": int(pos),
                        "chunk_id": chunk_id,
                        "document_id": entry["document_id"],
                        "page_start": entry.get("page_start"),
                        "page_end": entry.get("page_end"),
                        "category_id": entry.get("category_id"),
                        "bm25_score": round(float(score), 6),
                        "matched_terms": matched_terms,
                    }
                )

            # Sort descending by BM25 score, breaking ties by matched term count
            candidates.sort(
                key=lambda item: (item["bm25_score"], len(item["matched_terms"])),
                reverse=True,
            )
            return candidates[:top_k]

    # ------------------------------------------------------------------
    # Status / Staleness Check
    # ------------------------------------------------------------------
    def get_status(self, db_chunk_count=None):
        """Return BM25 index readiness, counts, and staleness diagnostics."""
        with self._lock:
            exists = self.files_exist()
            loaded = self._loaded_mtime is not None
            corrupted_error = None

            if exists and not loaded:
                try:
                    self.load()
                    loaded = self._loaded_mtime is not None
                except AppError as exc:
                    corrupted_error = exc.message

            indexed_count = len(self._chunk_ids)
            doc_count = len({e["document_id"] for e in self._entries.values()})

            stale_reasons = []
            if corrupted_error:
                stale_reasons.append(corrupted_error)
            if not exists and not loaded and indexed_count == 0:
                stale_reasons.append("BM25 index file has not been built yet.")
            if db_chunk_count is not None and db_chunk_count != indexed_count:
                stale_reasons.append(
                    f"BM25 index has {indexed_count} chunk(s), while database has "
                    f"{db_chunk_count} chunk(s) with processed_text."
                )

            return {
                "initialized": bool(exists or self._bm25 is not None),
                "loaded": loaded or self._bm25 is not None,
                "empty": indexed_count == 0,
                "stale": bool(stale_reasons),
                "stale_reasons": stale_reasons,
                "algorithm": "BM25Okapi",
                "source_field": "processed_text",
                "chunk_count": indexed_count,
                "document_count": doc_count,
                "db_chunk_count": db_chunk_count,
                "built_at": self._built_at,
                "index_location": "backend/data/indexes (private server storage)",
            }
