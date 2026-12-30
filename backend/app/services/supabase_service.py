import base64
import json
import logging
from functools import lru_cache
from urllib.parse import urlparse
from supabase import Client, create_client

from app.utils.errors import AppError

logger = logging.getLogger(__name__)

_PLACEHOLDER_KEY_MARKERS = ("your-service-role-key", "placeholder", "changeme")
_PLACEHOLDER_URL_MARKERS = ("your-project-id", "placeholder", "changeme")
_NON_PRIVILEGED_KEY_TYPES = {"publishable_key", "anon_jwt"}


def _classify_key_type(key):
    """Classify a Supabase API key locally without exposing or logging it."""
    cleaned = (key or "").strip()
    if not cleaned:
        return "missing"
    if cleaned.startswith("sb_publishable_"):
        return "publishable_key"
    if cleaned.startswith("sb_secret_"):
        return "secret_key"
    parts = cleaned.split(".")
    if len(parts) == 3:
        try:
            padded = parts[1] + "=" * (-len(parts[1]) % 4)
            payload = json.loads(base64.urlsafe_b64decode(padded))
            role = payload.get("role")
            if role == "service_role":
                return "service_role_jwt"
            if role == "anon":
                return "anon_jwt"
        except Exception:
            pass
    return "unknown"


def _safe_error_meta(exc):
    """Extract only safe error category metadata (no credentials or raw messages)."""
    exc_type = type(exc).__name__
    code = getattr(exc, "code", None)
    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        if resp is not None:
            status = getattr(resp, "status_code", None)
    return {
        "error_type": exc_type,
        "code": str(code) if code is not None else None,
        "http_status": int(status) if isinstance(status, int) else None,
    }

BATCH_INSERT_SIZE = 100

DOCUMENT_SELECT_FIELDS = (
    "id, user_id, filename, storage_path, file_size, file_type, "
    "content_hash, upload_date, processing_status, predicted_category_id, "
    "title, author, page_count, chunk_count, word_count, is_scanned, "
    "processing_error, processed_at, "
    "embedding_status, embedded_chunk_count, embedding_model, "
    "embedding_error, embedded_at, created_at, "
    "categories(id, name, description)"
)


def get_supabase_config_status(config):
    """Validate Supabase configuration without exposing URLs or secrets."""
    url = (config.get("SUPABASE_URL") or "").strip()
    key = (config.get("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    raw_bucket = config.get("SUPABASE_STORAGE_BUCKET", "documents")
    bucket = (raw_bucket if isinstance(raw_bucket, str) else "").strip()

    if not url or not key:
        return "not_configured"
    lowered_url = url.lower()
    lowered_key = key.lower()
    if any(m in lowered_url for m in _PLACEHOLDER_URL_MARKERS) or any(
        m in lowered_key for m in _PLACEHOLDER_KEY_MARKERS
    ):
        return "not_configured"

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "invalid_config"

    if not bucket:
        return "invalid_config"

    return "configured"


def is_supabase_configured(config):
    """Return True if required Supabase server credentials are validly set."""
    return get_supabase_config_status(config) == "configured"


@lru_cache(maxsize=4)
def _build_client(url, service_role_key):
    return create_client(url, service_role_key)


class SupabaseService:
    """Wrapper around Supabase PostgreSQL and private Storage operations.

    Uses the private SUPABASE_SERVICE_ROLE_KEY strictly on the Flask backend.
    """

    def __init__(self, config):
        if not is_supabase_configured(config):
            raise AppError(
                "Supabase is not configured yet. Add SUPABASE_URL and "
                "SUPABASE_SERVICE_ROLE_KEY to backend/.env and restart Flask.",
                status_code=503,
                code="SUPABASE_NOT_CONFIGURED",
            )

        self.url = config["SUPABASE_URL"].strip()
        self.key = config["SUPABASE_SERVICE_ROLE_KEY"].strip()
        self.bucket = config.get("SUPABASE_STORAGE_BUCKET", "documents").strip()
        self.signed_url_expires_in = int(
            config.get("SUPABASE_SIGNED_URL_EXPIRES_IN", 300)
        )
        self.client: Client = _build_client(self.url, self.key)

    def verify_connection(self):
        """Perform read-only checks on Supabase PostgreSQL, Storage, and bucket.

        Never creates/modifies/deletes data and never exposes credentials or
        raw exception strings in the returned dictionary or logs.
        """
        key_type = _classify_key_type(self.key)
        is_non_privileged_key = key_type in _NON_PRIVILEGED_KEY_TYPES

        database_status = {
            "connected": False,
            "message": "Database check not completed.",
            "error_code": None,
        }
        try:
            self.client.table("categories").select("id").limit(1).execute()
            database_status = {
                "connected": True,
                "message": "Database query succeeded.",
                "error_code": None,
            }
            logger.info(
                "Supabase DB verification succeeded (key_type=%s)", key_type
            )
        except Exception as exc:
            meta = _safe_error_meta(exc)
            logger.warning(
                "Supabase DB verification failed "
                "(key_type=%s, error_type=%s, code=%s, http_status=%s)",
                key_type,
                meta["error_type"],
                meta["code"],
                meta["http_status"],
            )
            if is_non_privileged_key:
                database_status = {
                    "connected": False,
                    "message": (
                        "SUPABASE_SERVICE_ROLE_KEY appears to be a publishable/anon "
                        "key instead of the secret/service_role key. Replace it in "
                        "backend/.env with your Secret key (sb_secret_...) or legacy "
                        "service_role JWT and restart Flask."
                    ),
                    "error_code": "INVALID_KEY_PRIVILEGE",
                }
            else:
                database_status = {
                    "connected": False,
                    "message": (
                        "Unable to query Supabase PostgreSQL. Verify credentials "
                        "and confirm database migrations have been applied."
                    ),
                    "error_code": "DATABASE_UNAVAILABLE",
                }

        storage_status = {
            "connected": False,
            "bucket_exists": False,
            "bucket_private": None,
            "message": "Storage check not completed.",
            "error_code": None,
        }
        try:
            buckets = self.client.storage.list_buckets() or []
            matched_bucket = None
            for bucket_obj in buckets:
                if isinstance(bucket_obj, dict):
                    b_name = bucket_obj.get("name") or bucket_obj.get("id")
                    b_public = bucket_obj.get("public")
                else:
                    b_name = getattr(bucket_obj, "name", None) or getattr(
                        bucket_obj, "id", None
                    )
                    b_public = getattr(bucket_obj, "public", None)
                if b_name == self.bucket:
                    matched_bucket = {"name": b_name, "public": b_public}
                    break

            logger.info(
                "Supabase Storage verification checked "
                "(key_type=%s, buckets_returned=%d, target_found=%s)",
                key_type,
                len(buckets),
                matched_bucket is not None,
            )

            if matched_bucket is None:
                if is_non_privileged_key and len(buckets) == 0:
                    storage_status = {
                        "connected": True,
                        "bucket_exists": False,
                        "bucket_private": None,
                        "message": (
                            f"Supabase Storage is reachable, but bucket "
                            f"'{self.bucket}' cannot be listed with a publishable/anon "
                            f"key. Use the secret/service_role key in backend/.env."
                        ),
                        "error_code": "INVALID_KEY_PRIVILEGE",
                    }
                else:
                    storage_status = {
                        "connected": True,
                        "bucket_exists": False,
                        "bucket_private": None,
                        "message": (
                            f"Supabase Storage is reachable, but bucket "
                            f"'{self.bucket}' does not exist."
                        ),
                        "error_code": "BUCKET_NOT_FOUND",
                    }
            else:
                is_private = (
                    None
                    if matched_bucket["public"] is None
                    else not bool(matched_bucket["public"])
                )
                storage_status = {
                    "connected": True,
                    "bucket_exists": True,
                    "bucket_private": is_private,
                    "message": (
                        f"Storage bucket '{self.bucket}' is available"
                        + (
                            " (private)."
                            if is_private is True
                            else " (warning: bucket is public)."
                            if is_private is False
                            else "."
                        )
                    ),
                    "error_code": None,
                }
        except Exception as exc:
            meta = _safe_error_meta(exc)
            logger.warning(
                "Supabase Storage verification failed "
                "(key_type=%s, error_type=%s, code=%s, http_status=%s)",
                key_type,
                meta["error_type"],
                meta["code"],
                meta["http_status"],
            )
            storage_status = {
                "connected": False,
                "bucket_exists": False,
                "bucket_private": None,
                "message": "Unable to reach Supabase Storage.",
                "error_code": "STORAGE_UNAVAILABLE",
            }

        db_ok = database_status["connected"]
        storage_ok = storage_status["connected"]
        bucket_ok = storage_status["bucket_exists"]

        if db_ok and storage_ok and bucket_ok:
            overall = "ready"
        elif db_ok and storage_ok and not bucket_ok:
            overall = "missing_bucket"
        elif db_ok or storage_ok:
            overall = "degraded"
        else:
            overall = "unavailable"

        return {
            "configured": True,
            "config_status": "configured",
            "key_type": key_type,
            "status": overall,
            "bucket_name": self.bucket,
            "database": database_status,
            "storage": storage_status,
        }

    # ------------------------------------------------------------------
    # Categories
    # ------------------------------------------------------------------
    def list_categories(self):
        try:
            response = (
                self.client.table("categories")
                .select("id, name, description")
                .order("name")
                .execute()
            )
            return response.data or []
        except Exception as exc:
            raise AppError(
                f"Failed to load categories from database: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def upsert_category(self, name, description=None):
        """Find or insert a category by exact name and return {id, name, description}."""
        clean_name = (name or "").strip()
        if not clean_name:
            raise AppError(
                "Category name cannot be empty.",
                status_code=400,
                code="INVALID_CATEGORY",
            )
        try:
            existing = (
                self.client.table("categories")
                .select("id, name, description")
                .eq("name", clean_name)
                .limit(1)
                .execute()
            )
            rows = existing.data or []
            if rows:
                return rows[0]

            payload = {"name": clean_name}
            if description is not None:
                payload["description"] = str(description).strip() or None
            inserted = (
                self.client.table("categories")
                .upsert(payload, on_conflict="name")
                .execute()
            )
            ins_rows = inserted.data or []
            if ins_rows:
                return ins_rows[0]

            # Fallback re-fetch if upsert returned empty data
            refetched = (
                self.client.table("categories")
                .select("id, name, description")
                .eq("name", clean_name)
                .limit(1)
                .execute()
            )
            return (refetched.data or [None])[0]
        except Exception as exc:
            raise AppError(
                f"Failed to upsert category '{clean_name}': {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def insert_classification_result(
        self,
        document_id,
        predicted_category_id,
        confidence=None,
        is_manual_override=False,
    ):
        """Insert a classification history row into `classification_results`."""
        try:
            payload = {
                "document_id": document_id,
                "predicted_category_id": predicted_category_id,
                "confidence": confidence,
                "is_manual_override": bool(is_manual_override),
            }
            response = (
                self.client.table("classification_results")
                .insert(payload)
                .execute()
            )
            rows = response.data or []
            return rows[0] if rows else payload
        except Exception as exc:
            raise AppError(
                f"Failed to save classification result: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    # ------------------------------------------------------------------
    # Documents Metadata (PostgreSQL)
    # ------------------------------------------------------------------
    def find_document_by_hash(self, content_hash, user_id=None):
        """Check whether an identical PDF (same SHA-256) is already uploaded."""
        try:
            query = (
                self.client.table("documents")
                .select("id, filename, upload_date")
                .eq("content_hash", content_hash)
            )
            if user_id:
                query = query.eq("user_id", user_id)
            response = query.limit(1).execute()
            rows = response.data or []
            return rows[0] if rows else None
        except Exception as exc:
            raise AppError(
                f"Database error while checking for duplicates: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def insert_document(self, record):
        try:
            response = (
                self.client.table("documents")
                .insert(record)
                .execute()
            )
            rows = response.data or []
            if not rows:
                raise AppError(
                    "Database did not return the created document record.",
                    status_code=502,
                    code="DATABASE_INSERT_FAILED",
                )
            return rows[0]
        except AppError:
            raise
        except Exception as exc:
            message = str(exc)
            if "23505" in message or "duplicate key" in message.lower():
                raise AppError(
                    "A duplicate document already exists in the library.",
                    status_code=409,
                    code="DUPLICATE_DOCUMENT",
                ) from exc
            raise AppError(
                f"Failed to save document metadata: {message}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def update_document(self, doc_id, updates, user_id=None):
        """Update document metadata/status fields and return serialized record."""
        try:
            query = self.client.table("documents").update(updates).eq("id", doc_id)
            if user_id:
                query = query.eq("user_id", user_id)
            response = query.execute()
            rows = response.data or []
            if not rows:
                raise AppError(
                    "Document not found for update.",
                    status_code=404,
                    code="DOCUMENT_NOT_FOUND",
                )
            return self._serialize_document(rows[0])
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                f"Failed to update document metadata: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def list_documents(self, search=None, category_id=None, status=None, user_id=None):
        try:
            query = self.client.table("documents").select(DOCUMENT_SELECT_FIELDS)
            if user_id:
                query = query.eq("user_id", user_id)
            if status:
                query = query.eq("processing_status", status)
            if category_id:
                query = query.eq("predicted_category_id", category_id)
            if search:
                query = query.ilike("filename", f"%{search.strip()}%")

            response = query.order("upload_date", desc=True).execute()
            return [self._serialize_document(row) for row in (response.data or [])]
        except Exception as exc:
            raise AppError(
                f"Failed to fetch documents from database: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def get_document(self, doc_id, user_id=None):
        try:
            query = (
                self.client.table("documents")
                .select(DOCUMENT_SELECT_FIELDS)
                .eq("id", doc_id)
            )
            if user_id:
                query = query.eq("user_id", user_id)
            response = query.limit(1).execute()
            rows = response.data or []
            if not rows:
                raise AppError(
                    "Document not found.",
                    status_code=404,
                    code="DOCUMENT_NOT_FOUND",
                )
            return self._serialize_document(rows[0])
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                f"Failed to retrieve document: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def delete_document_record(self, doc_id, user_id=None):
        try:
            query = self.client.table("documents").delete().eq("id", doc_id)
            if user_id:
                query = query.eq("user_id", user_id)
            response = query.execute()
            return bool(response.data)
        except Exception as exc:
            raise AppError(
                f"Failed to delete document record: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    # ------------------------------------------------------------------
    # Document Pages & Chunks (Phase 3)
    # ------------------------------------------------------------------
    def clear_document_pages_and_chunks(self, doc_id):
        """Remove derived pages and chunks for a document without touching the PDF."""
        try:
            self.client.table("document_chunks").delete().eq("document_id", doc_id).execute()
            self.client.table("document_pages").delete().eq("document_id", doc_id).execute()
        except Exception as exc:
            raise AppError(
                f"Failed to clear previous pages/chunks: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def _batch_insert(self, table_name, rows):
        for i in range(0, len(rows), BATCH_INSERT_SIZE):
            batch = rows[i : i + BATCH_INSERT_SIZE]
            self.client.table(table_name).insert(batch).execute()

    def replace_document_pages_and_chunks(self, doc_id, page_rows, chunk_rows):
        """Idempotently replace a document's extracted pages and chunks.

        Clears prior rows first, inserts in batches, and cleans up partial rows
        if any insert batch fails so incomplete records are never left behind.
        """
        self.clear_document_pages_and_chunks(doc_id)
        try:
            if page_rows:
                self._batch_insert("document_pages", page_rows)
            if chunk_rows:
                self._batch_insert("document_chunks", chunk_rows)
        except Exception as exc:
            try:
                self.clear_document_pages_and_chunks(doc_id)
            except Exception:
                pass
            raise AppError(
                f"Failed to save extracted pages and chunks: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def list_document_pages(self, doc_id):
        try:
            response = (
                self.client.table("document_pages")
                .select(
                    "id, document_id, page_number, extracted_text, "
                    "word_count, has_text, extraction_warning, created_at"
                )
                .eq("document_id", doc_id)
                .order("page_number")
                .execute()
            )
            return response.data or []
        except Exception as exc:
            raise AppError(
                f"Failed to fetch document pages: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def list_document_chunks(self, doc_id):
        try:
            response = (
                self.client.table("document_chunks")
                .select(
                    "id, document_id, chunk_index, content, processed_text, "
                    "page_start, page_end, word_count, faiss_id, "
                    "embedding_model, embedding_dim, embedded_at, created_at"
                )
                .eq("document_id", doc_id)
                .order("chunk_index")
                .execute()
            )
            return response.data or []
        except Exception as exc:
            raise AppError(
                f"Failed to fetch document chunks: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def save_chunk_embeddings(self, doc_id, embedding_updates):
        """Update existing chunk rows IN PLACE with their 384-dim vectors.

        Never inserts duplicate chunk rows and never overwrites `content`
        or `processed_text`.
        """
        try:
            for item in embedding_updates:
                (
                    self.client.table("document_chunks")
                    .update(
                        {
                            "embedding": item["embedding"],
                            "embedding_model": item["embedding_model"],
                            "embedding_dim": item["embedding_dim"],
                            "embedded_at": item["embedded_at"],
                        }
                    )
                    .eq("id", item["id"])
                    .eq("document_id", doc_id)
                    .execute()
                )
        except Exception as exc:
            raise AppError(
                f"Failed to save chunk embeddings to database: {exc}",
                status_code=502,
                code="EMBEDDING_DB_SAVE_FAILED",
            ) from exc

    # ------------------------------------------------------------------
    # Vector Index & Semantic Search Queries (Phase 5)
    # ------------------------------------------------------------------
    def count_embedded_chunks(self):
        """Return count of chunks currently holding non-null embeddings."""
        try:
            response = (
                self.client.table("document_chunks")
                .select("id", count="exact")
                .not_.is_("embedding", "null")
                .execute()
            )
            if response.count is not None:
                return int(response.count)
            return len(response.data or [])
        except Exception as exc:
            raise AppError(
                f"Failed to count embedded chunks: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def fetch_all_embedded_chunks(self, page_size=500):
        """Fetch all chunk embeddings and lightweight metadata for FAISS rebuilding."""
        records = []
        offset = 0
        try:
            while True:
                response = (
                    self.client.table("document_chunks")
                    .select(
                        "id, document_id, chunk_index, page_start, page_end, "
                        "embedding, embedding_model, "
                        "documents(id, predicted_category_id)"
                    )
                    .not_.is_("embedding", "null")
                    .order("id")
                    .range(offset, offset + page_size - 1)
                    .execute()
                )
                rows = response.data or []
                if not rows:
                    break

                for row in rows:
                    doc = row.get("documents")
                    if not isinstance(doc, dict):
                        # Skip orphaned chunks whose parent document no longer exists
                        continue
                    records.append(
                        {
                            "chunk_id": row["id"],
                            "document_id": row["document_id"],
                            "chunk_index": row.get("chunk_index", 0),
                            "page_start": row.get("page_start", 1),
                            "page_end": row.get("page_end", row.get("page_start", 1)),
                            "category_id": doc.get("predicted_category_id"),
                            "embedding": row.get("embedding"),
                            "embedding_model": row.get("embedding_model"),
                        }
                    )

                if len(rows) < page_size:
                    break
                offset += page_size

            return records
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                f"Failed to load stored embeddings from Supabase: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def get_chunks_with_documents_by_ids(self, chunk_ids):
        """Fetch original readable chunk content & document metadata by chunk UUIDs."""
        if not chunk_ids:
            return {}
        try:
            response = (
                self.client.table("document_chunks")
                .select(
                    "id, document_id, chunk_index, content, page_start, page_end, "
                    "word_count, embedding_model, "
                    "documents(id, filename, title, author, predicted_category_id, "
                    "processing_status, categories(id, name, description))"
                )
                .in_("id", list(chunk_ids))
                .execute()
            )
            hydrated = {}
            for row in response.data or []:
                doc = row.get("documents")
                if not isinstance(doc, dict):
                    continue
                category = doc.get("categories")
                hydrated[row["id"]] = {
                    "id": row["id"],
                    "document_id": row["document_id"],
                    "chunk_index": row.get("chunk_index", 0),
                    "content": row.get("content") or "",
                    "page_start": row.get("page_start"),
                    "page_end": row.get("page_end"),
                    "word_count": row.get("word_count", 0),
                    "embedding_model": row.get("embedding_model"),
                    "document": {
                        "id": doc["id"],
                        "filename": doc.get("filename"),
                        "title": doc.get("title"),
                        "author": doc.get("author"),
                        "predicted_category_id": doc.get("predicted_category_id"),
                        "processing_status": doc.get("processing_status"),
                        "category": (
                            {
                                "id": category["id"],
                                "name": category["name"],
                                "description": category.get("description"),
                            }
                            if isinstance(category, dict)
                            else None
                        ),
                    },
                }
            return hydrated
        except Exception as exc:
            raise AppError(
                f"Failed to retrieve matching chunks from database: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    # ------------------------------------------------------------------
    # BM25 Keyword Index Queries (Phase 6)
    # ------------------------------------------------------------------
    def count_bm25_chunks(self):
        """Return count of chunks containing non-empty `processed_text`."""
        try:
            response = (
                self.client.table("document_chunks")
                .select("id", count="exact")
                .neq("processed_text", "")
                .execute()
            )
            if response.count is not None:
                return int(response.count)
            return len(response.data or [])
        except Exception as exc:
            raise AppError(
                f"Failed to count BM25-eligible chunks: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    def fetch_all_chunks_for_bm25(self, page_size=500):
        """Fetch chunk `processed_text` and lightweight metadata for BM25 rebuilding.

        Never selects original `content` here because BM25 strictly indexes
        `processed_text`.
        """
        records = []
        offset = 0
        try:
            while True:
                response = (
                    self.client.table("document_chunks")
                    .select(
                        "id, document_id, chunk_index, page_start, page_end, "
                        "processed_text, "
                        "documents(id, predicted_category_id)"
                    )
                    .neq("processed_text", "")
                    .order("id")
                    .range(offset, offset + page_size - 1)
                    .execute()
                )
                rows = response.data or []
                if not rows:
                    break

                for row in rows:
                    doc = row.get("documents")
                    if not isinstance(doc, dict):
                        continue
                    processed = (row.get("processed_text") or "").strip()
                    if not processed:
                        continue
                    records.append(
                        {
                            "chunk_id": row["id"],
                            "document_id": row["document_id"],
                            "chunk_index": row.get("chunk_index", 0),
                            "page_start": row.get("page_start", 1),
                            "page_end": row.get("page_end", row.get("page_start", 1)),
                            "category_id": doc.get("predicted_category_id"),
                            "processed_text": processed,
                        }
                    )

                if len(rows) < page_size:
                    break
                offset += page_size

            return records
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                f"Failed to load chunks for BM25 indexing: {exc}",
                status_code=502,
                code="DATABASE_ERROR",
            ) from exc

    # ------------------------------------------------------------------
    # Private Storage Bucket Operations
    # ------------------------------------------------------------------
    def upload_pdf_to_storage(self, storage_path, file_bytes):
        try:
            self.client.storage.from_(self.bucket).upload(
                path=storage_path,
                file=file_bytes,
                file_options={
                    "content-type": "application/pdf",
                    "upsert": "false",
                },
            )
        except Exception as exc:
            raise AppError(
                f"Failed to upload PDF to Supabase Storage bucket '{self.bucket}': {exc}",
                status_code=502,
                code="STORAGE_UPLOAD_FAILED",
            ) from exc

    def download_pdf_from_storage(self, storage_path):
        try:
            data = self.client.storage.from_(self.bucket).download(storage_path)
            if not data:
                raise AppError(
                    "Downloaded PDF file from Storage is empty.",
                    status_code=502,
                    code="STORAGE_DOWNLOAD_FAILED",
                )
            return data
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                f"Failed to download PDF from Supabase Storage: {exc}",
                status_code=502,
                code="STORAGE_DOWNLOAD_FAILED",
            ) from exc

    def remove_from_storage(self, storage_path):
        try:
            self.client.storage.from_(self.bucket).remove([storage_path])
        except Exception as exc:
            raise AppError(
                f"Failed to remove file from Supabase Storage: {exc}",
                status_code=502,
                code="STORAGE_DELETE_FAILED",
            ) from exc

    def create_signed_url(self, storage_path, expires_in=None, download_filename=None):
        ttl = int(expires_in or self.signed_url_expires_in)
        try:
            options = {"download": download_filename} if download_filename else None
            result = (
                self.client.storage.from_(self.bucket).create_signed_url(
                    storage_path, ttl, options
                )
                if options
                else self.client.storage.from_(self.bucket).create_signed_url(
                    storage_path, ttl
                )
            )

            signed_url = None
            if isinstance(result, dict):
                signed_url = result.get("signedURL") or result.get("signedUrl")
            if not signed_url:
                raise AppError(
                    "Supabase Storage did not return a signed URL.",
                    status_code=502,
                    code="SIGNED_URL_FAILED",
                )

            return {
                "signed_url": signed_url,
                "expires_in": ttl,
            }
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                f"Failed to generate signed URL: {exc}",
                status_code=502,
                code="SIGNED_URL_FAILED",
            ) from exc

    # ------------------------------------------------------------------
    # Serialization helper
    # ------------------------------------------------------------------
    @staticmethod
    def _serialize_document(row):
        category = row.get("categories")
        return {
            "id": row["id"],
            "user_id": row.get("user_id"),
            "filename": row["filename"],
            "storage_path": row["storage_path"],
            "file_size": row["file_size"],
            "file_type": row["file_type"],
            "upload_date": row.get("upload_date"),
            "processing_status": row.get("processing_status", "uploaded"),
            "predicted_category_id": row.get("predicted_category_id"),
            "category": (
                {
                    "id": category["id"],
                    "name": category["name"],
                    "description": category.get("description"),
                }
                if isinstance(category, dict)
                else None
            ),
            # Phase 3 processing metadata
            "title": row.get("title"),
            "author": row.get("author"),
            "page_count": row.get("page_count") or 0,
            "chunk_count": row.get("chunk_count") or 0,
            "word_count": row.get("word_count") or 0,
            "is_scanned": bool(row.get("is_scanned", False)),
            "processing_error": row.get("processing_error"),
            "processed_at": row.get("processed_at"),
            # Phase 4 embedding metadata
            "embedding_status": row.get("embedding_status") or "not_generated",
            "embedded_chunk_count": row.get("embedded_chunk_count") or 0,
            "embedding_model": row.get("embedding_model"),
            "embedding_error": row.get("embedding_error"),
            "embedded_at": row.get("embedded_at"),
            "created_at": row.get("created_at"),
        }


def check_supabase_connection(config):
    """Safely verify Supabase configuration, database, Storage, and bucket.

    Returns a sanitized status dictionary without ever exposing credentials,
    URLs, or raw SDK tracebacks.
    """
    bucket = (
        config["SUPABASE_STORAGE_BUCKET"]
        if "SUPABASE_STORAGE_BUCKET" in config and config["SUPABASE_STORAGE_BUCKET"] is not None
        else "documents"
    ).strip()
    config_status = get_supabase_config_status(config)

    if config_status != "configured":
        message = (
            "Supabase is not configured. Add SUPABASE_URL and "
            "SUPABASE_SERVICE_ROLE_KEY to backend/.env and restart Flask."
            if config_status == "not_configured"
            else "Supabase configuration is invalid. Verify SUPABASE_URL uses "
            "http(s):// and SUPABASE_STORAGE_BUCKET is non-empty."
        )
        return {
            "configured": False,
            "config_status": config_status,
            "status": config_status,
            "bucket_name": bucket or None,
            "database": {
                "connected": False,
                "message": message,
                "error_code": (
                    "SUPABASE_NOT_CONFIGURED"
                    if config_status == "not_configured"
                    else "SUPABASE_INVALID_CONFIG"
                ),
            },
            "storage": {
                "connected": False,
                "bucket_exists": False,
                "bucket_private": None,
                "message": message,
                "error_code": (
                    "SUPABASE_NOT_CONFIGURED"
                    if config_status == "not_configured"
                    else "SUPABASE_INVALID_CONFIG"
                ),
            },
        }

    try:
        service = SupabaseService(config)
        return service.verify_connection()
    except Exception:
        return {
            "configured": True,
            "config_status": "configured",
            "status": "unavailable",
            "bucket_name": bucket or None,
            "database": {
                "connected": False,
                "message": "Failed to initialize Supabase client.",
                "error_code": "SUPABASE_INIT_FAILED",
            },
            "storage": {
                "connected": False,
                "bucket_exists": False,
                "bucket_private": None,
                "message": "Failed to initialize Supabase client.",
                "error_code": "SUPABASE_INIT_FAILED",
            },
        }
