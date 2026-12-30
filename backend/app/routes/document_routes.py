import uuid

from flask import Blueprint, current_app, request

from app.routes.auth_middleware import get_current_user_id
from app.services.bm25_service import Bm25IndexService
from app.services.document_processor import (
    auto_classify_document,
    process_document_pipeline,
)
from app.services.embedding_pipeline import generate_document_embeddings
from app.services.embedding_service import EmbeddingService
from app.services.faiss_service import FaissIndexService
from app.services.keyword_search_service import rebuild_bm25_index
from app.services.semantic_search_service import rebuild_faiss_index
from app.services.supabase_service import SupabaseService
from app.utils.errors import AppError, success_response
from app.utils.validators import (
    build_storage_path,
    validate_pdf_upload,
    validate_uuid,
)

documents_bp = Blueprint("documents", __name__)


def _get_service():
    return SupabaseService(current_app.config)


def _sync_remove_from_faiss(document_id):
    """Best-effort removal of deleted/reprocessed document chunks from local indexes."""
    try:
        faiss_service = FaissIndexService.from_config(current_app.config)
        if faiss_service.files_exist():
            faiss_service.remove_document(document_id, persist=True)
    except Exception as exc:
        current_app.logger.warning(
            "Could not remove document %s from FAISS index: %s",
            document_id,
            exc,
        )
    try:
        bm25_service = Bm25IndexService.from_config(current_app.config)
        if bm25_service.files_exist():
            bm25_service.remove_document(document_id, persist=True)
    except Exception as exc:
        current_app.logger.warning(
            "Could not remove document %s from BM25 index: %s",
            document_id,
            exc,
        )


def _sync_rebuild_faiss():
    """Best-effort rebuild of local FAISS index from Supabase embeddings."""
    try:
        rebuild_faiss_index(
            supabase_service=_get_service(),
            faiss_service=FaissIndexService.from_config(current_app.config),
            model_name=current_app.config.get("EMBEDDING_MODEL"),
        )
    except Exception as exc:
        current_app.logger.warning("Could not sync FAISS index: %s", exc)


def _sync_rebuild_bm25():
    """Best-effort rebuild of local BM25 index from Supabase processed chunks."""
    try:
        rebuild_bm25_index(
            supabase_service=_get_service(),
            bm25_service=Bm25IndexService.from_config(current_app.config),
        )
    except Exception as exc:
        current_app.logger.warning("Could not sync BM25 index: %s", exc)


@documents_bp.get("/categories")
def list_categories():
    """Return seeded arXiv categories from PostgreSQL."""
    service = _get_service()
    categories = service.list_categories()
    return success_response({"categories": categories})


@documents_bp.post("/documents/upload")
def upload_document():
    """Upload PDF to Storage, create DB record, and run Phase 3 extraction pipeline.

    Pipeline (synchronous):
      PDF upload -> Supabase Storage -> PostgreSQL record ->
      PyMuPDF extraction -> NLTK preprocessing -> Chunking ->
      Save pages & chunks -> Update processing_status.

    If processing fails (e.g., scanned/corrupted PDF), the original PDF is
    kept in Storage and the document is returned with processing_status='failed'
    and a clear processing_error message.
    """
    file_storage = request.files.get("file")
    validated = validate_pdf_upload(
        file_storage, current_app.config["MAX_CONTENT_LENGTH"]
    )

    user_id = get_current_user_id()
    service = _get_service()

    # Check exact duplicate using SHA-256 hash before uploading to Storage
    duplicate = service.find_document_by_hash(
        validated["content_hash"], user_id=user_id
    )
    if duplicate:
        raise AppError(
            f"Duplicate PDF detected: '{duplicate['filename']}' has already been uploaded.",
            status_code=409,
            code="DUPLICATE_DOCUMENT",
        )

    document_id = str(uuid.uuid4())
    storage_path = build_storage_path(
        document_id, validated["filename"], user_id=user_id
    )

    # Step 1: Upload raw PDF bytes to private Supabase Storage bucket
    service.upload_pdf_to_storage(storage_path, validated["file_bytes"])

    # Step 2: Insert metadata into PostgreSQL; clean up Storage object if insert fails
    record = {
        "id": document_id,
        "user_id": user_id,
        "filename": validated["filename"],
        "storage_path": storage_path,
        "file_size": validated["file_size"],
        "file_type": validated["file_type"],
        "content_hash": validated["content_hash"],
        "processing_status": "uploaded",
    }

    try:
        service.insert_document(record)
    except Exception:
        try:
            service.remove_from_storage(storage_path)
        except Exception as cleanup_exc:
            current_app.logger.warning(
                "Failed to roll back Storage object %s: %s",
                storage_path,
                cleanup_exc,
            )
        raise

    # Step 3: Run synchronous PDF extraction, chunking & NLTK preprocessing
    result = process_document_pipeline(
        service,
        document_id,
        validated["file_bytes"],
        logger=current_app.logger,
    )
    if result["document"].get("processing_status") == "ready":
        _sync_rebuild_bm25()

    return success_response(
        {
            "document": result["document"],
            "warnings": result["warnings"],
        },
        status_code=201,
    )


@documents_bp.get("/documents")
def list_documents():
    """List uploaded documents with optional search, category_id, and status filters."""
    search = request.args.get("search", "").strip() or None
    category_id = request.args.get("category_id", "").strip() or None
    status = request.args.get("status", "").strip() or None

    if category_id:
        category_id = validate_uuid(category_id, field_name="category_id")

    valid_statuses = {"uploaded", "processing", "ready", "failed"}
    if status and status not in valid_statuses:
        raise AppError(
            f"Invalid status '{status}'. Must be one of: {', '.join(sorted(valid_statuses))}.",
            status_code=400,
            code="INVALID_STATUS",
        )

    service = _get_service()
    documents = service.list_documents(
        search=search,
        category_id=category_id,
        status=status,
        user_id=get_current_user_id(),
    )
    return success_response({"documents": documents, "count": len(documents)})


@documents_bp.get("/documents/<doc_id>")
def get_document(doc_id):
    """Fetch metadata for a single document by UUID."""
    valid_id = validate_uuid(doc_id, field_name="document id")
    service = _get_service()
    document = service.get_document(valid_id, user_id=get_current_user_id())
    return success_response({"document": document})


@documents_bp.get("/documents/<doc_id>/pages")
def get_document_pages(doc_id):
    """Return page-by-page extracted text for a document."""
    valid_id = validate_uuid(doc_id, field_name="document id")
    service = _get_service()
    # Ensure document exists
    document = service.get_document(valid_id, user_id=get_current_user_id())
    pages = service.list_document_pages(valid_id)
    return success_response(
        {
            "document_id": document["id"],
            "filename": document["filename"],
            "page_count": len(pages),
            "pages": pages,
        }
    )


@documents_bp.get("/documents/<doc_id>/chunks")
def get_document_chunks(doc_id):
    """Return ordered chunks with both original content and NLTK processed_text."""
    valid_id = validate_uuid(doc_id, field_name="document id")
    service = _get_service()
    document = service.get_document(valid_id, user_id=get_current_user_id())
    chunks = service.list_document_chunks(valid_id)
    return success_response(
        {
            "document_id": document["id"],
            "filename": document["filename"],
            "chunk_count": len(chunks),
            "chunks": chunks,
        }
    )


@documents_bp.post("/documents/<doc_id>/reprocess")
def reprocess_document(doc_id):
    """Safely re-run extraction, chunking, and preprocessing without duplicates."""
    valid_id = validate_uuid(doc_id, field_name="document id")
    service = _get_service()
    document = service.get_document(valid_id, user_id=get_current_user_id())

    file_bytes = service.download_pdf_from_storage(document["storage_path"])
    result = process_document_pipeline(
        service,
        valid_id,
        file_bytes,
        logger=current_app.logger,
    )
    # Remove invalidated vectors from local FAISS index and refresh BM25
    _sync_remove_from_faiss(valid_id)
    if result["document"].get("processing_status") == "ready":
        _sync_rebuild_bm25()

    return success_response(
        {
            "document": result["document"],
            "warnings": result["warnings"],
        }
    )


@documents_bp.post("/documents/<doc_id>/generate-embeddings")
def generate_embeddings_endpoint(doc_id):
    """Generate (or regenerate in place) E5 384-dim embeddings for a document's chunks."""
    valid_id = validate_uuid(doc_id, field_name="document id")
    service = _get_service()
    embedding_service = EmbeddingService.from_config(current_app.config)

    result = generate_document_embeddings(
        service,
        valid_id,
        embedding_service,
        logger=current_app.logger,
    )
    _sync_rebuild_faiss()
    _sync_rebuild_bm25()
    return success_response(result, status_code=200)


@documents_bp.post("/documents/<doc_id>/classify")
def classify_document_endpoint(doc_id):
    """Classify (or re-classify) a processed document using the active OpenAlex model."""
    valid_id = validate_uuid(doc_id, field_name="document id")
    service = _get_service()
    document = service.get_document(valid_id, user_id=get_current_user_id())

    if document.get("is_scanned"):
        raise AppError(
            "Cannot classify a scanned PDF without selectable text.",
            status_code=422,
            code="SCANNED_PDF_UNCLASSIFIABLE",
        )

    chunks = service.list_document_chunks(valid_id)
    pages = service.list_document_pages(valid_id)
    if not chunks and not pages:
        raise AppError(
            "Document has no extracted text or chunks to classify. Process the PDF first.",
            status_code=400,
            code="NO_CHUNKS_TO_CLASSIFY",
        )

    outcome = auto_classify_document(
        service=service,
        document_id=valid_id,
        chunks=chunks,
        pages=pages,
        config=current_app.config,
        logger=current_app.logger,
    )
    if not outcome:
        raise AppError(
            "Unable to classify document: active OpenAlex model is unavailable or text is insufficient.",
            status_code=422,
            code="DOCUMENT_CLASSIFICATION_FAILED",
        )

    pred = outcome["prediction"]
    cat = outcome["category"]
    return success_response(
        {
            "document_id": valid_id,
            "predicted_category_id": cat["id"],
            "category": cat,
            "predicted_field_code": pred.get("predicted_field_code"),
            "predicted_field_name": pred.get("predicted_field_name"),
            "predicted_domain_name": pred.get("predicted_domain_name"),
            "decision_score": pred.get("decision_score"),
            "active_model": pred.get("active_model"),
            "model_version": pred.get("model_version"),
            "document": outcome.get("document"),
        },
        status_code=200,
    )


@documents_bp.get("/documents/<doc_id>/embedding-status")
def get_embedding_status(doc_id):
    """Return embedding status, chunk counts, model metadata, and any error."""
    valid_id = validate_uuid(doc_id, field_name="document id")
    service = _get_service()
    document = service.get_document(valid_id, user_id=get_current_user_id())
    embedding_service = EmbeddingService.from_config(current_app.config)

    return success_response(
        {
            "document_id": document["id"],
            "filename": document["filename"],
            "embedding_status": document.get("embedding_status", "not_generated"),
            "embedded_chunk_count": document.get("embedded_chunk_count", 0),
            "total_chunk_count": document.get("chunk_count", 0),
            "embedding_model": document.get("embedding_model") or embedding_service.model_name,
            "embedding_dim": embedding_service.expected_dim,
            "embedding_error": document.get("embedding_error"),
            "embedded_at": document.get("embedded_at"),
            "model_loaded": embedding_service.is_loaded(),
        }
    )


@documents_bp.get("/documents/<doc_id>/file-url")
def get_document_file_url(doc_id):
    """Generate a short-lived signed URL for viewing or downloading a private PDF."""
    valid_id = validate_uuid(doc_id, field_name="document id")
    download_flag = request.args.get("download", "").lower() in {"1", "true", "yes"}

    service = _get_service()
    document = service.get_document(valid_id, user_id=get_current_user_id())

    signed = service.create_signed_url(
        document["storage_path"],
        download_filename=document["filename"] if download_flag else None,
    )
    return success_response(
        {
            "document_id": document["id"],
            "filename": document["filename"],
            "signed_url": signed["signed_url"],
            "expires_in": signed["expires_in"],
            "download": download_flag,
        }
    )


@documents_bp.delete("/documents/<doc_id>")
def delete_document(doc_id):
    """Delete a PDF from private Storage and remove its database record."""
    valid_id = validate_uuid(doc_id, field_name="document id")
    user_id = get_current_user_id()
    service = _get_service()

    document = service.get_document(valid_id, user_id=user_id)

    service.remove_from_storage(document["storage_path"])
    service.delete_document_record(valid_id, user_id=user_id)
    _sync_remove_from_faiss(valid_id)

    return success_response(
        {
            "deleted": True,
            "document_id": valid_id,
            "filename": document["filename"],
        }
    )
