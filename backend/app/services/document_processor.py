from datetime import datetime, timezone

from flask import current_app, has_app_context

from app.config import Config
from app.services.chunker import chunk_pages
from app.services.openalex_prediction_service import OpenAlexPredictionService
from app.services.openalex_v2_prediction_service import OpenAlexV2PredictionService
from app.services.pdf_extractor import PdfExtractionError, extract_pdf_bytes
from app.services.text_preprocessor import preprocess_text


def _get_active_openalex_service(config=None):
    """Resolve the active OpenAlex prediction service strictly from config."""
    cfg = config
    if cfg is None:
        if has_app_context():
            cfg = current_app.config
        else:
            cfg = {
                key: getattr(Config, key)
                for key in dir(Config)
                if key.isupper()
            }

    version = str(cfg.get("OPENALEX_ACTIVE_MODEL", "v2") or "").strip().lower()
    if version == "v2":
        return OpenAlexV2PredictionService.from_config(cfg), cfg
    if version == "v1":
        return OpenAlexPredictionService.from_config(cfg), cfg
    raise ValueError(f"Unsupported OPENALEX_ACTIVE_MODEL: '{version}'")


def _build_classification_input(chunks, pages=None, max_chars=20000):
    """Build readable classification input dynamically from chunks or first page."""
    parts = []
    total_len = 0
    for chunk in chunks or []:
        text = (chunk.get("content") or "").strip()
        if not text:
            continue
        sep = "\n\n" if parts else ""
        if total_len + len(sep) + len(text) > max_chars:
            remaining = max_chars - total_len - len(sep)
            if remaining > 50:
                parts.append(text[:remaining].strip())
            break
        parts.append(text)
        total_len += len(sep) + len(text)

    combined = "\n\n".join(parts).strip()
    if len(combined.split()) < 10 and pages:
        first_page_text = (pages[0].get("extracted_text") or "").strip()
        if first_page_text:
            combined = first_page_text[:max_chars].strip()
    return combined


def auto_classify_document(service, document_id, chunks, pages=None, config=None, logger=None):
    """Automatically classify a processed PDF using the configured OpenAlex model.

    Wrapped safely so missing model artifacts, empty text, or DB errors never
    block document upload or search indexing.
    """
    try:
        predictor, cfg = _get_active_openalex_service(config=config)
        max_chars = int(cfg.get("OPENALEX_MAX_ABSTRACT_CHARS", 20000))
        input_text = _build_classification_input(chunks, pages=pages, max_chars=max_chars)
        if not input_text:
            return None

        prediction = predictor.predict(input_text)
        field_name = prediction.get("predicted_field_name")
        field_code = prediction.get("predicted_field_code")
        domain_name = prediction.get("predicted_domain_name")
        if not field_name:
            return None

        description = " · ".join(part for part in (field_code, domain_name) if part) or None
        category_row = service.upsert_category(field_name, description=description)
        if not isinstance(category_row, dict) or not isinstance(category_row.get("id"), str):
            return None

        updated_doc = service.update_document(
            document_id,
            {"predicted_category_id": category_row["id"]},
        )

        # Record classification history (LinearSVC decision_score is not a [0, 1] probability,
        # so confidence is stored as NULL to respect the schema's [0, 1] check constraint).
        try:
            service.insert_classification_result(
                document_id=document_id,
                predicted_category_id=category_row["id"],
                confidence=None,
                is_manual_override=False,
            )
        except Exception as hist_exc:
            if logger:
                logger.warning(
                    "Could not insert classification_results row for %s: %s",
                    document_id,
                    hist_exc,
                )

        return {
            "document": updated_doc,
            "category": category_row,
            "prediction": prediction,
        }
    except Exception as exc:
        if logger:
            logger.warning(
                "Auto-classification skipped for document %s: %s",
                document_id,
                exc,
            )
        return None


def process_document_pipeline(service, document_id, file_bytes, logger=None):
    """Run synchronous Phase 3 pipeline on an already-stored PDF document.

    Pipeline:
      mark 'processing'
        -> PyMuPDF page-by-page extraction
        -> intelligent overlapping chunking (page_start..page_end)
        -> NLTK preprocessing per chunk (preserving readable `content`)
        -> idempotent replacement of document_pages & document_chunks
        -> update document metadata & mark 'ready'

    On ANY failure:
      - removes any incomplete page/chunk records for this document
      - keeps the original PDF intact in Supabase Storage
      - updates documents.processing_status = 'failed' with clear error message
      - returns the updated document record (never throws silently)
    """
    service.update_document(
        document_id,
        {
            "processing_status": "processing",
            "processing_error": None,
        },
    )

    try:
        # 1. Extract metadata & page-by-page readable text
        extraction = extract_pdf_bytes(file_bytes)
        pages = extraction["pages"]
        metadata = extraction["metadata"]

        # 2. Chunk text preserving sentence boundaries and page ranges
        raw_chunks = chunk_pages(pages)
        if not raw_chunks:
            raise PdfExtractionError(
                "No text chunks could be created from the extracted PDF pages.",
                code="EMPTY_CHUNKS",
                page_count=metadata["page_count"],
            )

        # 3. Generate NLTK-cleaned representation alongside original readable content
        page_rows = [
            {
                "document_id": document_id,
                "page_number": page["page_number"],
                "extracted_text": page["extracted_text"],
                "word_count": page["word_count"],
                "has_text": page["has_text"],
                "extraction_warning": page["extraction_warning"],
            }
            for page in pages
        ]

        chunk_rows = [
            {
                "document_id": document_id,
                "chunk_index": chunk["chunk_index"],
                "content": chunk["content"],
                "processed_text": preprocess_text(chunk["content"]),
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
                "word_count": chunk["word_count"],
            }
            for chunk in raw_chunks
        ]

        # 4. Idempotently replace prior pages & chunks (safe for reprocessing!)
        service.replace_document_pages_and_chunks(document_id, page_rows, chunk_rows)

        # 5. Update document metadata & mark ready (reset embedding state since chunks were rebuilt)
        updated = service.update_document(
            document_id,
            {
                "processing_status": "ready",
                "title": metadata["title"],
                "author": metadata["author"],
                "page_count": metadata["page_count"],
                "chunk_count": len(chunk_rows),
                "word_count": extraction["total_word_count"],
                "is_scanned": False,
                "processing_error": None,
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "embedding_status": "not_generated",
                "embedded_chunk_count": 0,
                "embedding_error": None,
                "embedded_at": None,
            },
        )

        # 6. Auto-classify via configured OpenAlex model (non-blocking on failure)
        cls_outcome = auto_classify_document(
            service,
            document_id,
            chunk_rows,
            pages=pages,
            logger=logger,
        )
        if cls_outcome and isinstance(cls_outcome.get("document"), dict):
            updated = cls_outcome["document"]

        return {
            "document": updated,
            "warnings": extraction["warnings"],
        }

    except PdfExtractionError as exc:
        # Clear any partial pages/chunks; keep original PDF in Storage
        _safe_clear_derived_records(service, document_id, logger)
        updated = service.update_document(
            document_id,
            {
                "processing_status": "failed",
                "page_count": exc.page_count,
                "chunk_count": 0,
                "word_count": 0,
                "is_scanned": exc.is_scanned,
                "processing_error": exc.message,
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "embedding_status": "not_generated",
                "embedded_chunk_count": 0,
                "embedding_error": None,
                "embedded_at": None,
            },
        )
        return {
            "document": updated,
            "warnings": [exc.message],
        }

    except Exception as exc:
        _safe_clear_derived_records(service, document_id, logger)
        error_msg = f"Document processing failed: {exc}"
        if logger:
            logger.exception("Processing pipeline error for %s", document_id)
        updated = service.update_document(
            document_id,
            {
                "processing_status": "failed",
                "chunk_count": 0,
                "processing_error": error_msg,
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "embedding_status": "not_generated",
                "embedded_chunk_count": 0,
                "embedding_error": None,
                "embedded_at": None,
            },
        )
        return {
            "document": updated,
            "warnings": [error_msg],
        }


def _safe_clear_derived_records(service, document_id, logger=None):
    try:
        service.clear_document_pages_and_chunks(document_id)
    except Exception as cleanup_exc:
        if logger:
            logger.warning(
                "Could not clear partial pages/chunks for %s: %s",
                document_id,
                cleanup_exc,
            )
