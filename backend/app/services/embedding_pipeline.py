from datetime import datetime, timezone

from app.utils.errors import AppError


def generate_document_embeddings(service, document_id, embedding_service, logger=None):
    """Generate and persist E5 embeddings for all chunks of a single document.

    Workflow:
      1. Verify document exists and fetch its chunks (ordered by chunk_index).
      2. Ensure chunks exist and contain readable `content`.
      3. Mark `documents.embedding_status = 'processing'`.
      4. Prefix each chunk with `passage: ` (NEVER `processed_text`).
      5. Encode in batches with L2 normalization (384-dim vectors).
      6. Update each chunk row IN PLACE by chunk `id` (prevents duplicates and
         preserves `content` and `processed_text`).
      7. Update document-level embedding status, count, model, and timestamp.
      8. On ANY error, mark `embedding_status = 'failed'` with a useful message
         without deleting existing PDF, page, or chunk data.
    """
    document = service.get_document(document_id)
    chunks = service.list_document_chunks(document_id)

    if not chunks:
        raise AppError(
            "No extracted chunks found for this document. "
            "Process the PDF into chunks before generating embeddings.",
            status_code=422,
            code="NO_CHUNKS_TO_EMBED",
        )

    # Validate readable `content` exists on every chunk (never fall back to processed_text!)
    passage_texts = []
    valid_chunk_ids = []
    for chunk in chunks:
        content = (chunk.get("content") or "").strip()
        if not content:
            raise AppError(
                f"Chunk #{chunk.get('chunk_index', '?')} has empty readable content.",
                status_code=422,
                code="EMPTY_CHUNK_CONTENT",
            )
        passage_texts.append(content)
        valid_chunk_ids.append(chunk["id"])

    service.update_document(
        document_id,
        {
            "embedding_status": "processing",
            "embedding_error": None,
        },
    )

    try:
        # Generate normalized 384-dim vectors in batches using `passage:` prefix
        vectors = embedding_service.embed_passages(passage_texts)

        if len(vectors) != len(valid_chunk_ids):
            raise AppError(
                "Embedding count did not match chunk count.",
                status_code=500,
                code="EMBEDDING_COUNT_MISMATCH",
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        updates = [
            {
                "id": chunk_id,
                "embedding": vector,
                "embedding_model": embedding_service.model_name,
                "embedding_dim": embedding_service.expected_dim,
                "embedded_at": now_iso,
            }
            for chunk_id, vector in zip(valid_chunk_ids, vectors)
        ]

        # Update existing chunk rows in place -> zero duplicates on regeneration
        service.save_chunk_embeddings(document_id, updates)

        updated_doc = service.update_document(
            document_id,
            {
                "embedding_status": "completed",
                "embedded_chunk_count": len(updates),
                "embedding_model": embedding_service.model_name,
                "embedding_error": None,
                "embedded_at": now_iso,
            },
        )

        return {
            "document": updated_doc,
            "embedded_chunk_count": len(updates),
            "total_chunk_count": len(chunks),
            "embedding_model": embedding_service.model_name,
            "embedding_dim": embedding_service.expected_dim,
            "regenerated": document.get("embedding_status") == "completed",
        }

    except Exception as exc:
        error_msg = exc.message if isinstance(exc, AppError) else f"Embedding generation failed: {exc}"
        if logger:
            logger.exception("Embedding generation error for document %s", document_id)
        try:
            service.update_document(
                document_id,
                {
                    "embedding_status": "failed",
                    "embedding_error": error_msg,
                },
            )
        except Exception as status_exc:
            if logger:
                logger.warning(
                    "Could not mark embedding_status='failed' for %s: %s",
                    document_id,
                    status_exc,
                )
        if isinstance(exc, AppError):
            raise
        raise AppError(error_msg, status_code=500, code="EMBEDDING_FAILED") from exc
