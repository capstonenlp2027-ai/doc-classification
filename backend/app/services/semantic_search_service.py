import time

from app.utils.errors import AppError

MIN_TOP_K = 1
MAX_TOP_K = 50
DEFAULT_TOP_K = 5


def validate_top_k(raw_value, default=DEFAULT_TOP_K):
    if raw_value is None:
        return default
    if isinstance(raw_value, bool):
        raise AppError(
            "top_k must be an integer between 1 and 50.",
            status_code=400,
            code="INVALID_TOP_K",
        )
    try:
        top_k = int(raw_value)
    except (ValueError, TypeError) as exc:
        raise AppError(
            "top_k must be an integer between 1 and 50.",
            status_code=400,
            code="INVALID_TOP_K",
        ) from exc

    if top_k < MIN_TOP_K or top_k > MAX_TOP_K:
        raise AppError(
            f"top_k must be between {MIN_TOP_K} and {MAX_TOP_K}.",
            status_code=400,
            code="INVALID_TOP_K",
        )
    return top_k


def rebuild_faiss_index(supabase_service, faiss_service, model_name=None):
    """Fetch all stored E5 chunk embeddings from Supabase and rebuild FAISS cleanly."""
    records = supabase_service.fetch_all_embedded_chunks()
    stats = faiss_service.build_from_records(
        records,
        model_name=model_name,
        persist=True,
    )
    return stats


def run_semantic_search(
    query,
    supabase_service,
    embedding_service,
    faiss_service,
    top_k=DEFAULT_TOP_K,
    document_id=None,
    category_id=None,
):
    """Execute end-to-end semantic search using E5 query embeddings + FAISS IndexFlatIP.

    Steps:
      1. Validate query and top_k.
      2. Ensure FAISS index is initialized and non-empty.
      3. Embed query with `EmbeddingService.embed_query()` (`query:` prefix).
      4. Search FAISS index (exact inner product == cosine similarity).
      5. Hydrate matching chunk IDs from Supabase PostgreSQL using ORIGINAL
         readable `content` (NEVER `processed_text`).
      6. Exclude any chunk whose parent document was deleted or no longer matches
         the requested filter.
    """
    start_time = time.perf_counter()

    if not query or not isinstance(query, str) or not query.strip():
        raise AppError(
            "Search query cannot be empty.",
            status_code=400,
            code="EMPTY_QUERY",
        )

    cleaned_query = query.strip()
    validated_top_k = validate_top_k(top_k)

    # Check index readiness BEFORE paying query-embedding compute time
    status = faiss_service.get_status()
    if not status["initialized"]:
        raise AppError(
            "FAISS search index is not initialized yet. Generate E5 embeddings "
            "and click 'Rebuild Index' first.",
            status_code=404,
            code="INDEX_NOT_INITIALIZED",
        )
    if status["empty"]:
        raise AppError(
            "No embeddings are indexed in FAISS yet. Generate E5 embeddings for "
            "your documents and rebuild the index.",
            status_code=422,
            code="INDEX_EMPTY",
        )

    # Step 1: Embed query using E5 `query:` prefix (384-d L2-normalized)
    query_vector = embedding_service.embed_query(cleaned_query)

    # Step 2: Search FAISS (over-fetch slightly when unfiltered to guard against stale/deleted rows)
    faiss_fetch_k = (
        validated_top_k
        if (document_id or category_id)
        else min(status["vector_count"], max(validated_top_k * 2, validated_top_k))
    )
    candidates = faiss_service.search(
        query_vector,
        top_k=faiss_fetch_k,
        document_id=document_id,
        category_id=category_id,
    )

    if not candidates:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "query": cleaned_query,
            "mode": "semantic",
            "top_k": validated_top_k,
            "filters": {
                "document_id": document_id,
                "category_id": category_id,
            },
            "result_count": 0,
            "latency_ms": elapsed_ms,
            "model_name": embedding_service.model_name,
            "results": [],
        }

    # Step 3: Hydrate chunk records & document metadata from Supabase
    chunk_ids = [c["chunk_id"] for c in candidates]
    hydrated_map = supabase_service.get_chunks_with_documents_by_ids(chunk_ids)

    results = []
    skipped_deleted = 0

    for candidate in candidates:
        chunk_row = hydrated_map.get(candidate["chunk_id"])
        if not chunk_row:
            # Chunk or parent document was deleted in DB since last index build
            skipped_deleted += 1
            continue

        doc_info = chunk_row.get("document")
        if not doc_info:
            skipped_deleted += 1
            continue

        # Double-check live DB filters (handles category updates since index build)
        if document_id and doc_info["id"] != str(document_id):
            continue
        if category_id and doc_info.get("predicted_category_id") != str(category_id):
            continue

        # Original readable content only — NEVER processed_text
        content = chunk_row.get("content") or ""
        if not content.strip():
            continue

        results.append(
            {
                "rank": len(results) + 1,
                "chunk_id": chunk_row["id"],
                "document_id": doc_info["id"],
                "document_title": doc_info.get("title") or doc_info["filename"],
                "filename": doc_info["filename"],
                "author": doc_info.get("author"),
                "category": doc_info.get("category"),
                "chunk_index": chunk_row.get("chunk_index", 0),
                "page_start": chunk_row.get("page_start"),
                "page_end": chunk_row.get("page_end"),
                "word_count": chunk_row.get("word_count", 0),
                "similarity_score": candidate["similarity_score"],
                "content": content,
                "embedding_model": chunk_row.get("embedding_model"),
            }
        )

        if len(results) >= validated_top_k:
            break

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return {
        "query": cleaned_query,
        "mode": "semantic",
        "top_k": validated_top_k,
        "filters": {
            "document_id": document_id,
            "category_id": category_id,
        },
        "result_count": len(results),
        "skipped_unavailable": skipped_deleted,
        "latency_ms": elapsed_ms,
        "model_name": embedding_service.model_name,
        "results": results,
    }
