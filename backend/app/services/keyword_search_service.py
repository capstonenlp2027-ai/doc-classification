import time

from app.services.bm25_service import tokenize_processed_text
from app.services.semantic_search_service import DEFAULT_TOP_K, validate_top_k
from app.services.text_preprocessor import preprocess_text
from app.utils.errors import AppError


def rebuild_bm25_index(supabase_service, bm25_service):
    """Fetch all chunks with `processed_text` from Supabase and rebuild BM25."""
    records = supabase_service.fetch_all_chunks_for_bm25()
    return bm25_service.build_from_records(records, persist=True)


def run_keyword_search(
    query,
    supabase_service,
    bm25_service,
    top_k=DEFAULT_TOP_K,
    document_id=None,
    category_id=None,
):
    """Execute BM25 keyword search using the existing NLTK query preprocessor.

    Steps:
      1. Validate query and top_k (1..50).
      2. Check BM25 index initialization and non-empty status.
      3. Preprocess user query with `text_preprocessor.preprocess_text()`
         (same rules applied to stored chunks during Phase 3).
      4. Tokenize query & search BM25Okapi index.
      5. Hydrate matched chunk IDs from Supabase PostgreSQL returning ORIGINAL
         readable `content` (NEVER `processed_text`).
      6. Skip any chunk whose parent document was deleted or no longer matches filters.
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

    # Check index readiness cleanly before preprocessing
    status = bm25_service.get_status()
    if not status["initialized"]:
        raise AppError(
            "BM25 keyword index is not initialized yet. Click 'Rebuild BM25 Index' first.",
            status_code=404,
            code="BM25_INDEX_NOT_INITIALIZED",
        )
    if status["empty"]:
        raise AppError(
            "BM25 keyword index is empty. Upload and process at least one PDF, "
            "then rebuild the BM25 index.",
            status_code=422,
            code="BM25_INDEX_EMPTY",
        )

    # Apply the exact same NLTK rules used during Phase 3 chunk preprocessing
    processed_query = preprocess_text(cleaned_query)
    query_tokens = tokenize_processed_text(processed_query)

    if not query_tokens:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "query": cleaned_query,
            "processed_query": processed_query,
            "query_tokens": [],
            "mode": "keyword",
            "top_k": validated_top_k,
            "filters": {
                "document_id": document_id,
                "category_id": category_id,
            },
            "result_count": 0,
            "skipped_unavailable": 0,
            "latency_ms": elapsed_ms,
            "algorithm": "BM25Okapi",
            "results": [],
        }

    # Over-fetch slightly when unfiltered to cover any deleted DB records
    fetch_k = (
        validated_top_k
        if (document_id or category_id)
        else min(status["chunk_count"], max(validated_top_k * 2, validated_top_k))
    )
    candidates = bm25_service.search(
        query_tokens,
        top_k=fetch_k,
        document_id=document_id,
        category_id=category_id,
    )

    if not candidates:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "query": cleaned_query,
            "processed_query": processed_query,
            "query_tokens": query_tokens,
            "mode": "keyword",
            "top_k": validated_top_k,
            "filters": {
                "document_id": document_id,
                "category_id": category_id,
            },
            "result_count": 0,
            "skipped_unavailable": 0,
            "latency_ms": elapsed_ms,
            "algorithm": "BM25Okapi",
            "results": [],
        }

    # Hydrate readable content & parent document metadata from Supabase
    chunk_ids = [c["chunk_id"] for c in candidates]
    hydrated_map = supabase_service.get_chunks_with_documents_by_ids(chunk_ids)

    results = []
    skipped_deleted = 0

    for candidate in candidates:
        chunk_row = hydrated_map.get(candidate["chunk_id"])
        if not chunk_row:
            skipped_deleted += 1
            continue

        doc_info = chunk_row.get("document")
        if not doc_info:
            skipped_deleted += 1
            continue

        if document_id and doc_info["id"] != str(document_id):
            continue
        if category_id and doc_info.get("predicted_category_id") != str(category_id):
            continue

        # ALWAYS return original readable `content`, NEVER `processed_text`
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
                "bm25_score": candidate["bm25_score"],
                "matched_terms": candidate["matched_terms"],
                "content": content,
            }
        )

        if len(results) >= validated_top_k:
            break

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return {
        "query": cleaned_query,
        "processed_query": processed_query,
        "query_tokens": query_tokens,
        "mode": "keyword",
        "top_k": validated_top_k,
        "filters": {
            "document_id": document_id,
            "category_id": category_id,
        },
        "result_count": len(results),
        "skipped_unavailable": skipped_deleted,
        "latency_ms": elapsed_ms,
        "algorithm": "BM25Okapi",
        "results": results,
    }
