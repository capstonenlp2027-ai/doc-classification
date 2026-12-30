import math
import time

from app.services.bm25_service import tokenize_processed_text
from app.services.semantic_search_service import DEFAULT_TOP_K, validate_top_k
from app.services.text_preprocessor import preprocess_text
from app.utils.errors import AppError

DEFAULT_STRATEGY = "rrf"
SUPPORTED_STRATEGIES = {"rrf", "weighted"}
DEFAULT_RRF_K = 60
DEFAULT_SEMANTIC_WEIGHT = 0.5
DEFAULT_KEYWORD_WEIGHT = 0.5


def validate_strategy(raw_strategy):
    if raw_strategy is None or raw_strategy == "":
        return DEFAULT_STRATEGY
    if not isinstance(raw_strategy, str):
        raise AppError(
            "strategy must be 'rrf' or 'weighted'.",
            status_code=400,
            code="INVALID_STRATEGY",
        )
    strategy = raw_strategy.strip().lower()
    if strategy not in SUPPORTED_STRATEGIES:
        raise AppError(
            f"Unsupported fusion strategy '{raw_strategy}'. Use 'rrf' or 'weighted'.",
            status_code=400,
            code="INVALID_STRATEGY",
        )
    return strategy


def _parse_weight(value, field_name):
    if isinstance(value, bool):
        raise AppError(
            f"{field_name} must be a non-negative number.",
            status_code=400,
            code="INVALID_WEIGHTS",
        )
    try:
        num = float(value)
    except (ValueError, TypeError) as exc:
        raise AppError(
            f"{field_name} must be a non-negative number.",
            status_code=400,
            code="INVALID_WEIGHTS",
        ) from exc
    if not math.isfinite(num) or num < 0.0:
        raise AppError(
            f"{field_name} must be a finite non-negative number.",
            status_code=400,
            code="INVALID_WEIGHTS",
        )
    return num


def normalize_weights(semantic_weight=None, keyword_weight=None):
    """Validate and normalize semantic/keyword weights so they sum to 1.0."""
    if semantic_weight is None and keyword_weight is None:
        return DEFAULT_SEMANTIC_WEIGHT, DEFAULT_KEYWORD_WEIGHT

    if semantic_weight is not None and keyword_weight is None:
        w_sem = _parse_weight(semantic_weight, "semantic_weight")
        if w_sem > 1.0:
            raise AppError(
                "When keyword_weight is omitted, semantic_weight must be between 0 and 1.",
                status_code=400,
                code="INVALID_WEIGHTS",
            )
        return round(w_sem, 6), round(1.0 - w_sem, 6)

    if keyword_weight is not None and semantic_weight is None:
        w_kw = _parse_weight(keyword_weight, "keyword_weight")
        if w_kw > 1.0:
            raise AppError(
                "When semantic_weight is omitted, keyword_weight must be between 0 and 1.",
                status_code=400,
                code="INVALID_WEIGHTS",
            )
        return round(1.0 - w_kw, 6), round(w_kw, 6)

    w_sem = _parse_weight(semantic_weight, "semantic_weight")
    w_kw = _parse_weight(keyword_weight, "keyword_weight")
    total = w_sem + w_kw
    if total <= 0.0:
        raise AppError(
            "At least one of semantic_weight or keyword_weight must be greater than 0.",
            status_code=400,
            code="INVALID_WEIGHTS",
        )

    return round(w_sem / total, 6), round(w_kw / total, 6)


def min_max_normalize_scores(score_by_chunk_id):
    """Normalize a dictionary of {chunk_id: raw_score} independently to [0.0, 1.0].

    - If there are 2+ distinct scores: (s - s_min) / (s_max - s_min).
    - If all scores are identical (e.g., single result or flat BM25 IDF tie):
      assigns 1.0 to avoid division by zero and preserve matched relevance.
    """
    if not score_by_chunk_id:
        return {}

    values = list(score_by_chunk_id.values())
    s_min = min(values)
    s_max = max(values)
    spread = s_max - s_min

    if spread == 0.0:
        return {cid: 1.0 for cid in score_by_chunk_id}

    return {
        cid: (score - s_min) / spread
        for cid, score in score_by_chunk_id.items()
    }


def fuse_rrf(semantic_hits, keyword_hits, k=DEFAULT_RRF_K):
    """Combine ranked semantic and keyword lists using Reciprocal Rank Fusion.

    Formula: RRF(d) = Σ 1 / (k + rank_i(d))
    Uses 1-based integer ranks ONLY — never raw cosine or BM25 scores.
    """
    if k is None or int(k) < 1:
        raise AppError(
            "RRF constant k must be a positive integer.",
            status_code=400,
            code="INVALID_RRF_K",
        )
    k = int(k)

    merged = {}

    for rank, hit in enumerate(semantic_hits, start=1):
        cid = hit["chunk_id"]
        entry = merged.setdefault(
            cid,
            {
                "chunk_id": cid,
                "semantic_rank": None,
                "keyword_rank": None,
                "semantic_score": None,
                "bm25_score": None,
                "matched_terms": [],
                "rrf_score": 0.0,
            },
        )
        entry["semantic_rank"] = rank
        entry["semantic_score"] = hit.get("similarity_score")
        entry["rrf_score"] += 1.0 / (k + rank)

    for rank, hit in enumerate(keyword_hits, start=1):
        cid = hit["chunk_id"]
        entry = merged.setdefault(
            cid,
            {
                "chunk_id": cid,
                "semantic_rank": None,
                "keyword_rank": None,
                "semantic_score": None,
                "bm25_score": None,
                "matched_terms": [],
                "rrf_score": 0.0,
            },
        )
        entry["keyword_rank"] = rank
        entry["bm25_score"] = hit.get("bm25_score")
        entry["matched_terms"] = list(hit.get("matched_terms") or [])
        entry["rrf_score"] += 1.0 / (k + rank)

    ranked = []
    for entry in merged.values():
        in_sem = entry["semantic_rank"] is not None
        in_kw = entry["keyword_rank"] is not None
        source = "both" if (in_sem and in_kw) else ("semantic" if in_sem else "keyword")
        entry["sources"] = source
        entry["rrf_score"] = round(entry["rrf_score"], 6)
        entry["hybrid_score"] = entry["rrf_score"]
        ranked.append(entry)

    # Deterministic tie-breaking: RRF desc, "both" first, best individual rank asc
    ranked.sort(
        key=lambda e: (
            -e["rrf_score"],
            0 if e["sources"] == "both" else 1,
            min(
                e["semantic_rank"] if e["semantic_rank"] is not None else 10**9,
                e["keyword_rank"] if e["keyword_rank"] is not None else 10**9,
            ),
        )
    )
    return ranked


def fuse_weighted(
    semantic_hits,
    keyword_hits,
    semantic_weight=DEFAULT_SEMANTIC_WEIGHT,
    keyword_weight=DEFAULT_KEYWORD_WEIGHT,
):
    """Combine semantic & keyword candidates via per-method min-max normalization."""
    w_sem, w_kw = normalize_weights(semantic_weight, keyword_weight)

    sem_raw = {h["chunk_id"]: float(h["similarity_score"]) for h in semantic_hits}
    kw_raw = {h["chunk_id"]: float(h["bm25_score"]) for h in keyword_hits}

    sem_norm = min_max_normalize_scores(sem_raw)
    kw_norm = min_max_normalize_scores(kw_raw)

    merged = {}

    for rank, hit in enumerate(semantic_hits, start=1):
        cid = hit["chunk_id"]
        merged[cid] = {
            "chunk_id": cid,
            "semantic_rank": rank,
            "keyword_rank": None,
            "semantic_score": hit.get("similarity_score"),
            "bm25_score": None,
            "semantic_norm_score": round(sem_norm[cid], 6),
            "keyword_norm_score": 0.0,
            "matched_terms": [],
        }

    for rank, hit in enumerate(keyword_hits, start=1):
        cid = hit["chunk_id"]
        entry = merged.setdefault(
            cid,
            {
                "chunk_id": cid,
                "semantic_rank": None,
                "keyword_rank": None,
                "semantic_score": None,
                "bm25_score": None,
                "semantic_norm_score": 0.0,
                "keyword_norm_score": 0.0,
                "matched_terms": [],
            },
        )
        entry["keyword_rank"] = rank
        entry["bm25_score"] = hit.get("bm25_score")
        entry["keyword_norm_score"] = round(kw_norm[cid], 6)
        entry["matched_terms"] = list(hit.get("matched_terms") or [])

    ranked = []
    for entry in merged.values():
        in_sem = entry["semantic_rank"] is not None
        in_kw = entry["keyword_rank"] is not None
        entry["sources"] = (
            "both" if (in_sem and in_kw) else ("semantic" if in_sem else "keyword")
        )
        weighted_score = (
            w_sem * entry["semantic_norm_score"]
            + w_kw * entry["keyword_norm_score"]
        )
        entry["weighted_score"] = round(weighted_score, 6)
        entry["hybrid_score"] = entry["weighted_score"]
        ranked.append(entry)

    ranked.sort(
        key=lambda e: (
            -e["weighted_score"],
            0 if e["sources"] == "both" else 1,
            min(
                e["semantic_rank"] if e["semantic_rank"] is not None else 10**9,
                e["keyword_rank"] if e["keyword_rank"] is not None else 10**9,
            ),
        )
    )
    return ranked, w_sem, w_kw


def run_hybrid_search(
    query,
    supabase_service,
    embedding_service,
    faiss_service,
    bm25_service,
    top_k=DEFAULT_TOP_K,
    strategy=DEFAULT_STRATEGY,
    semantic_weight=None,
    keyword_weight=None,
    rrf_k=DEFAULT_RRF_K,
    document_id=None,
    category_id=None,
):
    """Run hybrid search combining E5+FAISS semantic and NLTK+BM25 keyword retrieval.

    Optimizations & guarantees:
      - Fetches candidate pools from FAISS and BM25 directly, merges by chunk UUID,
        and performs a SINGLE Supabase hydration query for all unique candidates.
      - Re-ranks surviving valid chunks after filtering deleted/recategorized docs
        so rankings stay mathematically accurate.
      - Explicit partial-availability reporting: never silently hides when one
        retrieval method is unavailable.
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
    validated_strategy = validate_strategy(strategy)

    w_sem, w_kw = None, None
    if validated_strategy == "weighted":
        w_sem, w_kw = normalize_weights(semantic_weight, keyword_weight)

    candidate_pool_size = max(validated_top_k * 3, 25)

    # 1. Semantic retrieval (E5 + FAISS)
    semantic_candidates = []
    semantic_error = None
    semantic_available = False
    try:
        faiss_status = faiss_service.get_status()
        if not faiss_status["initialized"]:
            raise AppError(
                "FAISS semantic index is not initialized yet.",
                status_code=404,
                code="INDEX_NOT_INITIALIZED",
            )
        if faiss_status["empty"]:
            raise AppError(
                "FAISS semantic index is empty.",
                status_code=422,
                code="INDEX_EMPTY",
            )

        query_vec = embedding_service.embed_query(cleaned_query)
        semantic_candidates = faiss_service.search(
            query_vec,
            top_k=min(faiss_status["vector_count"], candidate_pool_size),
            document_id=document_id,
            category_id=category_id,
        )
        semantic_available = True
    except AppError as exc:
        semantic_error = exc.message
    except Exception as exc:
        semantic_error = f"Semantic search failed: {exc}"

    # 2. Keyword retrieval (NLTK + BM25)
    keyword_candidates = []
    keyword_error = None
    keyword_available = False
    processed_query = ""
    query_tokens = []
    try:
        bm25_status = bm25_service.get_status()
        if not bm25_status["initialized"]:
            raise AppError(
                "BM25 keyword index is not initialized yet.",
                status_code=404,
                code="BM25_INDEX_NOT_INITIALIZED",
            )
        if bm25_status["empty"]:
            raise AppError(
                "BM25 keyword index is empty.",
                status_code=422,
                code="BM25_INDEX_EMPTY",
            )

        processed_query = preprocess_text(cleaned_query)
        query_tokens = tokenize_processed_text(processed_query)
        if query_tokens:
            keyword_candidates = bm25_service.search(
                query_tokens,
                top_k=min(bm25_status["chunk_count"], candidate_pool_size),
                document_id=document_id,
                category_id=category_id,
            )
        keyword_available = True
    except AppError as exc:
        keyword_error = exc.message
    except Exception as exc:
        keyword_error = f"Keyword search failed: {exc}"

    # Deliberate failure policy: if BOTH methods are unavailable, return clear error
    if not semantic_available and not keyword_available:
        raise AppError(
            f"Hybrid search unavailable — semantic: {semantic_error} | keyword: {keyword_error}",
            status_code=503,
            code="HYBRID_SEARCH_UNAVAILABLE",
        )

    partial_result = not (semantic_available and keyword_available)
    fallback_reason = None
    if partial_result:
        if not semantic_available:
            fallback_reason = f"Semantic retrieval unavailable ({semantic_error}). Returning keyword-only partial results."
        else:
            fallback_reason = f"Keyword retrieval unavailable ({keyword_error}). Returning semantic-only partial results."

    # 3. Single batched Supabase hydration for ALL unique candidate chunk UUIDs
    unique_chunk_ids = list(
        dict.fromkeys(
            [c["chunk_id"] for c in semantic_candidates]
            + [c["chunk_id"] for c in keyword_candidates]
        )
    )
    hydrated_map = (
        supabase_service.get_chunks_with_documents_by_ids(unique_chunk_ids)
        if unique_chunk_ids
        else {}
    )

    def _filter_valid(hits):
        valid = []
        skipped = 0
        for hit in hits:
            row = hydrated_map.get(hit["chunk_id"])
            if not row or not row.get("document"):
                skipped += 1
                continue
            doc = row["document"]
            if document_id and doc["id"] != str(document_id):
                continue
            if category_id and doc.get("predicted_category_id") != str(category_id):
                continue
            if not (row.get("content") or "").strip():
                continue
            valid.append(hit)
        return valid, skipped

    valid_semantic, skip_sem = _filter_valid(semantic_candidates)
    valid_keyword, skip_kw = _filter_valid(keyword_candidates)

    # 4. Fuse valid surviving candidate lists
    if validated_strategy == "rrf":
        fused = fuse_rrf(valid_semantic, valid_keyword, k=rrf_k)
        norm_method = None
    else:
        fused, w_sem, w_kw = fuse_weighted(
            valid_semantic,
            valid_keyword,
            semantic_weight=w_sem,
            keyword_weight=w_kw,
        )
        norm_method = "min_max_per_method"

    # 5. Assemble final top-k response with readable `content`
    results = []
    for idx, item in enumerate(fused[:validated_top_k], start=1):
        row = hydrated_map[item["chunk_id"]]
        doc = row["document"]

        result_entry = {
            "rank": idx,
            "chunk_id": row["id"],
            "document_id": doc["id"],
            "document_title": doc.get("title") or doc["filename"],
            "filename": doc["filename"],
            "author": doc.get("author"),
            "category": doc.get("category"),
            "chunk_index": row.get("chunk_index", 0),
            "page_start": row.get("page_start"),
            "page_end": row.get("page_end"),
            "word_count": row.get("word_count", 0),
            "content": row["content"],
            "hybrid_score": item["hybrid_score"],
            "semantic_rank": item["semantic_rank"],
            "keyword_rank": item["keyword_rank"],
            "semantic_score": item["semantic_score"],
            "bm25_score": item["bm25_score"],
            "sources": item["sources"],
            "matched_terms": item["matched_terms"],
        }

        if validated_strategy == "rrf":
            result_entry["rrf_score"] = item["rrf_score"]
        else:
            result_entry["weighted_score"] = item["weighted_score"]
            result_entry["semantic_norm_score"] = item["semantic_norm_score"]
            result_entry["keyword_norm_score"] = item["keyword_norm_score"]

        results.append(result_entry)

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return {
        "query": cleaned_query,
        "processed_query": processed_query,
        "mode": "hybrid",
        "strategy": validated_strategy,
        "rrf_k": int(rrf_k) if validated_strategy == "rrf" else None,
        "normalization": norm_method,
        "weights": (
            {"semantic_weight": w_sem, "keyword_weight": w_kw}
            if validated_strategy == "weighted"
            else None
        ),
        "top_k": validated_top_k,
        "filters": {
            "document_id": document_id,
            "category_id": category_id,
        },
        "retrieval_availability": {
            "semantic": {
                "available": semantic_available,
                "candidate_count": len(valid_semantic),
                "error": semantic_error,
            },
            "keyword": {
                "available": keyword_available,
                "candidate_count": len(valid_keyword),
                "error": keyword_error,
            },
        },
        "partial_result": partial_result,
        "fallback_reason": fallback_reason,
        "skipped_unavailable": max(skip_sem, skip_kw),
        "result_count": len(results),
        "latency_ms": elapsed_ms,
        "results": results,
    }
