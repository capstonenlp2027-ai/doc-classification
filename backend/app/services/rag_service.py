import re
import time

from app.services.hybrid_search_service import DEFAULT_RRF_K, run_hybrid_search
from app.utils.errors import AppError
from app.utils.validators import validate_uuid

DEFAULT_RETRIEVAL_METHOD = "hybrid_rrf"
DEFAULT_RAG_TOP_K = 5
MAX_RAG_TOP_K = 10
DEFAULT_MAX_QUESTION_CHARS = 2000
DEFAULT_MAX_CONTEXT_CHARS = 12000
DEFAULT_EXCERPT_CHARS = 450
MIN_SEMANTIC_ONLY_SCORE = 0.20

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "The uploaded documents do not contain sufficient evidence to answer this question."
)

SYSTEM_PROMPT = (
    "You are an academic research assistant. Answer the user's question ONLY using "
    "the numbered source excerpts provided below.\n"
    "Strict rules:\n"
    "1. Cite supporting sources inline using bracketed numbers like [1] or [2].\n"
    "2. Only use citation numbers that exist in the provided sources.\n"
    "3. Do NOT invent paper titles, authors, document IDs, page numbers, or facts.\n"
    "4. If the provided sources do not contain sufficient evidence to answer the "
    "question, state clearly: 'The uploaded documents do not contain sufficient "
    "evidence to answer this question.'"
)

_MEANINGFUL_TEXT_RE = re.compile(r"[A-Za-z0-9]{2,}")
_CITATION_GROUP_RE = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")


def validate_question(raw_question, max_chars=DEFAULT_MAX_QUESTION_CHARS):
    if raw_question is None:
        raise AppError(
            "Request must include a 'question' field.",
            status_code=400,
            code="MISSING_QUESTION",
        )
    if not isinstance(raw_question, str):
        raise AppError(
            "Field 'question' must be a text string.",
            status_code=400,
            code="INVALID_QUESTION_TYPE",
        )

    cleaned = raw_question.strip()
    if not cleaned:
        raise AppError(
            "Question cannot be empty or whitespace-only.",
            status_code=400,
            code="EMPTY_QUESTION",
        )
    if len(cleaned) > max_chars:
        raise AppError(
            f"Question exceeds the maximum allowed length of {max_chars} characters.",
            status_code=413,
            code="QUESTION_TOO_LONG",
        )
    if not _MEANINGFUL_TEXT_RE.search(cleaned):
        raise AppError(
            "Question must contain meaningful alphanumeric text.",
            status_code=400,
            code="MEANINGLESS_QUESTION",
        )
    return cleaned


def validate_rag_top_k(raw_value, default=DEFAULT_RAG_TOP_K, max_value=MAX_RAG_TOP_K):
    if raw_value is None:
        return default
    if isinstance(raw_value, bool):
        raise AppError(
            f"top_k must be an integer between 1 and {max_value}.",
            status_code=400,
            code="INVALID_TOP_K",
        )
    try:
        top_k = int(raw_value)
    except (ValueError, TypeError) as exc:
        raise AppError(
            f"top_k must be an integer between 1 and {max_value}.",
            status_code=400,
            code="INVALID_TOP_K",
        ) from exc

    if top_k < 1 or top_k > max_value:
        raise AppError(
            f"top_k must be between 1 and {max_value}.",
            status_code=400,
            code="INVALID_TOP_K",
        )
    return top_k


def validate_and_resolve_filters(raw_filters, supabase_service=None):
    """Validate optional `filters` object containing `document_id` and `category`/`category_id`."""
    if raw_filters is None:
        return None, None
    if not isinstance(raw_filters, dict):
        raise AppError(
            "Field 'filters' must be a JSON object.",
            status_code=400,
            code="INVALID_FILTERS",
        )

    allowed_keys = {"document_id", "category", "category_id"}
    unknown_keys = set(raw_filters.keys()) - allowed_keys
    if unknown_keys:
        raise AppError(
            f"Unsupported filter field(s): {', '.join(sorted(unknown_keys))}.",
            status_code=400,
            code="INVALID_FILTERS",
        )

    document_id = raw_filters.get("document_id")
    if document_id is not None and document_id != "":
        if not isinstance(document_id, str):
            raise AppError(
                "filters.document_id must be a valid UUID string.",
                status_code=400,
                code="INVALID_FILTERS",
            )
        document_id = validate_uuid(document_id, field_name="filters.document_id")
    else:
        document_id = None

    raw_category = raw_filters.get("category_id")
    if raw_category is None or raw_category == "":
        raw_category = raw_filters.get("category")

    category_id = None
    if raw_category is not None and raw_category != "":
        if not isinstance(raw_category, str):
            raise AppError(
                "filters.category must be a category UUID or code string.",
                status_code=400,
                code="INVALID_FILTERS",
            )
        cat_str = raw_category.strip()
        try:
            category_id = validate_uuid(cat_str, field_name="filters.category")
        except AppError:
            # Allow resolving exact category code (e.g. "cs.CV") via existing Supabase categories
            if supabase_service is None or not hasattr(supabase_service, "list_categories"):
                raise AppError(
                    "filters.category must be a valid category UUID.",
                    status_code=400,
                    code="INVALID_FILTERS",
                ) from None
            categories = supabase_service.list_categories()
            matched = next(
                (
                    c["id"]
                    for c in categories
                    if str(c.get("name", "")).lower() == cat_str.lower()
                ),
                None,
            )
            if not matched:
                raise AppError(
                    f"Unknown category filter '{cat_str}'.",
                    status_code=400,
                    code="INVALID_FILTERS",
                ) from None
            category_id = matched

    return document_id, category_id


def _make_excerpt(text, limit=DEFAULT_EXCERPT_CHARS):
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    clipped = cleaned[:limit].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{clipped}..."


def _format_page_label(page_start, page_end):
    if page_start is None and page_end is None:
        return "Unknown"
    if page_end is None or page_start == page_end:
        return f"{page_start}"
    return f"{page_start}-{page_end}"


def _is_relevant_chunk(chunk):
    """Ensure retrieved chunk carries readable text and meets minimum relevance."""
    content = (chunk.get("content") or "").strip()
    if not content:
        return False

    # Keyword matches already passed BM25 token overlap
    if chunk.get("keyword_rank") is not None:
        return True

    # Semantic-only hit: require non-trivial cosine similarity when provided
    sem_score = chunk.get("semantic_score")
    if sem_score is not None and float(sem_score) < MIN_SEMANTIC_ONLY_SCORE:
        return False

    return True


def build_rag_context_and_citations(
    retrieved_chunks,
    max_context_chars=DEFAULT_MAX_CONTEXT_CHARS,
):
    """Build grounded prompt context strictly from readable `content` and emit citations.

    Only chunks that fit into `max_context_chars` are included in BOTH the prompt
    and the returned `citations` list, guaranteeing exact 1-to-1 numbering `[1]..[N]`.
    """
    context_blocks = []
    citations = []
    used_chars = 0

    for chunk in retrieved_chunks:
        if not _is_relevant_chunk(chunk):
            continue

        citation_number = len(citations) + 1
        title = (chunk.get("document_title") or chunk.get("filename") or "Untitled").strip()
        page_start = chunk.get("page_start")
        page_end = chunk.get("page_end")
        page_label = _format_page_label(page_start, page_end)
        content = chunk["content"].strip()

        header = f"[{citation_number}] Title: {title} | Pages: {page_label}\n"
        separator = "\n\n" if context_blocks else ""
        overhead = len(separator) + len(header)
        remaining = max_context_chars - used_chars - overhead

        if remaining <= 0:
            break

        if len(content) > remaining:
            # Keep a meaningful clipped chunk only if enough space remains
            if remaining < 120 and citations:
                break
            if remaining < 20:
                break
            snippet_for_prompt = _make_excerpt(content, limit=remaining)
            block_text = f"{separator}{header}{snippet_for_prompt}"
        else:
            snippet_for_prompt = content
            block_text = f"{separator}{header}{content}"

        context_blocks.append(block_text)
        used_chars += len(block_text)

        score = chunk.get("rrf_score")
        if score is None:
            score = chunk.get("hybrid_score")

        citations.append(
            {
                "citation_number": citation_number,
                "document_id": chunk.get("document_id"),
                "title": title,
                "filename": chunk.get("filename"),
                "page_start": page_start,
                "page_end": page_end,
                "chunk_id": chunk.get("chunk_id"),
                "excerpt": _make_excerpt(content, limit=DEFAULT_EXCERPT_CHARS),
                "retrieval_score": score,
                "sources": chunk.get("sources"),
            }
        )

    return "".join(context_blocks), citations


_REFUSAL_PHRASES = (
    "do not contain sufficient evidence",
    "does not contain sufficient evidence",
    "insufficient evidence to answer",
    "not contain sufficient evidence to answer",
    "cannot answer this question based on the provided",
    "no relevant information in the provided",
)


def is_insufficient_evidence_response(answer_text):
    """Return True if the LLM answer is an insufficient-evidence refusal."""
    if not answer_text or not isinstance(answer_text, str):
        return False
    lowered = " ".join(answer_text.lower().split())
    return any(phrase in lowered for phrase in _REFUSAL_PHRASES)


def validate_and_sanitize_citations(answer_text, max_valid_citation):
    """Remove any citation markers `[n]` that do not map to `[1..max_valid_citation]`.

    Returns `(sanitized_answer, unsupported_numbers_removed)`.
    """
    if not answer_text:
        return "", []

    removed = []

    def _replace_group(match):
        raw_nums = [part.strip() for part in match.group(1).split(",")]
        kept = []
        for raw in raw_nums:
            num = int(raw)
            if 1 <= num <= max_valid_citation:
                if raw not in kept:
                    kept.append(raw)
            else:
                removed.append(num)
        if not kept:
            return ""
        return f"[{', '.join(kept)}]"

    cleaned = _CITATION_GROUP_RE.sub(_replace_group, answer_text)
    # Collapse stray spaces introduced by removed markers (e.g., "fact  ." -> "fact.")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    return cleaned.strip(), removed


def answer_question_with_rag(
    question,
    supabase_service,
    embedding_service,
    faiss_service,
    bm25_service,
    groq_service,
    top_k=DEFAULT_RAG_TOP_K,
    filters=None,
    max_question_chars=DEFAULT_MAX_QUESTION_CHARS,
    max_context_chars=DEFAULT_MAX_CONTEXT_CHARS,
    max_top_k=MAX_RAG_TOP_K,
):
    """Single-turn Retrieval-Augmented Generation using Hybrid Search (RRF) + Groq."""
    start_time = time.perf_counter()

    cleaned_question = validate_question(question, max_chars=max_question_chars)
    validated_top_k = validate_rag_top_k(top_k, default=DEFAULT_RAG_TOP_K, max_value=max_top_k)
    document_id, category_id = validate_and_resolve_filters(
        filters, supabase_service=supabase_service
    )

    # 1. Retrieve relevant chunks using EXISTING Hybrid Search (RRF default)
    try:
        retrieval = run_hybrid_search(
            query=cleaned_question,
            supabase_service=supabase_service,
            embedding_service=embedding_service,
            faiss_service=faiss_service,
            bm25_service=bm25_service,
            top_k=validated_top_k,
            strategy="rrf",
            rrf_k=DEFAULT_RRF_K,
            document_id=document_id,
            category_id=category_id,
        )
    except AppError as exc:
        if exc.code in {"HYBRID_SEARCH_UNAVAILABLE", "SUPABASE_NOT_CONFIGURED"}:
            raise
        raise AppError(
            "Retrieval service failed while searching uploaded documents.",
            status_code=503,
            code="RETRIEVAL_UNAVAILABLE",
        ) from None
    except Exception:
        raise AppError(
            "Retrieval service failed while searching uploaded documents.",
            status_code=503,
            code="RETRIEVAL_UNAVAILABLE",
        ) from None

    retrieved_chunks = retrieval.get("results") or []

    # 2. Build bounded grounded context strictly from readable `content`
    context_text, citations = build_rag_context_and_citations(
        retrieved_chunks,
        max_context_chars=max_context_chars,
    )

    # 3. Insufficient-evidence safeguard — NEVER ask Groq to hallucinate
    if not citations or not context_text.strip():
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
            "citations": [],
            "retrieval_method": DEFAULT_RETRIEVAL_METHOD,
            "retrieved_chunk_count": 0,
            "model_name": groq_service.model_name,
            "response_status": "insufficient_evidence",
            "partial_retrieval": bool(retrieval.get("partial_result", False)),
            "latency_ms": elapsed_ms,
        }

    # 4. Call Groq with grounded prompt
    user_prompt = (
        f"Context excerpts from uploaded research documents:\n\n"
        f"{context_text}\n\n"
        f"Question: {cleaned_question}\n\n"
        f"Provide a clear, factual answer grounded ONLY in the excerpts above, "
        f"citing sources using [1], [2], etc."
    )
    raw_answer = groq_service.generate_answer(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )

    # 5. Validate & sanitize citation markers against actual retrieved sources
    sanitized_answer, unsupported_removed = validate_and_sanitize_citations(
        raw_answer,
        max_valid_citation=len(citations),
    )

    is_refusal = is_insufficient_evidence_response(sanitized_answer)
    if is_refusal:
        citations = []
        response_status = "insufficient_evidence"
    else:
        response_status = "answered"

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return {
        "answer": sanitized_answer,
        "citations": citations,
        "retrieval_method": DEFAULT_RETRIEVAL_METHOD,
        "retrieved_chunk_count": len(citations),
        "model_name": groq_service.model_name,
        "response_status": response_status,
        "partial_retrieval": bool(retrieval.get("partial_result", False)),
        "unsupported_citations_removed": len(unsupported_removed),
        "latency_ms": elapsed_ms,
    }
