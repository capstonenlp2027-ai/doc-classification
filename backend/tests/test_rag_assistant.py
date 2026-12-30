import json
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app import create_app
from app.config import Config
from app.services.groq_service import GroqService, is_groq_configured
from app.services.rag_service import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    answer_question_with_rag,
    build_rag_context_and_citations,
    validate_and_resolve_filters,
    validate_and_sanitize_citations,
    validate_question,
    validate_rag_top_k,
)
from app.utils.errors import AppError

FAKE_SECRET_KEY = "gsk_super_secret_test_key_do_not_leak_987654"


def _make_chunk(
    chunk_id=None,
    document_id=None,
    title="Deep Learning for Brain Tumor Detection",
    filename="brain_tumor.pdf",
    content="Convolutional neural networks achieve strong segmentation accuracy on MRI scans.",
    processed_text="convolutional neural network achieve strong segmentation accuracy mri scan",
    page_start=3,
    page_end=4,
    rrf_score=0.0325,
    semantic_score=0.81,
    keyword_rank=1,
    sources="both",
):
    return {
        "chunk_id": chunk_id or str(uuid.uuid4()),
        "document_id": document_id or str(uuid.uuid4()),
        "document_title": title,
        "filename": filename,
        "content": content,
        "processed_text": processed_text,
        "page_start": page_start,
        "page_end": page_end,
        "rrf_score": rrf_score,
        "semantic_score": semantic_score,
        "keyword_rank": keyword_rank,
        "sources": sources,
    }


def _make_completion(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


def _create_test_app(extra_config=None):
    class TestConfig(Config):
        TESTING = True
        SUPABASE_URL = ""
        SUPABASE_SERVICE_ROLE_KEY = ""
        GROQ_API_KEY = ""
        GROQ_MODEL = "llama-3.1-8b-instant"

    if extra_config:
        for key, value in extra_config.items():
            setattr(TestConfig, key, value)

    return create_app(TestConfig)


# -----------------------------------------------------------------------------
# 1. Input Validation Tests
# -----------------------------------------------------------------------------
def test_validate_question_rejects_invalid_inputs():
    with pytest.raises(AppError) as exc:
        validate_question(None)
    assert exc.value.status_code == 400
    assert exc.value.code == "MISSING_QUESTION"

    with pytest.raises(AppError) as exc:
        validate_question(12345)
    assert exc.value.status_code == 400
    assert exc.value.code == "INVALID_QUESTION_TYPE"

    with pytest.raises(AppError) as exc:
        validate_question("   \n\t  ")
    assert exc.value.status_code == 400
    assert exc.value.code == "EMPTY_QUESTION"

    with pytest.raises(AppError) as exc:
        validate_question("??? !!! ...")
    assert exc.value.status_code == 400
    assert exc.value.code == "MEANINGLESS_QUESTION"

    with pytest.raises(AppError) as exc:
        validate_question("a" * 2001, max_chars=2000)
    assert exc.value.status_code == 413
    assert exc.value.code == "QUESTION_TOO_LONG"

    assert validate_question("  What models detect brain tumors?  ") == (
        "What models detect brain tumors?"
    )


@pytest.mark.parametrize("bad_value", [0, -2, 11, True, False, "abc"])
def test_validate_rag_top_k_rejects_invalid_values(bad_value):
    with pytest.raises(AppError) as exc:
        validate_rag_top_k(bad_value, max_value=10)
    assert exc.value.status_code == 400
    assert exc.value.code == "INVALID_TOP_K"


def test_validate_and_resolve_filters():
    doc_id = str(uuid.uuid4())
    cat_id = str(uuid.uuid4())

    assert validate_and_resolve_filters(None) == (None, None)

    with pytest.raises(AppError) as exc:
        validate_and_resolve_filters("not-a-dict")
    assert exc.value.code == "INVALID_FILTERS"

    with pytest.raises(AppError) as exc:
        validate_and_resolve_filters({"unknown_key": "value"})
    assert exc.value.code == "INVALID_FILTERS"

    with pytest.raises(AppError) as exc:
        validate_and_resolve_filters({"document_id": "bad-uuid"})
    assert exc.value.status_code == 400

    mock_supa = MagicMock()
    mock_supa.list_categories.return_value = [
        {"id": cat_id, "name": "cs.CV"},
        {"id": str(uuid.uuid4()), "name": "cs.LG"},
    ]

    # Exact category code resolved to UUID
    resolved_doc, resolved_cat = validate_and_resolve_filters(
        {"document_id": doc_id, "category": "cs.CV"},
        supabase_service=mock_supa,
    )
    assert resolved_doc == doc_id
    assert resolved_cat == cat_id

    # Unknown category code rejected
    with pytest.raises(AppError) as exc:
        validate_and_resolve_filters(
            {"category": "astro-ph.CO"},
            supabase_service=mock_supa,
        )
    assert exc.value.code == "INVALID_FILTERS"

    # Direct category UUID accepted without DB lookup
    resolved_doc, resolved_cat = validate_and_resolve_filters(
        {"category_id": cat_id},
        supabase_service=None,
    )
    assert resolved_doc is None
    assert resolved_cat == cat_id


# -----------------------------------------------------------------------------
# 2. Citation Building, Context Limits & Sanitization
# -----------------------------------------------------------------------------
def test_build_rag_context_uses_readable_content_and_limits_size():
    c1 = _make_chunk(
        title="Paper One",
        filename="p1.pdf",
        content="Readable sentence one. " * 10,
        processed_text="CLEANED_SHOULD_NOT_APPEAR",
        page_start=1,
        page_end=2,
    )
    c2 = _make_chunk(
        title="Paper Two",
        filename="p2.pdf",
        content="Readable sentence two. " * 30,
        processed_text="CLEANED_TWO_SHOULD_NOT_APPEAR",
        page_start=5,
        page_end=5,
    )
    c3 = _make_chunk(
        title="Paper Three",
        filename="p3.pdf",
        content="Readable sentence three. " * 30,
        page_start=8,
        page_end=9,
    )

    context_text, citations = build_rag_context_and_citations(
        [c1, c2, c3],
        max_context_chars=360,
    )

    assert len(context_text) <= 360
    assert "CLEANED_SHOULD_NOT_APPEAR" not in context_text
    assert "CLEANED_TWO_SHOULD_NOT_APPEAR" not in context_text
    assert "Readable sentence one." in context_text
    assert len(citations) >= 1
    assert len(citations) < 3
    assert [c["citation_number"] for c in citations] == list(range(1, len(citations) + 1))


def test_validate_and_sanitize_citations_removes_unsupported_markers():
    raw = "CNNs detect tumors accurately [1]. Unverified claim [9]. Mixed [1, 99] and zero [0]."
    sanitized, removed = validate_and_sanitize_citations(raw, max_valid_citation=2)

    assert "[1]" in sanitized
    assert "[9]" not in sanitized
    assert "[99]" not in sanitized
    assert "[0]" not in sanitized
    assert "Unverified claim." in sanitized
    assert "Mixed [1]" in sanitized
    assert removed == [9, 99, 0]


# -----------------------------------------------------------------------------
# 3. RAG Service Workflow Tests (Mocked Retrieval & Groq)
# -----------------------------------------------------------------------------
def test_rag_success_returns_grounded_answer_and_exact_citations():
    doc_id = str(uuid.uuid4())
    chunk_id = str(uuid.uuid4())
    chunk = _make_chunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        title="U-Net Medical Segmentation",
        filename="unet.pdf",
        content="U-Net uses an encoder-decoder structure with skip connections for MRI tumor segmentation.",
        processed_text="unet encoder decoder skip connection mri tumor segmentation",
        page_start=4,
        page_end=5,
        rrf_score=0.032787,
        sources="both",
    )

    mock_groq = MagicMock()
    mock_groq.model_name = "llama-3.1-8b-instant"
    mock_groq.generate_answer.return_value = (
        "U-Net uses skip connections for MRI tumor segmentation [1]. Unsupported note [5]."
    )

    with patch(
        "app.services.rag_service.run_hybrid_search",
        return_value={"results": [chunk], "partial_result": False},
    ) as mock_search:
        result = answer_question_with_rag(
            question="How does U-Net segment MRI tumors?",
            supabase_service=MagicMock(),
            embedding_service=MagicMock(),
            faiss_service=MagicMock(),
            bm25_service=MagicMock(),
            groq_service=mock_groq,
            top_k=5,
            filters={"document_id": doc_id},
        )

    mock_search.assert_called_once()
    call_kwargs = mock_search.call_args.kwargs
    assert call_kwargs["strategy"] == "rrf"
    assert call_kwargs["top_k"] == 5
    assert call_kwargs["document_id"] == doc_id

    # Verify original readable content (not processed_text) was passed to Groq
    sent_user_prompt = mock_groq.generate_answer.call_args.kwargs["user_prompt"]
    assert "encoder-decoder structure with skip connections" in sent_user_prompt
    assert "unet encoder decoder skip connection" not in sent_user_prompt

    assert result["response_status"] == "answered"
    assert result["retrieval_method"] == "hybrid_rrf"
    assert result["retrieved_chunk_count"] == 1
    assert result["model_name"] == "llama-3.1-8b-instant"
    assert result["unsupported_citations_removed"] == 1
    assert "[1]" in result["answer"]
    assert "[5]" not in result["answer"]

    assert len(result["citations"]) == 1
    cit = result["citations"][0]
    assert cit["citation_number"] == 1
    assert cit["document_id"] == doc_id
    assert cit["chunk_id"] == chunk_id
    assert cit["title"] == "U-Net Medical Segmentation"
    assert cit["filename"] == "unet.pdf"
    assert cit["page_start"] == 4
    assert cit["page_end"] == 5
    assert cit["retrieval_score"] == pytest.approx(0.032787)
    assert cit["sources"] == "both"
    assert "encoder-decoder" in cit["excerpt"]


def test_rag_no_relevant_context_does_not_call_groq():
    low_score_semantic_only = _make_chunk(
        keyword_rank=None,
        semantic_score=0.12,
        sources="semantic",
    )
    mock_groq = MagicMock()
    mock_groq.model_name = "llama-3.1-8b-instant"

    for retrieval_results in ([], [low_score_semantic_only]):
        with patch(
            "app.services.rag_service.run_hybrid_search",
            return_value={"results": retrieval_results, "partial_result": False},
        ):
            result = answer_question_with_rag(
                question="What is quantum gravity string theory?",
                supabase_service=MagicMock(),
                embedding_service=MagicMock(),
                faiss_service=MagicMock(),
                bm25_service=MagicMock(),
                groq_service=mock_groq,
            )

        assert result["response_status"] == "insufficient_evidence"
        assert result["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
        assert result["citations"] == []
        assert result["retrieved_chunk_count"] == 0
        mock_groq.generate_answer.assert_not_called()


def test_rag_handles_retrieval_unavailable():
    mock_groq = MagicMock()
    mock_groq.model_name = "llama-3.1-8b-instant"

    with patch(
        "app.services.rag_service.run_hybrid_search",
        side_effect=AppError("Unavailable", status_code=503, code="HYBRID_SEARCH_UNAVAILABLE"),
    ):
        with pytest.raises(AppError) as exc:
            answer_question_with_rag(
                question="What are transformers?",
                supabase_service=MagicMock(),
                embedding_service=MagicMock(),
                faiss_service=MagicMock(),
                bm25_service=MagicMock(),
                groq_service=mock_groq,
            )
    assert exc.value.status_code == 503
    assert exc.value.code == "HYBRID_SEARCH_UNAVAILABLE"

    with patch(
        "app.services.rag_service.run_hybrid_search",
        side_effect=RuntimeError("Internal DB traceback /secret/path"),
    ):
        with pytest.raises(AppError) as exc:
            answer_question_with_rag(
                question="What are transformers?",
                supabase_service=MagicMock(),
                embedding_service=MagicMock(),
                faiss_service=MagicMock(),
                bm25_service=MagicMock(),
                groq_service=mock_groq,
            )
    assert exc.value.status_code == 503
    assert exc.value.code == "RETRIEVAL_UNAVAILABLE"
    assert "/secret/path" not in exc.value.message


# -----------------------------------------------------------------------------
# 4. GroqService Error Handling & Leakage Prevention Tests
# -----------------------------------------------------------------------------
def test_groq_service_missing_or_placeholder_key():
    assert is_groq_configured({"GROQ_API_KEY": ""}) is False
    assert is_groq_configured({"GROQ_API_KEY": "your-groq-api-key-here"}) is False
    assert is_groq_configured({"GROQ_API_KEY": FAKE_SECRET_KEY}) is True

    svc = GroqService(api_key="")
    with pytest.raises(AppError) as exc:
        svc.generate_answer("system", "user")
    assert exc.value.status_code == 503
    assert exc.value.code == "GROQ_NOT_CONFIGURED"


@pytest.mark.parametrize(
    "exc_class_name, expected_status, expected_code",
    [
        ("RateLimitError", 429, "GROQ_RATE_LIMITED"),
        ("APITimeoutError", 504, "GROQ_TIMEOUT"),
        ("APIConnectionError", 502, "GROQ_NETWORK_ERROR"),
        ("AuthenticationError", 502, "GROQ_AUTH_FAILED"),
        ("NotFoundError", 502, "GROQ_MODEL_UNAVAILABLE"),
        ("InternalServerError", 502, "GROQ_API_ERROR"),
    ],
)
def test_groq_service_maps_sdk_errors_without_leaking_key(
    exc_class_name, expected_status, expected_code
):
    error_cls = type(exc_class_name, (Exception,), {})
    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = error_cls(
        f"Failed using key {FAKE_SECRET_KEY} at C:\\internal\\path"
    )

    svc = GroqService(api_key=FAKE_SECRET_KEY, client=fake_client)
    with pytest.raises(AppError) as exc:
        svc.generate_answer("system", "user")

    assert exc.value.status_code == expected_status
    assert exc.value.code == expected_code
    assert FAKE_SECRET_KEY not in exc.value.message
    assert "internal" not in exc.value.message


def test_groq_service_rejects_invalid_or_empty_responses():
    for bad_response in (
        SimpleNamespace(choices=[]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="   "))]),
        SimpleNamespace(choices=[SimpleNamespace(message=None)]),
        object(),
    ):
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = bad_response
        svc = GroqService(api_key=FAKE_SECRET_KEY, client=fake_client)
        with pytest.raises(AppError) as exc:
            svc.generate_answer("system", "user")
        assert exc.value.status_code == 502
        assert exc.value.code == "GROQ_INVALID_RESPONSE"


def test_groq_service_returns_trimmed_text():
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _make_completion(
        "  Grounded answer [1].  "
    )
    svc = GroqService(api_key=FAKE_SECRET_KEY, client=fake_client)
    assert svc.generate_answer("system", "user") == "Grounded answer [1]."


# -----------------------------------------------------------------------------
# 5. Flask API Endpoint Tests (`/api/assistant/status` & `/api/assistant/ask`)
# -----------------------------------------------------------------------------
def test_assistant_status_unconfigured_and_no_leakage():
    app = _create_test_app()
    client = app.test_client()

    resp = client.get("/api/assistant/status")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["success"] is True
    data = body["data"]
    assert data["groq_configured"] is False
    assert data["rag_available"] is False
    assert data["status"] == "groq_not_configured"
    assert data["retrieval_method"] == "hybrid_rrf"
    assert data["single_turn_only"] is True
    assert data["retrieval_dependencies"]["supabase_configured"] is False

    serialized = json.dumps(body)
    assert "GROQ_API_KEY" not in serialized
    assert "SUPABASE_SERVICE_ROLE_KEY" not in serialized
    assert "C:\\" not in serialized
    assert "backend" not in serialized.lower()


def test_assistant_status_configured_and_ready_mocked():
    app = _create_test_app(
        {
            "GROQ_API_KEY": FAKE_SECRET_KEY,
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "fake-service-role-key",
        }
    )
    client = app.test_client()

    fake_faiss = MagicMock()
    fake_faiss.get_status.return_value = {"initialized": True, "empty": False, "vector_count": 12}
    fake_bm25 = MagicMock()
    fake_bm25.get_status.return_value = {"initialized": True, "empty": False, "chunk_count": 12}
    fake_emb = MagicMock()
    fake_emb.is_loaded.return_value = True

    with (
        patch("app.routes.assistant_routes.is_groq_sdk_installed", return_value=True),
        patch("app.routes.assistant_routes._get_faiss", return_value=fake_faiss),
        patch("app.routes.assistant_routes._get_bm25", return_value=fake_bm25),
        patch("app.routes.assistant_routes._get_embeddings", return_value=fake_emb),
    ):
        resp = client.get("/api/assistant/status")

    assert resp.status_code == 200
    body = resp.get_json()
    data = body["data"]
    assert data["groq_configured"] is True
    assert data["rag_available"] is True
    assert data["status"] == "ready"
    assert data["retrieval_dependencies"]["retrieval_ready"] is True
    assert data["retrieval_dependencies"]["faiss_vector_count"] == 12
    assert data["retrieval_dependencies"]["bm25_chunk_count"] == 12

    serialized = json.dumps(body)
    assert FAKE_SECRET_KEY not in serialized
    assert "fake-service-role-key" not in serialized


def test_assistant_ask_endpoint_validation_and_success():
    app = _create_test_app({"GROQ_API_KEY": FAKE_SECRET_KEY})
    client = app.test_client()

    # Invalid JSON
    resp = client.post(
        "/api/assistant/ask",
        data="not-json",
        content_type="application/json",
    )
    assert resp.status_code == 400
    assert resp.get_json()["error"]["code"] == "INVALID_JSON"

    # Missing question field
    resp = client.post("/api/assistant/ask", json={"top_k": 3})
    assert resp.status_code == 400
    assert resp.get_json()["error"]["code"] == "MISSING_QUESTION"

    # Unconfigured Supabase returns 503 cleanly without leaking secrets
    resp = client.post(
        "/api/assistant/ask",
        json={"question": "How does self-attention work?", "top_k": 5},
    )
    assert resp.status_code == 503
    assert resp.get_json()["error"]["code"] == "SUPABASE_NOT_CONFIGURED"

    # Successful ask with mocked retrieval & Groq
    chunk = _make_chunk(title="Transformer Paper", filename="attn.pdf", page_start=2, page_end=2)
    fake_groq = MagicMock()
    fake_groq.model_name = "llama-3.1-8b-instant"
    fake_groq.generate_answer.return_value = "Self-attention relates positions in a sequence [1]."

    with (
        patch("app.routes.assistant_routes._get_supabase", return_value=MagicMock()),
        patch("app.routes.assistant_routes._get_embeddings", return_value=MagicMock()),
        patch("app.routes.assistant_routes._get_faiss", return_value=MagicMock()),
        patch("app.routes.assistant_routes._get_bm25", return_value=MagicMock()),
        patch("app.routes.assistant_routes._get_groq", return_value=fake_groq),
        patch(
            "app.services.rag_service.run_hybrid_search",
            return_value={"results": [chunk], "partial_result": False},
        ),
    ):
        resp = client.post(
            "/api/assistant/ask",
            json={
                "question": "How does self-attention work?",
                "top_k": 5,
                "filters": {"document_id": None, "category": None},
            },
        )

    assert resp.status_code == 200
    body = resp.get_json()
    assert body["success"] is True
    data = body["data"]
    assert data["response_status"] == "answered"
    assert data["retrieval_method"] == "hybrid_rrf"
    assert data["retrieved_chunk_count"] == 1
    assert data["model_name"] == "llama-3.1-8b-instant"
    assert data["citations"][0]["title"] == "Transformer Paper"
    assert FAKE_SECRET_KEY not in json.dumps(body)


def test_groq_service_passes_reasoning_params_for_gpt_oss_and_max_completion_tokens():
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _make_completion("Grounded answer [1].")

    oss_svc = GroqService(
        api_key=FAKE_SECRET_KEY,
        model_name="openai/gpt-oss-20b",
        max_tokens=2048,
        reasoning_effort="low",
        reasoning_format="hidden",
        client=fake_client,
    )
    assert oss_svc.generate_answer("sys", "usr") == "Grounded answer [1]."
    oss_kwargs = fake_client.chat.completions.create.call_args.kwargs
    assert oss_kwargs["max_completion_tokens"] == 2048
    assert "max_tokens" not in oss_kwargs
    assert oss_kwargs["reasoning_effort"] == "low"
    assert oss_kwargs["reasoning_format"] == "hidden"

    fake_client.chat.completions.create.reset_mock()
    llama_svc = GroqService(
        api_key=FAKE_SECRET_KEY,
        model_name="llama-3.1-8b-instant",
        max_tokens=2048,
        client=fake_client,
    )
    llama_svc.generate_answer("sys", "usr")
    llama_kwargs = fake_client.chat.completions.create.call_args.kwargs
    assert llama_kwargs["max_completion_tokens"] == 2048
    assert "reasoning_effort" not in llama_kwargs
    assert "reasoning_format" not in llama_kwargs


def test_rag_clears_citations_on_llm_insufficient_evidence_refusal():
    chunk = _make_chunk(title="Diabetes Paper", filename="r1.pdf", page_start=4, page_end=4)
    fake_groq = MagicMock()
    fake_groq.model_name = "openai/gpt-oss-20b"
    fake_groq.generate_answer.return_value = INSUFFICIENT_EVIDENCE_MESSAGE

    with patch(
        "app.services.rag_service.run_hybrid_search",
        return_value={"results": [chunk], "partial_result": False},
    ):
        result = answer_question_with_rag(
            question="What is the capital of France?",
            supabase_service=MagicMock(),
            embedding_service=MagicMock(),
            faiss_service=MagicMock(),
            bm25_service=MagicMock(),
            groq_service=fake_groq,
        )

    assert result["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
    assert result["response_status"] == "insufficient_evidence"
    assert result["citations"] == []
    assert result["retrieved_chunk_count"] == 0
