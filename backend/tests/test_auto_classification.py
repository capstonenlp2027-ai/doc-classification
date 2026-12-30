"""Unit tests for dynamic OpenAlex auto-classification in document_processor."""

from unittest.mock import MagicMock, patch
import uuid

import fitz

from app import create_app
from app.config import Config
from app.services.document_processor import auto_classify_document, process_document_pipeline


def _make_sample_pdf_bytes():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (50, 72),
        (
            "Deep learning transformer architectures improve clinical diabetes "
            "prediction using electronic health records and multi-center patient cohorts. "
            "We evaluate accuracy, precision, and recall across five validation folds."
        ),
        fontsize=11,
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_blank_pdf_bytes():
    doc = fitz.open()
    doc.new_page()
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_process_document_pipeline_auto_classifies_dynamically():
    doc_id = str(uuid.uuid4())
    cat_id = str(uuid.uuid4())

    mock_service = MagicMock()
    mock_service.update_document.side_effect = [
        {"id": doc_id, "processing_status": "processing"},
        {"id": doc_id, "processing_status": "ready", "predicted_category_id": None},
        {
            "id": doc_id,
            "processing_status": "ready",
            "predicted_category_id": cat_id,
            "category": {"id": cat_id, "name": "Medicine", "description": "oa_field_27 · Health Sciences"},
        },
    ]
    mock_service.upsert_category.return_value = {
        "id": cat_id,
        "name": "Medicine",
        "description": "oa_field_27 · Health Sciences",
    }

    fake_predictor = MagicMock()
    fake_predictor.predict.return_value = {
        "active_model": "v2",
        "predicted_field_code": "oa_field_27",
        "predicted_field_name": "Medicine",
        "predicted_domain_name": "Health Sciences",
        "decision_score": 0.412,
    }

    with patch(
        "app.services.document_processor._get_active_openalex_service",
        return_value=(fake_predictor, {"OPENALEX_MAX_ABSTRACT_CHARS": 20000}),
    ):
        result = process_document_pipeline(
            mock_service,
            doc_id,
            _make_sample_pdf_bytes(),
        )

    assert result["document"]["processing_status"] == "ready"
    assert result["document"]["predicted_category_id"] == cat_id
    mock_service.upsert_category.assert_called_once_with(
        "Medicine", description="oa_field_27 · Health Sciences"
    )
    mock_service.insert_classification_result.assert_called_once_with(
        document_id=doc_id,
        predicted_category_id=cat_id,
        confidence=None,
        is_manual_override=False,
    )


def test_auto_classify_graceful_failure_never_blocks_upload():
    doc_id = str(uuid.uuid4())
    mock_service = MagicMock()
    mock_service.update_document.side_effect = [
        {"id": doc_id, "processing_status": "processing"},
        {"id": doc_id, "processing_status": "ready", "predicted_category_id": None},
    ]
    mock_logger = MagicMock()

    with patch(
        "app.services.document_processor._get_active_openalex_service",
        side_effect=RuntimeError("Model artifacts missing"),
    ):
        result = process_document_pipeline(
            mock_service,
            doc_id,
            _make_sample_pdf_bytes(),
            logger=mock_logger,
        )

    assert result["document"]["processing_status"] == "ready"
    assert result["document"]["predicted_category_id"] is None
    mock_logger.warning.assert_called_once()


def test_scanned_empty_pdf_skips_auto_classification():
    doc_id = str(uuid.uuid4())
    mock_service = MagicMock()
    mock_service.update_document.side_effect = [
        {"id": doc_id, "processing_status": "processing"},
        {"id": doc_id, "processing_status": "failed", "is_scanned": True, "predicted_category_id": None},
    ]

    result = process_document_pipeline(mock_service, doc_id, _make_blank_pdf_bytes())
    assert result["document"]["processing_status"] == "failed"
    assert result["document"]["is_scanned"] is True
    assert result["document"]["predicted_category_id"] is None

    # Direct helper check on empty chunks/pages
    assert auto_classify_document(mock_service, doc_id, [], pages=[]) is None


def test_classify_document_endpoint_success_and_error_cases():
    doc_id = str(uuid.uuid4())
    cat_id = str(uuid.uuid4())

    class TestConfig(Config):
        TESTING = True
        SUPABASE_URL = "https://example.supabase.co"
        SUPABASE_SERVICE_ROLE_KEY = "test-service-role-key"

    app = create_app(TestConfig)
    client = app.test_client()

    mock_service = MagicMock()
    mock_service.get_document.return_value = {
        "id": doc_id,
        "filename": "paper.pdf",
        "is_scanned": False,
        "processing_status": "ready",
    }
    mock_service.list_document_chunks.return_value = [
        {"content": "Deep learning models for medical imaging and clinical diagnosis."}
    ]
    mock_service.list_document_pages.return_value = []
    mock_service.upsert_category.return_value = {
        "id": cat_id,
        "name": "Medicine",
        "description": "oa_field_27 · Health Sciences",
    }
    mock_service.update_document.return_value = {
        "id": doc_id,
        "filename": "paper.pdf",
        "predicted_category_id": cat_id,
        "category": {"id": cat_id, "name": "Medicine", "description": "oa_field_27 · Health Sciences"},
    }

    fake_predictor = MagicMock()
    fake_predictor.predict.return_value = {
        "active_model": "v2",
        "model_version": "2.0.0-exp",
        "predicted_field_code": "oa_field_27",
        "predicted_field_name": "Medicine",
        "predicted_domain_name": "Health Sciences",
        "decision_score": 0.5123,
    }

    with (
        patch("app.routes.document_routes.SupabaseService", return_value=mock_service),
        patch(
            "app.services.document_processor._get_active_openalex_service",
            return_value=(fake_predictor, {"OPENALEX_MAX_ABSTRACT_CHARS": 20000}),
        ),
    ):
        resp = client.post(f"/api/documents/{doc_id}/classify")

    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert data["document_id"] == doc_id
    assert data["predicted_category_id"] == cat_id
    assert data["category"]["name"] == "Medicine"
    assert data["decision_score"] == 0.5123
    assert data["active_model"] == "v2"

    # Scanned PDF returns 422 cleanly
    mock_service.get_document.return_value = {"id": doc_id, "is_scanned": True}
    with patch("app.routes.document_routes.SupabaseService", return_value=mock_service):
        r_scan = client.post(f"/api/documents/{doc_id}/classify")
    assert r_scan.status_code == 422
    assert r_scan.get_json()["error"]["code"] == "SCANNED_PDF_UNCLASSIFIABLE"

    # Missing chunks/pages returns 400 cleanly
    mock_service.get_document.return_value = {"id": doc_id, "is_scanned": False}
    mock_service.list_document_chunks.return_value = []
    mock_service.list_document_pages.return_value = []
    with patch("app.routes.document_routes.SupabaseService", return_value=mock_service):
        r_empty = client.post(f"/api/documents/{doc_id}/classify")
    assert r_empty.status_code == 400
    assert r_empty.get_json()["error"]["code"] == "NO_CHUNKS_TO_CLASSIFY"
