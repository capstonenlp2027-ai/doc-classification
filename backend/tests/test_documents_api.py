import io
import uuid
from unittest.mock import MagicMock, patch

import pytest

from app import create_app
from app.config import Config
from app.utils.errors import AppError

MINIMAL_PDF_BYTES = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"


class TestConfig(Config):
    TESTING = True
    MAX_UPLOAD_SIZE_MB = 1
    MAX_CONTENT_LENGTH = 1 * 1024 * 1024  # 1 MB for fast oversize test
    SUPABASE_URL = "https://example.supabase.co"
    SUPABASE_SERVICE_ROLE_KEY = "test-service-role-key"
    SUPABASE_STORAGE_BUCKET = "documents"


class UnconfiguredSupabaseConfig(Config):
    TESTING = True
    SUPABASE_URL = ""
    SUPABASE_SERVICE_ROLE_KEY = ""


@pytest.fixture
def client():
    app = create_app(TestConfig)
    return app.test_client()


def test_health_reports_phase3(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.get_json()
    assert body["success"] is True
    assert body["data"]["status"] == "ok"
    assert body["data"]["integrations"]["supabase_db_storage"] == "configured"
    assert body["data"]["integrations"]["pdf_extraction_pymupdf"] == "ready"
    assert body["data"]["integrations"]["nlp_preprocessing_nltk"] == "ready"


def test_unconfigured_supabase_returns_503():
    app = create_app(UnconfiguredSupabaseConfig)
    c = app.test_client()
    res = c.get("/api/documents")
    assert res.status_code == 503
    body = res.get_json()
    assert body["success"] is False
    assert body["error"]["code"] == "SUPABASE_NOT_CONFIGURED"


def test_upload_missing_file_returns_400(client):
    res = client.post("/api/documents/upload", data={}, content_type="multipart/form-data")
    assert res.status_code == 400
    assert res.get_json()["error"]["code"] == "MISSING_FILE"


def test_upload_non_pdf_extension_rejected(client):
    res = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(b"hello world"), "notes.txt", "text/plain")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 415
    assert res.get_json()["error"]["code"] == "UNSUPPORTED_FILE_TYPE"


def test_upload_path_traversal_filename_rejected(client):
    res = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(MINIMAL_PDF_BYTES), "../../evil.pdf", "application/pdf")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
    assert res.get_json()["error"]["code"] == "UNSAFE_FILENAME"


def test_upload_empty_pdf_rejected(client):
    res = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(b""), "empty.pdf", "application/pdf")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
    assert res.get_json()["error"]["code"] == "EMPTY_FILE"


def test_upload_fake_pdf_magic_bytes_rejected(client):
    res = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(b"NOT A REAL PDF"), "fake.pdf", "application/pdf")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 415
    assert res.get_json()["error"]["code"] == "INVALID_PDF_CONTENT"


def test_upload_oversized_pdf_rejected(client):
    big_pdf = MINIMAL_PDF_BYTES + (b"A" * (1024 * 1024 + 500))
    res = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(big_pdf), "large.pdf", "application/pdf")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 413
    assert res.get_json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_invalid_uuid_rejected(client):
    assert client.get("/api/documents/not-a-uuid").status_code == 400
    assert client.get("/api/documents/not-a-uuid/file-url").status_code == 400
    assert client.delete("/api/documents/not-a-uuid").status_code == 400


@patch("app.routes.document_routes.SupabaseService")
def test_upload_duplicate_returns_409(mock_service_cls, client):
    mock_service = MagicMock()
    mock_service.find_document_by_hash.return_value = {
        "id": str(uuid.uuid4()),
        "filename": "existing.pdf",
    }
    mock_service_cls.return_value = mock_service

    res = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(MINIMAL_PDF_BYTES), "existing.pdf", "application/pdf")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 409
    assert res.get_json()["error"]["code"] == "DUPLICATE_DOCUMENT"
    mock_service.upload_pdf_to_storage.assert_not_called()


@patch("app.routes.document_routes.SupabaseService")
def test_upload_cleans_up_storage_when_db_insert_fails(mock_service_cls, client):
    mock_service = MagicMock()
    mock_service.find_document_by_hash.return_value = None
    mock_service.insert_document.side_effect = AppError(
        "Database insert failed", status_code=502, code="DATABASE_ERROR"
    )
    mock_service_cls.return_value = mock_service

    res = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(MINIMAL_PDF_BYTES), "paper.pdf", "application/pdf")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 502
    mock_service.upload_pdf_to_storage.assert_called_once()
    uploaded_path = mock_service.upload_pdf_to_storage.call_args[0][0]
    mock_service.remove_from_storage.assert_called_once_with(uploaded_path)


@patch("app.routes.document_routes.process_document_pipeline")
@patch("app.routes.document_routes.SupabaseService")
def test_full_document_lifecycle_mocked_supabase(mock_service_cls, mock_pipeline, client):
    doc_id = str(uuid.uuid4())
    storage_path = f"shared/{doc_id}/abc12345_paper.pdf"
    doc_record = {
        "id": doc_id,
        "user_id": None,
        "filename": "paper.pdf",
        "storage_path": storage_path,
        "file_size": len(MINIMAL_PDF_BYTES),
        "file_type": "application/pdf",
        "upload_date": "2026-12-28T14:00:00+00:00",
        "processing_status": "uploaded",
        "predicted_category_id": None,
        "category": None,
        "created_at": "2026-12-28T14:00:00+00:00",
    }

    mock_service = MagicMock()
    mock_service.find_document_by_hash.return_value = None
    mock_service.insert_document.return_value = doc_record
    mock_service._serialize_document.return_value = doc_record
    mock_service.list_documents.return_value = [doc_record]
    mock_service.get_document.return_value = doc_record
    mock_service.create_signed_url.return_value = {
        "signed_url": "https://example.supabase.co/storage/v1/object/sign/documents/token",
        "expires_in": 300,
    }
    mock_service_cls.return_value = mock_service
    mock_pipeline.return_value = {
        "document": {**doc_record, "processing_status": "ready", "page_count": 1, "chunk_count": 1},
        "warnings": [],
    }

    # Upload
    up = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(MINIMAL_PDF_BYTES), "paper.pdf", "application/pdf")},
        content_type="multipart/form-data",
    )
    assert up.status_code == 201
    assert up.get_json()["data"]["document"]["filename"] == "paper.pdf"

    # List
    lst = client.get("/api/documents")
    assert lst.status_code == 200
    assert lst.get_json()["data"]["count"] == 1

    # Detail
    detail = client.get(f"/api/documents/{doc_id}")
    assert detail.status_code == 200
    assert detail.get_json()["data"]["document"]["id"] == doc_id

    # Signed URL (view & download)
    view_url = client.get(f"/api/documents/{doc_id}/file-url")
    assert view_url.status_code == 200
    assert view_url.get_json()["data"]["expires_in"] == 300
    assert view_url.get_json()["data"]["download"] is False

    dl_url = client.get(f"/api/documents/{doc_id}/file-url?download=true")
    assert dl_url.status_code == 200
    assert dl_url.get_json()["data"]["download"] is True

    # Delete
    deleted = client.delete(f"/api/documents/{doc_id}")
    assert deleted.status_code == 200
    assert deleted.get_json()["data"]["deleted"] is True
    mock_service.remove_from_storage.assert_called_once_with(storage_path)
    mock_service.delete_document_record.assert_called_once_with(doc_id, user_id=None)
