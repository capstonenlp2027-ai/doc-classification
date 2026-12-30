import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app import create_app
from app.config import Config
from app.services.supabase_service import (
    _build_client,
    check_supabase_connection,
    get_supabase_config_status,
    is_supabase_configured,
)

FAKE_URL = "https://secret-project-ref.supabase.co"
FAKE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.fake_service_role_secret"


def _make_app(extra=None):
    class TestConfig(Config):
        TESTING = True
        SUPABASE_URL = ""
        SUPABASE_SERVICE_ROLE_KEY = ""
        SUPABASE_STORAGE_BUCKET = "documents"

    if extra:
        for k, v in extra.items():
            setattr(TestConfig, k, v)
    return create_app(TestConfig)


@pytest.fixture(autouse=True)
def clear_client_cache():
    _build_client.cache_clear()
    yield
    _build_client.cache_clear()


def _mock_supabase_client(db_error=None, storage_error=None, buckets=None):
    client = MagicMock()
    query = client.table.return_value.select.return_value.limit.return_value
    if db_error is not None:
        query.execute.side_effect = db_error
    else:
        query.execute.return_value = SimpleNamespace(data=[{"id": "cat-1"}])

    if storage_error is not None:
        client.storage.list_buckets.side_effect = storage_error
    else:
        client.storage.list_buckets.return_value = buckets if buckets is not None else []
    return client


def test_missing_and_placeholder_credentials():
    for cfg in (
        {"SUPABASE_URL": "", "SUPABASE_SERVICE_ROLE_KEY": ""},
        {
            "SUPABASE_URL": "https://your-project-id.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "your-service-role-key-here",
        },
        {"SUPABASE_URL": FAKE_URL, "SUPABASE_SERVICE_ROLE_KEY": ""},
    ):
        assert get_supabase_config_status(cfg) == "not_configured"
        assert is_supabase_configured(cfg) is False

    app = _make_app()
    resp = app.test_client().get("/api/health/supabase")
    assert resp.status_code == 503
    body = resp.get_json()
    assert body["success"] is False
    assert body["error"]["code"] == "SUPABASE_NOT_CONFIGURED"
    assert body["data"]["configured"] is False
    assert body["data"]["status"] == "not_configured"
    assert body["data"]["database"]["connected"] is False
    assert body["data"]["storage"]["connected"] is False


@pytest.mark.parametrize(
    "bad_cfg",
    [
        {"SUPABASE_URL": "not-a-url", "SUPABASE_SERVICE_ROLE_KEY": FAKE_KEY},
        {"SUPABASE_URL": "ftp://example.com", "SUPABASE_SERVICE_ROLE_KEY": FAKE_KEY},
        {
            "SUPABASE_URL": FAKE_URL,
            "SUPABASE_SERVICE_ROLE_KEY": FAKE_KEY,
            "SUPABASE_STORAGE_BUCKET": "   ",
        },
    ],
)
def test_invalid_supabase_configuration(bad_cfg):
    assert get_supabase_config_status(bad_cfg) == "invalid_config"
    assert is_supabase_configured(bad_cfg) is False

    app = _make_app(bad_cfg)
    resp = app.test_client().get("/api/health/supabase")
    assert resp.status_code == 503
    body = resp.get_json()
    assert body["success"] is False
    assert body["error"]["code"] == "SUPABASE_INVALID_CONFIG"
    assert body["data"]["status"] == "invalid_config"
    serialized = json.dumps(body)
    assert FAKE_KEY not in serialized
    assert FAKE_URL not in serialized


def test_successful_mocked_database_and_private_storage_connectivity():
    fake_client = _mock_supabase_client(
        buckets=[SimpleNamespace(name="documents", id="documents", public=False)]
    )
    app = _make_app(
        {
            "SUPABASE_URL": FAKE_URL,
            "SUPABASE_SERVICE_ROLE_KEY": FAKE_KEY,
            "SUPABASE_STORAGE_BUCKET": "documents",
        }
    )

    with patch("app.services.supabase_service._build_client", return_value=fake_client):
        resp = app.test_client().get("/api/health/supabase")

    assert resp.status_code == 200
    body = resp.get_json()
    assert body["success"] is True
    data = body["data"]
    assert data["configured"] is True
    assert data["status"] == "ready"
    assert data["bucket_name"] == "documents"
    assert data["database"]["connected"] is True
    assert data["storage"]["connected"] is True
    assert data["storage"]["bucket_exists"] is True
    assert data["storage"]["bucket_private"] is True

    # Ensure strictly read-only query was executed and no secrets leaked
    fake_client.table.assert_called_once_with("categories")
    serialized = json.dumps(body)
    assert FAKE_KEY not in serialized
    assert FAKE_URL not in serialized


def test_missing_storage_bucket_returns_503():
    fake_client = _mock_supabase_client(
        buckets=[{"name": "other-bucket", "id": "other-bucket", "public": False}]
    )
    app = _make_app(
        {
            "SUPABASE_URL": FAKE_URL,
            "SUPABASE_SERVICE_ROLE_KEY": FAKE_KEY,
            "SUPABASE_STORAGE_BUCKET": "documents",
        }
    )

    with patch("app.services.supabase_service._build_client", return_value=fake_client):
        resp = app.test_client().get("/api/health/supabase")

    assert resp.status_code == 503
    body = resp.get_json()
    assert body["success"] is False
    assert body["error"]["code"] == "BUCKET_NOT_FOUND"
    assert body["data"]["status"] == "missing_bucket"
    assert body["data"]["database"]["connected"] is True
    assert body["data"]["storage"]["connected"] is True
    assert body["data"]["storage"]["bucket_exists"] is False


def test_public_bucket_is_reported_with_warning():
    fake_client = _mock_supabase_client(
        buckets=[{"name": "documents", "id": "documents", "public": True}]
    )
    with patch("app.services.supabase_service._build_client", return_value=fake_client):
        result = check_supabase_connection(
            {
                "SUPABASE_URL": FAKE_URL,
                "SUPABASE_SERVICE_ROLE_KEY": FAKE_KEY,
                "SUPABASE_STORAGE_BUCKET": "documents",
            }
        )
    assert result["status"] == "ready"
    assert result["storage"]["bucket_private"] is False
    assert "warning" in result["storage"]["message"].lower()


def test_sanitized_errors_never_leak_credentials_or_raw_exceptions():
    fake_client = _mock_supabase_client(
        db_error=RuntimeError(f"PG error at {FAKE_URL} using key {FAKE_KEY}"),
        storage_error=RuntimeError(f"Storage auth failed with {FAKE_KEY}"),
    )
    app = _make_app(
        {
            "SUPABASE_URL": FAKE_URL,
            "SUPABASE_SERVICE_ROLE_KEY": FAKE_KEY,
            "SUPABASE_STORAGE_BUCKET": "documents",
        }
    )

    with patch("app.services.supabase_service._build_client", return_value=fake_client):
        resp = app.test_client().get("/api/health/supabase")

    assert resp.status_code == 503
    body = resp.get_json()
    assert body["success"] is False
    assert body["data"]["status"] == "unavailable"
    assert body["data"]["database"]["error_code"] == "DATABASE_UNAVAILABLE"
    assert body["data"]["storage"]["error_code"] == "STORAGE_UNAVAILABLE"

    serialized = json.dumps(body)
    assert FAKE_KEY not in serialized
    assert FAKE_URL not in serialized
    assert "PG error" not in serialized
    assert "Storage auth failed" not in serialized


def test_client_init_failure_is_sanitized():
    with patch(
        "app.services.supabase_service._build_client",
        side_effect=RuntimeError(f"Init exploded with {FAKE_KEY}"),
    ):
        result = check_supabase_connection(
            {
                "SUPABASE_URL": FAKE_URL,
                "SUPABASE_SERVICE_ROLE_KEY": FAKE_KEY,
                "SUPABASE_STORAGE_BUCKET": "documents",
            }
        )

    assert result["status"] == "unavailable"
    assert result["database"]["error_code"] == "SUPABASE_INIT_FAILED"
    assert result["storage"]["error_code"] == "SUPABASE_INIT_FAILED"
    serialized = json.dumps(result)
    assert FAKE_KEY not in serialized
    assert "Init exploded" not in serialized


def test_publishable_key_reports_invalid_key_privilege_and_logs_safely(caplog):
    pub_key = "sb_publishable_fake_public_key_value_12345"
    fake_err = type("APIError", (Exception,), {"code": "42501", "status_code": 403})(
        f"permission denied for table categories using {pub_key}"
    )
    fake_client = _mock_supabase_client(db_error=fake_err, buckets=[])

    with (
        caplog.at_level("INFO", logger="app.services.supabase_service"),
        patch("app.services.supabase_service._build_client", return_value=fake_client),
    ):
        result = check_supabase_connection(
            {
                "SUPABASE_URL": FAKE_URL,
                "SUPABASE_SERVICE_ROLE_KEY": pub_key,
                "SUPABASE_STORAGE_BUCKET": "documents",
            }
        )

    assert result["key_type"] == "publishable_key"
    assert result["status"] == "degraded"
    assert result["database"]["connected"] is False
    assert result["database"]["error_code"] == "INVALID_KEY_PRIVILEGE"
    assert result["storage"]["connected"] is True
    assert result["storage"]["bucket_exists"] is False
    assert result["storage"]["error_code"] == "INVALID_KEY_PRIVILEGE"

    serialized = json.dumps(result)
    assert pub_key not in serialized
    assert FAKE_URL not in serialized

    log_text = caplog.text
    assert "key_type=publishable_key" in log_text
    assert "error_type=APIError" in log_text
    assert "code=42501" in log_text
    assert "http_status=403" in log_text
    assert "buckets_returned=0" in log_text
    assert pub_key not in log_text
    assert FAKE_URL not in log_text


def test_anon_jwt_is_detected_as_non_privileged():
    import base64

    header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
    payload = base64.urlsafe_b64encode(b'{"role":"anon","ref":"proj"}').decode().rstrip("=")
    anon_jwt = f"{header}.{payload}.fake_sig"
    fake_client = _mock_supabase_client(
        db_error=RuntimeError("permission denied"),
        buckets=[],
    )
    with patch("app.services.supabase_service._build_client", return_value=fake_client):
        result = check_supabase_connection(
            {
                "SUPABASE_URL": FAKE_URL,
                "SUPABASE_SERVICE_ROLE_KEY": anon_jwt,
                "SUPABASE_STORAGE_BUCKET": "documents",
            }
        )
    assert result["key_type"] == "anon_jwt"
    assert result["database"]["error_code"] == "INVALID_KEY_PRIVILEGE"
    assert result["storage"]["error_code"] == "INVALID_KEY_PRIVILEGE"
    assert anon_jwt not in json.dumps(result)
