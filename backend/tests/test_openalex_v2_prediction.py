"""Phase D integration & regression tests for OpenAlex Version 2 production service."""

import json
import os

import joblib
import pytest

from app import create_app
from app.config import Config
from app.services.openalex_prediction_service import OpenAlexPredictionService
from app.services.openalex_v2_prediction_service import OpenAlexV2PredictionService


@pytest.fixture(autouse=True)
def reset_all_singletons():
    OpenAlexV2PredictionService.clear_instances()
    OpenAlexPredictionService.clear_instances()
    yield
    OpenAlexV2PredictionService.clear_instances()
    OpenAlexPredictionService.clear_instances()


def test_default_active_model_is_v2_and_loads_frozen_30k_artifacts():
    class DefaultV2Config(Config):
        TESTING = True

    app = create_app(DefaultV2Config)
    assert app.config["OPENALEX_ACTIVE_MODEL"] == "v2"
    client = app.test_client()

    resp = client.get("/api/classification/openalex/model-status")
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert data["active_model"] == "v2"
    assert data["dataset_version"] == "v2"
    assert data["model_loaded"] is True
    assert data["status"] == "ready"
    assert data["field_count"] == 26
    assert data["domain_count"] == 4
    assert data["vocabulary_size"] == 30000
    assert data["training_sample_count"] == 18200
    assert data["score_type"] == "decision_function"
    assert data["hyperparameters"]["C"] == 1.0
    assert data["hyperparameters"]["class_weight"] == "balanced"


def test_v2_live_prediction_and_no_probabilities():
    class DefaultV2Config(Config):
        TESTING = True

    app = create_app(DefaultV2Config)
    client = app.test_client()

    abstract = (
        "We propose a deep learning transformer architecture for semantic image "
        "segmentation and object detection on medical radiology benchmarks, "
        "outperforming convolutional neural network baselines."
    )
    resp = client.post("/api/classification/openalex/predict", json={"abstract": abstract})
    assert resp.status_code == 200
    data = resp.get_json()["data"]

    assert data["active_model"] == "v2"
    assert data["dataset_version"] == "v2"
    assert data["score_type"] == "decision_function"
    assert "probabilities" not in data
    assert "confidence" not in data
    assert len(data["ranked_fields"]) == 26
    assert len(data["top_candidates"]) == 3
    assert len(data["top_alternatives"]) == 5
    scores = [r["decision_score"] for r in data["ranked_fields"]]
    assert scores == sorted(scores, reverse=True)
    assert "weak supervision" in data["weak_supervision_warning"].lower()


def test_v2_evaluation_endpoints_and_confusion_matrix():
    class DefaultV2Config(Config):
        TESTING = True

    app = create_app(DefaultV2Config)
    client = app.test_client()

    r_sum = client.get("/api/classification/openalex/evaluation-summary")
    assert r_sum.status_code == 200
    sdata = r_sum.get_json()["data"]
    assert sdata["active_model"] == "v2"
    assert sdata["metrics"]["accuracy"] == pytest.approx(0.797949, rel=1e-5)
    assert sdata["metrics"]["f1_macro"] == pytest.approx(0.797253, rel=1e-5)
    assert sdata["test_records"]["valid"] == 3900
    assert sdata["common_non_overlap_comparison"]["filter_stats"]["eligible_non_overlapping"] == 3738

    r_rep = client.get("/api/classification/openalex/classification-report")
    assert r_rep.status_code == 200
    rdata = r_rep.get_json()["data"]
    assert rdata["active_model"] == "v2"
    assert len(rdata["per_field_metrics"]) == 26

    r_png = client.get("/api/classification/openalex/confusion-matrix.png")
    assert r_png.status_code == 200
    assert r_png.mimetype == "image/png"
    assert r_png.data[:8] == b"\x89PNG\r\n\x1a\n"


def test_missing_v2_artifacts_never_silently_fallback_to_v1(tmp_path):
    empty_v2_dir = tmp_path / "missing_v2"
    empty_v2_dir.mkdir()

    class BrokenV2Config(Config):
        TESTING = True
        OPENALEX_ACTIVE_MODEL = "v2"
        OPENALEX_V2_MODELS_DIR = str(empty_v2_dir)

    app = create_app(BrokenV2Config)
    client = app.test_client()

    r_status = client.get("/api/classification/openalex/model-status")
    assert r_status.status_code == 200
    sdata = r_status.get_json()["data"]
    assert sdata["active_model"] == "v2"
    assert sdata["model_loaded"] is False
    assert sdata["status"] == "artifacts_missing"

    r_pred = client.post(
        "/api/classification/openalex/predict",
        json={"abstract": "Valid machine learning abstract for failure test."},
    )
    assert r_pred.status_code == 503
    assert r_pred.get_json()["error"]["code"] == "OPENALEX_V2_MODEL_NOT_AVAILABLE"


def test_invalid_active_model_config_returns_clear_error():
    class BadActiveConfig(Config):
        TESTING = True
        OPENALEX_ACTIVE_MODEL = "v3"

    app = create_app(BadActiveConfig)
    client = app.test_client()

    for endpoint in (
        "/api/classification/openalex/model-status",
        "/api/classification/openalex/fields",
        "/api/classification/openalex/evaluation-summary",
        "/api/classification/openalex/classification-report",
        "/api/classification/openalex/confusion-matrix.png",
    ):
        resp = client.get(endpoint)
        assert resp.status_code == 500
        assert resp.get_json()["error"]["code"] == "INVALID_OPENALEX_MODEL_CONFIG"


def test_v1_fallback_configuration_works_independently():
    class V1FallbackConfig(Config):
        TESTING = True
        OPENALEX_ACTIVE_MODEL = "v1"

    app = create_app(V1FallbackConfig)
    client = app.test_client()

    r_status = client.get("/api/classification/openalex/model-status")
    assert r_status.status_code == 200
    sdata = r_status.get_json()["data"]
    assert sdata["active_model"] == "v1"
    assert sdata["model_loaded"] is True
    assert sdata["training_sample_count"] == 10384

    r_sum = client.get("/api/classification/openalex/evaluation-summary")
    assert r_sum.status_code == 200
    assert r_sum.get_json()["data"]["active_model"] == "v1"
    assert r_sum.get_json()["data"]["metrics"]["accuracy"] == pytest.approx(0.774355, rel=1e-5)
