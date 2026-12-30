import json
import os
from unittest.mock import patch

import pytest

from app import create_app
from app.config import Config
from app.services.openalex_dataset_service import load_openalex_field_mapping
from app.services.openalex_evaluation_service import (
    CLASSIFICATION_REPORT_FILENAME,
    CONFUSION_MATRIX_PNG_FILENAME,
    EVALUATION_SUMMARY_FILENAME,
)
from app.services.openalex_prediction_service import OpenAlexPredictionService
from app.services.openalex_selected_model_service import (
    SELECTED_METADATA_FILENAME,
    SELECTED_MODEL_FILENAME,
    SELECTED_VECTORIZER_FILENAME,
    save_selected_model_artifacts,
    train_selected_linear_svc,
)
from app.services.openalex_training_service import get_ordered_openalex_labels

REAL_MAPPING_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "openalex_classification",
        "field_mapping.json",
    )
)


@pytest.fixture(autouse=True)
def reset_singletons():
    OpenAlexPredictionService.clear_instances()
    yield
    OpenAlexPredictionService.clear_instances()


@pytest.fixture
def mapping_cfg():
    return load_openalex_field_mapping(REAL_MAPPING_PATH)


def _synthetic_model_dir(tmp_path, mapping_cfg):
    texts = []
    labels = []
    for label in get_ordered_openalex_labels(mapping_cfg):
        name = mapping_cfg["label_to_display"][label]
        slug = label.replace("_", "")
        for idx in range(3):
            texts.append(
                f"Synthetic {name} study {idx} featuring {slug}unique {slug}method evaluation."
            )
            labels.append(label)

    vec, clf, meta = train_selected_linear_svc(
        texts=texts,
        labels=labels,
        mapping_config=mapping_cfg,
        tfidf_config={"min_df": 1, "max_features": 4000},
        svc_config={"C": 1.0, "class_weight": "balanced", "max_iter": 1000},
        random_seed=42,
    )
    models_dir = tmp_path / "exp" / "selected_model"
    save_selected_model_artifacts(str(models_dir), vec, clf, meta)
    return models_dir, vec, clf


def _make_app(models_dir, eval_dir, mapping_path=REAL_MAPPING_PATH, max_chars=20000):
    class TestConfig(Config):
        TESTING = True
        OPENALEX_ACTIVE_MODEL = "v1"
        OPENALEX_MODELS_DIR = str(models_dir)
        OPENALEX_MAPPING_PATH = str(mapping_path)
        OPENALEX_EVAL_DIR = str(eval_dir)
        OPENALEX_MAX_ABSTRACT_CHARS = max_chars

    return create_app(TestConfig)


def test_singleton_caching_model_status_and_fields_directory(tmp_path, mapping_cfg):
    models_dir, _, _ = _synthetic_model_dir(tmp_path, mapping_cfg)
    eval_dir = tmp_path / "exp" / "final_test_evaluation"
    app = _make_app(models_dir, eval_dir)

    s1 = OpenAlexPredictionService.from_config(app.config)
    s2 = OpenAlexPredictionService.from_config(app.config)
    assert s1 is s2

    client = app.test_client()
    r_status = client.get("/api/classification/openalex/model-status")
    assert r_status.status_code == 200
    status_body = r_status.get_json()
    assert status_body["success"] is True
    data = status_body["data"]
    assert data["model_loaded"] is True
    assert data["status"] == "ready"
    assert data["field_count"] == 26
    assert data["domain_count"] == 4
    assert data["score_type"] == "decision_function"
    assert "weak supervision" in data["weak_supervision_warning"].lower()
    # Zero filesystem path leakage
    serialized = json.dumps(status_body)
    assert str(tmp_path) not in serialized
    assert "selected_model" not in serialized

    r_fields = client.get("/api/classification/openalex/fields")
    assert r_fields.status_code == 200
    fdata = r_fields.get_json()["data"]
    assert fdata["domain_count"] == 4
    assert fdata["field_count"] == 26
    assert sum(d["field_count"] for d in fdata["domains"]) == 26


def test_predict_uses_decision_function_without_refitting_or_probabilities(tmp_path, mapping_cfg):
    models_dir, _, _ = _synthetic_model_dir(tmp_path, mapping_cfg)
    app = _make_app(models_dir, tmp_path / "eval")
    client = app.test_client()

    svc = OpenAlexPredictionService.from_config(app.config)
    svc.ensure_loaded()
    vocab_before = dict(svc._vectorizer.vocabulary_)

    with (
        patch.object(svc._vectorizer, "fit", side_effect=AssertionError("Must never call fit()")),
        patch.object(svc._vectorizer, "fit_transform", side_effect=AssertionError("Must never call fit_transform()")),
    ):
        resp = client.post(
            "/api/classification/openalex/predict",
            json={
                "abstract": "Synthetic Computer Science study featuring oa_field_17 oafield17unique oafield17method unseenwordxyz."
            },
        )

    assert resp.status_code == 200
    body = resp.get_json()
    assert body["success"] is True
    data = body["data"]

    assert data["predicted_field_code"] == "oa_field_17"
    assert data["predicted_field_id"] == "17"
    assert data["predicted_field_name"] == "Computer Science"
    assert data["predicted_domain_name"] == "Physical Sciences"
    assert data["score_type"] == "decision_function"
    assert "probabilities" not in data
    assert "confidence" not in data
    assert "not probabilities" in data["score_note"].lower()
    assert "weak supervision" in data["weak_supervision_warning"].lower()

    ranked = data["ranked_fields"]
    assert len(ranked) == 26
    scores = [r["decision_score"] for r in ranked]
    assert scores == sorted(scores, reverse=True)
    assert len(data["top_alternatives"]) == 5
    assert all(a["field_code"] != data["predicted_field_code"] for a in data["top_alternatives"])
    assert dict(svc._vectorizer.vocabulary_) == vocab_before
    assert str(tmp_path) not in json.dumps(body)


def test_predict_validation_errors(tmp_path, mapping_cfg):
    models_dir, _, _ = _synthetic_model_dir(tmp_path, mapping_cfg)
    app = _make_app(models_dir, tmp_path / "eval", max_chars=20000)
    client = app.test_client()

    assert client.post("/api/classification/openalex/predict", data="bad", content_type="application/json").status_code == 400
    assert client.post("/api/classification/openalex/predict", json={}).status_code == 400
    assert client.post("/api/classification/openalex/predict", json={"abstract": 123}).status_code == 400
    assert client.post("/api/classification/openalex/predict", json={"abstract": "   "}).status_code == 400
    assert client.post("/api/classification/openalex/predict", json={"abstract": "!!!"}).status_code == 400
    assert client.post("/api/classification/openalex/predict", json={"abstract": "a" * 20001}).status_code == 413


def test_missing_and_corrupted_artifacts_handled_gracefully(tmp_path):
    missing_dir = tmp_path / "missing_models"
    app = _make_app(missing_dir, tmp_path / "missing_eval")
    client = app.test_client()

    rs = client.get("/api/classification/openalex/model-status")
    assert rs.status_code == 200
    assert rs.get_json()["data"]["model_loaded"] is False
    assert rs.get_json()["data"]["status"] == "artifacts_missing"

    rp = client.post("/api/classification/openalex/predict", json={"abstract": "Valid research abstract text."})
    assert rp.status_code == 503
    assert rp.get_json()["error"]["code"] == "OPENALEX_MODEL_NOT_AVAILABLE"
    assert str(tmp_path) not in json.dumps(rp.get_json())

    # Corrupted artifacts
    corrupt_dir = tmp_path / "corrupt_models"
    corrupt_dir.mkdir(parents=True)
    for fname in (SELECTED_VECTORIZER_FILENAME, SELECTED_MODEL_FILENAME, SELECTED_METADATA_FILENAME):
        (corrupt_dir / fname).write_text("not a valid joblib", encoding="utf-8")

    OpenAlexPredictionService.clear_instances()
    app2 = _make_app(corrupt_dir, tmp_path / "missing_eval")
    rc = app2.test_client().post("/api/classification/openalex/predict", json={"abstract": "Valid research abstract text."})
    assert rc.status_code == 500
    assert rc.get_json()["error"]["code"] == "OPENALEX_MODEL_LOAD_FAILED"
    assert str(tmp_path) not in json.dumps(rc.get_json())


def test_evaluation_endpoints_strip_paths_and_handle_missing(tmp_path, mapping_cfg):
    models_dir, _, _ = _synthetic_model_dir(tmp_path, mapping_cfg)
    eval_dir = tmp_path / "eval_out"
    app = _make_app(models_dir, eval_dir)
    client = app.test_client()

    # Missing -> 404
    assert client.get("/api/classification/openalex/evaluation-summary").status_code == 404
    assert client.get("/api/classification/openalex/classification-report").status_code == 404
    assert client.get("/api/classification/openalex/confusion-matrix.png").status_code == 404

    eval_dir.mkdir(parents=True)
    (eval_dir / EVALUATION_SUMMARY_FILENAME).write_text(
        json.dumps({"metrics": {"accuracy": 0.774355}, "output_dir": str(eval_dir)}),
        encoding="utf-8",
    )
    (eval_dir / CLASSIFICATION_REPORT_FILENAME).write_text(
        json.dumps({"per_field_metrics": {}, "model_path": str(models_dir)}),
        encoding="utf-8",
    )
    # Minimal valid PNG header bytes
    (eval_dir / CONFUSION_MATRIX_PNG_FILENAME).write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    r_sum = client.get("/api/classification/openalex/evaluation-summary")
    assert r_sum.status_code == 200
    assert "output_dir" not in r_sum.get_json()["data"]
    assert str(eval_dir) not in json.dumps(r_sum.get_json())

    r_rep = client.get("/api/classification/openalex/classification-report")
    assert r_rep.status_code == 200
    assert "model_path" not in r_rep.get_json()["data"]

    r_png = client.get("/api/classification/openalex/confusion-matrix.png")
    assert r_png.status_code == 200
    assert r_png.mimetype == "image/png"


def test_real_openalex_artifacts_smoke_and_arxiv_regression():
    """Read-only smoke test against real saved OpenAlex artifacts + arXiv endpoint regression."""
    app = create_app(Config)
    client = app.test_client()

    # OpenAlex endpoints respond cleanly against real artifacts
    r_oa_status = client.get("/api/classification/openalex/model-status")
    assert r_oa_status.status_code == 200
    oa_status = r_oa_status.get_json()["data"]
    assert oa_status["model_loaded"] is True
    assert oa_status["field_count"] == 26
    assert oa_status["domain_count"] == 4

    r_oa_sum = client.get("/api/classification/openalex/evaluation-summary")
    assert r_oa_sum.status_code == 200
    assert r_oa_sum.get_json()["data"]["active_model"] == "v2"
    assert r_oa_sum.get_json()["data"]["metrics"]["accuracy"] == pytest.approx(0.797949)

    r_oa_pred = client.post(
        "/api/classification/openalex/predict",
        json={"abstract": "Transformer neural networks with self-attention improve semantic search and document classification accuracy."},
    )
    assert r_oa_pred.status_code == 200
    oa_pred = r_oa_pred.get_json()["data"]
    assert len(oa_pred["ranked_fields"]) == 26
    assert oa_pred["predicted_field_code"] == "oa_field_17"

    # Existing arXiv endpoints remain intact & unchanged
    r_arxiv_status = client.get("/api/classification/model-status")
    assert r_arxiv_status.status_code == 200
    assert r_arxiv_status.get_json()["data"]["supported_category_count"] == 9

    r_arxiv_cats = client.get("/api/classification/categories")
    assert r_arxiv_cats.status_code == 200
    assert r_arxiv_cats.get_json()["data"]["category_count"] == 9
