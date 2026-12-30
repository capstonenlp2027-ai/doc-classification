import json
import os
from unittest.mock import patch

import pytest

from app import create_app
from app.config import Config
from app.services.classification_prediction_service import (
    ClassificationPredictionService,
)
from app.services.classification_training_service import (
    MODEL_FILENAME,
    VECTORIZER_FILENAME,
    save_model_artifacts,
    train_tfidf_logreg,
)

REAL_MAPPING_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "classification",
        "category_mapping.json",
    )
)

SYNTHETIC_BY_CLASS = {
    "cs.CL": ("transformer language translation syntax parsing nlp", "Natural Language Processing"),
    "cs.CR": ("cryptography encryption authentication privacy security attack", "Cryptography & Security"),
    "cs.CV": ("convolutional vision image object detection segmentation", "Computer Vision"),
    "cs.DB": ("database sql query index transaction storage btree", "Databases"),
    "cs.LG": ("gradient descent optimization generalization supervised learning", "Machine Learning"),
    "cs.RO": ("robotics slam lidar trajectory autonomous manipulation", "Robotics"),
    "cs.SE": ("software engineering debugging testing refactoring compiler code", "Software Engineering"),
    "q-bio.QM": ("protein cellular biology genomics sequencing assay", "Quantitative Biology"),
    "quant-ph": ("quantum qubit entanglement circuit error surface code", "Quantum Physics"),
}


def _build_temp_9class_model(tmp_path):
    """Create temporary 9-class synthetic model artifacts strictly inside tmp_path."""
    models_dir = str(tmp_path / "models")
    texts, labels = [], []
    display_map = {}

    for code, (keywords, display_name) in SYNTHETIC_BY_CLASS.items():
        display_map[code] = display_name
        texts.append(f"This paper studies {keywords} in detail with experiments.")
        labels.append(code)
        texts.append(f"Novel method for {keywords} achieving strong benchmarks.")
        labels.append(code)

    vec, clf, meta = train_tfidf_logreg(
        texts,
        labels,
        category_display_map=display_map,
        tfidf_config={"min_df": 1},
        random_seed=42,
    )
    save_model_artifacts(models_dir, vec, clf, meta)
    return models_dir


@pytest.fixture(autouse=True)
def reset_singleton():
    ClassificationPredictionService.clear_instances()
    yield
    ClassificationPredictionService.clear_instances()


def _make_client(models_dir, report_path=None, max_chars=20000):
    class TestPredictConfig(Config):
        TESTING = True
        CLASSIFICATION_MODELS_DIR = models_dir
        CLASSIFICATION_MAPPING_PATH = REAL_MAPPING_PATH
        CLASSIFICATION_MAX_ABSTRACT_CHARS = max_chars
        if report_path is not None:
            CLASSIFICATION_REPORT_PATH = report_path

    return create_app(TestPredictConfig).test_client(), TestPredictConfig


# -----------------------------------------------------------------------------
# 1. Prediction Quality, Probabilities & No-Refit Guarantee
# -----------------------------------------------------------------------------
def test_predict_success_probabilities_sorted_and_sum_to_one(tmp_path):
    models_dir = _build_temp_9class_model(tmp_path)
    client, cfg = _make_client(models_dir)

    svc = ClassificationPredictionService.from_config(
        {
            "CLASSIFICATION_MODELS_DIR": cfg.CLASSIFICATION_MODELS_DIR,
            "CLASSIFICATION_MAPPING_PATH": cfg.CLASSIFICATION_MAPPING_PATH,
            "CLASSIFICATION_MAX_ABSTRACT_CHARS": cfg.CLASSIFICATION_MAX_ABSTRACT_CHARS,
        }
    )
    svc.ensure_loaded()

    with patch.object(svc._vectorizer, "fit", side_effect=AssertionError("fit() MUST NOT run")), \
         patch.object(svc._vectorizer, "fit_transform", side_effect=AssertionError("fit_transform() MUST NOT run")):
        res = client.post(
            "/api/classification/predict",
            json={
                "abstract": "We design a new quantum circuit for error-corrected qubit entanglement."
            },
        )

    assert res.status_code == 200
    body = res.get_json()
    assert body["success"] is True

    data = body["data"]
    assert data["predicted_category_code"] == "quant-ph"
    assert data["predicted_category_name"] == "Quantum Physics"
    assert len(data["probabilities"]) == 9
    assert data["model_name"]
    assert data["model_version"] == "1.0.0"

    probs = [item["probability"] for item in data["probabilities"]]
    # Sorted descending
    assert probs == sorted(probs, reverse=True)
    # Within [0, 1] and sum ≈ 1.0
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert sum(probs) == pytest.approx(1.0, abs=1e-3)
    # Confidence equals highest predicted probability
    assert data["confidence"] == pytest.approx(probs[0], abs=1e-6)
    assert data["probabilities"][0]["category_code"] == data["predicted_category_code"]
    assert data["probabilities"][0]["category_name"] == data["predicted_category_name"]
    # No path leakage
    assert models_dir not in json.dumps(body)


# -----------------------------------------------------------------------------
# 2. Input Validation & Oversized Abstract
# -----------------------------------------------------------------------------
def test_predict_validation_errors(tmp_path):
    models_dir = _build_temp_9class_model(tmp_path)
    client, _ = _make_client(models_dir, max_chars=200)

    # Invalid JSON / missing field
    assert client.post("/api/classification/predict", data="not json", content_type="application/json").status_code == 400
    r_miss = client.post("/api/classification/predict", json={})
    assert r_miss.status_code == 400
    assert r_miss.get_json()["error"]["code"] == "MISSING_ABSTRACT"

    # Non-string abstract
    r_type = client.post("/api/classification/predict", json={"abstract": 12345})
    assert r_type.status_code == 400
    assert r_type.get_json()["error"]["code"] == "INVALID_ABSTRACT_TYPE"

    # Empty / whitespace
    r_empty = client.post("/api/classification/predict", json={"abstract": "   \n\t  "})
    assert r_empty.status_code == 400
    assert r_empty.get_json()["error"]["code"] == "EMPTY_ABSTRACT"

    # Punctuation-only (no meaningful text)
    r_junk = client.post("/api/classification/predict", json={"abstract": "!!! ??? --- ..."})
    assert r_junk.status_code == 400
    assert r_junk.get_json()["error"]["code"] == "MEANINGLESS_ABSTRACT"

    # Oversized abstract
    r_long = client.post("/api/classification/predict", json={"abstract": "word " * 80})
    assert r_long.status_code == 413
    assert r_long.get_json()["error"]["code"] == "ABSTRACT_TOO_LONG"


# -----------------------------------------------------------------------------
# 3. Missing & Corrupted Artifacts
# -----------------------------------------------------------------------------
def test_missing_and_corrupted_artifacts_handled_cleanly(tmp_path):
    empty_dir = str(tmp_path / "empty_models")
    os.makedirs(empty_dir, exist_ok=True)
    client_miss, _ = _make_client(empty_dir)

    st_miss = client_miss.get("/api/classification/model-status")
    assert st_miss.status_code == 200
    assert st_miss.get_json()["data"]["artifacts_available"] is False
    assert st_miss.get_json()["data"]["model_loaded"] is False
    assert empty_dir not in json.dumps(st_miss.get_json())

    p_miss = client_miss.post("/api/classification/predict", json={"abstract": "valid research abstract text"})
    assert p_miss.status_code == 503
    assert p_miss.get_json()["error"]["code"] == "MODEL_NOT_AVAILABLE"
    assert empty_dir not in json.dumps(p_miss.get_json())

    # Corrupted joblib artifacts
    bad_dir = str(tmp_path / "corrupt_models")
    os.makedirs(bad_dir, exist_ok=True)
    (tmp_path / "corrupt_models" / VECTORIZER_FILENAME).write_bytes(b"corrupt")
    (tmp_path / "corrupt_models" / MODEL_FILENAME).write_bytes(b"corrupt")
    (tmp_path / "corrupt_models" / "model_metadata.json").write_text("{}", encoding="utf-8")

    client_bad, _ = _make_client(bad_dir)
    st_bad = client_bad.get("/api/classification/model-status")
    assert st_bad.status_code == 200
    assert st_bad.get_json()["data"]["model_loaded"] is False
    assert bad_dir not in json.dumps(st_bad.get_json())

    p_bad = client_bad.post("/api/classification/predict", json={"abstract": "valid research abstract text"})
    assert p_bad.status_code == 500
    assert p_bad.get_json()["error"]["code"] == "MODEL_LOAD_FAILED"
    assert bad_dir not in json.dumps(p_bad.get_json())


# -----------------------------------------------------------------------------
# 4. Singleton Caching & Reload
# -----------------------------------------------------------------------------
def test_singleton_caching_and_reload(tmp_path):
    models_dir = _build_temp_9class_model(tmp_path)
    svc = ClassificationPredictionService(models_dir=models_dir, mapping_path=REAL_MAPPING_PATH)

    with patch("app.services.classification_prediction_service.joblib.load", wraps=svc.__class__.__dict__ and __import__("joblib").load) as spy:
        svc.predict("deep learning optimization gradient descent")
        svc.predict("database sql query transaction")
        # Loaded ONLY once across both predictions (vectorizer + model = 2 calls total)
        assert spy.call_count == 2

        status = svc.reload()
        assert status["model_loaded"] is True
        assert spy.call_count == 4


# -----------------------------------------------------------------------------
# 5. Model Status, Categories & Dataset-Stats Regression
# -----------------------------------------------------------------------------
def test_model_status_categories_and_dataset_stats_regression(tmp_path):
    models_dir = _build_temp_9class_model(tmp_path)
    fake_report = tmp_path / "dataset_report.json"
    fake_report.write_text(json.dumps({"counts": {"final_record_count": 991}}), encoding="utf-8")
    client, _ = _make_client(models_dir, report_path=str(fake_report))

    st = client.get("/api/classification/model-status")
    assert st.status_code == 200
    st_data = st.get_json()["data"]
    assert st_data["artifacts_available"] is True
    assert st_data["model_loaded"] is True
    assert st_data["supported_category_count"] == 9
    assert st_data["status"] == "ready"
    assert models_dir not in json.dumps(st_data)

    cats = client.get("/api/classification/categories")
    assert cats.status_code == 200
    cats_data = cats.get_json()["data"]
    assert cats_data["category_count"] == 9
    codes = {c["code"] for c in cats_data["categories"]}
    assert codes == set(SYNTHETIC_BY_CLASS.keys())

    ds = client.get("/api/classification/dataset-stats")
    assert ds.status_code == 200
    assert ds.get_json()["data"]["counts"]["final_record_count"] == 991


def test_evaluation_artifact_endpoints_serve_and_handle_missing(tmp_path):
    empty_eval = str(tmp_path / "empty_eval")
    os.makedirs(empty_eval, exist_ok=True)
    models_dir = _build_temp_9class_model(tmp_path)

    class EvalTestConfig(Config):
        TESTING = True
        CLASSIFICATION_MODELS_DIR = models_dir
        CLASSIFICATION_MAPPING_PATH = REAL_MAPPING_PATH
        CLASSIFICATION_EVAL_DIR = empty_eval

    c_miss = create_app(EvalTestConfig).test_client()
    assert c_miss.get("/api/classification/evaluation-report").status_code == 404
    assert c_miss.get("/api/classification/misclassified-samples").status_code == 404
    assert c_miss.get("/api/classification/confusion-matrix.png").status_code == 404

    # Populate minimal valid artifacts and verify path stripping + PNG content-type
    with open(os.path.join(empty_eval, "evaluation_report.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "evaluation_completed": True,
                "metrics": {"accuracy": 0.5},
                "report_path": "C:/secret/eval.json",
            },
            fh,
        )
    with open(os.path.join(empty_eval, "misclassified_samples.json"), "w", encoding="utf-8") as fh:
        json.dump({"misclassified_count": 1, "samples": [], "output_dir": "C:/secret"}, fh)
    with open(os.path.join(empty_eval, "confusion_matrix.png"), "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\nfake-png-bytes")

    r_rep = c_miss.get("/api/classification/evaluation-report")
    assert r_rep.status_code == 200
    assert r_rep.get_json()["data"]["metrics"]["accuracy"] == 0.5
    assert "report_path" not in json.dumps(r_rep.get_json())

    r_mis = c_miss.get("/api/classification/misclassified-samples")
    assert r_mis.status_code == 200
    assert "output_dir" not in json.dumps(r_mis.get_json())

    r_img = c_miss.get("/api/classification/confusion-matrix.png")
    assert r_img.status_code == 200
    assert r_img.mimetype == "image/png"
