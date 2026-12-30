import json
import os

from flask import Blueprint, current_app, request, send_file

from app.services.classification_evaluation_service import (
    CONFUSION_MATRIX_FILENAME,
    MISCLASSIFIED_FILENAME,
    REPORT_FILENAME,
)
from app.services.classification_prediction_service import (
    ClassificationPredictionService,
)
from app.utils.errors import AppError, success_response

classification_bp = Blueprint("classification", __name__)

_FORBIDDEN_PATH_KEYS = {
    "report_path",
    "misclassified_path",
    "confusion_matrix_path",
    "output_dir",
    "input_path",
    "models_dir",
    "eval_dir",
}


def _get_service():
    return ClassificationPredictionService.from_config(current_app.config)


def _strip_paths(data):
    if isinstance(data, dict):
        return {
            k: _strip_paths(v)
            for k, v in data.items()
            if k not in _FORBIDDEN_PATH_KEYS
        }
    if isinstance(data, list):
        return [_strip_paths(item) for item in data]
    return data


def _read_eval_json(filename, missing_code, missing_message):
    eval_dir = current_app.config["CLASSIFICATION_EVAL_DIR"]
    target = os.path.join(eval_dir, filename)
    if not os.path.isfile(target):
        raise AppError(
            missing_message,
            status_code=404,
            code=missing_code,
        )
    try:
        with open(target, "r", encoding="utf-8") as fh:
            return _strip_paths(json.load(fh))
    except Exception:
        raise AppError(
            "Evaluation artifact could not be read.",
            status_code=500,
            code="EVALUATION_ARTIFACT_INVALID",
        ) from None


@classification_bp.post("/classification/predict")
def predict_abstract():
    """Classify a research-paper abstract using the saved TF-IDF + Logistic Regression model."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise AppError(
            "Request body must be valid JSON containing an 'abstract' field.",
            status_code=400,
            code="INVALID_JSON",
        )

    if "abstract" not in payload:
        raise AppError(
            "Request must include an 'abstract' field.",
            status_code=400,
            code="MISSING_ABSTRACT",
        )

    result = _get_service().predict(payload.get("abstract"))
    return success_response(result, status_code=200)


@classification_bp.get("/classification/model-status")
def get_model_status():
    """Return safe public readiness details for the trained classification model."""
    status = _get_service().get_model_status()
    return success_response(status, status_code=200)


@classification_bp.get("/classification/categories")
def get_configured_categories():
    """Return the configured arXiv category codes and readable names."""
    categories = _get_service().get_categories()
    return success_response(
        {
            "category_count": len(categories),
            "categories": categories,
        },
        status_code=200,
    )


# ------------------------------------------------------------------
# Phase 12: Read-Only Evaluation Artifact Endpoints (no paths leaked)
# ------------------------------------------------------------------
@classification_bp.get("/classification/evaluation-report")
def get_evaluation_report():
    """Serve the saved Phase 10 held-out evaluation report JSON."""
    report = _read_eval_json(
        REPORT_FILENAME,
        missing_code="EVALUATION_NOT_AVAILABLE",
        missing_message="Evaluation report is not available yet. Run ml/evaluate_classifier.py first.",
    )
    return success_response(report, status_code=200)


@classification_bp.get("/classification/misclassified-samples")
def get_misclassified_samples():
    """Serve misclassified excerpt summaries from Phase 10 evaluation."""
    data = _read_eval_json(
        MISCLASSIFIED_FILENAME,
        missing_code="MISCLASSIFIED_NOT_AVAILABLE",
        missing_message="Misclassification analysis is not available yet. Run ml/evaluate_classifier.py first.",
    )
    return success_response(data, status_code=200)


@classification_bp.get("/classification/confusion-matrix.png")
def get_confusion_matrix_image():
    """Serve the rendered confusion matrix PNG safely without exposing server paths."""
    eval_dir = current_app.config["CLASSIFICATION_EVAL_DIR"]
    image_path = os.path.join(eval_dir, CONFUSION_MATRIX_FILENAME)
    if not os.path.isfile(image_path):
        raise AppError(
            "Confusion matrix image is not available yet. Run ml/evaluate_classifier.py first.",
            status_code=404,
            code="CONFUSION_MATRIX_NOT_AVAILABLE",
        )
    return send_file(image_path, mimetype="image/png", max_age=60)
