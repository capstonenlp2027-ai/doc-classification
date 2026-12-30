import json
import os

from flask import Blueprint, current_app, request, send_file

from app.services.openalex_evaluation_service import (
    CLASSIFICATION_REPORT_FILENAME,
    CONFUSION_MATRIX_PNG_FILENAME,
    EVALUATION_SUMMARY_FILENAME,
)
from app.services.openalex_prediction_service import OpenAlexPredictionService
from app.services.openalex_v2_prediction_service import (
    OpenAlexV2PredictionService,
    V2_METADATA_FILENAME,
)
from app.utils.errors import AppError, success_response

openalex_classification_bp = Blueprint("openalex_classification", __name__)

V2_CONFUSION_MATRIX_PNG_FILENAME = "confusion_matrix_v2.png"
COMMON_COMPARISON_FILENAME = "common_non_overlap_comparison.json"
VALID_OPENALEX_MODEL_VERSIONS = {"v1", "v2"}

_FORBIDDEN_PATH_KEYS = {
    "evaluation_summary_path",
    "classification_report_path",
    "confusion_matrix_json_path",
    "confusion_matrix_png_path",
    "vectorizer_path",
    "model_path",
    "metadata_path",
    "output_dir",
    "input_path",
    "models_dir",
    "eval_dir",
    "train_path",
    "test_path",
}


def _resolve_active_model_version():
    raw = current_app.config.get("OPENALEX_ACTIVE_MODEL", "v2")
    version = str(raw).strip().lower() if raw is not None else ""
    if version not in VALID_OPENALEX_MODEL_VERSIONS:
        raise AppError(
            "Invalid OpenAlex active model configuration. Expected 'v2' or 'v1'.",
            status_code=500,
            code="INVALID_OPENALEX_MODEL_CONFIG",
        )
    return version


def _get_service():
    version = _resolve_active_model_version()
    if version == "v2":
        return OpenAlexV2PredictionService.from_config(current_app.config)
    return OpenAlexPredictionService.from_config(current_app.config)


def _get_eval_dir(version):
    if version == "v2":
        return current_app.config["OPENALEX_V2_EVAL_DIR"]
    return current_app.config["OPENALEX_EVAL_DIR"]


def _get_confusion_matrix_filename(version):
    if version == "v2":
        return V2_CONFUSION_MATRIX_PNG_FILENAME
    return CONFUSION_MATRIX_PNG_FILENAME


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


def _read_json_safe(target_path, missing_code, missing_message):
    if not os.path.isfile(target_path):
        raise AppError(missing_message, status_code=404, code=missing_code)
    try:
        with open(target_path, "r", encoding="utf-8") as fh:
            return _strip_paths(json.load(fh))
    except Exception:
        raise AppError(
            "OpenAlex evaluation artifact could not be read.",
            status_code=500,
            code="OPENALEX_EVAL_ARTIFACT_INVALID",
        ) from None


def _read_optional_json(target_path):
    if not target_path or not os.path.isfile(target_path):
        return None
    try:
        with open(target_path, "r", encoding="utf-8") as fh:
            return _strip_paths(json.load(fh))
    except Exception:
        return None


def _enrich_v2_evaluation_summary(data):
    """Add API compatibility fields and V2 hyperparameters/comparison without mutating files."""
    enriched = dict(data)
    enriched["active_model"] = "v2"
    enriched.setdefault("field_count_evaluated", 26)
    if "test_split_used_in_training" not in enriched:
        enriched["test_split_used_in_training"] = bool(
            enriched.get("test_split_used_in_training_or_selection", False)
        )

    tr = enriched.get("test_records")
    if isinstance(tr, dict):
        total = tr.get("total", 0)
        correct = tr.get("correct_predictions", tr.get("correct"))
        incorrect = tr.get("misclassified_count", tr.get("incorrect"))
        enriched["test_records"] = {
            "total": total,
            "valid": tr.get("valid", total),
            "correct_predictions": correct,
            "misclassified_count": incorrect,
        }

    models_dir = current_app.config.get("OPENALEX_V2_MODELS_DIR")
    if models_dir:
        meta = _read_optional_json(os.path.join(models_dir, V2_METADATA_FILENAME))
        if isinstance(meta, dict):
            enriched["hyperparameters"] = meta.get("classifier_config", {})
            enriched["training_sample_count"] = meta.get("training_sample_count")
            enriched["validation_sample_count"] = meta.get("validation_sample_count")
            enriched["tfidf_config"] = meta.get("tfidf_config", {})

    exp_dir = current_app.config.get("OPENALEX_V2_EXPERIMENTS_DIR")
    if exp_dir:
        comp = _read_optional_json(os.path.join(exp_dir, COMMON_COMPARISON_FILENAME))
        if isinstance(comp, dict):
            enriched["common_non_overlap_comparison"] = comp

    return enriched


@openalex_classification_bp.post("/classification/openalex/predict")
def predict_openalex_field():
    """Classify a research abstract into one of 26 OpenAlex academic fields."""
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


@openalex_classification_bp.get("/classification/openalex/model-status")
def get_openalex_model_status():
    """Return safe public readiness metadata for the active OpenAlex LinearSVC model."""
    version = _resolve_active_model_version()
    status_payload = _get_service().get_model_status()
    status_payload.setdefault("active_model", version)
    return success_response(status_payload, status_code=200)


@openalex_classification_bp.get("/classification/openalex/fields")
def get_openalex_fields():
    """Return all 26 OpenAlex research fields grouped under the 4 academic domains."""
    version = _resolve_active_model_version()
    directory = _get_service().get_fields_directory()
    directory.setdefault("active_model", version)
    return success_response(directory, status_code=200)


@openalex_classification_bp.get("/classification/openalex/evaluation-summary")
def get_openalex_evaluation_summary():
    """Serve the active OpenAlex model's held-out test evaluation summary JSON."""
    version = _resolve_active_model_version()
    eval_dir = _get_eval_dir(version)
    data = _read_json_safe(
        os.path.join(eval_dir, EVALUATION_SUMMARY_FILENAME),
        missing_code="OPENALEX_EVAL_NOT_AVAILABLE",
        missing_message="OpenAlex evaluation summary is not available.",
    )
    if version == "v2":
        data = _enrich_v2_evaluation_summary(data)
    else:
        data.setdefault("active_model", "v1")
    return success_response(data, status_code=200)


@openalex_classification_bp.get("/classification/openalex/classification-report")
def get_openalex_classification_report():
    """Serve the active OpenAlex model's 26-field classification report JSON."""
    version = _resolve_active_model_version()
    eval_dir = _get_eval_dir(version)
    data = _read_json_safe(
        os.path.join(eval_dir, CLASSIFICATION_REPORT_FILENAME),
        missing_code="OPENALEX_REPORT_NOT_AVAILABLE",
        missing_message="OpenAlex classification report is not available.",
    )
    data.setdefault("active_model", version)
    return success_response(data, status_code=200)


@openalex_classification_bp.get("/classification/openalex/confusion-matrix.png")
def get_openalex_confusion_matrix_png():
    """Serve the active OpenAlex model's 26x26 confusion matrix PNG without exposing server paths."""
    version = _resolve_active_model_version()
    eval_dir = _get_eval_dir(version)
    image_path = os.path.join(eval_dir, _get_confusion_matrix_filename(version))
    if not os.path.isfile(image_path):
        raise AppError(
            "OpenAlex confusion matrix image is not available.",
            status_code=404,
            code="OPENALEX_CM_NOT_AVAILABLE",
        )
    return send_file(image_path, mimetype="image/png", max_age=60)
