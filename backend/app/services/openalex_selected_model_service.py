from collections import Counter
from datetime import datetime, timezone
import json
import os
import tempfile
import warnings

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from app.services.openalex_experiment_service import (
    DEFAULT_SVC_C,
    DEFAULT_SVC_MAX_ITER,
    assert_safe_experiments_dir,
)
from app.services.openalex_training_service import (
    DEFAULT_OPENALEX_TFIDF_CONFIG,
    DEFAULT_RANDOM_SEED,
    OPENALEX_ARTIFACT_VERSION,
    WEAK_SUPERVISION_WARNING,
    get_ordered_openalex_labels,
)
from app.utils.errors import AppError

SELECTED_VECTORIZER_FILENAME = "tfidf_vectorizer.joblib"
SELECTED_MODEL_FILENAME = "linear_svc.joblib"
SELECTED_METADATA_FILENAME = "model_metadata.json"

DEFAULT_SELECTED_SVC_CONFIG = {
    "C": float(DEFAULT_SVC_C),
    "class_weight": "balanced",
    "max_iter": int(DEFAULT_SVC_MAX_ITER),
    "random_state": int(DEFAULT_RANDOM_SEED),
}


def _atomic_write_json(target_path, payload):
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=target_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _atomic_joblib_dump(obj, target_path):
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".joblib", dir=target_dir)
    os.close(fd)
    try:
        joblib.dump(obj, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _safe_iterations_used(classifier):
    raw = getattr(classifier, "n_iter_", None)
    if raw is None:
        return None
    if isinstance(raw, (int, np.integer)):
        return int(raw)
    try:
        return int(max(raw))
    except Exception:
        return None


def train_selected_linear_svc(
    texts,
    labels,
    mapping_config,
    tfidf_config=None,
    svc_config=None,
    random_seed=DEFAULT_RANDOM_SEED,
    require_all_classes=True,
    selected_from_experiment="linear_svc_c_1",
):
    """Fit TF-IDF strictly on training abstracts and train the selected LinearSVC model.

    Never accesses held-out test data. Reuses `DEFAULT_OPENALEX_TFIDF_CONFIG`
    identical to the 5-fold CV experimentation pipeline.
    """
    if not texts or not labels or len(texts) != len(labels):
        raise AppError(
            "Training texts and labels must be non-empty lists of equal length.",
            status_code=400,
            code="INVALID_TRAINING_INPUT",
        )

    expected_labels = get_ordered_openalex_labels(mapping_config)
    expected_set = set(expected_labels)
    unknown_labels = sorted(set(labels) - expected_set)
    if unknown_labels:
        raise AppError(
            f"Unexpected category label(s) passed to training: {', '.join(unknown_labels)}",
            status_code=400,
            code="UNEXPECTED_CATEGORY_LABEL",
        )

    if require_all_classes:
        missing = sorted(expected_set - set(labels))
        if missing:
            raise AppError(
                f"Training data is missing {len(missing)} expected OpenAlex field(s): "
                f"{', '.join(missing)}",
                status_code=400,
                code="MISSING_EXPECTED_CLASSES",
            )

    effective_tfidf = {**DEFAULT_OPENALEX_TFIDF_CONFIG, **(tfidf_config or {})}
    effective_svc = {**DEFAULT_SELECTED_SVC_CONFIG, **(svc_config or {})}
    effective_svc["random_state"] = int(random_seed)

    vectorizer = TfidfVectorizer(
        max_features=effective_tfidf["max_features"],
        ngram_range=tuple(effective_tfidf["ngram_range"]),
        min_df=effective_tfidf["min_df"],
        max_df=effective_tfidf["max_df"],
        sublinear_tf=effective_tfidf["sublinear_tf"],
        lowercase=effective_tfidf["lowercase"],
        strip_accents=effective_tfidf["strip_accents"],
        stop_words=effective_tfidf["stop_words"],
        token_pattern=effective_tfidf["token_pattern"],
    )
    X_train = vectorizer.fit_transform(texts)

    classifier = LinearSVC(**effective_svc)
    convergence_warnings = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier.fit(X_train, labels)
        for item in caught:
            if issubclass(item.category, ConvergenceWarning):
                convergence_warnings.append(str(item.message))

    max_iter = int(effective_svc["max_iter"])
    iters_used = _safe_iterations_used(classifier)
    converged = (len(convergence_warnings) == 0) and (
        iters_used is None or iters_used < max_iter
    )

    learned_classes = [str(c) for c in classifier.classes_.tolist()]
    label_to_meta = mapping_config["label_to_meta"]
    class_counts = Counter(labels)

    metadata = {
        "model_name": "OpenAlex 26-Field TF-IDF + LinearSVC (Selected Candidate)",
        "algorithm": "TfidfVectorizer + LinearSVC",
        "selected_from_experiment": selected_from_experiment,
        "artifact_version": OPENALEX_ARTIFACT_VERSION,
        "training_completed": True,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "input_field": "abstract (reconstructed OpenAlex abstract text)",
        "label_source": "OpenAlex primary_topic.field.id",
        "weak_supervision_warning": WEAK_SUPERVISION_WARNING,
        "test_split_used": False,
        "random_seed": int(random_seed),
        "training_sample_count": len(texts),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "feature_matrix_shape": [int(X_train.shape[0]), int(X_train.shape[1])],
        "category_count": len(learned_classes),
        "expected_category_count": len(expected_labels),
        "classes": learned_classes,
        "ordered_classes_by_field_id": [c for c in expected_labels if c in set(learned_classes)],
        "label_mapping": {
            code: label_to_meta[code]["display_name"] for code in learned_classes
        },
        "domain_mapping": {
            code: {
                "domain_id": label_to_meta[code]["domain_id"],
                "domain_name": label_to_meta[code]["domain_name"],
            }
            for code in learned_classes
        },
        "class_distribution": {
            code: int(class_counts[code]) for code in sorted(class_counts.keys())
        },
        "tfidf_config": effective_tfidf,
        "classifier_config": effective_svc,
        "convergence": {
            "converged": converged,
            "iterations_used": iters_used,
            "max_iter": max_iter,
            "warnings": convergence_warnings,
        },
        "artifacts": {
            "vectorizer": SELECTED_VECTORIZER_FILENAME,
            "model": SELECTED_MODEL_FILENAME,
            "metadata": SELECTED_METADATA_FILENAME,
        },
    }
    return vectorizer, classifier, metadata


def save_selected_model_artifacts(output_dir, vectorizer, classifier, metadata):
    """Atomically save selected LinearSVC artifacts strictly inside an experiment directory."""
    safe_dir = assert_safe_experiments_dir(output_dir)
    os.makedirs(safe_dir, exist_ok=True)

    vec_path = os.path.join(safe_dir, SELECTED_VECTORIZER_FILENAME)
    model_path = os.path.join(safe_dir, SELECTED_MODEL_FILENAME)
    meta_path = os.path.join(safe_dir, SELECTED_METADATA_FILENAME)

    _atomic_joblib_dump(vectorizer, vec_path)
    _atomic_joblib_dump(classifier, model_path)
    _atomic_write_json(meta_path, metadata)

    return {
        "vectorizer_path": vec_path,
        "model_path": model_path,
        "metadata_path": meta_path,
    }


def load_selected_model_artifacts(models_dir):
    """Load saved selected LinearSVC vectorizer, classifier, and metadata."""
    vec_path = os.path.join(models_dir, SELECTED_VECTORIZER_FILENAME)
    model_path = os.path.join(models_dir, SELECTED_MODEL_FILENAME)
    meta_path = os.path.join(models_dir, SELECTED_METADATA_FILENAME)

    missing = [
        name
        for name, path in [
            (SELECTED_VECTORIZER_FILENAME, vec_path),
            (SELECTED_MODEL_FILENAME, model_path),
            (SELECTED_METADATA_FILENAME, meta_path),
        ]
        if not os.path.isfile(path)
    ]
    if missing:
        raise AppError(
            f"Selected OpenAlex model artifacts missing: {', '.join(missing)}. "
            "Run ml/train_selected_openalex_model.py first.",
            status_code=404,
            code="SELECTED_MODEL_ARTIFACTS_MISSING",
        )

    vectorizer = joblib.load(vec_path)
    classifier = joblib.load(model_path)
    with open(meta_path, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    return vectorizer, classifier, metadata
