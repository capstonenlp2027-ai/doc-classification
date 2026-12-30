from collections import Counter
from datetime import datetime, timezone
import json
import os
import tempfile
import warnings

import joblib
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from app.utils.errors import AppError

OPENALEX_ARTIFACT_VERSION = "1.0.0"
DEFAULT_RANDOM_SEED = 42

VECTORIZER_FILENAME = "tfidf_vectorizer.joblib"
MODEL_FILENAME = "logistic_regression.joblib"
METADATA_FILENAME = "model_metadata.json"

WEAK_SUPERVISION_WARNING = (
    "Labels are derived from OpenAlex primary_topic.field metadata (weak supervision), "
    "not expert human-annotated ground truth."
)

# Preserves hyphens, dots, slashes, and digits inside technical terms
SCIENTIFIC_TOKEN_PATTERN = (
    r"(?u)\b[A-Za-z0-9][A-Za-z0-9\-\./]*[A-Za-z0-9]\b|\b[A-Za-z0-9]{2,}\b"
)

DEFAULT_OPENALEX_TFIDF_CONFIG = {
    "max_features": 30000,
    "ngram_range": [1, 2],
    "min_df": 2,
    "max_df": 0.9,
    "sublinear_tf": True,
    "lowercase": True,
    "strip_accents": "unicode",
    "stop_words": "english",
    "token_pattern": SCIENTIFIC_TOKEN_PATTERN,
}

DEFAULT_OPENALEX_LOGREG_CONFIG = {
    "C": 1.0,
    "class_weight": "balanced",
    "max_iter": 1000,
    "solver": "lbfgs",
    "random_state": DEFAULT_RANDOM_SEED,
}


def get_ordered_openalex_labels(mapping_config):
    """Return canonical labels (`oa_field_11`..`oa_field_36`) sorted by numeric field ID."""
    return [
        label
        for label, _meta in sorted(
            mapping_config["label_to_meta"].items(),
            key=lambda kv: int(kv[1]["field_id"]),
        )
    ]


def assert_not_test_split_path(train_path):
    """Refuse to train on any file whose name indicates a test or evaluation split."""
    if not train_path:
        raise AppError(
            "Training split path must be provided.",
            status_code=400,
            code="MISSING_TRAINING_PATH",
        )
    basename = os.path.basename(train_path).lower()
    if "test_split" in basename or basename == "test.jsonl" or "evaluation" in basename:
        raise AppError(
            "Refusing to train on a test or evaluation split file. Use train_split.jsonl only.",
            status_code=400,
            code="TEST_SPLIT_REFUSED",
        )


def load_openalex_training_split(
    train_path,
    expected_labels=None,
    require_all_expected=True,
    min_samples_per_class=2,
):
    """Load and strictly validate ONLY the prepared OpenAlex training split JSONL.

    - Refuses test-split paths.
    - Rejects unexpected category labels immediately (never silently skips).
    - Validates that all expected labels (26 fields) are present when required.
    """
    assert_not_test_split_path(train_path)

    if not os.path.isfile(train_path):
        raise AppError(
            "OpenAlex training dataset file was not found.",
            status_code=404,
            code="TRAINING_DATA_NOT_FOUND",
        )

    expected_set = set(expected_labels) if expected_labels is not None else None
    texts = []
    labels = []
    total_lines = 0

    with open(train_path, "r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            total_lines += 1

            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise AppError(
                    f"Invalid JSON in OpenAlex training split at line {line_num}: {exc}",
                    status_code=400,
                    code="INVALID_TRAINING_JSON",
                ) from exc

            if not isinstance(record, dict):
                raise AppError(
                    f"Training record at line {line_num} must be a JSON object.",
                    status_code=400,
                    code="INVALID_TRAINING_RECORD",
                )

            abstract = record.get("abstract")
            category = record.get("category")

            if not isinstance(abstract, str) or not abstract.strip():
                raise AppError(
                    f"Training record at line {line_num} has missing or empty 'abstract'.",
                    status_code=400,
                    code="INVALID_TRAINING_RECORD",
                )
            if not isinstance(category, str) or not category.strip():
                raise AppError(
                    f"Training record at line {line_num} has missing or empty 'category'.",
                    status_code=400,
                    code="INVALID_TRAINING_RECORD",
                )

            clean_label = category.strip()
            if expected_set is not None and clean_label not in expected_set:
                raise AppError(
                    f"Unexpected category label '{clean_label}' at line {line_num}. "
                    "Training does not silently skip unknown labels.",
                    status_code=400,
                    code="UNEXPECTED_CATEGORY_LABEL",
                )

            texts.append(abstract.strip())
            labels.append(clean_label)

    if not texts:
        raise AppError(
            "OpenAlex training dataset contains 0 valid records.",
            status_code=400,
            code="EMPTY_TRAINING_DATA",
        )

    class_counts = Counter(labels)
    if len(class_counts) < 2:
        raise AppError(
            f"Training requires at least 2 distinct categories; found {len(class_counts)}.",
            status_code=400,
            code="INSUFFICIENT_CLASSES",
        )

    if expected_set is not None and require_all_expected:
        missing_labels = sorted(expected_set - set(class_counts.keys()))
        if missing_labels:
            raise AppError(
                f"Training split is missing {len(missing_labels)} expected OpenAlex field(s): "
                f"{', '.join(missing_labels)}",
                status_code=400,
                code="MISSING_EXPECTED_CLASSES",
            )

    insufficient = {
        label: count
        for label, count in sorted(class_counts.items())
        if count < int(min_samples_per_class)
    }
    if insufficient:
        raise AppError(
            f"Categories with fewer than {min_samples_per_class} training samples: {insufficient}",
            status_code=400,
            code="INSUFFICIENT_CLASS_SAMPLES",
        )

    summary = {
        "total_lines_read": total_lines,
        "valid_training_records": len(texts),
        "class_count": len(class_counts),
        "class_distribution": dict(sorted(class_counts.items())),
    }
    return texts, labels, summary


def train_openalex_tfidf_logreg(
    texts,
    labels,
    mapping_config,
    tfidf_config=None,
    logreg_config=None,
    random_seed=DEFAULT_RANDOM_SEED,
    require_all_classes=True,
):
    """Fit TF-IDF exclusively on training abstracts and train 26-field Logistic Regression.

    Never reads or touches any test data. Captures scikit-learn ConvergenceWarnings.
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
    effective_logreg = {**DEFAULT_OPENALEX_LOGREG_CONFIG, **(logreg_config or {})}
    effective_logreg["random_state"] = int(random_seed)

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

    classifier = LogisticRegression(**effective_logreg)
    convergence_warnings = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier.fit(X_train, labels)
        for item in caught:
            if issubclass(item.category, ConvergenceWarning):
                convergence_warnings.append(str(item.message))

    max_iter = int(effective_logreg["max_iter"])
    raw_n_iter = getattr(classifier, "n_iter_", None)
    max_n_iter_used = int(max(raw_n_iter)) if raw_n_iter is not None else None
    converged = (len(convergence_warnings) == 0) and (
        max_n_iter_used is None or max_n_iter_used < max_iter
    )

    learned_classes = [str(c) for c in classifier.classes_.tolist()]
    label_to_meta = mapping_config["label_to_meta"]
    class_counts = Counter(labels)

    metadata = {
        "model_name": "OpenAlex 26-Field TF-IDF + Logistic Regression",
        "algorithm": "TfidfVectorizer + LogisticRegression",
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
        "class_distribution": {code: int(class_counts[code]) for code in sorted(class_counts.keys())},
        "tfidf_config": effective_tfidf,
        "logreg_config": effective_logreg,
        "convergence": {
            "converged": converged,
            "iterations_used": max_n_iter_used,
            "max_iter": max_iter,
            "warnings": convergence_warnings,
        },
        "artifacts": {
            "vectorizer": VECTORIZER_FILENAME,
            "model": MODEL_FILENAME,
            "metadata": METADATA_FILENAME,
        },
    }
    return vectorizer, classifier, metadata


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


def save_openalex_model_artifacts(models_dir, vectorizer, classifier, metadata):
    """Persist fitted OpenAlex vectorizer, classifier, and metadata separately."""
    os.makedirs(models_dir, exist_ok=True)
    vectorizer_path = os.path.join(models_dir, VECTORIZER_FILENAME)
    model_path = os.path.join(models_dir, MODEL_FILENAME)
    metadata_path = os.path.join(models_dir, METADATA_FILENAME)

    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(classifier, model_path)
    _atomic_write_json(metadata_path, metadata)

    return {
        "vectorizer_path": vectorizer_path,
        "model_path": model_path,
        "metadata_path": metadata_path,
    }


def load_openalex_model_artifacts(models_dir):
    """Load saved OpenAlex TF-IDF vectorizer, Logistic Regression model, and metadata."""
    vectorizer_path = os.path.join(models_dir, VECTORIZER_FILENAME)
    model_path = os.path.join(models_dir, MODEL_FILENAME)
    metadata_path = os.path.join(models_dir, METADATA_FILENAME)

    missing = [
        name
        for name, path in [
            (VECTORIZER_FILENAME, vectorizer_path),
            (MODEL_FILENAME, model_path),
            (METADATA_FILENAME, metadata_path),
        ]
        if not os.path.isfile(path)
    ]
    if missing:
        raise AppError(
            f"OpenAlex model artifacts missing: {', '.join(missing)}. "
            "Run ml/train_openalex_classifier.py first.",
            status_code=404,
            code="OPENALEX_MODEL_ARTIFACTS_MISSING",
        )

    vectorizer = joblib.load(vectorizer_path)
    classifier = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    return vectorizer, classifier, metadata
