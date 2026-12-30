from collections import Counter
from datetime import datetime, timezone
import json
import os
import warnings

import joblib
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from app.utils.errors import AppError

MODEL_ARTIFACT_VERSION = "1.0.0"
DEFAULT_RANDOM_SEED = 42

VECTORIZER_FILENAME = "tfidf_vectorizer.joblib"
MODEL_FILENAME = "logistic_regression.joblib"
METADATA_FILENAME = "model_metadata.json"

# Technical-term-friendly token pattern: keeps hyphens, dots, slashes, and digits
# inside words (e.g., "tf-idf", "cs.lg", "3d", "f1", "e5-small-v2", "self-attention").
SCIENTIFIC_TOKEN_PATTERN = r"(?u)\b[A-Za-z0-9][A-Za-z0-9\-\./]*[A-Za-z0-9]\b|\b[A-Za-z0-9]{2,}\b"

DEFAULT_TFIDF_CONFIG = {
    "max_features": 15000,
    "ngram_range": [1, 2],
    "min_df": 2,
    "max_df": 0.9,
    "sublinear_tf": True,
    "lowercase": True,
    "strip_accents": "unicode",
    "stop_words": "english",
    "token_pattern": SCIENTIFIC_TOKEN_PATTERN,
}

DEFAULT_LOGREG_CONFIG = {
    "C": 1.0,
    "class_weight": "balanced",
    "max_iter": 1000,
    "solver": "lbfgs",
    "random_state": DEFAULT_RANDOM_SEED,
}


def load_training_split(train_path, allowed_categories=None, min_samples_per_class=2):
    """Load and validate ONLY the prepared training split JSONL file.

    Returns `(texts, labels, category_display_map, validation_summary)` where
    `texts` are the original readable research-paper abstracts.
    """
    if not train_path or not os.path.isfile(train_path):
        raise AppError(
            "Training dataset file was not found. Ensure Phase 8 prepared train_split.jsonl.",
            status_code=404,
            code="TRAINING_DATA_NOT_FOUND",
        )

    texts = []
    labels = []
    display_map = {}
    skipped_invalid = 0
    skipped_unknown_label = 0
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
                    f"Invalid JSON in training split at line {line_num}: {exc}",
                    status_code=400,
                    code="INVALID_TRAINING_JSON",
                ) from exc

            if not isinstance(record, dict):
                skipped_invalid += 1
                continue

            abstract = record.get("abstract")
            category = record.get("category")
            if (
                not isinstance(abstract, str)
                or not abstract.strip()
                or not isinstance(category, str)
                or not category.strip()
            ):
                skipped_invalid += 1
                continue

            clean_label = category.strip()
            if allowed_categories is not None and clean_label not in allowed_categories:
                skipped_unknown_label += 1
                continue

            texts.append(abstract.strip())
            labels.append(clean_label)
            if isinstance(record.get("category_name"), str) and record["category_name"].strip():
                display_map[clean_label] = record["category_name"].strip()

    if not texts:
        raise AppError(
            "Training dataset contains 0 valid records with 'abstract' and 'category'.",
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

    insufficient = {
        label: count
        for label, count in class_counts.items()
        if count < min_samples_per_class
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
        "skipped_invalid_records": skipped_invalid,
        "skipped_unknown_labels": skipped_unknown_label,
        "class_distribution": dict(sorted(class_counts.items())),
    }
    return texts, labels, display_map, summary


def train_tfidf_logreg(
    texts,
    labels,
    category_display_map=None,
    tfidf_config=None,
    logreg_config=None,
    random_seed=DEFAULT_RANDOM_SEED,
):
    """Fit TF-IDF exclusively on training abstracts and train Logistic Regression.

    Does NOT touch any test data, does NOT compute test metrics, and captures
    scikit-learn convergence warnings accurately.
    """
    if not texts or not labels or len(texts) != len(labels):
        raise AppError(
            "Training texts and labels must be non-empty lists of equal length.",
            status_code=400,
            code="INVALID_TRAINING_INPUT",
        )

    effective_tfidf = {**DEFAULT_TFIDF_CONFIG, **(tfidf_config or {})}
    effective_logreg = {**DEFAULT_LOGREG_CONFIG, **(logreg_config or {})}
    effective_logreg["random_state"] = int(random_seed)

    vectorizer_kwargs = {
        "max_features": effective_tfidf["max_features"],
        "ngram_range": tuple(effective_tfidf["ngram_range"]),
        "min_df": effective_tfidf["min_df"],
        "max_df": effective_tfidf["max_df"],
        "sublinear_tf": effective_tfidf["sublinear_tf"],
        "lowercase": effective_tfidf["lowercase"],
        "strip_accents": effective_tfidf["strip_accents"],
        "stop_words": effective_tfidf["stop_words"],
        "token_pattern": effective_tfidf["token_pattern"],
    }

    vectorizer = TfidfVectorizer(**vectorizer_kwargs)
    X_train = vectorizer.fit_transform(texts)

    classifier = LogisticRegression(**effective_logreg)
    convergence_warnings = []

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier.fit(X_train, labels)
        for w in caught:
            if issubclass(w.category, ConvergenceWarning):
                convergence_warnings.append(str(w.message))

    max_iter = int(effective_logreg["max_iter"])
    raw_n_iter = getattr(classifier, "n_iter_", None)
    max_n_iter_used = int(max(raw_n_iter)) if raw_n_iter is not None else None
    converged = (len(convergence_warnings) == 0) and (
        max_n_iter_used is None or max_n_iter_used < max_iter
    )

    learned_classes = [str(c) for c in classifier.classes_.tolist()]
    display_map = category_display_map or {}
    class_counts = dict(sorted(Counter(labels).items()))

    metadata = {
        "model_name": "arXiv Baseline TF-IDF + Logistic Regression",
        "algorithm": "TfidfVectorizer + LogisticRegression",
        "artifact_version": MODEL_ARTIFACT_VERSION,
        "training_completed": True,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "input_field": "abstract (original readable text; NOT E5 embeddings)",
        "test_split_used": False,
        "random_seed": int(random_seed),
        "training_sample_count": len(texts),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "feature_matrix_shape": [int(X_train.shape[0]), int(X_train.shape[1])],
        "category_count": len(learned_classes),
        "classes": learned_classes,
        "label_mapping": {
            code: display_map.get(code, code) for code in learned_classes
        },
        "class_distribution": class_counts,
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


def save_model_artifacts(models_dir, vectorizer, classifier, metadata):
    """Persist fitted TF-IDF vectorizer, Logistic Regression model, and metadata JSON."""
    os.makedirs(models_dir, exist_ok=True)
    vectorizer_path = os.path.join(models_dir, VECTORIZER_FILENAME)
    model_path = os.path.join(models_dir, MODEL_FILENAME)
    metadata_path = os.path.join(models_dir, METADATA_FILENAME)

    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(classifier, model_path)
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    return {
        "vectorizer_path": vectorizer_path,
        "model_path": model_path,
        "metadata_path": metadata_path,
    }


def load_model_artifacts(models_dir):
    """Load saved TF-IDF vectorizer, Logistic Regression model, and metadata.

    Raises a clear AppError if any required artifact file is missing.
    """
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
            f"Trained classifier artifacts missing: {', '.join(missing)}. "
            "Run ml/train_classifier.py first.",
            status_code=404,
            code="MODEL_ARTIFACTS_MISSING",
        )

    vectorizer = joblib.load(vectorizer_path)
    classifier = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    return vectorizer, classifier, metadata


def load_public_model_metadata(models_dir):
    """Read metadata JSON while guaranteeing no filesystem paths are returned."""
    metadata_path = os.path.join(models_dir, METADATA_FILENAME)
    if not os.path.isfile(metadata_path):
        raise AppError(
            "Model metadata not found. Run ml/train_classifier.py first.",
            status_code=404,
            code="MODEL_METADATA_MISSING",
        )
    with open(metadata_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    for forbidden in ("vectorizer_path", "model_path", "metadata_path", "train_path", "models_dir"):
        data.pop(forbidden, None)
    return data
