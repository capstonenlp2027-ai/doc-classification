import json
import os
import re
import threading

import joblib
import numpy as np

from app.services.classification_training_service import (
    METADATA_FILENAME,
    MODEL_FILENAME,
    VECTORIZER_FILENAME,
)
from app.services.dataset_service import load_category_mapping
from app.utils.errors import AppError

DEFAULT_MAX_ABSTRACT_CHARS = 20000
_MEANINGFUL_TEXT_RE = re.compile(r"[A-Za-z0-9]{2,}")


class ClassificationPredictionService:
    """Thread-safe lazy singleton for TF-IDF + Logistic Regression inference.

    - Loads saved artifacts once per process (never per request).
    - Calls `vectorizer.transform()` ONLY (never fits, refits, or retrains).
    - Validates vectorizer/classifier feature compatibility and category alignment.
    - Never exposes local filesystem paths or internal tracebacks in API errors.
    """

    _global_lock = threading.Lock()
    _instances = {}

    def __init__(
        self,
        models_dir,
        mapping_path,
        max_abstract_chars=DEFAULT_MAX_ABSTRACT_CHARS,
    ):
        self.models_dir = os.path.abspath(models_dir)
        self.mapping_path = os.path.abspath(mapping_path)
        self.max_abstract_chars = int(max_abstract_chars)

        self._lock = threading.RLock()
        self._loaded = False
        self._vectorizer = None
        self._classifier = None
        self._metadata = None
        self._categories = []       # [{ code, name }, ...]
        self._code_to_name = {}     # code -> readable display name

    @classmethod
    def from_config(cls, config):
        """Return a shared singleton keyed by `(models_dir, mapping_path)`."""
        models_dir = os.path.abspath(config["CLASSIFICATION_MODELS_DIR"])
        mapping_path = os.path.abspath(config["CLASSIFICATION_MAPPING_PATH"])
        max_chars = int(
            config.get("CLASSIFICATION_MAX_ABSTRACT_CHARS", DEFAULT_MAX_ABSTRACT_CHARS)
        )
        key = (models_dir, mapping_path)

        with cls._global_lock:
            if key not in cls._instances:
                cls._instances[key] = cls(
                    models_dir=models_dir,
                    mapping_path=mapping_path,
                    max_abstract_chars=max_chars,
                )
            else:
                cls._instances[key].max_abstract_chars = max_chars
            return cls._instances[key]

    @classmethod
    def clear_instances(cls):
        """Clear cached singleton instances (primarily for automated tests)."""
        with cls._global_lock:
            cls._instances.clear()

    # ------------------------------------------------------------------
    # Artifact Availability & Loading
    # ------------------------------------------------------------------
    def artifacts_available(self):
        return all(
            os.path.isfile(os.path.join(self.models_dir, name))
            for name in (VECTORIZER_FILENAME, MODEL_FILENAME, METADATA_FILENAME)
        ) and os.path.isfile(self.mapping_path)

    def _load_categories_safe(self):
        try:
            mapping_cfg = load_category_mapping(self.mapping_path)
        except AppError:
            raise AppError(
                "Classification category configuration is unavailable or invalid.",
                status_code=503,
                code="CATEGORY_CONFIG_UNAVAILABLE",
            ) from None
        except Exception:
            raise AppError(
                "Classification category configuration could not be read.",
                status_code=500,
                code="CATEGORY_CONFIG_INVALID",
            ) from None

        code_to_name = dict(sorted(mapping_cfg["label_to_display"].items()))
        categories = [
            {"code": code, "name": name} for code, name in code_to_name.items()
        ]
        return categories, code_to_name

    def _validate_artifacts(self, vectorizer, classifier, metadata, code_to_name):
        if not hasattr(vectorizer, "transform") or not hasattr(vectorizer, "vocabulary_"):
            raise AppError(
                "Saved TF-IDF vectorizer artifact is invalid or incompatible.",
                status_code=500,
                code="MODEL_ARTIFACT_INVALID",
            )

        vocab_size = len(vectorizer.vocabulary_ or {})
        if vocab_size == 0:
            raise AppError(
                "Saved TF-IDF vectorizer vocabulary is empty.",
                status_code=500,
                code="MODEL_ARTIFACT_INVALID",
            )

        for attr in ("predict", "predict_proba", "classes_", "coef_"):
            if not hasattr(classifier, attr):
                raise AppError(
                    "Saved classification model artifact is invalid or incompatible.",
                    status_code=500,
                    code="MODEL_ARTIFACT_INVALID",
                )

        # Ensure feature matrix width expected by classifier matches vectorizer vocab
        expected_features = int(classifier.coef_.shape[1])
        if vocab_size != expected_features:
            raise AppError(
                "Vectorizer vocabulary size does not match classifier feature dimensions.",
                status_code=500,
                code="MODEL_VECTORIZER_MISMATCH",
            )

        learned_classes = {str(c) for c in classifier.classes_.tolist()}
        configured_classes = set(code_to_name.keys())
        if learned_classes != configured_classes:
            raise AppError(
                "Classifier categories do not match the configured category mapping.",
                status_code=500,
                code="MODEL_CATEGORY_MISMATCH",
            )

        if not isinstance(metadata, dict):
            raise AppError(
                "Saved model metadata is invalid.",
                status_code=500,
                code="MODEL_ARTIFACT_INVALID",
            )

    def ensure_loaded(self):
        """Lazily load and validate saved model artifacts once."""
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._load_locked()

    def reload(self):
        """Force-reload artifacts from disk (development & testing helper)."""
        with self._lock:
            self._loaded = False
            self._vectorizer = None
            self._classifier = None
            self._metadata = None
            self._categories = []
            self._code_to_name = {}
            self._load_locked()
            return self.get_model_status()

    def _load_locked(self):
        categories, code_to_name = self._load_categories_safe()

        required_files = (VECTORIZER_FILENAME, MODEL_FILENAME, METADATA_FILENAME)
        missing = [
            name
            for name in required_files
            if not os.path.isfile(os.path.join(self.models_dir, name))
        ]
        if missing:
            raise AppError(
                "Trained classification model artifacts are not available. "
                "Please train the classifier before requesting predictions.",
                status_code=503,
                code="MODEL_NOT_AVAILABLE",
            )

        vec_path = os.path.join(self.models_dir, VECTORIZER_FILENAME)
        clf_path = os.path.join(self.models_dir, MODEL_FILENAME)
        meta_path = os.path.join(self.models_dir, METADATA_FILENAME)

        try:
            vectorizer = joblib.load(vec_path)
            classifier = joblib.load(clf_path)
            with open(meta_path, "r", encoding="utf-8") as fh:
                metadata = json.load(fh)
        except Exception:
            # Never leak internal exception strings or local paths to clients
            raise AppError(
                "Failed to load classification model artifacts. "
                "Artifacts may be corrupted or incompatible.",
                status_code=500,
                code="MODEL_LOAD_FAILED",
            ) from None

        self._validate_artifacts(vectorizer, classifier, metadata, code_to_name)

        self._vectorizer = vectorizer
        self._classifier = classifier
        self._metadata = metadata
        self._categories = categories
        self._code_to_name = code_to_name
        self._loaded = True

    # ------------------------------------------------------------------
    # Public Read-Only Metadata
    # ------------------------------------------------------------------
    def get_categories(self):
        """Return the configured arXiv category codes and readable names."""
        if self._categories:
            return list(self._categories)
        categories, _ = self._load_categories_safe()
        return categories

    def get_model_status(self):
        """Return safe public status without paths, secrets, or stack traces."""
        available = self.artifacts_available()
        loaded = self._loaded
        load_error_code = None

        if available and not loaded:
            try:
                self.ensure_loaded()
                loaded = self._loaded
            except AppError as exc:
                load_error_code = exc.code

        if loaded and self._metadata:
            return {
                "artifacts_available": available,
                "model_loaded": True,
                "model_name": self._metadata.get(
                    "model_name", "arXiv Baseline TF-IDF + Logistic Regression"
                ),
                "model_version": self._metadata.get("artifact_version", "unknown"),
                "algorithm": self._metadata.get(
                    "algorithm", "TfidfVectorizer + LogisticRegression"
                ),
                "supported_category_count": len(self._categories),
                "supported_categories": self._categories,
                "status": "ready",
            }

        return {
            "artifacts_available": available,
            "model_loaded": False,
            "model_name": None,
            "model_version": None,
            "algorithm": "TfidfVectorizer + LogisticRegression",
            "supported_category_count": 0,
            "supported_categories": [],
            "status": load_error_code or ("artifacts_missing" if not available else "not_loaded"),
        }

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def _validate_abstract(self, raw_abstract):
        if raw_abstract is None:
            raise AppError(
                "Request must include an 'abstract' field.",
                status_code=400,
                code="MISSING_ABSTRACT",
            )
        if not isinstance(raw_abstract, str):
            raise AppError(
                "Field 'abstract' must be a text string.",
                status_code=400,
                code="INVALID_ABSTRACT_TYPE",
            )

        cleaned = raw_abstract.strip()
        if not cleaned:
            raise AppError(
                "Abstract cannot be empty or whitespace-only.",
                status_code=400,
                code="EMPTY_ABSTRACT",
            )
        if len(cleaned) > self.max_abstract_chars:
            raise AppError(
                f"Abstract exceeds the maximum allowed length of {self.max_abstract_chars} characters.",
                status_code=413,
                code="ABSTRACT_TOO_LONG",
            )
        if not _MEANINGFUL_TEXT_RE.search(cleaned):
            raise AppError(
                "Abstract must contain meaningful alphanumeric text.",
                status_code=400,
                code="MEANINGLESS_ABSTRACT",
            )
        return cleaned

    def predict(self, raw_abstract):
        """Classify a readable research abstract into one of the configured categories.

        Uses `vectorizer.transform()` ONLY (never fits or retrains).
        """
        cleaned_abstract = self._validate_abstract(raw_abstract)
        self.ensure_loaded()

        try:
            features = self._vectorizer.transform([cleaned_abstract])
            raw_proba = self._classifier.predict_proba(features)[0]
            predicted_label = str(self._classifier.predict(features)[0])
        except Exception:
            raise AppError(
                "Failed to run classification inference on the provided abstract.",
                status_code=500,
                code="PREDICTION_FAILED",
            ) from None

        classes = [str(c) for c in self._classifier.classes_.tolist()]
        proba_by_code = {}
        for code, prob in zip(classes, raw_proba):
            safe_prob = float(np.clip(float(prob), 0.0, 1.0))
            proba_by_code[code] = safe_prob

        # Sort descending by estimated probability
        sorted_items = sorted(
            proba_by_code.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )

        # Ensure predicted category matches classifier's argmax & configured labels
        top_code, top_prob = sorted_items[0]
        if predicted_label not in self._code_to_name:
            predicted_label = top_code
        confidence = float(proba_by_code.get(predicted_label, top_prob))

        probabilities = [
            {
                "category_code": code,
                "category_name": self._code_to_name.get(code, code),
                "probability": round(prob, 6),
            }
            for code, prob in sorted_items
        ]

        return {
            "predicted_category_code": predicted_label,
            "predicted_category_name": self._code_to_name.get(
                predicted_label, predicted_label
            ),
            "confidence": round(confidence, 6),
            "probabilities": probabilities,
            "model_name": self._metadata.get(
                "model_name", "arXiv Baseline TF-IDF + Logistic Regression"
            ),
            "model_version": self._metadata.get("artifact_version", "unknown"),
            "probability_note": (
                "Values represent the classifier's estimated class probabilities, "
                "not guaranteed real-world certainty."
            ),
        }
