import json
import os
import re
import threading

import joblib
import numpy as np

from app.services.openalex_dataset_service import load_openalex_field_mapping
from app.services.openalex_selected_model_service import (
    SELECTED_METADATA_FILENAME,
    SELECTED_MODEL_FILENAME,
    SELECTED_VECTORIZER_FILENAME,
)
from app.services.openalex_training_service import WEAK_SUPERVISION_WARNING
from app.utils.errors import AppError

DEFAULT_MAX_ABSTRACT_CHARS = 20000
DEFAULT_EXPECTED_FIELD_COUNT = 26
DEFAULT_EXPECTED_DOMAIN_COUNT = 4
DEFAULT_TOP_ALTERNATIVES = 5
_MEANINGFUL_TEXT_RE = re.compile(r"[A-Za-z0-9]{2,}")

SCORE_NOTE = (
    "Decision scores are uncalibrated LinearSVC margin scores (relative model scores), "
    "not probabilities, percentages, or guaranteed certainty."
)


class OpenAlexPredictionService:
    """Thread-safe lazy singleton for OpenAlex 26-field TF-IDF + LinearSVC inference.

    - Loads saved artifacts once per process (never retrains or refits).
    - Calls `vectorizer.transform()` ONLY.
    - Uses `predict()` for predicted field and `decision_function()` for ranking.
    - Never presents LinearSVC decision scores as probabilities or percentages.
    - Never exposes local filesystem paths or raw tracebacks in API errors.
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
        self._mapping_cfg = None
        self._label_to_meta = {}
        self._domains = {}

    @classmethod
    def from_config(cls, config):
        """Return a cached singleton keyed by `(models_dir, mapping_path)`."""
        models_dir = os.path.abspath(config["OPENALEX_MODELS_DIR"])
        mapping_path = os.path.abspath(config["OPENALEX_MAPPING_PATH"])
        max_chars = int(
            config.get("OPENALEX_MAX_ABSTRACT_CHARS", DEFAULT_MAX_ABSTRACT_CHARS)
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

    def artifacts_available(self):
        return (
            all(
                os.path.isfile(os.path.join(self.models_dir, name))
                for name in (
                    SELECTED_VECTORIZER_FILENAME,
                    SELECTED_MODEL_FILENAME,
                    SELECTED_METADATA_FILENAME,
                )
            )
            and os.path.isfile(self.mapping_path)
        )

    def _load_mapping_safe(self):
        try:
            mapping_cfg = load_openalex_field_mapping(
                self.mapping_path,
                expected_field_count=DEFAULT_EXPECTED_FIELD_COUNT,
                expected_domain_count=DEFAULT_EXPECTED_DOMAIN_COUNT,
            )
        except AppError:
            raise AppError(
                "OpenAlex field mapping configuration is unavailable or invalid.",
                status_code=503,
                code="OPENALEX_MAPPING_UNAVAILABLE",
            ) from None
        except Exception:
            raise AppError(
                "OpenAlex field mapping configuration could not be read.",
                status_code=500,
                code="OPENALEX_MAPPING_INVALID",
            ) from None
        return mapping_cfg

    def _validate_artifacts(self, vectorizer, classifier, metadata, mapping_cfg):
        if not hasattr(vectorizer, "transform") or not hasattr(vectorizer, "vocabulary_"):
            raise AppError(
                "Saved OpenAlex TF-IDF vectorizer artifact is invalid or incompatible.",
                status_code=500,
                code="OPENALEX_ARTIFACT_INVALID",
            )

        vocab_size = len(vectorizer.vocabulary_ or {})
        if vocab_size == 0:
            raise AppError(
                "Saved OpenAlex TF-IDF vectorizer vocabulary is empty.",
                status_code=500,
                code="OPENALEX_ARTIFACT_INVALID",
            )

        for attr in ("predict", "decision_function", "classes_", "coef_"):
            if not hasattr(classifier, attr):
                raise AppError(
                    "Saved OpenAlex LinearSVC artifact is invalid or incompatible.",
                    status_code=500,
                    code="OPENALEX_ARTIFACT_INVALID",
                )

        if int(classifier.coef_.shape[1]) != vocab_size:
            raise AppError(
                "OpenAlex vectorizer vocabulary size does not match classifier dimensions.",
                status_code=500,
                code="OPENALEX_VECTORIZER_MISMATCH",
            )

        learned_classes = [str(c) for c in classifier.classes_.tolist()]
        if len(learned_classes) != len(set(learned_classes)):
            raise AppError(
                "OpenAlex classifier contains duplicate class labels.",
                status_code=500,
                code="OPENALEX_CLASS_MISMATCH",
            )

        configured_classes = set(mapping_cfg["label_to_meta"].keys())
        if set(learned_classes) != configured_classes:
            raise AppError(
                "OpenAlex classifier classes do not match the 26 configured fields.",
                status_code=500,
                code="OPENALEX_CLASS_MISMATCH",
            )

        if int(classifier.coef_.shape[0]) != len(learned_classes):
            raise AppError(
                "OpenAlex classifier coefficient rows do not match class count.",
                status_code=500,
                code="OPENALEX_ARTIFACT_INVALID",
            )

        if not isinstance(metadata, dict):
            raise AppError(
                "Saved OpenAlex model metadata is invalid.",
                status_code=500,
                code="OPENALEX_ARTIFACT_INVALID",
            )

    def ensure_loaded(self):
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
            self._mapping_cfg = None
            self._label_to_meta = {}
            self._domains = {}
            self._load_locked()
            return self.get_model_status()

    def _load_locked(self):
        mapping_cfg = self._load_mapping_safe()

        missing = [
            name
            for name in (
                SELECTED_VECTORIZER_FILENAME,
                SELECTED_MODEL_FILENAME,
                SELECTED_METADATA_FILENAME,
            )
            if not os.path.isfile(os.path.join(self.models_dir, name))
        ]
        if missing:
            raise AppError(
                "OpenAlex trained model artifacts are not available.",
                status_code=503,
                code="OPENALEX_MODEL_NOT_AVAILABLE",
            )

        vec_path = os.path.join(self.models_dir, SELECTED_VECTORIZER_FILENAME)
        model_path = os.path.join(self.models_dir, SELECTED_MODEL_FILENAME)
        meta_path = os.path.join(self.models_dir, SELECTED_METADATA_FILENAME)

        try:
            vectorizer = joblib.load(vec_path)
            classifier = joblib.load(model_path)
            with open(meta_path, "r", encoding="utf-8") as fh:
                metadata = json.load(fh)
        except Exception:
            raise AppError(
                "Failed to load OpenAlex model artifacts. Artifacts may be corrupted or incompatible.",
                status_code=500,
                code="OPENALEX_MODEL_LOAD_FAILED",
            ) from None

        self._validate_artifacts(vectorizer, classifier, metadata, mapping_cfg)

        self._vectorizer = vectorizer
        self._classifier = classifier
        self._metadata = metadata
        self._mapping_cfg = mapping_cfg
        self._label_to_meta = dict(mapping_cfg["label_to_meta"])
        self._domains = dict(mapping_cfg["domains"])
        self._loaded = True

    def get_fields_directory(self):
        """Return all 26 OpenAlex fields and the 4 parent domains with grouping."""
        mapping_cfg = self._mapping_cfg or self._load_mapping_safe()
        domains_map = mapping_cfg["domains"]
        label_to_meta = mapping_cfg["label_to_meta"]

        ordered_fields = sorted(
            label_to_meta.values(),
            key=lambda m: int(m["field_id"]),
        )
        fields_list = [
            {
                "field_code": m["label"],
                "field_id": m["field_id"],
                "field_name": m["display_name"],
                "domain_id": m["domain_id"],
                "domain_name": m["domain_name"],
            }
            for m in ordered_fields
        ]

        domains_list = []
        for domain_id in sorted(domains_map.keys(), key=lambda x: int(x)):
            dom = domains_map[domain_id]
            dom_fields = [f for f in fields_list if f["domain_id"] == domain_id]
            domains_list.append(
                {
                    "domain_id": domain_id,
                    "domain_name": dom["display_name"],
                    "field_count": len(dom_fields),
                    "fields": dom_fields,
                }
            )

        return {
            "domain_count": len(domains_list),
            "field_count": len(fields_list),
            "domains": domains_list,
            "fields": fields_list,
        }

    def get_model_status(self):
        """Return safe public readiness details without exposing local paths or secrets."""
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
                    "model_name",
                    "OpenAlex 26-Field TF-IDF + LinearSVC (Selected Candidate)",
                ),
                "model_version": self._metadata.get("artifact_version", "unknown"),
                "algorithm": self._metadata.get(
                    "algorithm", "TfidfVectorizer + LinearSVC"
                ),
                "score_type": "decision_function",
                "score_note": SCORE_NOTE,
                "field_count": len(self._label_to_meta),
                "domain_count": len(self._domains),
                "vocabulary_size": int(len(self._vectorizer.vocabulary_)),
                "training_sample_count": self._metadata.get("training_sample_count"),
                "max_abstract_chars": self.max_abstract_chars,
                "weak_supervision_warning": self._metadata.get(
                    "weak_supervision_warning", WEAK_SUPERVISION_WARNING
                ),
                "status": "ready",
            }

        return {
            "artifacts_available": available,
            "model_loaded": False,
            "model_name": None,
            "model_version": None,
            "algorithm": "TfidfVectorizer + LinearSVC",
            "score_type": "decision_function",
            "score_note": SCORE_NOTE,
            "field_count": 0,
            "domain_count": 0,
            "vocabulary_size": 0,
            "training_sample_count": None,
            "max_abstract_chars": self.max_abstract_chars,
            "weak_supervision_warning": WEAK_SUPERVISION_WARNING,
            "status": load_error_code
            or ("artifacts_missing" if not available else "not_loaded"),
        }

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
        """Classify a readable abstract into one of 26 OpenAlex fields.

        Uses `vectorizer.transform()` ONLY, `predict()` for predicted class, and
        `decision_function()` for relative margin ranking. Never reports probabilities.
        """
        cleaned = self._validate_abstract(raw_abstract)
        self.ensure_loaded()

        try:
            features = self._vectorizer.transform([cleaned])
            predicted_label = str(self._classifier.predict(features)[0])
            raw_scores = np.asarray(
                self._classifier.decision_function(features), dtype=np.float64
            )
        except Exception:
            raise AppError(
                "Failed to run OpenAlex classification inference on the provided abstract.",
                status_code=500,
                code="OPENALEX_PREDICTION_FAILED",
            ) from None

        if raw_scores.ndim == 2:
            raw_scores = raw_scores[0]

        classes = [str(c) for c in self._classifier.classes_.tolist()]
        if len(raw_scores) != len(classes):
            raise AppError(
                "OpenAlex decision_function output length does not match class count.",
                status_code=500,
                code="OPENALEX_PREDICTION_FAILED",
            )

        # Pair each class explicitly with its corresponding decision score (order-safe)
        score_rows = []
        score_by_code = {}
        for code, raw_val in zip(classes, raw_scores.tolist()):
            if not np.isfinite(raw_val):
                raise AppError(
                    "OpenAlex model produced a non-finite decision score.",
                    status_code=500,
                    code="OPENALEX_PREDICTION_FAILED",
                )
            score = round(float(raw_val), 6)
            meta = self._label_to_meta[code]
            score_by_code[code] = score
            score_rows.append(
                {
                    "field_code": code,
                    "field_id": meta["field_id"],
                    "field_name": meta["display_name"],
                    "domain_id": meta["domain_id"],
                    "domain_name": meta["domain_name"],
                    "decision_score": score,
                }
            )

        # Sort descending by decision score (deterministic tie-break on numeric field_id)
        score_rows.sort(key=lambda r: (-r["decision_score"], int(r["field_id"])))
        for rank_idx, row in enumerate(score_rows, start=1):
            row["rank"] = rank_idx

        if predicted_label not in self._label_to_meta:
            predicted_label = score_rows[0]["field_code"]

        pred_meta = self._label_to_meta[predicted_label]
        pred_score = score_by_code[predicted_label]

        alternatives = [
            row for row in score_rows if row["field_code"] != predicted_label
        ]

        return {
            "predicted_field_code": predicted_label,
            "predicted_field_id": pred_meta["field_id"],
            "predicted_field_name": pred_meta["display_name"],
            "predicted_domain_id": pred_meta["domain_id"],
            "predicted_domain_name": pred_meta["domain_name"],
            "decision_score": pred_score,
            "score_type": "decision_function",
            "score_label": "Decision Score (relative model score)",
            "score_note": SCORE_NOTE,
            "top_alternatives": alternatives[:DEFAULT_TOP_ALTERNATIVES],
            "ranked_fields": score_rows,
            "model_name": self._metadata.get(
                "model_name",
                "OpenAlex 26-Field TF-IDF + LinearSVC (Selected Candidate)",
            ),
            "model_version": self._metadata.get("artifact_version", "unknown"),
            "algorithm": self._metadata.get(
                "algorithm", "TfidfVectorizer + LinearSVC"
            ),
            "weak_supervision_warning": self._metadata.get(
                "weak_supervision_warning", WEAK_SUPERVISION_WARNING
            ),
        }
