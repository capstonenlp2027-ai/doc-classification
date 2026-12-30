"""Phase C: OpenAlex Version 2 Experimental Training, Selection, Evaluation & Fair v1 Comparison.

Strict guarantees:
  - Completely separate from v1 (`openalex_classification/`) and arXiv (`classification/`).
  - Writes ONLY inside `openalex_classification_v2/experiments/`.
  - Stage 1 (training & model selection) reads ONLY `train_split.jsonl` and `val_split.jsonl`.
  - Stage 2 (held-out test evaluation) runs strictly on the frozen winner via `transform()` only.
  - Stage 3 (fair v1 vs v2 comparison) evaluates frozen v1 and frozen v2 on the exact same
    non-overlapping subset of v2 `test_split.jsonl` (excluded if work ID, normalized DOI, or
    abstract hash appears anywhere in v1 `cleaned_dataset.jsonl`).
  - All metrics measure agreement with OpenAlex `primary_topic.field` weak-supervision labels.
"""

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import tempfile
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.svm import LinearSVC

from app.services.openalex_dataset_service import (
    normalize_doi,
    normalize_openalex_work_id,
)
from app.services.openalex_training_service import (
    DEFAULT_OPENALEX_LOGREG_CONFIG,
    DEFAULT_OPENALEX_TFIDF_CONFIG,
    DEFAULT_RANDOM_SEED,
    get_ordered_openalex_labels,
)
from app.utils.errors import AppError

V2_ARTIFACT_VERSION = "2.0.0-exp"

WEAK_SUPERVISION_DISCLAIMER = (
    "Metrics measure agreement with OpenAlex `primary_topic.field` metadata "
    "(weak supervision), NOT expert human-annotated ground truth. Interdisciplinary "
    "papers may legitimately belong to multiple academic fields."
)

DEFAULT_V2_EXPERIMENTS = (
    {
        "name": "logreg_c_1.0",
        "algorithm": "LogisticRegression",
        "is_baseline": True,
        "params": {
            "C": 1.0,
            "class_weight": DEFAULT_OPENALEX_LOGREG_CONFIG["class_weight"],
            "solver": DEFAULT_OPENALEX_LOGREG_CONFIG["solver"],
            "max_iter": DEFAULT_OPENALEX_LOGREG_CONFIG["max_iter"],
            "random_state": DEFAULT_RANDOM_SEED,
        },
    },
    {
        "name": "linear_svc_c_0.1",
        "algorithm": "LinearSVC",
        "is_baseline": False,
        "params": {"C": 0.1, "class_weight": "balanced", "max_iter": 2000, "random_state": DEFAULT_RANDOM_SEED},
    },
    {
        "name": "linear_svc_c_0.5",
        "algorithm": "LinearSVC",
        "is_baseline": False,
        "params": {"C": 0.5, "class_weight": "balanced", "max_iter": 2000, "random_state": DEFAULT_RANDOM_SEED},
    },
    {
        "name": "linear_svc_c_1.0",
        "algorithm": "LinearSVC",
        "is_baseline": False,
        "params": {"C": 1.0, "class_weight": "balanced", "max_iter": 2000, "random_state": DEFAULT_RANDOM_SEED},
    },
    {
        "name": "linear_svc_c_2.0",
        "algorithm": "LinearSVC",
        "is_baseline": False,
        "params": {"C": 2.0, "class_weight": "balanced", "max_iter": 2000, "random_state": DEFAULT_RANDOM_SEED},
    },
)


# -----------------------------------------------------------------------------
# Safety, Hashing & Atomic IO
# -----------------------------------------------------------------------------
def assert_safe_v2_experiments_dir(output_dir):
    """Refuse to write outside a safe Version 2 experiments directory."""
    if not output_dir:
        raise AppError("Output directory must be provided.", status_code=400, code="INVALID_OUTPUT_DIR")
    resolved = os.path.normpath(os.path.abspath(output_dir))
    norm_lower = resolved.replace("\\", "/").lower()
    if "/openalex_classification/" in norm_lower or norm_lower.endswith("/openalex_classification"):
        raise AppError(
            "Refusing to write inside protected OpenAlex v1 directory.",
            status_code=400,
            code="PROTECTED_V1_DIR",
        )
    if "/data/classification/" in norm_lower or norm_lower.endswith("/data/classification"):
        raise AppError(
            "Refusing to write inside protected arXiv classification directory.",
            status_code=400,
            code="PROTECTED_ARXIV_DIR",
        )
    return resolved


def compute_file_sha256(file_path):
    """Compute SHA-256 hex digest of a file for reproducibility tracking."""
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_environment_versions():
    """Record runtime and ML library versions for reproducibility."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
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


def _atomic_write_joblib(target_path, obj):
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".joblib", dir=target_dir)
    os.close(fd)
    try:
        joblib.dump(obj, tmp_path, compress=3)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


# -----------------------------------------------------------------------------
# Split Loading & Integrity Verification
# -----------------------------------------------------------------------------
def load_v2_split_records(split_path, allowed_labels=None, require_all_labels=True):
    """Load and validate a single v2 JSONL split file."""
    if not split_path or not os.path.isfile(split_path):
        raise AppError(f"Split file not found: {split_path}", status_code=404, code="SPLIT_NOT_FOUND")

    allowed_set = set(allowed_labels) if allowed_labels is not None else None
    records = []

    with open(split_path, "r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            abstract = row.get("abstract")
            category = row.get("category")
            if not isinstance(abstract, str) or not abstract.strip():
                raise AppError(
                    f"Empty/invalid abstract in {os.path.basename(split_path)} line {line_num}.",
                    status_code=400,
                    code="INVALID_SPLIT_RECORD",
                )
            if not isinstance(category, str) or not category.strip():
                raise AppError(
                    f"Empty/invalid category in {os.path.basename(split_path)} line {line_num}.",
                    status_code=400,
                    code="INVALID_SPLIT_RECORD",
                )
            clean_label = category.strip()
            if allowed_set is not None and clean_label not in allowed_set:
                raise AppError(
                    f"Unexpected label '{clean_label}' in {os.path.basename(split_path)} line {line_num}.",
                    status_code=400,
                    code="UNEXPECTED_CATEGORY_LABEL",
                )
            records.append(
                {
                    "openalex_work_id": normalize_openalex_work_id(row.get("openalex_work_id")),
                    "doi": normalize_doi(row.get("doi")) or None,
                    "abstract_hash": str(row.get("abstract_hash") or "").strip() or None,
                    "title": str(row.get("title") or "").strip() or "(Untitled)",
                    "publication_year": row.get("publication_year"),
                    "abstract": abstract.strip(),
                    "category": clean_label,
                }
            )

    if not records:
        raise AppError(
            f"Split file is empty: {os.path.basename(split_path)}",
            status_code=400,
            code="EMPTY_SPLIT",
        )

    if require_all_labels and allowed_set is not None:
        present = {r["category"] for r in records}
        missing = sorted(allowed_set - present)
        if missing:
            raise AppError(
                f"Split {os.path.basename(split_path)} missing classes: {missing}",
                status_code=400,
                code="MISSING_SPLIT_CLASSES",
            )

    return records


def verify_three_way_zero_overlap(train_records, val_records, test_records):
    """Confirm zero overlap across train/val/test by work ID, DOI, and abstract hash."""
    def _sets(recs):
        return (
            {r["openalex_work_id"] for r in recs if r.get("openalex_work_id")},
            {r["doi"] for r in recs if r.get("doi")},
            {r["abstract_hash"] for r in recs if r.get("abstract_hash")},
        )

    tw, td, th = _sets(train_records)
    vw, vd, vh = _sets(val_records)
    ew, ed, eh = _sets(test_records)

    report = {
        "train_vs_val": {"work_id": len(tw & vw), "doi": len(td & vd), "abstract_hash": len(th & vh)},
        "train_vs_test": {"work_id": len(tw & ew), "doi": len(td & ed), "abstract_hash": len(th & eh)},
        "val_vs_test": {"work_id": len(vw & ew), "doi": len(vd & ed), "abstract_hash": len(vh & eh)},
    }
    has_leak = any(v > 0 for pair in report.values() for v in pair.values())
    report["zero_leakage_verified"] = not has_leak
    if has_leak:
        raise AppError(
            f"Split leakage detected across v2 splits: {report}",
            status_code=500,
            code="V2_SPLIT_LEAKAGE",
        )
    return report


# -----------------------------------------------------------------------------
# Vectorizer, Classifier & Metrics Helpers
# -----------------------------------------------------------------------------
def _make_vectorizer(tfidf_config):
    return TfidfVectorizer(
        max_features=tfidf_config["max_features"],
        ngram_range=tuple(tfidf_config["ngram_range"]),
        min_df=tfidf_config["min_df"],
        max_df=tfidf_config["max_df"],
        sublinear_tf=tfidf_config["sublinear_tf"],
        lowercase=tfidf_config["lowercase"],
        strip_accents=tfidf_config["strip_accents"],
        stop_words=tfidf_config["stop_words"],
        token_pattern=tfidf_config["token_pattern"],
    )


def _make_classifier(spec):
    alg = spec["algorithm"]
    params = dict(spec["params"])
    if alg == "LogisticRegression":
        return LogisticRegression(**params)
    if alg == "LinearSVC":
        return LinearSVC(**params)
    raise AppError(f"Unsupported algorithm: {alg}", status_code=400, code="UNSUPPORTED_ALGORITHM")


def _safe_n_iter(clf):
    raw = getattr(clf, "n_iter_", None)
    if raw is None:
        return None
    if isinstance(raw, (int, np.integer)):
        return int(raw)
    try:
        return int(max(raw))
    except Exception:
        return None


def compute_detailed_metrics(records, vectorizer, classifier, ordered_labels, label_to_meta):
    """Evaluate strictly via `vectorizer.transform()` (asserts vocabulary unchanged)."""
    vocab_before = len(vectorizer.vocabulary_)
    texts = [r["abstract"] for r in records]
    y_true = [r["category"] for r in records]

    X = vectorizer.transform(texts)
    y_pred = [str(p) for p in classifier.predict(X).tolist()]

    if len(vectorizer.vocabulary_) != vocab_before:
        raise AppError(
            "Vectorizer vocabulary mutated during evaluation!",
            status_code=500,
            code="VECTORIZER_MUTATED",
        )

    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=ordered_labels, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=ordered_labels, average="weighted", zero_division=0
    )
    raw_report = classification_report(
        y_true, y_pred, labels=ordered_labels, output_dict=True, zero_division=0
    )

    per_field = {}
    for code in ordered_labels:
        stats = raw_report.get(code, {})
        meta = label_to_meta[code]
        per_field[code] = {
            "field_id": meta["field_id"],
            "display_name": meta["display_name"],
            "domain_id": meta["domain_id"],
            "domain_name": meta["domain_name"],
            "precision": round(float(stats.get("precision", 0.0)), 6),
            "recall": round(float(stats.get("recall", 0.0)), 6),
            "f1_score": round(float(stats.get("f1-score", 0.0)), 6),
            "support": int(stats.get("support", 0)),
        }

    cm = confusion_matrix(y_true, y_pred, labels=ordered_labels)
    correct = int(sum(1 for t, p in zip(y_true, y_pred) if t == p))
    incorrect = int(len(y_true) - correct)

    return {
        "metrics": {
            "accuracy": round(acc, 6),
            "precision_macro": round(float(p_macro), 6),
            "recall_macro": round(float(r_macro), 6),
            "f1_macro": round(float(f1_macro), 6),
            "precision_weighted": round(float(p_weighted), 6),
            "recall_weighted": round(float(r_weighted), 6),
            "f1_weighted": round(float(f1_weighted), 6),
        },
        "counts": {
            "total": len(y_true),
            "correct": correct,
            "incorrect": incorrect,
        },
        "per_field_metrics": per_field,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "vocabulary_size": vocab_before,
    }


def analyze_confusion_errors(cm, ordered_labels, label_to_meta, per_field_metrics, top_k=15):
    """Extract top confused field pairs plus lowest/highest F1 fields."""
    arr = np.asarray(cm, dtype=int)
    n = len(ordered_labels)
    pairs = []
    for i in range(n):
        for j in range(n):
            if i == j or arr[i, j] == 0:
                continue
            src = ordered_labels[i]
            dst = ordered_labels[j]
            pairs.append(
                {
                    "actual_code": src,
                    "actual_name": label_to_meta[src]["display_name"],
                    "predicted_code": dst,
                    "predicted_name": label_to_meta[dst]["display_name"],
                    "count": int(arr[i, j]),
                    "same_domain": label_to_meta[src]["domain_name"] == label_to_meta[dst]["domain_name"],
                }
            )
    pairs.sort(key=lambda x: (-x["count"], x["actual_code"], x["predicted_code"]))

    ranked_fields = sorted(
        (
            {
                "field_code": code,
                "display_name": meta["display_name"],
                "domain_name": meta["domain_name"],
                "f1_score": meta["f1_score"],
                "precision": meta["precision"],
                "recall": meta["recall"],
                "support": meta["support"],
            }
            for code, meta in per_field_metrics.items()
        ),
        key=lambda x: (x["f1_score"], x["field_code"]),
    )

    within_domain_errors = sum(p["count"] for p in pairs if p["same_domain"])
    cross_domain_errors = sum(p["count"] for p in pairs if not p["same_domain"])
    total_errors = within_domain_errors + cross_domain_errors

    return {
        "total_errors": total_errors,
        "within_domain_errors": within_domain_errors,
        "cross_domain_errors": cross_domain_errors,
        "within_domain_error_share_pct": round((within_domain_errors / total_errors) * 100.0, 2) if total_errors else 0.0,
        "top_confused_pairs": pairs[:top_k],
        "hardest_5_fields": ranked_fields[:5],
        "easiest_5_fields": list(reversed(ranked_fields[-5:])),
    }


def plot_v2_confusion_matrix_png(cm, labels, display_names, title, output_path):
    """Render a readable 26x26 confusion matrix PNG with accurate model title."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    arr = np.asarray(cm, dtype=int)
    n = len(labels)
    axis_labels = [
        f"{code.replace('oa_field_', '')}: {name[:22]}"
        for code, name in zip(labels, display_names)
    ]

    fig, ax = plt.subplots(figsize=(max(12, n * 0.68), max(11, n * 0.62)))
    im = ax.imshow(arr, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.ax.set_ylabel("Sample Count", rotation=-90, va="bottom", fontsize=10)

    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=axis_labels,
        yticklabels=axis_labels,
        ylabel="Actual OpenAlex Field (Weak Supervision)",
        xlabel="Predicted OpenAlex Field",
        title=f"{title}\n(Weak supervision: OpenAlex primary_topic.field labels, not expert ground truth)",
    )
    ax.title.set_fontsize(11.5)
    ax.title.set_fontweight("bold")
    plt.setp(ax.get_xticklabels(), rotation=50, ha="right", rotation_mode="anchor", fontsize=7.5)
    plt.setp(ax.get_yticklabels(), fontsize=7.5)

    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(n):
        for j in range(n):
            val = int(arr[i, j])
            if val == 0 and n > 15:
                continue
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "#0f172a",
                fontsize=6.5 if n > 15 else 9,
                fontweight="bold" if i == j and val > 0 else "normal",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


# -----------------------------------------------------------------------------
# Stage 1: Training & Validation-Only Model Selection (NEVER touches test split)
# -----------------------------------------------------------------------------
def run_v2_validation_experiments(
    train_records,
    val_records,
    mapping_config,
    output_dir,
    experiments=DEFAULT_V2_EXPERIMENTS,
    tfidf_config=None,
    random_seed=DEFAULT_RANDOM_SEED,
    dataset_hashes=None,
):
    """Fit each candidate ONLY on train_records, select winner ONLY on val_records, and freeze."""
    safe_dir = assert_safe_v2_experiments_dir(output_dir)
    os.makedirs(safe_dir, exist_ok=True)
    cfg_tfidf = dict(tfidf_config or DEFAULT_OPENALEX_TFIDF_CONFIG)

    ordered_labels = get_ordered_openalex_labels(mapping_config)
    label_to_meta = mapping_config["label_to_meta"]

    train_texts = [r["abstract"] for r in train_records]
    train_labels = [r["category"] for r in train_records]

    # Fit shared TF-IDF vocabulary strictly on training split (consistent across all candidates)
    shared_vectorizer = _make_vectorizer(cfg_tfidf)
    X_train = shared_vectorizer.fit_transform(train_texts)
    vocab_size = len(shared_vectorizer.vocabulary_)

    candidates = []
    fitted_classifiers = {}

    for spec in experiments:
        clf = _make_classifier(spec)
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(X_train, train_labels)
        elapsed_s = round(time.perf_counter() - t0, 3)

        conv_warnings = [
            str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
        ]

        val_eval = compute_detailed_metrics(
            val_records, shared_vectorizer, clf, ordered_labels, label_to_meta
        )

        entry = {
            "name": spec["name"],
            "algorithm": spec["algorithm"],
            "is_baseline": bool(spec.get("is_baseline", False)),
            "params": dict(spec["params"]),
            "train_seconds": elapsed_s,
            "iterations_used": _safe_n_iter(clf),
            "convergence_warnings": conv_warnings,
            "converged": len(conv_warnings) == 0,
            "val_metrics": val_eval["metrics"],
            "val_counts": val_eval["counts"],
            "val_per_field_metrics": val_eval["per_field_metrics"],
        }
        candidates.append(entry)
        fitted_classifiers[spec["name"]] = clf

    # Rank strictly by validation macro F1, then accuracy, then name
    ranked = sorted(
        candidates,
        key=lambda c: (-c["val_metrics"]["f1_macro"], -c["val_metrics"]["accuracy"], c["name"]),
    )
    for rank, c in enumerate(ranked, start=1):
        c["validation_rank"] = rank

    winner = ranked[0]
    winner_clf = fitted_classifiers[winner["name"]]

    selection_timestamp = datetime.now(timezone.utc).isoformat()
    selected_dir = os.path.join(safe_dir, "selected_model")
    os.makedirs(selected_dir, exist_ok=True)

    # Save frozen winner artifacts BEFORE any test-set evaluation occurs
    vec_path = os.path.join(selected_dir, "tfidf_vectorizer.joblib")
    clf_path = os.path.join(selected_dir, "classifier.joblib")
    meta_path = os.path.join(selected_dir, "model_metadata.json")

    _atomic_write_joblib(vec_path, shared_vectorizer)
    _atomic_write_joblib(clf_path, winner_clf)

    model_metadata = {
        "model_name": f"OpenAlex v2 26-Field TF-IDF + {winner['algorithm']} ({winner['name']})",
        "dataset_version": "v2",
        "experiment_name": winner["name"],
        "algorithm": f"TfidfVectorizer + {winner['algorithm']}",
        "artifact_version": V2_ARTIFACT_VERSION,
        "trained_and_frozen_at": selection_timestamp,
        "selected_using": "val_split.jsonl ONLY (primary metric: f1_macro)",
        "test_split_used_in_training_or_selection": False,
        "random_seed": int(random_seed),
        "training_sample_count": len(train_records),
        "validation_sample_count": len(val_records),
        "vocabulary_size": vocab_size,
        "feature_matrix_shape": [int(X_train.shape[0]), int(X_train.shape[1])],
        "category_count": len(ordered_labels),
        "classes": [str(c) for c in winner_clf.classes_.tolist()],
        "ordered_classes_by_field_id": ordered_labels,
        "label_mapping": {c: label_to_meta[c]["display_name"] for c in ordered_labels},
        "domain_mapping": {
            c: {"domain_id": label_to_meta[c]["domain_id"], "domain_name": label_to_meta[c]["domain_name"]}
            for c in ordered_labels
        },
        "tfidf_config": cfg_tfidf,
        "classifier_config": winner["params"],
        "convergence": {
            "converged": winner["converged"],
            "iterations_used": winner["iterations_used"],
            "warnings": winner["convergence_warnings"],
        },
        "validation_metrics": winner["val_metrics"],
        "weak_supervision_warning": WEAK_SUPERVISION_DISCLAIMER,
        "artifacts": {
            "vectorizer": "tfidf_vectorizer.joblib",
            "model": "classifier.joblib",
            "metadata": "model_metadata.json",
        },
    }
    _atomic_write_json(meta_path, model_metadata)

    # Save model selection report, CSV comparison, config, and reproducibility files
    baseline_entry = next((c for c in ranked if c["is_baseline"]), None)
    macro_f1_gain = (
        round(winner["val_metrics"]["f1_macro"] - baseline_entry["val_metrics"]["f1_macro"], 6)
        if baseline_entry
        else None
    )

    selection_report = {
        "stage": "validation_model_selection",
        "selected_at": selection_timestamp,
        "selection_criterion": "validation f1_macro (primary), validation accuracy (tie-break)",
        "test_split_accessed": False,
        "weak_supervision_warning": WEAK_SUPERVISION_DISCLAIMER,
        "winner": {
            "name": winner["name"],
            "algorithm": winner["algorithm"],
            "params": winner["params"],
            "val_metrics": winner["val_metrics"],
            "macro_f1_gain_vs_logreg_baseline": macro_f1_gain,
            "rationale": (
                f"Selected '{winner['name']}' because it achieved the highest validation macro F1 "
                f"({winner['val_metrics']['f1_macro']:.6f}) and validation accuracy "
                f"({winner['val_metrics']['accuracy']:.6f}) across all {len(ranked)} candidates "
                f"trained strictly on train_split.jsonl (n={len(train_records)})."
            ),
        },
        "candidates_ranked": ranked,
    }
    _atomic_write_json(os.path.join(safe_dir, "model_selection_report.json"), selection_report)

    csv_path = os.path.join(safe_dir, "validation_comparison.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "rank", "name", "algorithm", "C", "class_weight", "max_iter",
            "val_accuracy", "val_precision_macro", "val_recall_macro",
            "val_f1_macro", "val_f1_weighted", "converged", "iterations_used", "train_seconds",
        ])
        for c in ranked:
            writer.writerow([
                c["validation_rank"],
                c["name"],
                c["algorithm"],
                c["params"].get("C"),
                c["params"].get("class_weight"),
                c["params"].get("max_iter"),
                c["val_metrics"]["accuracy"],
                c["val_metrics"]["precision_macro"],
                c["val_metrics"]["recall_macro"],
                c["val_metrics"]["f1_macro"],
                c["val_metrics"]["f1_weighted"],
                c["converged"],
                c["iterations_used"],
                c["train_seconds"],
            ])

    _atomic_write_json(
        os.path.join(safe_dir, "experiment_config.json"),
        {
            "dataset_version": "v2",
            "random_seed": int(random_seed),
            "tfidf_config": cfg_tfidf,
            "experiments": [dict(e) for e in experiments],
            "selection_metric": "f1_macro",
            "weak_supervision_warning": WEAK_SUPERVISION_DISCLAIMER,
        },
    )
    _atomic_write_json(
        os.path.join(safe_dir, "reproducibility.json"),
        {
            "created_at": selection_timestamp,
            "random_seed": int(random_seed),
            "environment": get_environment_versions(),
            "dataset_file_hashes_sha256": dataset_hashes or {},
            "selected_model_files_sha256": {
                "tfidf_vectorizer.joblib": compute_file_sha256(vec_path),
                "classifier.joblib": compute_file_sha256(clf_path),
                "model_metadata.json": compute_file_sha256(meta_path),
            },
            "ordered_classes": ordered_labels,
        },
    )

    return selection_report, model_metadata, selected_dir


# -----------------------------------------------------------------------------
# Stage 2: One-Time Held-Out Test Evaluation on Frozen Winner
# -----------------------------------------------------------------------------
def evaluate_frozen_v2_on_test(selected_dir, test_records, mapping_config, output_dir):
    """Load the frozen v2 model from disk and evaluate ONCE on test_records."""
    safe_dir = assert_safe_v2_experiments_dir(output_dir)
    eval_dir = os.path.join(safe_dir, "final_test_evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    vectorizer = joblib.load(os.path.join(selected_dir, "tfidf_vectorizer.joblib"))
    classifier = joblib.load(os.path.join(selected_dir, "classifier.joblib"))
    with open(os.path.join(selected_dir, "model_metadata.json"), "r", encoding="utf-8") as fh:
        model_metadata = json.load(fh)

    ordered_labels = get_ordered_openalex_labels(mapping_config)
    label_to_meta = mapping_config["label_to_meta"]
    display_names = [label_to_meta[c]["display_name"] for c in ordered_labels]

    res = compute_detailed_metrics(test_records, vectorizer, classifier, ordered_labels, label_to_meta)
    evaluated_at = datetime.now(timezone.utc).isoformat()

    summary = {
        "evaluation_completed": True,
        "evaluated_at": evaluated_at,
        "dataset_version": "v2",
        "model_name": model_metadata["model_name"],
        "experiment_name": model_metadata["experiment_name"],
        "algorithm": model_metadata["algorithm"],
        "artifact_version": model_metadata["artifact_version"],
        "test_split_used_in_training_or_selection": False,
        "vectorizer_refitted": False,
        "vocabulary_size": res["vocabulary_size"],
        "test_records": res["counts"],
        "metrics": res["metrics"],
        "weak_supervision_warning": WEAK_SUPERVISION_DISCLAIMER,
    }
    cls_report = {
        "evaluated_at": evaluated_at,
        "model_name": model_metadata["model_name"],
        "field_order": ordered_labels,
        "metrics": res["metrics"],
        "per_field_metrics": res["per_field_metrics"],
        "weak_supervision_warning": WEAK_SUPERVISION_DISCLAIMER,
    }
    cm_doc = {
        "evaluated_at": evaluated_at,
        "model_name": model_metadata["model_name"],
        "axis_convention": "rows = actual label, columns = predicted label",
        "labels": ordered_labels,
        "display_names": display_names,
        "matrix": [[int(v) for v in row] for row in res["confusion_matrix"].tolist()],
        "weak_supervision_warning": WEAK_SUPERVISION_DISCLAIMER,
    }
    error_analysis = analyze_confusion_errors(
        res["confusion_matrix"], ordered_labels, label_to_meta, res["per_field_metrics"], top_k=15
    )
    error_analysis["evaluated_at"] = evaluated_at
    error_analysis["weak_supervision_warning"] = WEAK_SUPERVISION_DISCLAIMER

    _atomic_write_json(os.path.join(eval_dir, "evaluation_summary.json"), summary)
    _atomic_write_json(os.path.join(eval_dir, "classification_report.json"), cls_report)
    _atomic_write_json(os.path.join(eval_dir, "confusion_matrix.json"), cm_doc)
    _atomic_write_json(os.path.join(eval_dir, "error_analysis.json"), error_analysis)
    plot_v2_confusion_matrix_png(
        res["confusion_matrix"],
        ordered_labels,
        display_names,
        f"OpenAlex v2 ({model_metadata['experiment_name']}) — Held-Out Test Confusion Matrix",
        os.path.join(eval_dir, "confusion_matrix_v2.png"),
    )

    return summary, cls_report, error_analysis, eval_dir


# -----------------------------------------------------------------------------
# Stage 3: Fair Non-Overlap Comparison (Frozen v1 vs Frozen v2)
# -----------------------------------------------------------------------------
def filter_non_overlapping_v2_test(v2_test_records, v1_cleaned_path):
    """Exclude any v2 test record matching v1 by work ID, normalized DOI, or abstract hash."""
    v1_wids, v1_dois, v1_hashes = set(), set(), set()
    v1_count = 0

    with open(v1_cleaned_path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            v1_count += 1
            wid = normalize_openalex_work_id(row.get("openalex_work_id"))
            if wid:
                v1_wids.add(wid)
            doi = normalize_doi(row.get("doi"))
            if doi:
                v1_dois.add(doi)
            ahash = str(row.get("abstract_hash") or "").strip()
            if ahash:
                v1_hashes.add(ahash)

    eligible = []
    excluded_wid = 0
    excluded_doi = 0
    excluded_hash = 0

    for rec in v2_test_records:
        wid = normalize_openalex_work_id(rec.get("openalex_work_id"))
        doi = normalize_doi(rec.get("doi"))
        ahash = str(rec.get("abstract_hash") or "").strip()
        hit_w = bool(wid and wid in v1_wids)
        hit_d = bool(doi and doi in v1_dois)
        hit_h = bool(ahash and ahash in v1_hashes)
        if hit_w:
            excluded_wid += 1
        if hit_d:
            excluded_doi += 1
        if hit_h:
            excluded_hash += 1
        if hit_w or hit_d or hit_h:
            continue
        eligible.append(rec)

    return eligible, {
        "v1_records_scanned": v1_count,
        "v2_test_total": len(v2_test_records),
        "excluded_by_work_id": excluded_wid,
        "excluded_by_doi": excluded_doi,
        "excluded_by_abstract_hash": excluded_hash,
        "total_excluded_unique": len(v2_test_records) - len(eligible),
        "eligible_non_overlapping": len(eligible),
    }


def run_common_non_overlap_comparison(
    v1_selected_dir,
    v1_cleaned_path,
    v2_selected_dir,
    v2_test_records,
    mapping_config,
    output_dir,
    min_field_support_warning=20,
):
    """Evaluate frozen v1 and frozen v2 on the exact same non-overlapping v2 test subset."""
    safe_dir = assert_safe_v2_experiments_dir(output_dir)
    os.makedirs(safe_dir, exist_ok=True)

    ordered_labels = get_ordered_openalex_labels(mapping_config)
    label_to_meta = mapping_config["label_to_meta"]

    common_records, filter_stats = filter_non_overlapping_v2_test(v2_test_records, v1_cleaned_path)
    if not common_records:
        raise AppError(
            "No non-overlapping v2 test records available for fair comparison.",
            status_code=400,
            code="EMPTY_COMMON_SUBSET",
        )

    v1_vec = joblib.load(os.path.join(v1_selected_dir, "tfidf_vectorizer.joblib"))
    v1_clf = joblib.load(os.path.join(v1_selected_dir, "linear_svc.joblib"))
    with open(os.path.join(v1_selected_dir, "model_metadata.json"), "r", encoding="utf-8") as fh:
        v1_meta = json.load(fh)

    v2_vec = joblib.load(os.path.join(v2_selected_dir, "tfidf_vectorizer.joblib"))
    v2_clf = joblib.load(os.path.join(v2_selected_dir, "classifier.joblib"))
    with open(os.path.join(v2_selected_dir, "model_metadata.json"), "r", encoding="utf-8") as fh:
        v2_meta = json.load(fh)

    v1_res = compute_detailed_metrics(common_records, v1_vec, v1_clf, ordered_labels, label_to_meta)
    v2_res = compute_detailed_metrics(common_records, v2_vec, v2_clf, ordered_labels, label_to_meta)

    per_field_comp = {}
    low_support_fields = []
    for code in ordered_labels:
        sup = v2_res["per_field_metrics"][code]["support"]
        if sup < int(min_field_support_warning):
            low_support_fields.append({"field_code": code, "display_name": label_to_meta[code]["display_name"], "support": sup})
        v1_f1 = v1_res["per_field_metrics"][code]["f1_score"]
        v2_f1 = v2_res["per_field_metrics"][code]["f1_score"]
        per_field_comp[code] = {
            "display_name": label_to_meta[code]["display_name"],
            "support": sup,
            "v1_f1": v1_f1,
            "v2_f1": v2_f1,
            "delta_f1": round(v2_f1 - v1_f1, 6),
        }

    report = {
        "compared_at": datetime.now(timezone.utc).isoformat(),
        "methodology": (
            "Evaluated BOTH frozen models strictly via transform() on the exact same "
            "subset of v2 test_split.jsonl that has ZERO overlap with any record in "
            "v1 cleaned_dataset.jsonl (by work ID, normalized DOI, or abstract hash). "
            "NOTE: v1's original 77.44% accuracy and v2's full-test accuracy are NOT "
            "directly comparable because their test sets differ."
        ),
        "weak_supervision_warning": WEAK_SUPERVISION_DISCLAIMER,
        "filter_stats": filter_stats,
        "low_support_fields_below_threshold": {
            "threshold": int(min_field_support_warning),
            "fields": low_support_fields,
        },
        "v1_model": {
            "model_name": v1_meta.get("model_name"),
            "training_sample_count": v1_meta.get("training_sample_count"),
            "metrics_on_common_subset": v1_res["metrics"],
            "counts_on_common_subset": v1_res["counts"],
        },
        "v2_model": {
            "model_name": v2_meta.get("model_name"),
            "experiment_name": v2_meta.get("experiment_name"),
            "training_sample_count": v2_meta.get("training_sample_count"),
            "metrics_on_common_subset": v2_res["metrics"],
            "counts_on_common_subset": v2_res["counts"],
        },
        "deltas_v2_minus_v1": {
            "accuracy": round(v2_res["metrics"]["accuracy"] - v1_res["metrics"]["accuracy"], 6),
            "precision_macro": round(v2_res["metrics"]["precision_macro"] - v1_res["metrics"]["precision_macro"], 6),
            "recall_macro": round(v2_res["metrics"]["recall_macro"] - v1_res["metrics"]["recall_macro"], 6),
            "f1_macro": round(v2_res["metrics"]["f1_macro"] - v1_res["metrics"]["f1_macro"], 6),
            "f1_weighted": round(v2_res["metrics"]["f1_weighted"] - v1_res["metrics"]["f1_weighted"], 6),
        },
        "per_field_comparison": per_field_comp,
    }
    _atomic_write_json(os.path.join(safe_dir, "common_non_overlap_comparison.json"), report)
    return report
