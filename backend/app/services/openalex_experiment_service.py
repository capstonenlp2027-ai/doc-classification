import csv
from datetime import datetime, timezone
import json
import os
import tempfile
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.services.openalex_training_service import (
    DEFAULT_OPENALEX_LOGREG_CONFIG,
    DEFAULT_OPENALEX_TFIDF_CONFIG,
    DEFAULT_RANDOM_SEED,
    WEAK_SUPERVISION_WARNING,
    assert_not_test_split_path,
    get_ordered_openalex_labels,
)
from app.utils.errors import AppError

DEFAULT_N_SPLITS = 5
DEFAULT_LOGREG_C_VALUES = (0.1, 0.5, 1.0, 2.0, 5.0)
CONTROL_LOGREG_C = 1.0
DEFAULT_SVC_C = 1.0
DEFAULT_SVC_MAX_ITER = 2000

EXPERIMENT_REPORT_FILENAME = "experiment_report.json"
EXPERIMENT_COMPARISON_CSV_FILENAME = "experiment_comparison.csv"


def assert_safe_experiments_dir(output_dir):
    """Refuse to write experiment outputs inside any `models` or `evaluation` folder."""
    if not output_dir:
        raise AppError(
            "Experiment output directory must be provided.",
            status_code=400,
            code="INVALID_OUTPUT_DIR",
        )
    resolved = os.path.normpath(os.path.abspath(output_dir))
    parts = [p.lower() for p in resolved.split(os.sep)]
    forbidden = {"models", "evaluation"}
    if any(part in forbidden for part in parts):
        raise AppError(
            "Refusing to save experiment outputs inside a protected 'models' or 'evaluation' directory.",
            status_code=400,
            code="PROTECTED_OUTPUT_DIR",
        )
    return resolved


def build_default_experiments(
    logreg_c_values=DEFAULT_LOGREG_C_VALUES,
    svc_c=DEFAULT_SVC_C,
    logreg_max_iter=None,
    svc_max_iter=DEFAULT_SVC_MAX_ITER,
    random_seed=DEFAULT_RANDOM_SEED,
):
    """Build candidate experiment specs with LogisticRegression C=1.0 as the control."""
    lr_max_iter = int(logreg_max_iter or DEFAULT_OPENALEX_LOGREG_CONFIG["max_iter"])
    experiments = []

    for c_val in logreg_c_values:
        c_float = float(c_val)
        is_control = abs(c_float - CONTROL_LOGREG_C) < 1e-12
        experiments.append(
            {
                "name": f"logreg_c_{c_float:g}",
                "algorithm": "LogisticRegression",
                "is_control": is_control,
                "params": {
                    "C": c_float,
                    "class_weight": DEFAULT_OPENALEX_LOGREG_CONFIG["class_weight"],
                    "solver": DEFAULT_OPENALEX_LOGREG_CONFIG["solver"],
                    "max_iter": lr_max_iter,
                    "random_state": int(random_seed),
                },
            }
        )

    experiments.append(
        {
            "name": f"linear_svc_c_{float(svc_c):g}",
            "algorithm": "LinearSVC",
            "is_control": False,
            "params": {
                "C": float(svc_c),
                "class_weight": "balanced",
                "max_iter": int(svc_max_iter),
                "random_state": int(random_seed),
            },
        }
    )

    return experiments


def _build_fresh_pipeline(experiment_spec, tfidf_config):
    """Create a brand-new sklearn Pipeline with a fresh unfitted TfidfVectorizer."""
    vectorizer = TfidfVectorizer(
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

    alg = experiment_spec["algorithm"]
    params = dict(experiment_spec["params"])
    if alg == "LogisticRegression":
        clf = LogisticRegression(**params)
    elif alg == "LinearSVC":
        clf = LinearSVC(**params)
    else:
        raise AppError(
            f"Unsupported experiment algorithm: '{alg}'.",
            status_code=400,
            code="UNSUPPORTED_ALGORITHM",
        )

    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def _safe_iterations_used(clf):
    raw = getattr(clf, "n_iter_", None)
    if raw is None:
        return None
    if isinstance(raw, (int, np.integer)):
        return int(raw)
    try:
        return int(max(raw))
    except Exception:
        return None


def generate_stratified_folds(texts, labels, n_splits=DEFAULT_N_SPLITS, random_seed=DEFAULT_RANDOM_SEED):
    """Generate deterministic stratified folds shared identically by every candidate model."""
    if not texts or not labels or len(texts) != len(labels):
        raise AppError(
            "Texts and labels must be non-empty sequences of equal length.",
            status_code=400,
            code="INVALID_EXPERIMENT_INPUT",
        )

    skf = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=int(random_seed))
    try:
        return list(skf.split(texts, labels))
    except ValueError as exc:
        raise AppError(
            f"Cannot build {n_splits}-fold stratified split: {exc}",
            status_code=400,
            code="INSUFFICIENT_FOLD_SAMPLES",
        ) from exc


def run_cv_experiments(
    texts,
    labels,
    mapping_config,
    experiments=None,
    tfidf_config=None,
    n_splits=DEFAULT_N_SPLITS,
    random_seed=DEFAULT_RANDOM_SEED,
    require_all_classes=True,
    fold_observer=None,
):
    """Run stratified K-fold cross-validation STRICTLY on training data.

    Guarantees:
      - Fresh TfidfVectorizer fitted independently inside every training fold.
      - Identical precomputed stratified folds across all candidate experiments.
      - Verifies all 26 OpenAlex fields are present in every training fold.
      - Captures ConvergenceWarning per fold.
      - Ranks candidates by mean macro F1 (primary), then mean accuracy (secondary).
    """
    ordered_labels = get_ordered_openalex_labels(mapping_config)
    expected_set = set(ordered_labels)
    unknown = sorted(set(labels) - expected_set)
    if unknown:
        raise AppError(
            f"Unexpected category label(s) in training data: {', '.join(unknown)}",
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
    experiment_specs = experiments or build_default_experiments(random_seed=random_seed)
    folds = generate_stratified_folds(
        texts=texts,
        labels=labels,
        n_splits=n_splits,
        random_seed=random_seed,
    )

    # Verify every training fold contains all expected labels when required
    for fold_idx, (train_idx, _val_idx) in enumerate(folds, start=1):
        fold_classes = {labels[i] for i in train_idx}
        if require_all_classes and fold_classes != expected_set:
            missing = sorted(expected_set - fold_classes)
            raise AppError(
                f"Fold {fold_idx} training split is missing expected class(es): {', '.join(missing)}",
                status_code=400,
                code="MISSING_CLASSES_IN_FOLD",
            )

    results = []
    control_name = None

    for spec in experiment_specs:
        if spec.get("is_control"):
            control_name = spec["name"]

        exp_start = time.perf_counter()
        fold_metrics = []
        convergence_warnings_all = []

        for fold_idx, (train_idx, val_idx) in enumerate(folds, start=1):
            X_tr = [texts[i] for i in train_idx]
            y_tr = [labels[i] for i in train_idx]
            X_va = [texts[i] for i in val_idx]
            y_va = [labels[i] for i in val_idx]

            pipeline = _build_fresh_pipeline(spec, effective_tfidf)
            fold_warnings = []

            fold_start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                pipeline.fit(X_tr, y_tr)
                for w in caught:
                    if issubclass(w.category, ConvergenceWarning):
                        fold_warnings.append(str(w.message))

            y_pred = [str(p) for p in pipeline.predict(X_va).tolist()]
            fold_elapsed = round(time.perf_counter() - fold_start, 4)

            if fold_observer is not None:
                fold_observer(spec["name"], fold_idx, pipeline, train_idx, val_idx)

            acc = float(accuracy_score(y_va, y_pred))
            p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
                y_va, y_pred, labels=ordered_labels, average="macro", zero_division=0
            )
            clf_step = pipeline.named_steps["clf"]
            max_iter = int(spec["params"]["max_iter"])
            iters_used = _safe_iterations_used(clf_step)
            fold_converged = (len(fold_warnings) == 0) and (
                iters_used is None or iters_used < max_iter
            )

            if fold_warnings:
                convergence_warnings_all.append(
                    {"fold": fold_idx, "warnings": fold_warnings}
                )

            fold_metrics.append(
                {
                    "fold": fold_idx,
                    "train_size": len(train_idx),
                    "val_size": len(val_idx),
                    "vocabulary_size": len(pipeline.named_steps["tfidf"].vocabulary_),
                    "accuracy": round(acc, 6),
                    "macro_precision": round(float(p_macro), 6),
                    "macro_recall": round(float(r_macro), 6),
                    "macro_f1": round(float(f1_macro), 6),
                    "iterations_used": iters_used,
                    "converged": fold_converged,
                    "warnings": fold_warnings,
                    "duration_seconds": fold_elapsed,
                }
            )

        accs = [m["accuracy"] for m in fold_metrics]
        precs = [m["macro_precision"] for m in fold_metrics]
        recs = [m["macro_recall"] for m in fold_metrics]
        f1s = [m["macro_f1"] for m in fold_metrics]

        results.append(
            {
                "experiment_name": spec["name"],
                "algorithm": spec["algorithm"],
                "is_control": bool(spec.get("is_control", False)),
                "config": {
                    "tfidf": effective_tfidf,
                    "classifier": dict(spec["params"]),
                },
                "fold_scores": fold_metrics,
                "mean_accuracy": round(float(np.mean(accs)), 6),
                "std_accuracy": round(float(np.std(accs, ddof=0)), 6),
                "mean_macro_precision": round(float(np.mean(precs)), 6),
                "std_macro_precision": round(float(np.std(precs, ddof=0)), 6),
                "mean_macro_recall": round(float(np.mean(recs)), 6),
                "std_macro_recall": round(float(np.std(recs, ddof=0)), 6),
                "mean_macro_f1": round(float(np.mean(f1s)), 6),
                "std_macro_f1": round(float(np.std(f1s, ddof=0)), 6),
                "all_folds_converged": all(m["converged"] for m in fold_metrics),
                "convergence_warnings": convergence_warnings_all,
                "total_duration_seconds": round(time.perf_counter() - exp_start, 4),
            }
        )

    # Rank strictly by mean macro F1 (primary), then mean accuracy (secondary)
    ranked = sorted(
        results,
        key=lambda r: (-r["mean_macro_f1"], -r["mean_accuracy"], r["experiment_name"]),
    )
    for rank_idx, item in enumerate(ranked, start=1):
        item["rank"] = rank_idx

    best = ranked[0]
    control_entry = next((r for r in ranked if r["is_control"]), None)
    improvement_over_control = (
        round(best["mean_macro_f1"] - control_entry["mean_macro_f1"], 6)
        if control_entry is not None
        else None
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pipeline": "OpenAlex 26-Field Stratified K-Fold CV Experimentation",
        "primary_metric": "mean_macro_f1",
        "secondary_metric": "mean_accuracy",
        "n_splits": int(n_splits),
        "random_seed": int(random_seed),
        "identical_folds_across_models": True,
        "tfidf_fit_per_fold": True,
        "test_split_used": False,
        "training_sample_count": len(texts),
        "category_count": len(ordered_labels),
        "ordered_labels": ordered_labels,
        "weak_supervision_warning": WEAK_SUPERVISION_WARNING,
        "control_experiment": control_name,
        "best_experiment": {
            "experiment_name": best["experiment_name"],
            "algorithm": best["algorithm"],
            "mean_macro_f1": best["mean_macro_f1"],
            "std_macro_f1": best["std_macro_f1"],
            "mean_accuracy": best["mean_accuracy"],
            "std_accuracy": best["std_accuracy"],
            "macro_f1_delta_vs_control": improvement_over_control,
        },
        "experiments": ranked,
    }
    return report


def _atomic_write_text(target_path, content):
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".out", dir=target_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def save_experiment_outputs(output_dir, report):
    """Save JSON report and CSV comparison summary strictly inside `output_dir`."""
    safe_dir = assert_safe_experiments_dir(output_dir)
    os.makedirs(safe_dir, exist_ok=True)

    json_path = os.path.join(safe_dir, EXPERIMENT_REPORT_FILENAME)
    csv_path = os.path.join(safe_dir, EXPERIMENT_COMPARISON_CSV_FILENAME)

    _atomic_write_text(json_path, json.dumps(report, indent=2, ensure_ascii=False))

    import io

    buf = io.StringIO()
    fieldnames = [
        "rank",
        "experiment_name",
        "algorithm",
        "is_control",
        "C",
        "mean_macro_f1",
        "std_macro_f1",
        "mean_accuracy",
        "std_accuracy",
        "mean_macro_precision",
        "std_macro_precision",
        "mean_macro_recall",
        "std_macro_recall",
        "all_folds_converged",
        "total_duration_seconds",
        "test_split_used",
        "weak_supervision_warning",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for exp in report["experiments"]:
        writer.writerow(
            {
                "rank": exp["rank"],
                "experiment_name": exp["experiment_name"],
                "algorithm": exp["algorithm"],
                "is_control": exp["is_control"],
                "C": exp["config"]["classifier"].get("C"),
                "mean_macro_f1": exp["mean_macro_f1"],
                "std_macro_f1": exp["std_macro_f1"],
                "mean_accuracy": exp["mean_accuracy"],
                "std_accuracy": exp["std_accuracy"],
                "mean_macro_precision": exp["mean_macro_precision"],
                "std_macro_precision": exp["std_macro_precision"],
                "mean_macro_recall": exp["mean_macro_recall"],
                "std_macro_recall": exp["std_macro_recall"],
                "all_folds_converged": exp["all_folds_converged"],
                "total_duration_seconds": exp["total_duration_seconds"],
                "test_split_used": False,
                "weak_supervision_warning": report["weak_supervision_warning"],
            }
        )

    _atomic_write_text(csv_path, buf.getvalue())
    return {"report_json_path": json_path, "comparison_csv_path": csv_path}
