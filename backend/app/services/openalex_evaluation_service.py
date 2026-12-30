from collections import Counter
from datetime import datetime, timezone
import json
import os
import tempfile

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for CLI and servers
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from app.services.openalex_training_service import (
    WEAK_SUPERVISION_WARNING,
    get_ordered_openalex_labels,
)
from app.utils.errors import AppError

CLASSIFICATION_REPORT_FILENAME = "classification_report.json"
CONFUSION_MATRIX_JSON_FILENAME = "confusion_matrix.json"
CONFUSION_MATRIX_PNG_FILENAME = "confusion_matrix.png"
EVALUATION_SUMMARY_FILENAME = "evaluation_summary.json"


def assert_not_train_split_path(test_path):
    """Refuse to evaluate against a training split file."""
    if not test_path:
        raise AppError(
            "Test split path must be provided.",
            status_code=400,
            code="MISSING_TEST_PATH",
        )
    basename = os.path.basename(test_path).lower()
    if "train_split" in basename or basename == "train.jsonl":
        raise AppError(
            "Refusing to evaluate on a training split file. Use test_split.jsonl only.",
            status_code=400,
            code="TRAIN_SPLIT_REFUSED",
        )


def load_openalex_test_split(test_path, allowed_labels=None):
    """Load and strictly validate ONLY the held-out OpenAlex test split JSONL."""
    assert_not_train_split_path(test_path)

    if not os.path.isfile(test_path):
        raise AppError(
            "OpenAlex test dataset file was not found.",
            status_code=404,
            code="TEST_DATA_NOT_FOUND",
        )

    allowed_set = set(allowed_labels) if allowed_labels is not None else None
    records = []
    total_lines = 0

    with open(test_path, "r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            total_lines += 1

            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise AppError(
                    f"Invalid JSON in OpenAlex test split at line {line_num}: {exc}",
                    status_code=400,
                    code="INVALID_TEST_JSON",
                ) from exc

            if not isinstance(row, dict):
                raise AppError(
                    f"Test record at line {line_num} must be a JSON object.",
                    status_code=400,
                    code="INVALID_TEST_RECORD",
                )

            abstract = row.get("abstract")
            category = row.get("category")
            if not isinstance(abstract, str) or not abstract.strip():
                raise AppError(
                    f"Test record at line {line_num} has missing or empty 'abstract'.",
                    status_code=400,
                    code="INVALID_TEST_RECORD",
                )
            if not isinstance(category, str) or not category.strip():
                raise AppError(
                    f"Test record at line {line_num} has missing or empty 'category'.",
                    status_code=400,
                    code="INVALID_TEST_RECORD",
                )

            clean_label = category.strip()
            if allowed_set is not None and clean_label not in allowed_set:
                raise AppError(
                    f"Unexpected category label '{clean_label}' in test split at line {line_num}.",
                    status_code=400,
                    code="UNEXPECTED_CATEGORY_LABEL",
                )

            records.append(
                {
                    "openalex_work_id": row.get("openalex_work_id"),
                    "title": " ".join(str(row.get("title") or "").split()) or "(Untitled)",
                    "abstract": abstract.strip(),
                    "category": clean_label,
                }
            )

    if not records:
        raise AppError(
            "OpenAlex test dataset contains 0 valid records.",
            status_code=400,
            code="EMPTY_TEST_DATA",
        )

    summary = {
        "total_test_lines": total_lines,
        "valid_test_records": len(records),
    }
    return records, summary


def evaluate_openalex_classifier(
    records,
    vectorizer,
    classifier,
    model_metadata,
    mapping_config,
    validation_summary=None,
):
    """Evaluate a saved OpenAlex classifier strictly via `vectorizer.transform()`.

    Guarantees:
      - NEVER calls `fit()` or `fit_transform()`.
      - Includes ALL 26 configured fields even if any field has 0 test records.
      - Includes explicit weak-supervision warning metadata.
    """
    if not records:
        raise AppError(
            "Cannot evaluate on an empty test record list.",
            status_code=400,
            code="EMPTY_TEST_DATA",
        )

    ordered_labels = get_ordered_openalex_labels(mapping_config)
    label_to_meta = mapping_config["label_to_meta"]
    display_labels = [label_to_meta[code]["display_name"] for code in ordered_labels]

    vocab_size_before = len(vectorizer.vocabulary_)
    texts = [r["abstract"] for r in records]
    y_true = [r["category"] for r in records]

    # STRICT: transform() only — never refit
    X_test = vectorizer.transform(texts)
    y_pred = [str(p) for p in classifier.predict(X_test).tolist()]

    vocab_size_after = len(vectorizer.vocabulary_)
    if vocab_size_after != vocab_size_before:
        raise AppError(
            "Vectorizer vocabulary changed unexpectedly during evaluation.",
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
        y_true,
        y_pred,
        labels=ordered_labels,
        output_dict=True,
        zero_division=0,
    )

    true_counts = Counter(y_true)
    missing_fields_in_test = [code for code in ordered_labels if true_counts.get(code, 0) == 0]
    correct_count = int(sum(1 for t, p in zip(y_true, y_pred) if t == p))
    misclassified_count = int(len(records) - correct_count)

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
    cm_list = [[int(val) for val in row] for row in cm.tolist()]

    evaluated_at = datetime.now(timezone.utc).isoformat()
    model_name = model_metadata.get("model_name", "OpenAlex 26-Field TF-IDF + Logistic Regression")
    artifact_version = model_metadata.get("artifact_version", "unknown")

    summary_counts = validation_summary or {
        "total_test_lines": len(records),
        "valid_test_records": len(records),
    }

    evaluation_summary = {
        "evaluation_completed": True,
        "evaluated_at": evaluated_at,
        "model_name": model_name,
        "algorithm": model_metadata.get("algorithm", "TfidfVectorizer + LogisticRegression"),
        "artifact_version": artifact_version,
        "label_source": "OpenAlex primary_topic.field.id",
        "weak_supervision_warning": WEAK_SUPERVISION_WARNING,
        "test_split_used_in_training": bool(model_metadata.get("test_split_used", False)),
        "vectorizer_refitted": False,
        "vocabulary_size": vocab_size_after,
        "field_count_evaluated": len(ordered_labels),
        "missing_fields_in_test": missing_fields_in_test,
        "test_records": {
            "total": summary_counts["total_test_lines"],
            "valid": summary_counts["valid_test_records"],
            "correct_predictions": correct_count,
            "misclassified_count": misclassified_count,
        },
        "metrics": {
            "accuracy": round(acc, 6),
            "precision_macro": round(float(p_macro), 6),
            "recall_macro": round(float(r_macro), 6),
            "f1_macro": round(float(f1_macro), 6),
            "precision_weighted": round(float(p_weighted), 6),
            "recall_weighted": round(float(r_weighted), 6),
            "f1_weighted": round(float(f1_weighted), 6),
        },
    }

    classification_report_doc = {
        "evaluated_at": evaluated_at,
        "model_name": model_name,
        "artifact_version": artifact_version,
        "weak_supervision_warning": WEAK_SUPERVISION_WARNING,
        "field_order": ordered_labels,
        "aggregate": {
            "accuracy": round(acc, 6),
            "macro_avg": {
                "precision": round(float(p_macro), 6),
                "recall": round(float(r_macro), 6),
                "f1_score": round(float(f1_macro), 6),
                "support": len(records),
            },
            "weighted_avg": {
                "precision": round(float(p_weighted), 6),
                "recall": round(float(r_weighted), 6),
                "f1_score": round(float(f1_weighted), 6),
                "support": len(records),
            },
        },
        "per_field_metrics": per_field,
    }

    confusion_matrix_doc = {
        "evaluated_at": evaluated_at,
        "model_name": model_name,
        "artifact_version": artifact_version,
        "weak_supervision_warning": WEAK_SUPERVISION_WARNING,
        "axis_convention": "rows = actual label, columns = predicted label",
        "labels": ordered_labels,
        "display_names": display_labels,
        "matrix": cm_list,
    }

    return (
        evaluation_summary,
        classification_report_doc,
        confusion_matrix_doc,
        cm,
        ordered_labels,
        display_labels,
    )


def plot_openalex_confusion_matrix_png(cm, labels, display_names, output_path):
    """Render a readable 26x26 confusion matrix PNG for OpenAlex fields."""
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
        title=(
            "OpenAlex 26-Field TF-IDF + Logistic Regression — Held-Out Test Confusion Matrix\n"
            "(Warning: labels are OpenAlex primary-topic field labels, not expert ground truth)"
        ),
    )
    ax.title.set_fontsize(12)
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(10)
    ax.yaxis.label.set_fontsize(10)

    plt.setp(ax.get_xticklabels(), rotation=50, ha="right", rotation_mode="anchor", fontsize=7.5)
    plt.setp(ax.get_yticklabels(), fontsize=7.5)

    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(n):
        for j in range(n):
            val = int(arr[i, j])
            if val == 0 and n > 15:
                continue  # Keep 26x26 matrix clean and readable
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


def save_openalex_evaluation_artifacts(
    output_dir,
    evaluation_summary,
    classification_report_doc,
    confusion_matrix_doc,
    cm_array,
    labels,
    display_names,
):
    """Save all 4 required evaluation artifacts exclusively under `output_dir`."""
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, EVALUATION_SUMMARY_FILENAME)
    report_path = os.path.join(output_dir, CLASSIFICATION_REPORT_FILENAME)
    cm_json_path = os.path.join(output_dir, CONFUSION_MATRIX_JSON_FILENAME)
    cm_png_path = os.path.join(output_dir, CONFUSION_MATRIX_PNG_FILENAME)

    _atomic_write_json(summary_path, evaluation_summary)
    _atomic_write_json(report_path, classification_report_doc)
    _atomic_write_json(cm_json_path, confusion_matrix_doc)
    plot_openalex_confusion_matrix_png(cm_array, labels, display_names, cm_png_path)

    return {
        "evaluation_summary_path": summary_path,
        "classification_report_path": report_path,
        "confusion_matrix_json_path": cm_json_path,
        "confusion_matrix_png_path": cm_png_path,
    }
