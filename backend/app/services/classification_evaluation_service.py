from datetime import datetime, timezone
import json
import os

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for servers & CLI
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from app.utils.errors import AppError

REPORT_FILENAME = "evaluation_report.json"
MISCLASSIFIED_FILENAME = "misclassified_samples.json"
CONFUSION_MATRIX_FILENAME = "confusion_matrix.png"
EXCERPT_CHAR_LIMIT = 240


def _make_excerpt(text, limit=EXCERPT_CHAR_LIMIT):
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    clipped = cleaned[:limit].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{clipped}..."


def load_test_split(test_path, allowed_categories=None):
    """Load and validate ONLY the held-out test split JSONL file.

    Returns `(records, validation_summary)`. Never modifies the input file.
    """
    if not test_path or not os.path.isfile(test_path):
        raise AppError(
            "Test dataset file was not found. Ensure Phase 8 prepared test_split.jsonl.",
            status_code=404,
            code="TEST_DATA_NOT_FOUND",
        )

    records = []
    skipped_invalid = 0
    skipped_unknown = 0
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
                    f"Invalid JSON in test split at line {line_num}: {exc}",
                    status_code=400,
                    code="INVALID_TEST_JSON",
                ) from exc

            if not isinstance(row, dict):
                skipped_invalid += 1
                continue

            abstract = row.get("abstract")
            category = row.get("category")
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
                skipped_unknown += 1
                continue

            records.append(
                {
                    "title": " ".join(str(row.get("title") or "").split()) or "(Untitled)",
                    "abstract": abstract.strip(),
                    "category": clean_label,
                }
            )

    if not records:
        raise AppError(
            "Test dataset contains 0 valid records with 'abstract' and 'category'.",
            status_code=400,
            code="EMPTY_TEST_DATA",
        )

    summary = {
        "total_test_records": total_lines,
        "valid_test_records": len(records),
        "skipped_invalid_records": skipped_invalid,
        "skipped_unknown_labels": skipped_unknown,
        "skipped_total": skipped_invalid + skipped_unknown,
    }
    return records, summary


def evaluate_classifier(
    records,
    vectorizer,
    classifier,
    model_metadata,
    label_order=None,
    validation_summary=None,
):
    """Evaluate a pre-trained classifier strictly via `vectorizer.transform()`.

    Guarantees:
      - NEVER calls `fit()` or `fit_transform()` on the vectorizer.
      - NEVER retrains or tunes the classifier.
      - Ensures all configured categories appear in per-category metrics and
        confusion matrix in a consistent, documented label order.
    """
    if not records:
        raise AppError(
            "Cannot evaluate on an empty test record list.",
            status_code=400,
            code="EMPTY_TEST_DATA",
        )

    # Consistent deterministic label order across report & confusion matrix
    ordered_labels = list(label_order or sorted(model_metadata.get("classes") or []))
    if not ordered_labels:
        raise AppError(
            "No category label order could be determined from model metadata.",
            status_code=400,
            code="MISSING_CATEGORY_ORDER",
        )

    # Verify vectorizer was NOT mutated during evaluation
    vocab_size_before = len(vectorizer.vocabulary_)

    texts = [r["abstract"] for r in records]
    y_true = [r["category"] for r in records]

    # STRICT: transform() ONLY — never fit() or fit_transform()
    X_test = vectorizer.transform(texts)
    y_pred = [str(p) for p in classifier.predict(X_test).tolist()]

    # Confidence scores from predict_proba if supported
    confidences = [None] * len(records)
    if hasattr(classifier, "predict_proba"):
        proba_matrix = classifier.predict_proba(X_test)
        for idx in range(len(records)):
            confidences[idx] = round(float(np.max(proba_matrix[idx])), 6)

    vocab_size_after = len(vectorizer.vocabulary_)
    if vocab_size_after != vocab_size_before:
        raise AppError(
            "Vectorizer vocabulary changed unexpectedly during evaluation!",
            status_code=500,
            code="VECTORIZER_MUTATED",
        )

    # Core aggregate metrics
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=ordered_labels, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=ordered_labels, average="weighted", zero_division=0
    )

    # Full per-category report covering ALL ordered_labels even if 0 predictions
    raw_report = classification_report(
        y_true,
        y_pred,
        labels=ordered_labels,
        output_dict=True,
        zero_division=0,
    )
    label_mapping = model_metadata.get("label_mapping") or {}
    per_category = {}
    for code in ordered_labels:
        stats = raw_report.get(code, {})
        per_category[code] = {
            "display_name": label_mapping.get(code, code),
            "precision": round(float(stats.get("precision", 0.0)), 6),
            "recall": round(float(stats.get("recall", 0.0)), 6),
            "f1_score": round(float(stats.get("f1-score", 0.0)), 6),
            "support": int(stats.get("support", 0)),
        }

    # Confusion matrix (rows = actual, columns = predicted, exact ordered_labels order)
    cm = confusion_matrix(y_true, y_pred, labels=ordered_labels)
    cm_list = [[int(val) for val in row] for row in cm.tolist()]

    # Misclassification analysis (short excerpt only — no full abstracts stored)
    misclassified = []
    for rec, actual, pred, conf in zip(records, y_true, y_pred, confidences):
        if actual != pred:
            misclassified.append(
                {
                    "title": rec["title"],
                    "actual_category": actual,
                    "predicted_category": pred,
                    "prediction_confidence": conf,
                    "abstract_excerpt": _make_excerpt(rec["abstract"]),
                }
            )

    summary = validation_summary or {
        "total_test_records": len(records),
        "valid_test_records": len(records),
        "skipped_invalid_records": 0,
        "skipped_unknown_labels": 0,
        "skipped_total": 0,
    }

    report = {
        "evaluation_completed": True,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model_name": model_metadata.get("model_name", "TF-IDF + Logistic Regression"),
        "algorithm": model_metadata.get("algorithm", "TfidfVectorizer + LogisticRegression"),
        "artifact_version": model_metadata.get("artifact_version", "unknown"),
        "test_split_used_in_training": bool(model_metadata.get("test_split_used", False)),
        "vectorizer_refitted": False,
        "vocabulary_size": vocab_size_after,
        "test_records": {
            "total": summary["total_test_records"],
            "valid": summary["valid_test_records"],
            "skipped": summary["skipped_total"],
            "skipped_invalid": summary["skipped_invalid_records"],
            "skipped_unknown_labels": summary["skipped_unknown_labels"],
            "correct_predictions": int(len(records) - len(misclassified)),
            "misclassified_count": len(misclassified),
        },
        "category_labels": ordered_labels,
        "label_order_note": "Sorted lexicographically matching scikit-learn classifier.classes_ order.",
        "label_mapping": {code: label_mapping.get(code, code) for code in ordered_labels},
        "metrics": {
            "accuracy": round(acc, 6),
            "precision_macro": round(float(p_macro), 6),
            "recall_macro": round(float(r_macro), 6),
            "f1_macro": round(float(f1_macro), 6),
            "precision_weighted": round(float(p_weighted), 6),
            "recall_weighted": round(float(r_weighted), 6),
            "f1_weighted": round(float(f1_weighted), 6),
        },
        "per_category_metrics": per_category,
        "confusion_matrix": {
            "labels": ordered_labels,
            "axis_convention": "rows = actual label, columns = predicted label",
            "matrix": cm_list,
        },
    }

    return report, misclassified, cm


def plot_confusion_matrix_png(cm, labels, output_path):
    """Render a clean, readable confusion matrix PNG visualization."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    arr = np.asarray(cm, dtype=int)
    n = len(labels)

    fig, ax = plt.subplots(figsize=(max(8, n * 0.95), max(7, n * 0.8)))
    im = ax.imshow(arr, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Sample Count", rotation=-90, va="bottom", fontsize=10)

    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Actual Category",
        xlabel="Predicted Category",
        title="TF-IDF + Logistic Regression — Held-Out Test Confusion Matrix",
    )
    ax.title.set_fontsize(12)
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(10)
    ax.yaxis.label.set_fontsize(10)

    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor", fontsize=9)
    plt.setp(ax.get_yticklabels(), fontsize=9)

    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(n):
        for j in range(n):
            val = int(arr[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "#0f172a",
                fontsize=9,
                fontweight="bold" if i == j and val > 0 else "normal",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_evaluation_artifacts(output_dir, report, misclassified, cm, labels):
    """Persist evaluation JSON report, misclassified excerpts, and confusion matrix PNG."""
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, REPORT_FILENAME)
    mis_path = os.path.join(output_dir, MISCLASSIFIED_FILENAME)
    cm_path = os.path.join(output_dir, CONFUSION_MATRIX_FILENAME)

    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    with open(mis_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "evaluated_at": report["evaluated_at"],
                "model_name": report["model_name"],
                "artifact_version": report["artifact_version"],
                "total_test_records": report["test_records"]["valid"],
                "misclassified_count": len(misclassified),
                "samples": misclassified,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )

    plot_confusion_matrix_png(cm, labels, cm_path)

    return {
        "report_path": report_path,
        "misclassified_path": mis_path,
        "confusion_matrix_path": cm_path,
    }
