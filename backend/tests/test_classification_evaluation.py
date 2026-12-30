import json
import os
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.metrics import accuracy_score

from app.services.classification_evaluation_service import (
    CONFUSION_MATRIX_FILENAME,
    MISCLASSIFIED_FILENAME,
    REPORT_FILENAME,
    evaluate_classifier,
    load_test_split,
    save_evaluation_artifacts,
)
from app.services.classification_training_service import (
    load_model_artifacts,
    train_tfidf_logreg,
)
from app.utils.errors import AppError

NINE_CATEGORIES = sorted([
    "cs.LG", "cs.CL", "cs.CV", "cs.CR", "cs.SE",
    "cs.DB", "cs.RO", "quant-ph", "q-bio.QM",
])


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def _build_fixture_model():
    """Small synthetic model strictly for unit testing evaluation logic."""
    train = [
        ("convolutional neural vision image segmentation object", "cs.CV"),
        ("vision transformer patches radiology detection image", "cs.CV"),
        ("gradient descent machine learning optimization loss", "cs.LG"),
        ("supervised tabular boosting regularization model", "cs.LG"),
        ("transformer language nlp translation syntax parsing", "cs.CL"),
        ("semantic question answering tokenization language", "cs.CL"),
    ]
    texts = [t for t, _ in train]
    labels = [y for _, y in train]
    vec, clf, meta = train_tfidf_logreg(
        texts,
        labels,
        category_display_map={
            "cs.CV": "Computer Vision",
            "cs.LG": "Machine Learning",
            "cs.CL": "Natural Language Processing",
        },
        tfidf_config={"min_df": 1},
    )
    return vec, clf, meta


# -----------------------------------------------------------------------------
# 1. Test Split Loading & Validation
# -----------------------------------------------------------------------------
def test_load_test_split_validates_and_skips_invalid(tmp_path):
    test_file = tmp_path / "test.jsonl"
    _write_jsonl(
        test_file,
        [
            {"title": "Valid Paper", "abstract": "Valid abstract text for testing.", "category": "cs.CV"},
            {"title": "Empty", "abstract": "   ", "category": "cs.CV"},
            {"title": "Missing Cat", "abstract": "Abstract without label."},
            {"title": "Unknown", "abstract": "Out of scope paper.", "category": "hep-th"},
        ],
    )
    records, summary = load_test_split(str(test_file), allowed_categories=set(NINE_CATEGORIES))
    assert len(records) == 1
    assert summary["total_test_records"] == 4
    assert summary["valid_test_records"] == 1
    assert summary["skipped_invalid_records"] == 2
    assert summary["skipped_unknown_labels"] == 1
    assert summary["skipped_total"] == 3


def test_load_test_split_and_artifacts_missing_errors(tmp_path):
    with pytest.raises(AppError) as e_test:
        load_test_split(str(tmp_path / "missing_test.jsonl"))
    assert e_test.value.code == "TEST_DATA_NOT_FOUND"

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(AppError) as e_empty:
        load_test_split(str(empty))
    assert e_empty.value.code == "EMPTY_TEST_DATA"

    with pytest.raises(AppError) as e_model:
        load_model_artifacts(str(tmp_path / "no_models"))
    assert e_model.value.code == "MODEL_ARTIFACTS_MISSING"


# -----------------------------------------------------------------------------
# 2. No Refitting, All 9 Categories, Metrics & Confusion Matrix
# -----------------------------------------------------------------------------
def test_evaluation_never_refits_vectorizer_and_includes_all_9_categories():
    vec, clf, meta = _build_fixture_model()
    original_vocab = dict(vec.vocabulary_)

    records = [
        {"title": "Vision 1", "abstract": "convolutional image object segmentation", "category": "cs.CV"},
        {"title": "ML 1", "abstract": "gradient descent optimization machine learning", "category": "cs.LG"},
        {"title": "Ambiguous", "abstract": "brandnewunseentokenxyz convolutional image", "category": "cs.CL"},
    ]

    with patch.object(vec, "fit", side_effect=AssertionError("fit() MUST NOT be called")), \
         patch.object(vec, "fit_transform", side_effect=AssertionError("fit_transform() MUST NOT be called")):
        report, misclassified, cm = evaluate_classifier(
            records=records,
            vectorizer=vec,
            classifier=clf,
            model_metadata=meta,
            label_order=NINE_CATEGORIES,
        )

    assert dict(vec.vocabulary_) == original_vocab
    assert "brandnewunseentokenxyz" not in vec.vocabulary_
    assert report["vectorizer_refitted"] is False
    assert report["test_split_used_in_training"] is False
    assert report["evaluation_completed"] is True

    # All 9 categories MUST appear even if some have 0 support or 0 predictions
    assert report["category_labels"] == NINE_CATEGORIES
    assert list(report["per_category_metrics"].keys()) == NINE_CATEGORIES
    assert cm.shape == (9, 9)
    assert int(cm.sum()) == len(records)

    # Verify accuracy matches sklearn directly
    preds = clf.predict(vec.transform([r["abstract"] for r in records])).tolist()
    expected_acc = accuracy_score([r["category"] for r in records], preds)
    assert report["metrics"]["accuracy"] == pytest.approx(round(expected_acc, 6))

    # Misclassification analysis captures excerpt without full dump
    assert len(misclassified) == report["test_records"]["misclassified_count"]
    for item in misclassified:
        assert {"title", "actual_category", "predicted_category", "prediction_confidence", "abstract_excerpt"} == set(item.keys())
        assert item["actual_category"] != item["predicted_category"]
        assert 0.0 <= item["prediction_confidence"] <= 1.0


# -----------------------------------------------------------------------------
# 3. Artifact Generation & Excerpt Truncation
# -----------------------------------------------------------------------------
def test_save_evaluation_artifacts_writes_json_and_png(tmp_path):
    vec, clf, meta = _build_fixture_model()
    long_abstract = ("convolutional image vision object detection segmentation " * 15).strip()
    records = [
        {"title": "Long Title", "abstract": long_abstract, "category": "cs.DB"},  # guaranteed misclassification
        {"title": "Correct ML", "abstract": "gradient descent optimization machine learning", "category": "cs.LG"},
    ]
    report, misclassified, cm = evaluate_classifier(
        records=records,
        vectorizer=vec,
        classifier=clf,
        model_metadata=meta,
        label_order=NINE_CATEGORIES,
    )

    out_dir = str(tmp_path / "eval_out")
    paths = save_evaluation_artifacts(out_dir, report, misclassified, cm, NINE_CATEGORIES)

    assert os.path.isfile(paths["report_path"])
    assert os.path.isfile(paths["misclassified_path"])
    assert os.path.isfile(paths["confusion_matrix_path"])
    assert os.path.getsize(paths["confusion_matrix_path"]) > 1000

    with open(paths["report_path"], "r", encoding="utf-8") as fh:
        saved_report = json.load(fh)
    assert saved_report["evaluation_completed"] is True
    assert "tmp_path" not in json.dumps(saved_report)
    assert out_dir not in json.dumps(saved_report)

    with open(paths["misclassified_path"], "r", encoding="utf-8") as fh:
        saved_mis = json.load(fh)
    assert saved_mis["misclassified_count"] >= 1
    assert len(saved_mis["samples"][0]["abstract_excerpt"]) <= 245
    assert saved_mis["samples"][0]["abstract_excerpt"].endswith("...")
