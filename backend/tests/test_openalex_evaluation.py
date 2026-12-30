import json
import os

import pytest

from app.services.openalex_dataset_service import load_openalex_field_mapping
from app.services.openalex_evaluation_service import (
    CLASSIFICATION_REPORT_FILENAME,
    CONFUSION_MATRIX_JSON_FILENAME,
    CONFUSION_MATRIX_PNG_FILENAME,
    EVALUATION_SUMMARY_FILENAME,
    evaluate_openalex_classifier,
    load_openalex_test_split,
    save_openalex_evaluation_artifacts,
)
from app.services.openalex_training_service import (
    get_ordered_openalex_labels,
    save_openalex_model_artifacts,
    train_openalex_tfidf_logreg,
)
from app.utils.errors import AppError
from ml import evaluate_openalex_classifier as eval_cli

REAL_MAPPING_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "openalex_classification",
        "field_mapping.json",
    )
)


@pytest.fixture
def mapping_cfg():
    return load_openalex_field_mapping(REAL_MAPPING_PATH)


def _make_dataset(mapping_cfg, per_field=3, tag="train"):
    rows = []
    for label in get_ordered_openalex_labels(mapping_cfg):
        name = mapping_cfg["label_to_display"][label]
        slug = label.replace("_", "")
        for idx in range(per_field):
            rows.append(
                {
                    "openalex_work_id": f"W_{tag}_{slug}_{idx}",
                    "title": f"Synthetic {name} paper {idx}",
                    "abstract": (
                        f"Synthetic {name} research abstract {idx} featuring unique "
                        f"marker {slug}unique {slug}concept evidence methodology."
                    ),
                    "category": label,
                }
            )
    return rows


def test_evaluation_refuses_train_split_path(tmp_path, mapping_cfg):
    train_file = tmp_path / "train_split.jsonl"
    train_file.write_text('{"abstract": "Sample text.", "category": "oa_field_17"}\n', encoding="utf-8")

    with pytest.raises(AppError) as exc:
        load_openalex_test_split(
            str(train_file),
            allowed_labels=get_ordered_openalex_labels(mapping_cfg),
        )
    assert exc.value.code == "TRAIN_SPLIT_REFUSED"


def test_evaluation_metrics_26_fields_missing_field_and_no_refit(tmp_path, mapping_cfg):
    train_rows = _make_dataset(mapping_cfg, per_field=3, tag="tr")
    vectorizer, classifier, metadata = train_openalex_tfidf_logreg(
        texts=[r["abstract"] for r in train_rows],
        labels=[r["category"] for r in train_rows],
        mapping_config=mapping_cfg,
        tfidf_config={"max_features": 4000, "min_df": 1},
        logreg_config={"max_iter": 500},
        random_seed=42,
    )
    vocab_before = dict(vectorizer.vocabulary_)

    # Drop oa_field_36 from test set to verify ALL 26 fields still appear
    test_rows = [
        r for r in _make_dataset(mapping_cfg, per_field=1, tag="te")
        if r["category"] != "oa_field_36"
    ]
    # Add an unseen word to prove transform() does not mutate vocabulary
    test_rows[0]["abstract"] += " nevertouchedvocabtokenzzz"

    (
        summary,
        report_doc,
        cm_doc,
        cm_array,
        ordered_labels,
        display_labels,
    ) = evaluate_openalex_classifier(
        records=test_rows,
        vectorizer=vectorizer,
        classifier=classifier,
        model_metadata=metadata,
        mapping_config=mapping_cfg,
    )

    assert dict(vectorizer.vocabulary_) == vocab_before
    assert "nevertouchedvocabtokenzzz" not in vectorizer.vocabulary_
    assert summary["vectorizer_refitted"] is False
    assert summary["field_count_evaluated"] == 26
    assert summary["missing_fields_in_test"] == ["oa_field_36"]
    assert "weak supervision" in summary["weak_supervision_warning"].lower()

    assert len(ordered_labels) == 26
    assert len(report_doc["per_field_metrics"]) == 26
    assert report_doc["per_field_metrics"]["oa_field_36"]["support"] == 0
    assert cm_array.shape == (26, 26)
    assert len(cm_doc["matrix"]) == 26
    assert len(cm_doc["matrix"][0]) == 26
    assert sum(sum(row) for row in cm_doc["matrix"]) == len(test_rows)

    for key in (
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
    ):
        assert 0.0 <= summary["metrics"][key] <= 1.0

    eval_dir = tmp_path / "evaluation"
    save_openalex_evaluation_artifacts(
        str(eval_dir),
        summary,
        report_doc,
        cm_doc,
        cm_array,
        ordered_labels,
        display_labels,
    )
    for fname in (
        CLASSIFICATION_REPORT_FILENAME,
        CONFUSION_MATRIX_JSON_FILENAME,
        CONFUSION_MATRIX_PNG_FILENAME,
        EVALUATION_SUMMARY_FILENAME,
    ):
        assert (eval_dir / fname).is_file()
        assert (eval_dir / fname).stat().st_size > 0


def test_evaluate_cli_end_to_end_in_temp_dirs(tmp_path, mapping_cfg):
    train_rows = _make_dataset(mapping_cfg, per_field=3, tag="tr")
    vectorizer, classifier, metadata = train_openalex_tfidf_logreg(
        texts=[r["abstract"] for r in train_rows],
        labels=[r["category"] for r in train_rows],
        mapping_config=mapping_cfg,
        tfidf_config={"max_features": 4000, "min_df": 1},
        logreg_config={"max_iter": 500},
        random_seed=42,
    )

    models_dir = tmp_path / "models"
    eval_dir = tmp_path / "eval"
    test_file = tmp_path / "test_split.jsonl"
    test_rows = _make_dataset(mapping_cfg, per_field=1, tag="te")
    test_file.write_text("\n".join(json.dumps(r) for r in test_rows) + "\n", encoding="utf-8")

    save_openalex_model_artifacts(str(models_dir), vectorizer, classifier, metadata)

    rc = eval_cli.main(
        [
            "--test",
            str(test_file),
            "--models-dir",
            str(models_dir),
            "--output-dir",
            str(eval_dir),
        ]
    )
    assert rc == 0
    assert (eval_dir / CLASSIFICATION_REPORT_FILENAME).is_file()
    assert (eval_dir / CONFUSION_MATRIX_JSON_FILENAME).is_file()
    assert (eval_dir / CONFUSION_MATRIX_PNG_FILENAME).is_file()
    assert (eval_dir / EVALUATION_SUMMARY_FILENAME).is_file()

    # Confirm default output path points exclusively to openalex_classification/evaluation
    assert "openalex_classification" in eval_cli.DEFAULT_EVAL_DIR
    assert "data\\classification\\evaluation" not in eval_cli.DEFAULT_EVAL_DIR
