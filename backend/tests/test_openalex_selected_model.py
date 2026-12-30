import json
import os

import pytest
from sklearn.svm import LinearSVC

from app.services.openalex_dataset_service import load_openalex_field_mapping
from app.services.openalex_evaluation_service import (
    CLASSIFICATION_REPORT_FILENAME,
    CONFUSION_MATRIX_JSON_FILENAME,
    CONFUSION_MATRIX_PNG_FILENAME,
    EVALUATION_SUMMARY_FILENAME,
)
from app.services.openalex_selected_model_service import (
    DEFAULT_SELECTED_SVC_CONFIG,
    SELECTED_METADATA_FILENAME,
    SELECTED_MODEL_FILENAME,
    SELECTED_VECTORIZER_FILENAME,
    load_selected_model_artifacts,
    save_selected_model_artifacts,
    train_selected_linear_svc,
)
from app.services.openalex_training_service import (
    DEFAULT_OPENALEX_TFIDF_CONFIG,
    get_ordered_openalex_labels,
)
from app.utils.errors import AppError
from ml import evaluate_selected_openalex_model as eval_sel_cli
from ml import train_selected_openalex_model as train_sel_cli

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


def _synthetic_26_field_rows(mapping_cfg, per_field=3, tag="tr"):
    rows = []
    for label in get_ordered_openalex_labels(mapping_cfg):
        name = mapping_cfg["label_to_display"][label]
        slug = label.replace("_", "")
        for idx in range(per_field):
            rows.append(
                {
                    "openalex_work_id": f"W_{tag}_{slug}_{idx}",
                    "title": f"Synthetic {name} study {idx}",
                    "abstract": (
                        f"Synthetic {name} abstract {idx} containing {slug}signal "
                        f"{slug}method empirical evaluation benchmark results."
                    ),
                    "category": label,
                }
            )
    return rows


def test_selected_defaults_match_approved_config_and_separate_paths():
    assert DEFAULT_SELECTED_SVC_CONFIG == {
        "C": 1.0,
        "class_weight": "balanced",
        "max_iter": 2000,
        "random_state": 42,
    }
    assert train_sel_cli.DEFAULT_OUTPUT_DIR.endswith(
        os.path.join("openalex_classification", "experiments", "selected_model")
    )
    assert eval_sel_cli.DEFAULT_OUTPUT_DIR.endswith(
        os.path.join("openalex_classification", "experiments", "final_test_evaluation")
    )
    assert os.path.sep + "models" + os.path.sep not in train_sel_cli.DEFAULT_OUTPUT_DIR
    assert os.path.sep + "evaluation" + os.path.sep not in eval_sel_cli.DEFAULT_OUTPUT_DIR


def test_training_refuses_test_split_and_protected_dirs(tmp_path):
    test_file = tmp_path / "test_split.jsonl"
    test_file.write_text('{"abstract": "Text.", "category": "oa_field_17"}\n', encoding="utf-8")

    rc = train_sel_cli.main(
        ["--train", str(test_file), "--output-dir", str(tmp_path / "selected_out")]
    )
    assert rc == 1
    assert not (tmp_path / "selected_out").exists()

    for forbidden in (
        tmp_path / "models",
        tmp_path / "data" / "openalex_classification" / "models",
        tmp_path / "evaluation",
        tmp_path / "data" / "openalex_classification" / "evaluation",
    ):
        rc_bad = train_sel_cli.main(["--output-dir", str(forbidden)])
        assert rc_bad == 1


def test_evaluation_refuses_train_split_and_protected_dirs(tmp_path):
    train_file = tmp_path / "train_split.jsonl"
    train_file.write_text('{"abstract": "Text.", "category": "oa_field_17"}\n', encoding="utf-8")

    rc = eval_sel_cli.main(
        ["--test", str(train_file), "--output-dir", str(tmp_path / "eval_out")]
    )
    assert rc == 1
    assert not (tmp_path / "eval_out").exists()

    rc_protected = eval_sel_cli.main(
        ["--test", str(tmp_path / "test_split.jsonl"), "--output-dir", str(tmp_path / "evaluation")]
    )
    assert rc_protected == 1


def test_train_save_and_evaluate_selected_model_without_refitting(tmp_path, mapping_cfg):
    train_rows = _synthetic_26_field_rows(mapping_cfg, per_field=3, tag="tr")
    test_rows = _synthetic_26_field_rows(mapping_cfg, per_field=1, tag="te")
    # Place unique sentinel token ONLY in test split to guarantee zero fitting on test data
    sentinel = "onlyintestsetsentinelxyz"
    test_rows[0]["abstract"] += f" {sentinel}"

    train_file = tmp_path / "train_split.jsonl"
    test_file = tmp_path / "test_split.jsonl"
    train_file.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    # Initially corrupt test_split.jsonl to prove training NEVER opens it
    test_file.write_text("{CORRUPTED\n", encoding="utf-8")

    selected_dir = tmp_path / "experiments_sub" / "selected_model"
    final_eval_dir = tmp_path / "experiments_sub" / "final_test_evaluation"

    # 1. Final training CLI (must ignore corrupted test_split.jsonl)
    rc_train = train_sel_cli.main(
        ["--train", str(train_file), "--output-dir", str(selected_dir), "--seed", "42"]
    )
    # Default min_df=2 works with 3 docs per field sharing field tokens
    assert rc_train == 0

    for fname in (SELECTED_VECTORIZER_FILENAME, SELECTED_MODEL_FILENAME, SELECTED_METADATA_FILENAME):
        assert (selected_dir / fname).is_file()

    vec, clf, meta = load_selected_model_artifacts(str(selected_dir))
    assert isinstance(clf, LinearSVC)
    assert clf.C == 1.0
    assert clf.class_weight == "balanced"
    assert clf.random_state == 42
    assert clf.max_iter == 2000
    assert meta["algorithm"] == "TfidfVectorizer + LinearSVC"
    assert meta["tfidf_config"] == DEFAULT_OPENALEX_TFIDF_CONFIG
    assert meta["test_split_used"] is False
    assert meta["training_sample_count"] == len(train_rows)
    assert meta["category_count"] == 26
    assert meta["vocabulary_size"] == len(vec.vocabulary_)
    assert "weak supervision" in meta["weak_supervision_warning"].lower()
    assert sentinel not in vec.vocabulary_
    vocab_before = dict(vec.vocabulary_)

    # 2. Now write valid held-out test_split.jsonl and run final evaluation CLI
    test_file.write_text("\n".join(json.dumps(r) for r in test_rows) + "\n", encoding="utf-8")
    rc_eval = eval_sel_cli.main(
        [
            "--test",
            str(test_file),
            "--models-dir",
            str(selected_dir),
            "--output-dir",
            str(final_eval_dir),
        ]
    )
    assert rc_eval == 0

    for fname in (
        EVALUATION_SUMMARY_FILENAME,
        CLASSIFICATION_REPORT_FILENAME,
        CONFUSION_MATRIX_JSON_FILENAME,
        CONFUSION_MATRIX_PNG_FILENAME,
    ):
        assert (final_eval_dir / fname).is_file()
        assert (final_eval_dir / fname).stat().st_size > 0

    summary = json.loads((final_eval_dir / EVALUATION_SUMMARY_FILENAME).read_text(encoding="utf-8"))
    cm_doc = json.loads((final_eval_dir / CONFUSION_MATRIX_JSON_FILENAME).read_text(encoding="utf-8"))
    report_doc = json.loads((final_eval_dir / CLASSIFICATION_REPORT_FILENAME).read_text(encoding="utf-8"))

    assert summary["test_split_used_in_training"] is False
    assert summary["vectorizer_refitted"] is False
    assert summary["single_held_out_evaluation"] is True
    assert summary["field_count_evaluated"] == 26
    assert "weak supervision" in summary["weak_supervision_warning"].lower()
    assert len(report_doc["per_field_metrics"]) == 26
    assert len(cm_doc["matrix"]) == 26 and len(cm_doc["matrix"][0]) == 26
    assert cm_doc["vectorizer_refitted"] is False
    assert cm_doc["test_split_used_in_training"] is False

    # Reload vectorizer to double-check vocabulary wasn't mutated on disk
    vec_after, _, _ = load_selected_model_artifacts(str(selected_dir))
    assert dict(vec_after.vocabulary_) == vocab_before
    assert sentinel not in vec_after.vocabulary_


def test_missing_artifacts_and_protected_save_errors(tmp_path, mapping_cfg):
    with pytest.raises(AppError) as exc:
        load_selected_model_artifacts(str(tmp_path / "does_not_exist"))
    assert exc.value.code == "SELECTED_MODEL_ARTIFACTS_MISSING"

    rows = _synthetic_26_field_rows(mapping_cfg, per_field=2, tag="tr")
    vec, clf, meta = train_selected_linear_svc(
        [r["abstract"] for r in rows],
        [r["category"] for r in rows],
        mapping_config=mapping_cfg,
        tfidf_config={"min_df": 1},
        svc_config={"max_iter": 1},  # Tiny max_iter verifies warning capture path
    )
    assert meta["convergence"]["max_iter"] == 1
    with pytest.raises(AppError) as exc2:
        save_selected_model_artifacts(str(tmp_path / "models"), vec, clf, meta)
    assert exc2.value.code == "PROTECTED_OUTPUT_DIR"
