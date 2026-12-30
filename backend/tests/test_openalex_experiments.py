import csv
import json
import os

import numpy as np
import pytest

from app.services.openalex_dataset_service import load_openalex_field_mapping
from app.services.openalex_experiment_service import (
    EXPERIMENT_COMPARISON_CSV_FILENAME,
    EXPERIMENT_REPORT_FILENAME,
    assert_safe_experiments_dir,
    build_default_experiments,
    run_cv_experiments,
    save_experiment_outputs,
)
from app.services.openalex_training_service import get_ordered_openalex_labels
from app.utils.errors import AppError
from ml import run_openalex_experiments as exp_cli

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


def _synthetic_26_field_dataset(mapping_cfg, per_field=5):
    texts = []
    labels = []
    for label in get_ordered_openalex_labels(mapping_cfg):
        name = mapping_cfg["label_to_display"][label]
        slug = label.replace("_", "")
        for idx in range(per_field):
            # Include a unique per-sample token to verify validation-only vocab never leaks
            texts.append(
                f"Synthetic {name} paper {idx} with distinctive {slug}core "
                f"{slug}signal valonlytok_{slug}_{idx} empirical evaluation study."
            )
            labels.append(label)
    return texts, labels


def test_default_experiments_include_logreg_grid_control_and_linearsvc():
    specs = build_default_experiments(random_seed=42)
    names = [s["name"] for s in specs]
    assert names == [
        "logreg_c_0.1",
        "logreg_c_0.5",
        "logreg_c_1",
        "logreg_c_2",
        "logreg_c_5",
        "linear_svc_c_1",
    ]
    controls = [s for s in specs if s["is_control"]]
    assert len(controls) == 1
    assert controls[0]["algorithm"] == "LogisticRegression"
    assert controls[0]["params"]["C"] == 1.0
    assert all(s["params"]["random_state"] == 42 for s in specs)


def test_cli_refuses_test_split_and_protected_baseline_directories(tmp_path, mapping_cfg):
    test_file = tmp_path / "test_split.jsonl"
    test_file.write_text('{"abstract": "sample", "category": "oa_field_17"}\n', encoding="utf-8")

    # Refuse test split input
    rc_test = exp_cli.main(
        ["--train", str(test_file), "--output-dir", str(tmp_path / "experiments")]
    )
    assert rc_test == 1

    # Refuse protected models/ and evaluation/ output dirs
    for forbidden in (
        tmp_path / "models",
        tmp_path / "data" / "openalex_classification" / "models",
        tmp_path / "evaluation",
        tmp_path / "data" / "openalex_classification" / "evaluation",
    ):
        with pytest.raises(AppError) as exc:
            assert_safe_experiments_dir(str(forbidden))
        assert exc.value.code == "PROTECTED_OUTPUT_DIR"


def test_cv_uses_identical_folds_fresh_tfidf_per_fold_and_all_26_classes(mapping_cfg):
    texts, labels = _synthetic_26_field_dataset(mapping_cfg, per_field=5)
    seen_folds_by_exp = {}
    kept_vectorizers = []

    def observer(exp_name, fold_idx, pipeline, train_idx, val_idx):
        seen_folds_by_exp.setdefault(exp_name, []).append(
            (fold_idx, tuple(train_idx.tolist()), tuple(val_idx.tolist()))
        )
        # Keep strong reference so CPython cannot recycle memory addresses between folds
        vec = pipeline.named_steps["tfidf"]
        kept_vectorizers.append(vec)
        # Confirm validation-only tokens NEVER leak into training fold vocabulary
        vocab = vec.vocabulary_
        for idx in val_idx:
            val_unique_tok = [t for t in texts[idx].lower().split() if t.startswith("valonlytok_")][0].strip(".")
            assert val_unique_tok not in vocab
        # Confirm all 26 classes appear in every training fold
        assert len({labels[i] for i in train_idx}) == 26

    specs = [
        {
            "name": "logreg_c_1",
            "algorithm": "LogisticRegression",
            "is_control": True,
            "params": {"C": 1.0, "class_weight": "balanced", "solver": "lbfgs", "max_iter": 500, "random_state": 42},
        },
        {
            "name": "linear_svc_c_1",
            "algorithm": "LinearSVC",
            "is_control": False,
            "params": {"C": 1.0, "class_weight": "balanced", "max_iter": 1000, "random_state": 42},
        },
    ]

    report = run_cv_experiments(
        texts=texts,
        labels=labels,
        mapping_config=mapping_cfg,
        experiments=specs,
        tfidf_config={"max_features": 4000, "min_df": 1},
        n_splits=5,
        random_seed=42,
        require_all_classes=True,
        fold_observer=observer,
    )

    # Identical folds across both candidate models
    assert seen_folds_by_exp["logreg_c_1"] == seen_folds_by_exp["linear_svc_c_1"]
    assert len(seen_folds_by_exp["logreg_c_1"]) == 5
    # Distinct TF-IDF vectorizer object created inside every single fold
    assert len(kept_vectorizers) == 10
    assert len({id(v) for v in kept_vectorizers}) == 10

    assert report["test_split_used"] is False
    assert report["tfidf_fit_per_fold"] is True
    assert report["identical_folds_across_models"] is True
    assert report["category_count"] == 26
    assert report["control_experiment"] == "logreg_c_1"
    assert "weak supervision" in report["weak_supervision_warning"].lower()

    # Exact metric aggregation check (mean/std match fold scores)
    for exp in report["experiments"]:
        f1s = [f["macro_f1"] for f in exp["fold_scores"]]
        accs = [f["accuracy"] for f in exp["fold_scores"]]
        assert exp["mean_macro_f1"] == pytest.approx(round(float(np.mean(f1s)), 6))
        assert exp["std_macro_f1"] == pytest.approx(round(float(np.std(f1s, ddof=0)), 6))
        assert exp["mean_accuracy"] == pytest.approx(round(float(np.mean(accs)), 6))
        assert exp["std_accuracy"] == pytest.approx(round(float(np.std(accs, ddof=0)), 6))

    # Ranked by mean_macro_f1 desc, then mean_accuracy desc
    exps = report["experiments"]
    assert (exps[0]["mean_macro_f1"], exps[0]["mean_accuracy"]) >= (
        exps[1]["mean_macro_f1"],
        exps[1]["mean_accuracy"],
    )


def test_cv_reproducibility_with_fixed_seed_and_convergence_recording(mapping_cfg):
    texts, labels = _synthetic_26_field_dataset(mapping_cfg, per_field=5)
    # Intentionally tiny max_iter=1 to test ConvergenceWarning capture per fold
    specs = [
        {
            "name": "logreg_c_1",
            "algorithm": "LogisticRegression",
            "is_control": True,
            "params": {"C": 1.0, "class_weight": "balanced", "solver": "lbfgs", "max_iter": 1, "random_state": 42},
        }
    ]
    r1 = run_cv_experiments(
        texts, labels, mapping_cfg, experiments=specs,
        tfidf_config={"max_features": 2000, "min_df": 1}, n_splits=5, random_seed=42,
    )
    r2 = run_cv_experiments(
        texts, labels, mapping_cfg, experiments=specs,
        tfidf_config={"max_features": 2000, "min_df": 1}, n_splits=5, random_seed=42,
    )

    assert r1["experiments"][0]["mean_macro_f1"] == r2["experiments"][0]["mean_macro_f1"]
    assert r1["experiments"][0]["mean_accuracy"] == r2["experiments"][0]["mean_accuracy"]
    assert r1["experiments"][0]["all_folds_converged"] is False
    assert len(r1["experiments"][0]["convergence_warnings"]) > 0


def test_experiment_cli_outputs_json_csv_and_ignores_corrupted_test_split(tmp_path, mapping_cfg):
    texts, labels = _synthetic_26_field_dataset(mapping_cfg, per_field=5)
    train_file = tmp_path / "train_split.jsonl"
    train_file.write_text(
        "\n".join(json.dumps({"abstract": t, "category": l}) for t, l in zip(texts, labels)) + "\n",
        encoding="utf-8",
    )
    # Place corrupted test_split.jsonl alongside — CLI must NEVER open it
    (tmp_path / "test_split.jsonl").write_text("{CORRUPTED_NOT_JSON\n", encoding="utf-8")

    out_dir = tmp_path / "experiments_out"
    rc = exp_cli.main(
        [
            "--train",
            str(train_file),
            "--output-dir",
            str(out_dir),
            "--n-splits",
            "5",
            "--seed",
            "42",
            "--logreg-c-values",
            "0.5,1.0",
            "--svc-c",
            "1.0",
            "--max-features",
            "3000",
            "--min-df",
            "1",
        ]
    )
    assert rc == 0

    json_path = out_dir / EXPERIMENT_REPORT_FILENAME
    csv_path = out_dir / EXPERIMENT_COMPARISON_CSV_FILENAME
    assert json_path.is_file()
    assert csv_path.is_file()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["test_split_used"] is False
    assert report["control_experiment"] == "logreg_c_1"
    assert len(report["experiments"]) == 3

    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert {"rank", "experiment_name", "algorithm", "is_control", "mean_macro_f1", "std_macro_f1", "mean_accuracy", "std_accuracy", "weak_supervision_warning"}.issubset(rows[0].keys())
    assert sum(1 for r in rows if r["is_control"] == "True") == 1

    # Default output directory points exclusively to openalex_classification/experiments
    assert exp_cli.DEFAULT_EXPERIMENTS_DIR.endswith(os.path.join("openalex_classification", "experiments"))
    # Confirm save_experiment_outputs itself rejects protected dirs
    with pytest.raises(AppError):
        save_experiment_outputs(str(tmp_path / "models"), report)
