"""Focused synthetic unit tests for Phase C OpenAlex v2 experimental pipeline."""

import json
import os

import joblib
import pytest

from app.services.openalex_v2_experiment_service import (
    assert_safe_v2_experiments_dir,
    evaluate_frozen_v2_on_test,
    filter_non_overlapping_v2_test,
    run_common_non_overlap_comparison,
    run_v2_validation_experiments,
    verify_three_way_zero_overlap,
)
from app.utils.errors import AppError


def _synthetic_mapping():
    return {
        "metadata": {"dataset_source": "synthetic"},
        "domains": {
            "1": {"domain_id": "1", "display_name": "Physical Sciences"},
            "4": {"domain_id": "4", "display_name": "Health Sciences"},
        },
        "categories": {
            "oa_field_17": {"field_id": "17", "display_name": "Computer Science", "domain_id": "1", "domain_name": "Physical Sciences"},
            "oa_field_27": {"field_id": "27", "display_name": "Medicine", "domain_id": "4", "domain_name": "Health Sciences"},
        },
        "field_id_to_label": {"17": "oa_field_17", "27": "oa_field_27"},
        "label_to_display": {"oa_field_17": "Computer Science", "oa_field_27": "Medicine"},
        "label_to_meta": {
            "oa_field_17": {"field_id": "17", "display_name": "Computer Science", "domain_id": "1", "domain_name": "Physical Sciences"},
            "oa_field_27": {"field_id": "27", "display_name": "Medicine", "domain_id": "4", "domain_name": "Health Sciences"},
        },
    }


def _make_split(prefix, count_per_class):
    cs_words = "neural network compiler graph algorithm distributed database software architecture optimization"
    med_words = "clinical trial patient cohort cardiovascular oncology dosage therapy hospital diagnosis"
    recs = []
    for i in range(count_per_class):
        recs.append({
            "openalex_work_id": f"W{prefix}1{i:03d}",
            "doi": f"10.1000/{prefix}.cs.{i}",
            "abstract_hash": f"hash_{prefix}_cs_{i}",
            "title": f"CS {prefix} {i}",
            "abstract": f"{cs_words} experiment {prefix} index {i} performance benchmark",
            "category": "oa_field_17",
        })
        recs.append({
            "openalex_work_id": f"W{prefix}2{i:03d}",
            "doi": f"10.1000/{prefix}.med.{i}",
            "abstract_hash": f"hash_{prefix}_med_{i}",
            "title": f"Med {prefix} {i}",
            "abstract": f"{med_words} study {prefix} group {i} outcome efficacy",
            "category": "oa_field_27",
        })
    return recs


def test_protected_dir_guards():
    with pytest.raises(AppError) as exc1:
        assert_safe_v2_experiments_dir(r"C:\proj\backend\data\openalex_classification\experiments")
    assert exc1.value.code == "PROTECTED_V1_DIR"

    with pytest.raises(AppError) as exc2:
        assert_safe_v2_experiments_dir(r"C:\proj\backend\data\classification\models")
    assert exc2.value.code == "PROTECTED_ARXIV_DIR"


def test_three_way_overlap_check():
    tr = _make_split("TR", 4)
    va = _make_split("VA", 2)
    te = _make_split("TE", 2)
    rep = verify_three_way_zero_overlap(tr, va, te)
    assert rep["zero_leakage_verified"] is True

    bad_te = te + [dict(tr[0])]
    with pytest.raises(AppError) as exc:
        verify_three_way_zero_overlap(tr, va, bad_te)
    assert exc.value.code == "V2_SPLIT_LEAKAGE"


def test_validation_selection_test_eval_and_common_comparison(tmp_path):
    mapping = _synthetic_mapping()
    tr = _make_split("TR", 10)
    va = _make_split("VA", 5)
    te = _make_split("TE", 5)
    out_dir = str(tmp_path / "openalex_classification_v2" / "experiments")

    # Stage 1: train + val ONLY (no test passed)
    sel_report, meta, selected_dir = run_v2_validation_experiments(
        train_records=tr,
        val_records=va,
        mapping_config=mapping,
        output_dir=out_dir,
        tfidf_config={
            "max_features": 200,
            "ngram_range": [1, 2],
            "min_df": 1,
            "max_df": 0.95,
            "sublinear_tf": True,
            "lowercase": True,
            "strip_accents": "unicode",
            "stop_words": "english",
            "token_pattern": r"(?u)\b[A-Za-z0-9]{2,}\b",
        },
    )
    assert sel_report["test_split_accessed"] is False
    assert meta["test_split_used_in_training_or_selection"] is False
    assert len(sel_report["candidates_ranked"]) == 5
    assert sel_report["candidates_ranked"][0]["validation_rank"] == 1
    assert os.path.isfile(os.path.join(selected_dir, "tfidf_vectorizer.joblib"))
    assert os.path.isfile(os.path.join(selected_dir, "classifier.joblib"))
    assert os.path.isfile(os.path.join(out_dir, "validation_comparison.csv"))
    assert os.path.isfile(os.path.join(out_dir, "reproducibility.json"))

    # Stage 2: frozen test eval (vocab unchanged)
    summary, cls_rep, err, eval_dir = evaluate_frozen_v2_on_test(
        selected_dir=selected_dir,
        test_records=te,
        mapping_config=mapping,
        output_dir=out_dir,
    )
    assert summary["vectorizer_refitted"] is False
    assert summary["metrics"]["accuracy"] == 1.0
    assert "weak supervision" in summary["weak_supervision_warning"].lower()
    assert os.path.isfile(os.path.join(eval_dir, "confusion_matrix_v2.png"))
    assert os.path.isfile(os.path.join(eval_dir, "error_analysis.json"))

    # Stage 3: non-overlap filtering + common subset comparison
    v1_dir = tmp_path / "v1_selected"
    v1_dir.mkdir()
    joblib.dump(joblib.load(os.path.join(selected_dir, "tfidf_vectorizer.joblib")), v1_dir / "tfidf_vectorizer.joblib")
    joblib.dump(joblib.load(os.path.join(selected_dir, "classifier.joblib")), v1_dir / "linear_svc.joblib")
    (v1_dir / "model_metadata.json").write_text(json.dumps({"model_name": "v1_synth", "training_sample_count": 20}), encoding="utf-8")

    v1_cleaned = tmp_path / "v1_cleaned.jsonl"
    v1_cleaned.write_text(
        json.dumps({"openalex_work_id": te[0]["openalex_work_id"], "doi": "10.9/x", "abstract_hash": "z"}) + "\n"
        + json.dumps({"openalex_work_id": "WOTHER", "doi": te[1]["doi"], "abstract_hash": "z2"}) + "\n",
        encoding="utf-8",
    )

    eligible, stats = filter_non_overlapping_v2_test(te, str(v1_cleaned))
    assert stats["total_excluded_unique"] == 2
    assert len(eligible) == len(te) - 2

    comp = run_common_non_overlap_comparison(
        v1_selected_dir=str(v1_dir),
        v1_cleaned_path=str(v1_cleaned),
        v2_selected_dir=selected_dir,
        v2_test_records=te,
        mapping_config=mapping,
        output_dir=out_dir,
    )
    assert comp["filter_stats"]["eligible_non_overlapping"] == len(te) - 2
    assert comp["deltas_v2_minus_v1"]["f1_macro"] == 0.0
    assert os.path.isfile(os.path.join(out_dir, "common_non_overlap_comparison.json"))
