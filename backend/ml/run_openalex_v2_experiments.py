"""Phase C CLI: Run OpenAlex Version 2 training, validation selection, test eval, and fair v1 comparison.

Strictly separate from Version 1 (`openalex_classification/`) and does NOT integrate
into the live application.

Usage (Windows PowerShell from backend/):
  python ml/run_openalex_v2_experiments.py
"""

import json
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.services.openalex_dataset_service import load_openalex_field_mapping  # noqa: E402
from app.services.openalex_training_service import get_ordered_openalex_labels  # noqa: E402
from app.services.openalex_v2_experiment_service import (  # noqa: E402
    compute_file_sha256,
    evaluate_frozen_v2_on_test,
    load_v2_split_records,
    run_common_non_overlap_comparison,
    run_v2_validation_experiments,
    verify_three_way_zero_overlap,
)

MAPPING_PATH = os.path.join(BASE_DIR, "data", "openalex_classification", "field_mapping.json")
V1_SELECTED_DIR = os.path.join(BASE_DIR, "data", "openalex_classification", "experiments", "selected_model")
V1_CLEANED_PATH = os.path.join(BASE_DIR, "data", "openalex_classification", "processed", "cleaned_dataset.jsonl")

V2_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "openalex_classification_v2", "processed")
V2_TRAIN_PATH = os.path.join(V2_PROCESSED_DIR, "train_split.jsonl")
V2_VAL_PATH = os.path.join(V2_PROCESSED_DIR, "val_split.jsonl")
V2_TEST_PATH = os.path.join(V2_PROCESSED_DIR, "test_split.jsonl")
V2_CLEANED_PATH = os.path.join(V2_PROCESSED_DIR, "cleaned_dataset.jsonl")
V2_EXPERIMENTS_DIR = os.path.join(BASE_DIR, "data", "openalex_classification_v2", "experiments")


def main():
    print("=== PHASE C: OPENALEX VERSION 2 EXPERIMENTAL PIPELINE ===", flush=True)
    mapping_config = load_openalex_field_mapping(MAPPING_PATH)
    ordered_labels = get_ordered_openalex_labels(mapping_config)

    # 1. Load & verify splits (zero overlap before any training)
    print("[1/4] Verifying v2 dataset splits and zero leakage...", flush=True)
    train_records = load_v2_split_records(V2_TRAIN_PATH, allowed_labels=ordered_labels, require_all_labels=True)
    val_records = load_v2_split_records(V2_VAL_PATH, allowed_labels=ordered_labels, require_all_labels=True)
    test_records = load_v2_split_records(V2_TEST_PATH, allowed_labels=ordered_labels, require_all_labels=True)
    leakage = verify_three_way_zero_overlap(train_records, val_records, test_records)
    print(
        f"    -> train={len(train_records)}, val={len(val_records)}, test={len(test_records)} | "
        f"zero_leakage={leakage['zero_leakage_verified']}",
        flush=True,
    )

    dataset_hashes = {
        "cleaned_dataset.jsonl": compute_file_sha256(V2_CLEANED_PATH),
        "train_split.jsonl": compute_file_sha256(V2_TRAIN_PATH),
        "val_split.jsonl": compute_file_sha256(V2_VAL_PATH),
        "test_split.jsonl": compute_file_sha256(V2_TEST_PATH),
        "field_mapping.json": compute_file_sha256(MAPPING_PATH),
    }

    # 2. Stage 1: Train strictly on train_split & select winner strictly on val_split
    #    (test_records is intentionally NOT passed to this function)
    print("[2/4] Running training & validation-only model selection (5 candidates)...", flush=True)
    selection_report, _model_meta, selected_dir = run_v2_validation_experiments(
        train_records=train_records,
        val_records=val_records,
        mapping_config=mapping_config,
        output_dir=V2_EXPERIMENTS_DIR,
        dataset_hashes=dataset_hashes,
    )
    winner = selection_report["winner"]
    print(
        f"    -> FROZEN WINNER: {winner['name']} | "
        f"val_f1_macro={winner['val_metrics']['f1_macro']:.6f} | "
        f"val_accuracy={winner['val_metrics']['accuracy']:.6f}",
        flush=True,
    )

    # 3. Stage 2: One-time held-out test evaluation on the frozen winner
    print("[3/4] Evaluating frozen winner ONCE on held-out test_split.jsonl...", flush=True)
    test_summary, _cls_report, error_analysis, eval_dir = evaluate_frozen_v2_on_test(
        selected_dir=selected_dir,
        test_records=test_records,
        mapping_config=mapping_config,
        output_dir=V2_EXPERIMENTS_DIR,
    )
    print(
        f"    -> TEST: accuracy={test_summary['metrics']['accuracy']:.6f} | "
        f"f1_macro={test_summary['metrics']['f1_macro']:.6f} | "
        f"f1_weighted={test_summary['metrics']['f1_weighted']:.6f} | "
        f"correct={test_summary['test_records']['correct']}/{test_summary['test_records']['total']}",
        flush=True,
    )

    # 4. Stage 3: Fair non-overlap comparison (frozen v1 vs frozen v2)
    print("[4/4] Running fair non-overlap comparison (frozen v1 vs frozen v2)...", flush=True)
    comparison = run_common_non_overlap_comparison(
        v1_selected_dir=V1_SELECTED_DIR,
        v1_cleaned_path=V1_CLEANED_PATH,
        v2_selected_dir=selected_dir,
        v2_test_records=test_records,
        mapping_config=mapping_config,
        output_dir=V2_EXPERIMENTS_DIR,
    )
    print(
        json.dumps(
            {
                "common_subset_size": comparison["filter_stats"]["eligible_non_overlapping"],
                "excluded_overlap": comparison["filter_stats"]["total_excluded_unique"],
                "v1_common_accuracy": comparison["v1_model"]["metrics_on_common_subset"]["accuracy"],
                "v1_common_f1_macro": comparison["v1_model"]["metrics_on_common_subset"]["f1_macro"],
                "v2_common_accuracy": comparison["v2_model"]["metrics_on_common_subset"]["accuracy"],
                "v2_common_f1_macro": comparison["v2_model"]["metrics_on_common_subset"]["f1_macro"],
                "delta_f1_macro": comparison["deltas_v2_minus_v1"]["f1_macro"],
                "saved_eval_dir": eval_dir,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
