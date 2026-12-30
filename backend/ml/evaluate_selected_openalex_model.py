"""CLI: Single-pass held-out test evaluation of the selected OpenAlex LinearSVC model.

Usage (Windows PowerShell from backend/):
  python ml/evaluate_selected_openalex_model.py

Strict guarantees:
  - Loads saved candidate artifacts from data/openalex_classification/experiments/selected_model/.
  - Evaluates ONLY against data/openalex_classification/processed/test_split.jsonl.
  - Uses vectorizer.transform() ONLY (never fit() or fit_transform()).
  - Saves evaluation_summary.json, classification_report.json, confusion_matrix.json,
    and confusion_matrix.png exclusively under
    data/openalex_classification/experiments/final_test_evaluation/.
  - Never overwrites the baseline Logistic Regression model or evaluation directory.
"""

import argparse
import json
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.services.openalex_dataset_service import load_openalex_field_mapping  # noqa: E402
from app.services.openalex_evaluation_service import (  # noqa: E402
    assert_not_train_split_path,
    evaluate_openalex_classifier,
    load_openalex_test_split,
    save_openalex_evaluation_artifacts,
)
from app.services.openalex_experiment_service import assert_safe_experiments_dir  # noqa: E402
from app.services.openalex_selected_model_service import load_selected_model_artifacts  # noqa: E402
from app.services.openalex_training_service import get_ordered_openalex_labels  # noqa: E402

DEFAULT_TEST_PATH = os.path.join(
    BASE_DIR, "data", "openalex_classification", "processed", "test_split.jsonl"
)
DEFAULT_MAPPING_PATH = os.path.join(
    BASE_DIR, "data", "openalex_classification", "field_mapping.json"
)
DEFAULT_MODELS_DIR = os.path.join(
    BASE_DIR, "data", "openalex_classification", "experiments", "selected_model"
)
DEFAULT_OUTPUT_DIR = os.path.join(
    BASE_DIR, "data", "openalex_classification", "experiments", "final_test_evaluation"
)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate saved selected LinearSVC model on held-out OpenAlex test_split.jsonl."
    )
    parser.add_argument("--test", default=DEFAULT_TEST_PATH, help="Path to test_split.jsonl.")
    parser.add_argument("--mapping", default=DEFAULT_MAPPING_PATH, help="Path to field_mapping.json.")
    parser.add_argument(
        "--models-dir",
        default=DEFAULT_MODELS_DIR,
        help="Directory holding selected LinearSVC artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory (must not be inside models/ or evaluation/).",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        assert_not_train_split_path(args.test)
        safe_output_dir = assert_safe_experiments_dir(args.output_dir)

        mapping_config = load_openalex_field_mapping(args.mapping)
        expected_labels = get_ordered_openalex_labels(mapping_config)

        vectorizer, classifier, model_metadata = load_selected_model_artifacts(args.models_dir)
        records, val_summary = load_openalex_test_split(
            args.test,
            allowed_labels=expected_labels,
        )

        print(
            f"Loaded candidate model '{model_metadata.get('model_name')}' "
            f"(v{model_metadata.get('artifact_version')})."
        )
        print(f"Loaded {val_summary['valid_test_records']} held-out OpenAlex test records.")
        print("Transforming test abstracts (no refitting) and computing 26-field metrics...")

        (
            evaluation_summary,
            classification_report_doc,
            confusion_matrix_doc,
            cm_array,
            ordered_labels,
            display_labels,
        ) = evaluate_openalex_classifier(
            records=records,
            vectorizer=vectorizer,
            classifier=classifier,
            model_metadata=model_metadata,
            mapping_config=mapping_config,
            validation_summary=val_summary,
        )

        # Record explicit provenance confirming single held-out evaluation pass
        evaluation_summary["selected_from_experiment"] = model_metadata.get(
            "selected_from_experiment", "linear_svc_c_1"
        )
        evaluation_summary["single_held_out_evaluation"] = True
        classification_report_doc["test_split_used_in_training"] = bool(
            evaluation_summary["test_split_used_in_training"]
        )
        classification_report_doc["vectorizer_refitted"] = False
        confusion_matrix_doc["test_split_used_in_training"] = bool(
            evaluation_summary["test_split_used_in_training"]
        )
        confusion_matrix_doc["vectorizer_refitted"] = False

        paths = save_openalex_evaluation_artifacts(
            output_dir=safe_output_dir,
            evaluation_summary=evaluation_summary,
            classification_report_doc=classification_report_doc,
            confusion_matrix_doc=confusion_matrix_doc,
            cm_array=cm_array,
            labels=ordered_labels,
            display_names=display_labels,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\n=== SELECTED LINEARSVC FINAL HELD-OUT TEST EVALUATION ===")
    print(
        json.dumps(
            {
                "model_name": evaluation_summary["model_name"],
                "test_records": evaluation_summary["test_records"],
                "metrics": evaluation_summary["metrics"],
                "field_count_evaluated": evaluation_summary["field_count_evaluated"],
                "missing_fields_in_test": evaluation_summary["missing_fields_in_test"],
                "test_split_used_in_training": evaluation_summary["test_split_used_in_training"],
                "vectorizer_refitted": evaluation_summary["vectorizer_refitted"],
                "weak_supervision_warning": evaluation_summary["weak_supervision_warning"],
                "saved_files": [os.path.basename(p) for p in paths.values()],
            },
            indent=2,
        )
    )
    print(f"\nFinal test evaluation artifacts saved to: {safe_output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
