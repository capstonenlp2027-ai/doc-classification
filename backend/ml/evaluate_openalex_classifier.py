"""CLI: Evaluate the saved OpenAlex 26-field classifier strictly on test_split.jsonl.

Usage (Windows PowerShell from backend/):
  python ml/evaluate_openalex_classifier.py

Strict guarantees:
  - Loads already-fitted vectorizer and classifier (NEVER refits or retrains).
  - Evaluates ONLY against data/openalex_classification/processed/test_split.jsonl.
  - Refuses training split paths.
  - Saves classification_report.json, confusion_matrix.json, confusion_matrix.png,
    and evaluation_summary.json exclusively under data/openalex_classification/evaluation/.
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
from app.services.openalex_training_service import (  # noqa: E402
    get_ordered_openalex_labels,
    load_openalex_model_artifacts,
)

DEFAULT_TEST_PATH = os.path.join(
    BASE_DIR, "data", "openalex_classification", "processed", "test_split.jsonl"
)
DEFAULT_MAPPING_PATH = os.path.join(
    BASE_DIR, "data", "openalex_classification", "field_mapping.json"
)
DEFAULT_MODELS_DIR = os.path.join(
    BASE_DIR, "data", "openalex_classification", "models"
)
DEFAULT_EVAL_DIR = os.path.join(
    BASE_DIR, "data", "openalex_classification", "evaluation"
)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate saved OpenAlex 26-field classifier on held-out test_split.jsonl."
    )
    parser.add_argument("--test", default=DEFAULT_TEST_PATH, help="Path to test_split.jsonl.")
    parser.add_argument("--mapping", default=DEFAULT_MAPPING_PATH, help="Path to field_mapping.json.")
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help="Directory with saved OpenAlex model artifacts.")
    parser.add_argument("--output-dir", default=DEFAULT_EVAL_DIR, help="Output directory for OpenAlex evaluation artifacts.")
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        assert_not_train_split_path(args.test)

        mapping_config = load_openalex_field_mapping(args.mapping)
        expected_labels = get_ordered_openalex_labels(mapping_config)

        vectorizer, classifier, model_metadata = load_openalex_model_artifacts(args.models_dir)
        records, val_summary = load_openalex_test_split(
            args.test,
            allowed_labels=expected_labels,
        )

        print(
            f"Loaded saved model '{model_metadata.get('model_name')}' "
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

        paths = save_openalex_evaluation_artifacts(
            output_dir=args.output_dir,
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

    print("\n=== OPENALEX HELD-OUT TEST EVALUATION SUMMARY ===")
    print(
        json.dumps(
            {
                "test_records": evaluation_summary["test_records"],
                "metrics": evaluation_summary["metrics"],
                "field_count_evaluated": evaluation_summary["field_count_evaluated"],
                "missing_fields_in_test": evaluation_summary["missing_fields_in_test"],
                "vectorizer_refitted": evaluation_summary["vectorizer_refitted"],
                "weak_supervision_warning": evaluation_summary["weak_supervision_warning"],
                "saved_files": [os.path.basename(p) for p in paths.values()],
            },
            indent=2,
        )
    )
    print(f"\nSaved evaluation artifacts to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
