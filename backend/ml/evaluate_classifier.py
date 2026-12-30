"""Phase 10 CLI: Evaluate trained TF-IDF + Logistic Regression on held-out test_split.jsonl.

Usage (Windows PowerShell from backend/):
  python ml/evaluate_classifier.py

Strict rules:
  - Loads already-fitted vectorizer & trained model (NEVER refits or retrains).
  - Loads ONLY backend/data/classification/processed/test_split.jsonl.
  - Saves evaluation_report.json, misclassified_samples.json, and confusion_matrix.png
    under backend/data/classification/evaluation/.
"""

import argparse
import json
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.services.classification_evaluation_service import (  # noqa: E402
    evaluate_classifier,
    load_test_split,
    save_evaluation_artifacts,
)
from app.services.classification_training_service import load_model_artifacts  # noqa: E402
from app.services.dataset_service import load_category_mapping  # noqa: E402

DEFAULT_TEST_PATH = os.path.join(
    BASE_DIR, "data", "classification", "processed", "test_split.jsonl"
)
DEFAULT_MAPPING_PATH = os.path.join(
    BASE_DIR, "data", "classification", "category_mapping.json"
)
DEFAULT_MODELS_DIR = os.path.join(BASE_DIR, "data", "classification", "models")
DEFAULT_EVAL_DIR = os.path.join(BASE_DIR, "data", "classification", "evaluation")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate saved TF-IDF + Logistic Regression on held-out test_split.jsonl."
    )
    parser.add_argument("--test", default=DEFAULT_TEST_PATH, help="Path to test_split.jsonl.")
    parser.add_argument("--mapping", default=DEFAULT_MAPPING_PATH, help="Path to category_mapping.json.")
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help="Directory containing saved model artifacts.")
    parser.add_argument("--output-dir", default=DEFAULT_EVAL_DIR, help="Output directory for evaluation artifacts.")
    args = parser.parse_args()

    # Guardrail: refuse accidental train split evaluation
    if "train_split" in os.path.basename(args.test).lower():
        print("ERROR: Refusing to evaluate on train_split file! Use test_split.jsonl only.", file=sys.stderr)
        sys.exit(2)

    mapping_cfg = load_category_mapping(args.mapping)
    label_order = sorted(mapping_cfg["categories"].keys())

    vectorizer, classifier, model_metadata = load_model_artifacts(args.models_dir)
    records, val_summary = load_test_split(args.test, allowed_categories=set(label_order))

    print(
        f"Loaded saved model '{model_metadata.get('model_name')}' "
        f"(v{model_metadata.get('artifact_version')})."
    )
    print(
        f"Loaded {val_summary['valid_test_records']} valid held-out test records "
        f"(skipped: {val_summary['skipped_total']})."
    )
    print("Transforming test abstracts (no refitting) and computing metrics...")

    report, misclassified, cm = evaluate_classifier(
        records=records,
        vectorizer=vectorizer,
        classifier=classifier,
        model_metadata=model_metadata,
        label_order=label_order,
        validation_summary=val_summary,
    )

    save_evaluation_artifacts(
        output_dir=args.output_dir,
        report=report,
        misclassified=misclassified,
        cm=cm,
        labels=report["category_labels"],
    )

    print("\n=== HELD-OUT TEST EVALUATION SUMMARY ===")
    print(
        json.dumps(
            {
                "test_records": report["test_records"],
                "metrics": report["metrics"],
                "vectorizer_refitted": report["vectorizer_refitted"],
                "test_split_used_in_training": report["test_split_used_in_training"],
                "evaluation_completed": report["evaluation_completed"],
            },
            indent=2,
        )
    )
    print(f"\nSaved evaluation_report.json, misclassified_samples.json, and confusion_matrix.png to: {args.output_dir}")


if __name__ == "__main__":
    main()
