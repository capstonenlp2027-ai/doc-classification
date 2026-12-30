
"""CLI: Final training of the selected OpenAlex LinearSVC candidate model.

Usage (Windows PowerShell from backend/):
  python ml/train_selected_openalex_model.py

Strict guarantees:
  - Trains on data/openalex_classification/processed/train_split.jsonl ONLY.
  - NEVER opens or accesses test_split.jsonl.
  - Reuses the exact OpenAlex TF-IDF configuration from cross-validation.
  - Saves artifacts exclusively under data/openalex_classification/experiments/selected_model/.
  - Refuses protected baseline directories (`models/` or `evaluation/`).
"""

import argparse
import json
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.services.openalex_dataset_service import load_openalex_field_mapping  # noqa: E402
from app.services.openalex_experiment_service import assert_safe_experiments_dir  # noqa: E402
from app.services.openalex_selected_model_service import (  # noqa: E402
    DEFAULT_SELECTED_SVC_CONFIG,
    save_selected_model_artifacts,
    train_selected_linear_svc,
)
from app.services.openalex_training_service import (  # noqa: E402
    DEFAULT_OPENALEX_TFIDF_CONFIG,
    DEFAULT_RANDOM_SEED,
    assert_not_test_split_path,
    get_ordered_openalex_labels,
    load_openalex_training_split,
)

DEFAULT_TRAIN_PATH = os.path.join(
    BASE_DIR, "data", "openalex_classification", "processed", "train_split.jsonl"
)
DEFAULT_MAPPING_PATH = os.path.join(
    BASE_DIR, "data", "openalex_classification", "field_mapping.json"
)
DEFAULT_OUTPUT_DIR = os.path.join(
    BASE_DIR, "data", "openalex_classification", "experiments", "selected_model"
)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Train final selected LinearSVC model strictly on OpenAlex train_split.jsonl."
    )
    parser.add_argument("--train", default=DEFAULT_TRAIN_PATH, help="Path to train_split.jsonl.")
    parser.add_argument("--mapping", default=DEFAULT_MAPPING_PATH, help="Path to field_mapping.json.")
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory (must not be inside models/ or evaluation/).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="Random seed (default 42).")
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        assert_not_test_split_path(args.train)
        safe_output_dir = assert_safe_experiments_dir(args.output_dir)

        mapping_config = load_openalex_field_mapping(args.mapping)
        expected_labels = get_ordered_openalex_labels(mapping_config)

        texts, labels, val_summary = load_openalex_training_split(
            args.train,
            expected_labels=expected_labels,
            require_all_expected=True,
        )

        print(
            f"Loaded {val_summary['valid_training_records']} valid training abstracts "
            f"across {val_summary['class_count']} OpenAlex fields."
        )
        print(
            "Fitting CV-matched TF-IDF strictly on training split and training "
            f"LinearSVC (C={DEFAULT_SELECTED_SVC_CONFIG['C']}, "
            f"class_weight={DEFAULT_SELECTED_SVC_CONFIG['class_weight']}, "
            f"max_iter={DEFAULT_SELECTED_SVC_CONFIG['max_iter']}, "
            f"random_state={args.seed})..."
        )

        vectorizer, classifier, metadata = train_selected_linear_svc(
            texts=texts,
            labels=labels,
            mapping_config=mapping_config,
            tfidf_config=dict(DEFAULT_OPENALEX_TFIDF_CONFIG),
            svc_config=dict(DEFAULT_SELECTED_SVC_CONFIG),
            random_seed=args.seed,
            require_all_classes=True,
        )

        save_selected_model_artifacts(safe_output_dir, vectorizer, classifier, metadata)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\n=== SELECTED LINEARSVC FINAL TRAINING SUMMARY ===")
    print(
        json.dumps(
            {
                "model_name": metadata["model_name"],
                "selected_from_experiment": metadata["selected_from_experiment"],
                "training_sample_count": metadata["training_sample_count"],
                "vocabulary_size": metadata["vocabulary_size"],
                "feature_matrix_shape": metadata["feature_matrix_shape"],
                "category_count": metadata["category_count"],
                "classifier_config": metadata["classifier_config"],
                "convergence": metadata["convergence"],
                "test_split_used": metadata["test_split_used"],
                "weak_supervision_warning": metadata["weak_supervision_warning"],
                "saved_files": list(metadata["artifacts"].values()),
            },
            indent=2,
        )
    )
    print(f"\nSelected model artifacts saved to: {safe_output_dir}")
    if not metadata["convergence"]["converged"]:
        print("WARNING: LinearSVC reported convergence warnings!", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
