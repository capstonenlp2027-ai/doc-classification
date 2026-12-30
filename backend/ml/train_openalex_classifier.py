"""CLI: Train the separate OpenAlex 26-field TF-IDF + Logistic Regression classifier.

Usage (Windows PowerShell from backend/):
  python ml/train_openalex_classifier.py

Strict guarantees:
  - Reads ONLY data/openalex_classification/processed/train_split.jsonl.
  - Refuses any test/evaluation split path.
  - Never touches the existing 9-category arXiv classifier or artifacts.
  - Saves artifacts exclusively under data/openalex_classification/models/.
"""

import argparse
import json
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.services.openalex_dataset_service import load_openalex_field_mapping  # noqa: E402
from app.services.openalex_training_service import (  # noqa: E402
    DEFAULT_OPENALEX_LOGREG_CONFIG,
    DEFAULT_OPENALEX_TFIDF_CONFIG,
    DEFAULT_RANDOM_SEED,
    assert_not_test_split_path,
    get_ordered_openalex_labels,
    load_openalex_training_split,
    save_openalex_model_artifacts,
    train_openalex_tfidf_logreg,
)

DEFAULT_TRAIN_PATH = os.path.join(
    BASE_DIR, "data", "openalex_classification", "processed", "train_split.jsonl"
)
DEFAULT_MAPPING_PATH = os.path.join(
    BASE_DIR, "data", "openalex_classification", "field_mapping.json"
)
DEFAULT_MODELS_DIR = os.path.join(
    BASE_DIR, "data", "openalex_classification", "models"
)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Train OpenAlex 26-field TF-IDF + Logistic Regression baseline."
    )
    parser.add_argument("--train", default=DEFAULT_TRAIN_PATH, help="Path to train_split.jsonl.")
    parser.add_argument("--mapping", default=DEFAULT_MAPPING_PATH, help="Path to field_mapping.json.")
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help="Output directory for OpenAlex model artifacts.")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="Random seed (default 42).")
    parser.add_argument(
        "--max-features",
        type=int,
        default=DEFAULT_OPENALEX_TFIDF_CONFIG["max_features"],
        help="TF-IDF max_features (default 30000).",
    )
    parser.add_argument(
        "--ngram-max",
        type=int,
        default=DEFAULT_OPENALEX_TFIDF_CONFIG["ngram_range"][1],
        help="Upper bound for TF-IDF ngram_range (default 2).",
    )
    parser.add_argument(
        "--min-df",
        type=int,
        default=DEFAULT_OPENALEX_TFIDF_CONFIG["min_df"],
        help="TF-IDF min_df (default 2).",
    )
    parser.add_argument(
        "--max-df",
        type=float,
        default=DEFAULT_OPENALEX_TFIDF_CONFIG["max_df"],
        help="TF-IDF max_df (default 0.9).",
    )
    parser.add_argument(
        "--logreg-c",
        type=float,
        default=DEFAULT_OPENALEX_LOGREG_CONFIG["C"],
        help="LogisticRegression inverse regularization strength C (default 1.0).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=DEFAULT_OPENALEX_LOGREG_CONFIG["max_iter"],
        help="LogisticRegression max_iter (default 1000).",
    )
    parser.add_argument(
        "--class-weight",
        choices=["balanced", "none"],
        default="balanced",
        help="LogisticRegression class_weight (default balanced).",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        assert_not_test_split_path(args.train)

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
        print("Fitting TF-IDF strictly on training split and training Logistic Regression...")

        tfidf_cfg = {
            "max_features": args.max_features,
            "ngram_range": [1, args.ngram_max],
            "min_df": args.min_df,
            "max_df": args.max_df,
        }
        logreg_cfg = {
            "C": args.logreg_c,
            "max_iter": args.max_iter,
            "class_weight": None if args.class_weight == "none" else "balanced",
        }

        vectorizer, classifier, metadata = train_openalex_tfidf_logreg(
            texts=texts,
            labels=labels,
            mapping_config=mapping_config,
            tfidf_config=tfidf_cfg,
            logreg_config=logreg_cfg,
            random_seed=args.seed,
            require_all_classes=True,
        )

        save_openalex_model_artifacts(args.models_dir, vectorizer, classifier, metadata)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\n=== OPENALEX TRAINING SUMMARY ===")
    print(
        json.dumps(
            {
                "model_name": metadata["model_name"],
                "training_sample_count": metadata["training_sample_count"],
                "vocabulary_size": metadata["vocabulary_size"],
                "feature_matrix_shape": metadata["feature_matrix_shape"],
                "category_count": metadata["category_count"],
                "random_seed": metadata["random_seed"],
                "test_split_used": metadata["test_split_used"],
                "convergence": metadata["convergence"],
                "weak_supervision_warning": metadata["weak_supervision_warning"],
                "saved_files": list(metadata["artifacts"].values()),
            },
            indent=2,
        )
    )
    print(f"\nArtifacts saved to: {args.models_dir}")
    if not metadata["convergence"]["converged"]:
        print("WARNING: LogisticRegression reported convergence warnings!", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
