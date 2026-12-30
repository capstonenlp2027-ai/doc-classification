"""Phase 9 CLI: Train baseline TF-IDF + Logistic Regression classifier.

Usage (Windows PowerShell from backend/):
  python ml/train_classifier.py

Strict rules:
  - Uses ONLY backend/data/classification/processed/train_split.jsonl.
  - NEVER touches test_split.jsonl, NEVER downloads datasets, NEVER regenerates splits.
  - Fits TfidfVectorizer strictly on training abstracts.
  - Saves artifacts to backend/data/classification/models/.
"""

import argparse
import json
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.services.classification_training_service import (  # noqa: E402
    DEFAULT_RANDOM_SEED,
    load_training_split,
    save_model_artifacts,
    train_tfidf_logreg,
)
from app.services.dataset_service import load_category_mapping  # noqa: E402

DEFAULT_TRAIN_PATH = os.path.join(
    BASE_DIR, "data", "classification", "processed", "train_split.jsonl"
)
DEFAULT_MAPPING_PATH = os.path.join(
    BASE_DIR, "data", "classification", "category_mapping.json"
)
DEFAULT_MODELS_DIR = os.path.join(BASE_DIR, "data", "classification", "models")


def main():
    parser = argparse.ArgumentParser(
        description="Train TF-IDF + Logistic Regression strictly on train_split.jsonl."
    )
    parser.add_argument("--train", default=DEFAULT_TRAIN_PATH, help="Path to train_split.jsonl.")
    parser.add_argument("--mapping", default=DEFAULT_MAPPING_PATH, help="Path to category_mapping.json.")
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help="Output folder for model artifacts.")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="Random seed (default 42).")
    args = parser.parse_args()

    # Guardrail: refuse accidental test split input
    if "test_split" in os.path.basename(args.train).lower():
        print("ERROR: Refusing to train on test_split file! Use train_split.jsonl only.", file=sys.stderr)
        sys.exit(2)

    mapping_cfg = load_category_mapping(args.mapping)
    allowed_labels = set(mapping_cfg["categories"].keys())

    texts, labels, found_display_map, summary = load_training_split(
        args.train,
        allowed_categories=allowed_labels,
    )

    # Prefer display names from category_mapping.json for canonical consistency
    merged_display_map = {**found_display_map, **mapping_cfg["label_to_display"]}

    print(f"Loaded {summary['valid_training_records']} valid training abstracts "
          f"(skipped invalid: {summary['skipped_invalid_records']}, "
          f"unknown labels: {summary['skipped_unknown_labels']}).")
    print("Training TF-IDF vectorizer + Logistic Regression (training split ONLY)...")

    vectorizer, classifier, metadata = train_tfidf_logreg(
        texts=texts,
        labels=labels,
        category_display_map=merged_display_map,
        random_seed=args.seed,
    )

    paths = save_model_artifacts(args.models_dir, vectorizer, classifier, metadata)

    print("\n=== TRAINING SUMMARY ===")
    print(json.dumps(
        {
            "model_name": metadata["model_name"],
            "training_sample_count": metadata["training_sample_count"],
            "vocabulary_size": metadata["vocabulary_size"],
            "feature_matrix_shape": metadata["feature_matrix_shape"],
            "category_count": metadata["category_count"],
            "classes": metadata["classes"],
            "convergence": metadata["convergence"],
            "test_split_used": metadata["test_split_used"],
            "saved_files": list(metadata["artifacts"].values()),
        },
        indent=2,
    ))
    print(f"\nArtifacts saved to: {os.path.dirname(paths['model_path'])}")

    if not metadata["convergence"]["converged"]:
        print("WARNING: LogisticRegression reported convergence warnings!", file=sys.stderr)


if __name__ == "__main__":
    main()
