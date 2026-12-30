"""CLI: Independent 5-Fold Stratified CV Experimentation for OpenAlex 26-Field Classification.

Usage (Windows PowerShell from backend/):
  python ml/run_openalex_experiments.py

Strict guarantees:
  - Reads ONLY data/openalex_classification/processed/train_split.jsonl.
  - NEVER opens, reads, or tunes against test_split.jsonl.
  - Fits a fresh TF-IDF vectorizer independently inside EVERY training fold.
  - Compares Logistic Regression C=[0.1, 0.5, 1.0 (control), 2.0, 5.0] and LinearSVC
    across identical stratified 5-fold splits (random_state=42).
  - Saves outputs strictly under data/openalex_classification/experiments/ (never models/ or evaluation/).
"""

import argparse
import json
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.services.openalex_dataset_service import load_openalex_field_mapping  # noqa: E402
from app.services.openalex_experiment_service import (  # noqa: E402
    DEFAULT_LOGREG_C_VALUES,
    DEFAULT_N_SPLITS,
    DEFAULT_SVC_C,
    DEFAULT_SVC_MAX_ITER,
    assert_safe_experiments_dir,
    build_default_experiments,
    run_cv_experiments,
    save_experiment_outputs,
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
DEFAULT_EXPERIMENTS_DIR = os.path.join(
    BASE_DIR, "data", "openalex_classification", "experiments"
)


def _parse_c_values(raw):
    try:
        vals = [float(part.strip()) for part in str(raw).split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"Invalid --logreg-c-values '{raw}': {exc}") from exc
    if not vals or any(v <= 0 for v in vals):
        raise ValueError("--logreg-c-values must contain positive numbers.")
    return tuple(vals)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Run stratified 5-fold CV experiments on OpenAlex training data ONLY."
    )
    parser.add_argument("--train", default=DEFAULT_TRAIN_PATH, help="Path to train_split.jsonl.")
    parser.add_argument("--mapping", default=DEFAULT_MAPPING_PATH, help="Path to field_mapping.json.")
    parser.add_argument("--output-dir", default=DEFAULT_EXPERIMENTS_DIR, help="Output directory for experiment reports.")
    parser.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS, help="Stratified CV folds (default 5).")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="Random seed (default 42).")
    parser.add_argument(
        "--logreg-c-values",
        default=",".join(str(c) for c in DEFAULT_LOGREG_C_VALUES),
        help="Comma-separated LogisticRegression C values (default: 0.1,0.5,1.0,2.0,5.0).",
    )
    parser.add_argument("--svc-c", type=float, default=DEFAULT_SVC_C, help="LinearSVC C value (default 1.0).")
    parser.add_argument(
        "--max-features",
        type=int,
        default=DEFAULT_OPENALEX_TFIDF_CONFIG["max_features"],
        help="TF-IDF max_features per fold (default 30000).",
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
        help="TF-IDF min_df per fold (default 2).",
    )
    parser.add_argument(
        "--max-df",
        type=float,
        default=DEFAULT_OPENALEX_TFIDF_CONFIG["max_df"],
        help="TF-IDF max_df per fold (default 0.9).",
    )
    parser.add_argument(
        "--svc-max-iter",
        type=int,
        default=DEFAULT_SVC_MAX_ITER,
        help="LinearSVC max_iter (default 2000).",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        assert_not_test_split_path(args.train)
        safe_output_dir = assert_safe_experiments_dir(args.output_dir)
        c_values = _parse_c_values(args.logreg_c_values)

        mapping_config = load_openalex_field_mapping(args.mapping)
        expected_labels = get_ordered_openalex_labels(mapping_config)

        texts, labels, val_summary = load_openalex_training_split(
            args.train,
            expected_labels=expected_labels,
            require_all_expected=True,
            min_samples_per_class=args.n_splits,
        )

        tfidf_cfg = {
            "max_features": args.max_features,
            "ngram_range": [1, args.ngram_max],
            "min_df": args.min_df,
            "max_df": args.max_df,
        }
        experiments = build_default_experiments(
            logreg_c_values=c_values,
            svc_c=args.svc_c,
            svc_max_iter=args.svc_max_iter,
            random_seed=args.seed,
        )

        print(
            f"Loaded {val_summary['valid_training_records']} training records across "
            f"{val_summary['class_count']} OpenAlex fields."
        )
        print(
            f"Running {len(experiments)} experiments with {args.n_splits}-fold StratifiedKFold "
            f"(seed={args.seed}, fresh TF-IDF per fold, test_split NEVER accessed)..."
        )

        report = run_cv_experiments(
            texts=texts,
            labels=labels,
            mapping_config=mapping_config,
            experiments=experiments,
            tfidf_config=tfidf_cfg,
            n_splits=args.n_splits,
            random_seed=args.seed,
            require_all_classes=True,
        )

        saved_paths = save_experiment_outputs(safe_output_dir, report)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\n=== OPENALEX 5-FOLD CV EXPERIMENT COMPARISON ===")
    print(
        json.dumps(
            {
                "best_experiment": report["best_experiment"],
                "control_experiment": report["control_experiment"],
                "test_split_used": report["test_split_used"],
                "tfidf_fit_per_fold": report["tfidf_fit_per_fold"],
                "ranking": [
                    {
                        "rank": e["rank"],
                        "name": e["experiment_name"],
                        "is_control": e["is_control"],
                        "mean_macro_f1": e["mean_macro_f1"],
                        "std_macro_f1": e["std_macro_f1"],
                        "mean_accuracy": e["mean_accuracy"],
                        "std_accuracy": e["std_accuracy"],
                        "all_folds_converged": e["all_folds_converged"],
                    }
                    for e in report["experiments"]
                ],
                "saved_files": [os.path.basename(p) for p in saved_paths.values()],
            },
            indent=2,
        )
    )
    print(f"\nOutputs saved to: {safe_output_dir}")
    print(f"Note: {report['weak_supervision_warning']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
