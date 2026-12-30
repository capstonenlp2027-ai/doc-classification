"""Phase B CLI: Prepare OpenAlex Version 2 Dataset (70/15/15 splits, report, charts).

Reads raw v2 JSONL files from `data/openalex_classification_v2/raw/`, checks
overlap against v1 read-only, verifies zero leakage across all 3 split pairs,
and writes outputs atomically to `data/openalex_classification_v2/processed/`
and `data/openalex_classification_v2/reports/`.

Does NOT modify v1 files, train models, or touch application routes/frontend.
"""

import argparse
import glob
import json
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.services.openalex_dataset_service import (  # noqa: E402
    DEFAULT_MIN_ABSTRACT_WORDS,
    DEFAULT_RANDOM_SEED,
    load_openalex_field_mapping,
)
from app.services.openalex_v2_dataset_service import (  # noqa: E402
    DEFAULT_V2_TEST_RATIO,
    DEFAULT_V2_TRAIN_RATIO,
    DEFAULT_V2_VAL_RATIO,
    DEFAULT_V2_YEAR_FROM,
    DEFAULT_V2_YEAR_TO,
    generate_v2_distribution_charts,
    prepare_openalex_v2_dataset,
)
from ml.prepare_openalex_dataset import (  # noqa: E402
    atomic_write_json,
    atomic_write_jsonl,
    discover_field_jsonl_files,
    load_raw_field_files,
)

DEFAULT_MAPPING_PATH = os.path.join(
    BASE_DIR, "data", "openalex_classification", "field_mapping.json"
)
DEFAULT_V1_CLEANED_PATH = os.path.join(
    BASE_DIR, "data", "openalex_classification", "processed", "cleaned_dataset.jsonl"
)
DEFAULT_V2_RAW_DIR = os.path.join(
    BASE_DIR, "data", "openalex_classification_v2", "raw"
)
DEFAULT_V2_PROCESSED_DIR = os.path.join(
    BASE_DIR, "data", "openalex_classification_v2", "processed"
)
DEFAULT_V2_REPORTS_DIR = os.path.join(
    BASE_DIR, "data", "openalex_classification_v2", "reports"
)


def load_checkpoints_summary(raw_dir):
    cp_dir = os.path.join(raw_dir, "checkpoints")
    if not os.path.isdir(cp_dir):
        return []
    items = []
    for path in sorted(glob.glob(os.path.join(cp_dir, "field_*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                items.append(data)
        except Exception:
            continue
    return items


def run_v2_preparation(
    raw_dir=DEFAULT_V2_RAW_DIR,
    processed_dir=DEFAULT_V2_PROCESSED_DIR,
    reports_dir=DEFAULT_V2_REPORTS_DIR,
    mapping_path=DEFAULT_MAPPING_PATH,
    v1_cleaned_path=DEFAULT_V1_CLEANED_PATH,
    target_per_field=1000,
    max_per_field=None,
    year_from=DEFAULT_V2_YEAR_FROM,
    year_to=DEFAULT_V2_YEAR_TO,
    min_abstract_words=DEFAULT_MIN_ABSTRACT_WORDS,
    train_ratio=DEFAULT_V2_TRAIN_RATIO,
    val_ratio=DEFAULT_V2_VAL_RATIO,
    test_ratio=DEFAULT_V2_TEST_RATIO,
    random_seed=DEFAULT_RANDOM_SEED,
):
    mapping_config = load_openalex_field_mapping(mapping_path)
    field_files = discover_field_jsonl_files(raw_dir)
    if not field_files:
        raise FileNotFoundError(
            f"No field_<ID>.jsonl files found in '{raw_dir}'. Run ml/fetch_openalex_v2.py first."
        )

    raw_records, invalid_json_lines = load_raw_field_files(field_files)
    checkpoints = load_checkpoints_summary(raw_dir)

    input_summary = {
        "field_files_loaded": len(field_files),
        "file_names": [os.path.basename(p) for p in field_files],
        "invalid_json_lines_detected": invalid_json_lines,
    }

    cleaned, train_split, val_split, test_split, report = prepare_openalex_v2_dataset(
        raw_records=raw_records,
        mapping_config=mapping_config,
        v1_cleaned_path=v1_cleaned_path,
        min_abstract_words=min_abstract_words,
        year_from=year_from,
        year_to=year_to,
        reject_retracted=True,
        max_per_field=max_per_field,
        target_per_field=target_per_field,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
        input_summary=input_summary,
        collection_checkpoints=checkpoints,
    )

    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    paths = {
        "cleaned": os.path.join(processed_dir, "cleaned_dataset.jsonl"),
        "train": os.path.join(processed_dir, "train_split.jsonl"),
        "val": os.path.join(processed_dir, "val_split.jsonl"),
        "test": os.path.join(processed_dir, "test_split.jsonl"),
        "report": os.path.join(reports_dir, "dataset_report_v2.json"),
        "field_chart": os.path.join(reports_dir, "field_distribution_v2.png"),
        "year_chart": os.path.join(reports_dir, "year_distribution_v2.png"),
    }

    atomic_write_jsonl(paths["cleaned"], cleaned)
    atomic_write_jsonl(paths["train"], train_split)
    atomic_write_jsonl(paths["val"], val_split)
    atomic_write_jsonl(paths["test"], test_split)
    atomic_write_json(paths["report"], report)
    generate_v2_distribution_charts(report, paths["field_chart"], paths["year_chart"])

    return report, paths


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Prepare OpenAlex Version 2 raw JSONLs into 70/15/15 splits, report, and charts."
    )
    parser.add_argument("--raw-dir", default=DEFAULT_V2_RAW_DIR)
    parser.add_argument("--processed-dir", default=DEFAULT_V2_PROCESSED_DIR)
    parser.add_argument("--reports-dir", default=DEFAULT_V2_REPORTS_DIR)
    parser.add_argument("--mapping", default=DEFAULT_MAPPING_PATH)
    parser.add_argument("--v1-cleaned", default=DEFAULT_V1_CLEANED_PATH)
    parser.add_argument("--target-per-field", type=int, default=1000)
    parser.add_argument("--max-per-field", type=int, default=None)
    parser.add_argument("--year-from", type=int, default=DEFAULT_V2_YEAR_FROM)
    parser.add_argument("--year-to", type=int, default=DEFAULT_V2_YEAR_TO)
    parser.add_argument("--min-abstract-words", type=int, default=DEFAULT_MIN_ABSTRACT_WORDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        report, paths = run_v2_preparation(
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            reports_dir=args.reports_dir,
            mapping_path=args.mapping,
            v1_cleaned_path=args.v1_cleaned,
            target_per_field=args.target_per_field,
            max_per_field=args.max_per_field,
            year_from=args.year_from,
            year_to=args.year_to,
            min_abstract_words=args.min_abstract_words,
            random_seed=args.seed,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\n=== OPENALEX V2 DATASET PREPARATION SUMMARY ===")
    print(
        json.dumps(
            {
                "counts": report["counts"],
                "leakage_check": report["leakage_check"],
                "v1_overlap_rate_pct": report["v1_overlap"]["overlap_rate_pct"],
                "fields_below_target_count": len(report["fields_below_target"]),
                "saved_files": {k: os.path.basename(v) for k, v in paths.items()},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
