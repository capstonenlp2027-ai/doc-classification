"""Step 3 CLI: Prepare OpenAlex Multi-Domain Dataset for Classification.

Usage (Windows PowerShell from backend/):
  python ml/prepare_openalex_dataset.py

What it does:
  1. Loads all available `raw/field_<ID>.jsonl` files.
  2. Reads `field_mapping.json`.
  3. Calls `prepare_openalex_dataset()` (global dedup, conflict quarantine,
     max 500 per field, stratified 80:20 split with seed 42, zero leakage check).
  4. Saves outputs atomically to `processed/`:
     - cleaned_dataset.jsonl
     - train_split.jsonl
     - test_split.jsonl
     - dataset_report.json

Does NOT fit TF-IDF, train models, download data, or modify arXiv files.
"""

import argparse
import glob
import json
import os
import re
import sys
import tempfile

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.services.openalex_dataset_service import (  # noqa: E402
    DEFAULT_MIN_ABSTRACT_WORDS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TEST_SIZE,
    load_openalex_field_mapping,
    prepare_openalex_dataset,
)

DEFAULT_MAPPING_PATH = os.path.join(
    BASE_DIR, "data", "openalex_classification", "field_mapping.json"
)
DEFAULT_RAW_DIR = os.path.join(BASE_DIR, "data", "openalex_classification", "raw")
DEFAULT_OUTPUT_DIR = os.path.join(
    BASE_DIR, "data", "openalex_classification", "processed"
)
DEFAULT_MAX_PER_FIELD = 500

_FIELD_FILE_RE = re.compile(r"^field_(\d+)\.jsonl$")


def discover_field_jsonl_files(raw_dir):
    """Return sorted list of raw `field_<ID>.jsonl` file paths."""
    if not raw_dir or not os.path.isdir(raw_dir):
        return []
    matched = []
    for path in glob.glob(os.path.join(raw_dir, "field_*.jsonl")):
        base = os.path.basename(path)
        m = _FIELD_FILE_RE.match(base)
        if m and os.path.isfile(path):
            matched.append((int(m.group(1)), path))
    matched.sort(key=lambda item: item[0])
    return [path for _, path in matched]


def load_raw_field_files(file_paths):
    """Load raw OpenAlex JSONL lines across all discovered field files."""
    raw_records = []
    invalid_json_lines = 0

    for path in file_paths:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    invalid_json_lines += 1
                    raw_records.append(None)
                    continue
                raw_records.append(obj)

    return raw_records, invalid_json_lines


def atomic_write_jsonl(target_path, records):
    """Write JSONL atomically via a temporary file in the same directory."""
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".jsonl", dir=target_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def atomic_write_json(target_path, payload):
    """Write JSON atomically via a temporary file in the same directory."""
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=target_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def build_all_field_coverage(report, mapping_config, target_per_field):
    """Show actual valid counts for all 26 configured fields, including shortfalls."""
    present_fields = report.get("fields") or {}
    coverage = {}
    below_target = []

    for label, meta in sorted(
        mapping_config["label_to_meta"].items(),
        key=lambda kv: int(kv[1]["field_id"]),
    ):
        stats = present_fields.get(label)
        actual = int(stats["total"]) if stats else 0
        shortfall = max(0, int(target_per_field) - actual)
        if actual == 0:
            status = "missing"
            below_target.append(label)
        elif actual < int(target_per_field):
            status = "below_target"
            below_target.append(label)
        else:
            status = "target_met"

        coverage[label] = {
            "field_id": meta["field_id"],
            "display_name": meta["display_name"],
            "domain_name": meta["domain_name"],
            "target": int(target_per_field),
            "valid_final_count": actual,
            "shortfall": shortfall,
            "status": status,
        }

    return coverage, below_target


def save_openalex_outputs_atomically(output_dir, cleaned, train_split, test_split, report):
    """Atomically write cleaned dataset, train/test splits, and JSON report."""
    os.makedirs(output_dir, exist_ok=True)
    paths = {
        "cleaned": os.path.join(output_dir, "cleaned_dataset.jsonl"),
        "train": os.path.join(output_dir, "train_split.jsonl"),
        "test": os.path.join(output_dir, "test_split.jsonl"),
        "report": os.path.join(output_dir, "dataset_report.json"),
    }
    atomic_write_jsonl(paths["cleaned"], cleaned)
    atomic_write_jsonl(paths["train"], train_split)
    atomic_write_jsonl(paths["test"], test_split)
    atomic_write_json(paths["report"], report)
    return paths


def run_preparation(
    raw_dir=DEFAULT_RAW_DIR,
    output_dir=DEFAULT_OUTPUT_DIR,
    mapping_path=DEFAULT_MAPPING_PATH,
    max_per_field=DEFAULT_MAX_PER_FIELD,
    test_size=DEFAULT_TEST_SIZE,
    random_seed=DEFAULT_RANDOM_SEED,
    min_abstract_words=DEFAULT_MIN_ABSTRACT_WORDS,
    run_nltk_preprocess=False,
):
    """Load all raw field JSONLs, run prepare_openalex_dataset(), and save atomically."""
    mapping_config = load_openalex_field_mapping(mapping_path)
    field_files = discover_field_jsonl_files(raw_dir)
    if not field_files:
        raise FileNotFoundError(
            f"No field_<ID>.jsonl files found in '{raw_dir}'. "
            "Run ml/fetch_openalex_dataset.py first."
        )

    raw_records, invalid_json_lines = load_raw_field_files(field_files)

    # prepare_openalex_dataset() returns (cleaned_records, train_records, test_records, report)
    cleaned, train_split, test_split, report = prepare_openalex_dataset(
        raw_records=raw_records,
        mapping_config=mapping_config,
        test_size=test_size,
        random_seed=random_seed,
        min_abstract_words=min_abstract_words,
        max_per_field=max_per_field,
        run_nltk_preprocess=run_nltk_preprocess,
    )

    coverage, below_target = build_all_field_coverage(report, mapping_config, max_per_field)
    report["input_summary"] = {
        "field_files_loaded": len(field_files),
        "file_names": [os.path.basename(p) for p in field_files],
        "invalid_json_lines_detected": invalid_json_lines,
        "target_per_field": int(max_per_field),
    }
    report["fields_coverage"] = coverage
    report["fields_below_target"] = below_target

    paths = save_openalex_outputs_atomically(
        output_dir, cleaned, train_split, test_split, report
    )
    return report, paths


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Prepare collected OpenAlex field_<ID>.jsonl files into stratified 80/20 splits."
    )
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR, help="Directory containing field_<ID>.jsonl files.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output directory for processed splits and report.")
    parser.add_argument("--mapping", default=DEFAULT_MAPPING_PATH, help="Path to field_mapping.json.")
    parser.add_argument("--max-per-field", type=int, default=DEFAULT_MAX_PER_FIELD, help="Max records per field (default 500).")
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE, help="Test split ratio (default 0.2).")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="Random seed (default 42).")
    parser.add_argument(
        "--min-abstract-words",
        type=int,
        default=DEFAULT_MIN_ABSTRACT_WORDS,
        help="Minimum abstract word count (default 10).",
    )
    parser.add_argument(
        "--with-nltk",
        action="store_true",
        help="Optionally populate separate NLTK processed_text column.",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.max_per_field < 1:
        parser.error("--max-per-field must be >= 1.")

    try:
        report, paths = run_preparation(
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            mapping_path=args.mapping,
            max_per_field=args.max_per_field,
            test_size=args.test_size,
            random_seed=args.seed,
            min_abstract_words=args.min_abstract_words,
            run_nltk_preprocess=args.with_nltk,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\n=== OPENALEX DATASET PREPARATION SUMMARY ===")
    print(
        json.dumps(
            {
                "counts": report["counts"],
                "leakage_check": report["leakage_check"],
                "fields_below_target_count": len(report["fields_below_target"]),
                "saved_files": [os.path.basename(p) for p in paths.values()],
            },
            indent=2,
        )
    )
    print(f"\nOutputs saved atomically to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
