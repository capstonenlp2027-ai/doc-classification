import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
import re

from sklearn.model_selection import train_test_split

from app.services.text_preprocessor import preprocess_text
from app.utils.errors import AppError

DEFAULT_RANDOM_SEED = 42
DEFAULT_TEST_SIZE = 0.2


def load_category_mapping(mapping_path):
    """Load configurable arXiv code -> broad category mapping JSON."""
    if not mapping_path or not os.path.isfile(mapping_path):
        raise AppError(
            "Category mapping configuration file not found.",
            status_code=404,
            code="MAPPING_NOT_FOUND",
        )
    with open(mapping_path, "r", encoding="utf-8") as fh:
        config = json.load(fh)

    categories = config.get("categories") or {}
    if not categories:
        raise AppError(
            "Category mapping contains no category definitions.",
            status_code=400,
            code="INVALID_MAPPING",
        )

    # Build reverse lookup: exact arXiv code (lowercase) -> canonical label
    code_to_label = {}
    label_to_display = {}
    for canonical_label, spec in categories.items():
        label_to_display[canonical_label] = spec.get("display_name", canonical_label)
        for code in spec.get("arxiv_codes") or [canonical_label]:
            code_key = str(code).strip().lower()
            if code_key in code_to_label and code_to_label[code_key] != canonical_label:
                raise AppError(
                    f"Ambiguous overlapping mapping for arXiv code '{code}'.",
                    status_code=400,
                    code="AMBIGUOUS_CATEGORY_MAPPING",
                )
            code_to_label[code_key] = canonical_label

    return {
        "metadata": {
            "dataset_source": config.get("dataset_source", "arXiv"),
            "license": config.get("license", "CC0: Public Domain"),
            "mapping_policy": config.get("mapping_policy", "primary_category_only"),
            "description": config.get("description", ""),
        },
        "categories": categories,
        "code_to_label": code_to_label,
        "label_to_display": label_to_display,
    }


def normalize_whitespace(text):
    if not text or not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def extract_primary_arxiv_codes(raw_categories):
    """Normalize arXiv category field into an ordered list of exact codes."""
    if raw_categories is None:
        return []
    if isinstance(raw_categories, list):
        return [str(c).strip() for c in raw_categories if str(c).strip()]
    text = str(raw_categories).strip()
    if not text:
        return []
    # Support space-separated (official arXiv/Kaggle format) or comma/semicolon-separated
    parts = re.split(r"[\s,;]+", text)
    return [p.strip() for p in parts if p.strip()]


def map_category(raw_categories, code_to_label, reject_ambiguous_multi=False):
    """Map raw arXiv categories to a single canonical label.

    Returns `(label, primary_code, all_codes, reason)` where `label` is None if excluded.
    """
    codes = extract_primary_arxiv_codes(raw_categories)
    if not codes:
        return None, None, [], "missing_category"

    primary_code = codes[0]
    mapped_primary = code_to_label.get(primary_code.lower())
    if not mapped_primary:
        return None, primary_code, codes, "outside_selected_categories"

    if reject_ambiguous_multi:
        matched_labels = {
            code_to_label[c.lower()]
            for c in codes
            if c.lower() in code_to_label
        }
        if len(matched_labels) > 1:
            return None, primary_code, codes, "ambiguous_cross_listed"

    return mapped_primary, primary_code, codes, None


def compute_abstract_fingerprint(normalized_abstract):
    """Case-insensitive whitespace-normalized SHA-256 fingerprint for deduplication."""
    return hashlib.sha256(normalized_abstract.lower().encode("utf-8")).hexdigest()


def load_raw_records(input_path, max_raw_records=None):
    """Load genuine arXiv records from JSONL, JSON array, or CSV file."""
    if not input_path or not os.path.isfile(input_path):
        raise AppError(
            "Dataset input file does not exist.",
            status_code=404,
            code="DATASET_FILE_NOT_FOUND",
        )

    ext = os.path.splitext(input_path)[1].lower()
    records = []

    if ext in {".jsonl", ".ndjson"} or input_path.lower().endswith("snapshot.json"):
        with open(input_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        records.append(obj)
                except json.JSONDecodeError:
                    records.append({"_invalid_json_line": True})
                if max_raw_records and len(records) >= max_raw_records:
                    break
    elif ext == ".json":
        with open(input_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("records"), list):
            records = data["records"]
        elif isinstance(data, list):
            records = data
        else:
            raise AppError(
                "JSON dataset must be a list of paper records or contain a 'records' list.",
                status_code=400,
                code="INVALID_DATASET_FORMAT",
            )
        if max_raw_records:
            records = records[:max_raw_records]
    elif ext == ".csv":
        with open(input_path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                records.append(dict(row))
                if max_raw_records and len(records) >= max_raw_records:
                    break
    else:
        raise AppError(
            f"Unsupported dataset format '{ext}'. Use .jsonl, .json, or .csv.",
            status_code=400,
            code="UNSUPPORTED_DATASET_FORMAT",
        )

    return records


def _extract_field(rec, *candidates):
    for key in candidates:
        if key in rec and rec[key] is not None:
            return rec[key]
    return ""


def prepare_dataset_records(
    raw_records,
    mapping_config,
    test_size=DEFAULT_TEST_SIZE,
    random_seed=DEFAULT_RANDOM_SEED,
    max_per_category=None,
    reject_ambiguous_multi=False,
    run_nltk_preprocess=True,
    min_abstract_words=10,
):
    """Clean, map, deduplicate, and stratified-split arXiv records without leakage.

    Guarantees:
      - Original `title` and `abstract` are preserved untouched (only whitespace-normalized copy saved).
      - `processed_text` (optional NLTK representation) is stored separately.
      - Duplicate abstracts are removed BEFORE splitting so zero leakage occurs
        between train and test splits.
      - Does NOT fit TF-IDF or any supervised model.
    """
    if not raw_records:
        raise AppError(
            "Dataset contains 0 records.",
            status_code=400,
            code="EMPTY_DATASET",
        )

    code_to_label = mapping_config["code_to_label"]
    label_to_display = mapping_config["label_to_display"]

    stats = {
        "original_record_count": len(raw_records),
        "invalid_records_removed": 0,
        "missing_abstracts_removed": 0,
        "short_abstracts_removed": 0,
        "missing_category_removed": 0,
        "excluded_by_category": 0,
        "ambiguous_cross_listed_removed": 0,
        "duplicates_removed": 0,
        "capped_by_balance_limit": 0,
    }

    seen_ids = set()
    seen_abstract_hashes = set()
    cleaned_records = []
    per_category_counts = Counter()

    for rec in raw_records:
        if not isinstance(rec, dict) or rec.get("_invalid_json_line"):
            stats["invalid_records_removed"] += 1
            continue

        paper_id = normalize_whitespace(str(_extract_field(rec, "id", "arxiv_id", "paper_id")))
        raw_title = _extract_field(rec, "title")
        raw_abstract = _extract_field(rec, "abstract", "summary")
        raw_categories = _extract_field(rec, "categories", "category", "label", "primary_category")

        title = normalize_whitespace(raw_title) if isinstance(raw_title, str) else ""
        abstract = normalize_whitespace(raw_abstract) if isinstance(raw_abstract, str) else ""

        if not abstract:
            stats["missing_abstracts_removed"] += 1
            continue

        if len(abstract.split()) < min_abstract_words:
            stats["short_abstracts_removed"] += 1
            continue

        label, primary_code, all_codes, exclude_reason = map_category(
            raw_categories,
            code_to_label=code_to_label,
            reject_ambiguous_multi=reject_ambiguous_multi,
        )
        if label is None:
            if exclude_reason == "missing_category":
                stats["missing_category_removed"] += 1
            elif exclude_reason == "ambiguous_cross_listed":
                stats["ambiguous_cross_listed_removed"] += 1
            else:
                stats["excluded_by_category"] += 1
            continue

        # Deduplicate by paper ID AND normalized abstract hash (prevents train/test leakage!)
        abstract_hash = compute_abstract_fingerprint(abstract)
        if (paper_id and paper_id in seen_ids) or abstract_hash in seen_abstract_hashes:
            stats["duplicates_removed"] += 1
            continue

        if max_per_category and per_category_counts[label] >= max_per_category:
            stats["capped_by_balance_limit"] += 1
            continue

        if paper_id:
            seen_ids.add(paper_id)
        seen_abstract_hashes.add(abstract_hash)
        per_category_counts[label] += 1

        combined_raw = f"{title}. {abstract}".strip(". ") if title else abstract
        processed = preprocess_text(combined_raw) if run_nltk_preprocess else ""

        cleaned_records.append(
            {
                "paper_id": paper_id or abstract_hash[:16],
                "title": title,
                "abstract": abstract,
                "processed_text": processed,
                "category": label,
                "category_name": label_to_display.get(label, label),
                "primary_arxiv_code": primary_code,
                "all_arxiv_codes": all_codes,
                "abstract_hash": abstract_hash,
                "word_count": len(abstract.split()),
            }
        )

    if not cleaned_records:
        raise AppError(
            "No valid records remained after cleaning and category mapping.",
            status_code=400,
            code="NO_VALID_RECORDS",
        )

    # Check stratified split feasibility
    class_counts = Counter(r["category"] for r in cleaned_records)
    too_small = {k: v for k, v in class_counts.items() if v < 2}
    if too_small:
        raise AppError(
            f"Cannot perform stratified split: categories with fewer than 2 samples: {too_small}",
            status_code=400,
            code="INSUFFICIENT_CLASS_SAMPLES",
        )

    labels = [r["category"] for r in cleaned_records]
    train_records, test_records = train_test_split(
        cleaned_records,
        test_size=test_size,
        random_state=random_seed,
        stratify=labels,
    )

    # Explicit post-split leakage verification (zero overlap allowed!)
    train_hashes = {r["abstract_hash"] for r in train_records}
    test_hashes = {r["abstract_hash"] for r in test_records}
    overlap = train_hashes.intersection(test_hashes)
    if overlap:
        raise AppError(
            f"Data leakage detected: {len(overlap)} duplicate abstracts across train/test splits.",
            status_code=500,
            code="DATA_LEAKAGE_DETECTED",
        )

    train_dist = dict(sorted(Counter(r["category"] for r in train_records).items()))
    test_dist = dict(sorted(Counter(r["category"] for r in test_records).items()))
    full_dist = dict(sorted(class_counts.items()))

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": mapping_config["metadata"]["dataset_source"],
        "license": mapping_config["metadata"]["license"],
        "mapping_policy": mapping_config["metadata"]["mapping_policy"],
        "random_seed": int(random_seed),
        "test_size_ratio": float(test_size),
        "train_size_ratio": round(1.0 - float(test_size), 4),
        "nltk_preprocessed": bool(run_nltk_preprocess),
        "tfidf_fitted": False,
        "model_trained": False,
        "counts": {
            **stats,
            "valid_record_count": len(cleaned_records),
            "final_record_count": len(cleaned_records),
            "category_count": len(full_dist),
            "train_count": len(train_records),
            "test_count": len(test_records),
        },
        "leakage_check": {
            "duplicate_abstracts_across_splits": len(overlap),
            "passed": len(overlap) == 0,
        },
        "categories": {
            code: {
                "display_name": label_to_display.get(code, code),
                "total": full_dist[code],
                "train": train_dist.get(code, 0),
                "test": test_dist.get(code, 0),
            }
            for code in full_dist
        },
    }

    return cleaned_records, train_records, test_records, report


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def save_prepared_dataset(processed_dir, cleaned, train_split, test_split, report):
    """Persist cleaned dataset, train/test splits, and JSON report locally."""
    os.makedirs(processed_dir, exist_ok=True)
    _write_jsonl(os.path.join(processed_dir, "cleaned_dataset.jsonl"), cleaned)
    _write_jsonl(os.path.join(processed_dir, "train_split.jsonl"), train_split)
    _write_jsonl(os.path.join(processed_dir, "test_split.jsonl"), test_split)
    with open(os.path.join(processed_dir, "dataset_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)


def load_public_dataset_report(report_path):
    """Read dataset preparation report for API responses without exposing server paths."""
    if not report_path or not os.path.isfile(report_path):
        raise AppError(
            "Classification dataset has not been prepared yet. "
            "Run ml/prepare_dataset.py with a real arXiv dataset first.",
            status_code=404,
            code="DATASET_NOT_PREPARED",
        )
    with open(report_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    # Explicitly strip any unexpected path-like keys before returning over HTTP
    data.pop("input_path", None)
    data.pop("output_dir", None)
    return data
