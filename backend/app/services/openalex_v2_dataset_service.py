"""OpenAlex Version 2 dataset validation, cleaning, overlap audit, splitting, and reporting.

Completely separate from v1 (`openalex_dataset_service.py`) and never mutates any
v1 dataset, split, model artifact, or evaluation output. Reuses read-only helper
functions from `openalex_dataset_service.py`.
"""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from app.services.openalex_dataset_service import (
    DEFAULT_MIN_ABSTRACT_WORDS,
    DEFAULT_RANDOM_SEED,
    extract_openalex_short_id,
    load_openalex_field_mapping,
    normalize_doi,
    normalize_openalex_work_id,
    normalize_whitespace,
    validate_and_prepare_openalex_work,
)
from app.utils.errors import AppError

DEFAULT_V2_YEAR_FROM = 2018
DEFAULT_V2_YEAR_TO = 2026
DEFAULT_V2_TRAIN_RATIO = 0.70
DEFAULT_V2_VAL_RATIO = 0.15
DEFAULT_V2_TEST_RATIO = 0.15

WEAK_SUPERVISION_WARNING = (
    "Labels originate from OpenAlex `primary_topic.field` metadata (weak supervision) "
    "rather than expert human annotation. Interdisciplinary papers may legitimately "
    "span multiple fields. This dataset is for experimental comparison and must not be "
    "treated as infallible ground truth."
)


# -----------------------------------------------------------------------------
# A. Metadata Extraction & Record Validation
# -----------------------------------------------------------------------------
def extract_primary_source_metadata(raw_work):
    """Extract journal/venue source metadata from `primary_location.source` if present."""
    empty = {
        "source_id": None,
        "source_name": None,
        "source_type": None,
        "source_issn_l": None,
    }
    if not isinstance(raw_work, dict):
        return empty
    primary_loc = raw_work.get("primary_location")
    if not isinstance(primary_loc, dict):
        return empty
    source = primary_loc.get("source")
    if not isinstance(source, dict):
        return empty

    source_id = extract_openalex_short_id(source.get("id")) or None
    source_name = normalize_whitespace(source.get("display_name") or "") or None
    source_type = normalize_whitespace(source.get("type") or "") or None
    source_issn_l = normalize_whitespace(source.get("issn_l") or "") or None
    return {
        "source_id": source_id,
        "source_name": source_name,
        "source_type": source_type,
        "source_issn_l": source_issn_l,
    }


def validate_and_prepare_openalex_v2_work(
    raw_work,
    mapping_config,
    min_abstract_words=DEFAULT_MIN_ABSTRACT_WORDS,
    year_from=DEFAULT_V2_YEAR_FROM,
    year_to=DEFAULT_V2_YEAR_TO,
    reject_retracted=True,
):
    """Validate and prepare a single raw OpenAlex work for Dataset Version 2.

    Enforces:
      - Not retracted (when `reject_retracted=True` and `is_retracted` is True).
      - Reconstructable abstract from `abstract_inverted_index` (>= min_abstract_words).
      - Valid `primary_topic` and mapped `field_id` in the 26-field taxonomy.
      - Publication year within `[year_from, year_to]` when bounds are set.
      - Preserves `source_id`, `source_name`, `source_type`, `source_issn_l`.
      - Keeps `title` and `abstract` strictly separate.
    """
    if not isinstance(raw_work, dict):
        return None, "invalid_record"

    is_retracted = raw_work.get("is_retracted")
    if reject_retracted and is_retracted is True:
        return None, "retracted_work"

    prepared, reason = validate_and_prepare_openalex_work(
        raw_work,
        mapping_config=mapping_config,
        min_abstract_words=min_abstract_words,
        run_nltk_preprocess=False,
    )
    if prepared is None:
        return None, reason

    pub_year = prepared.get("publication_year")
    if year_from is not None or year_to is not None:
        if pub_year is None:
            return None, "missing_publication_year"
        if year_from is not None and pub_year < int(year_from):
            return None, "out_of_year_range"
        if year_to is not None and pub_year > int(year_to):
            return None, "out_of_year_range"

    source_meta = extract_primary_source_metadata(raw_work)
    prepared.update(source_meta)
    prepared["is_retracted"] = bool(is_retracted) if isinstance(is_retracted, bool) else None
    prepared["dataset_version"] = "v2"
    return prepared, None


# -----------------------------------------------------------------------------
# B. Global Deduplication & Conservative Conflict Quarantine
# -----------------------------------------------------------------------------
def deduplicate_and_quarantine_v2(prepared_records, max_per_field=None):
    """Deduplicate globally and quarantine records with conflicting field labels.

    Checks conflicts across ALL three identity keys before keeping any record:
      - `openalex_work_id`
      - normalized `doi`
      - normalized `abstract_hash`

    Returns `(cleaned_records, dedup_stats, conflict_stats, per_field_raw_valid)`.
    """
    labels_by_wid = defaultdict(set)
    labels_by_doi = defaultdict(set)
    labels_by_hash = defaultdict(set)
    raw_valid_per_field = Counter()

    for rec in prepared_records:
        label = rec["category"]
        raw_valid_per_field[label] += 1
        wid = rec["openalex_work_id"]
        doi = rec.get("doi")
        ahash = rec["abstract_hash"]

        labels_by_wid[wid].add(label)
        if doi:
            labels_by_doi[doi].add(label)
        labels_by_hash[ahash].add(label)

    conflicting_wids = {k for k, v in labels_by_wid.items() if len(v) > 1}
    conflicting_dois = {k for k, v in labels_by_doi.items() if len(v) > 1}
    conflicting_hashes = {k for k, v in labels_by_hash.items() if len(v) > 1}

    # Sort deterministically by work ID so retained representative is reproducible
    ordered = sorted(
        prepared_records,
        key=lambda r: (r["category"], r["openalex_work_id"]),
    )

    seen_wids = set()
    seen_dois = set()
    seen_hashes = set()

    dup_wid_count = 0
    dup_doi_count = 0
    dup_hash_count = 0
    quarantined_count = 0
    per_field_kept = Counter()
    capped_count = 0
    cleaned = []

    for rec in ordered:
        wid = rec["openalex_work_id"]
        doi = rec.get("doi")
        ahash = rec["abstract_hash"]
        label = rec["category"]

        if (
            wid in conflicting_wids
            or (doi and doi in conflicting_dois)
            or ahash in conflicting_hashes
        ):
            quarantined_count += 1
            continue

        if wid in seen_wids:
            dup_wid_count += 1
            continue
        if doi and doi in seen_dois:
            dup_doi_count += 1
            continue
        if ahash in seen_hashes:
            dup_hash_count += 1
            continue

        if max_per_field is not None and per_field_kept[label] >= int(max_per_field):
            capped_count += 1
            continue

        seen_wids.add(wid)
        if doi:
            seen_dois.add(doi)
        seen_hashes.add(ahash)
        per_field_kept[label] += 1
        cleaned.append(rec)

    dedup_stats = {
        "valid_before_dedup": len(prepared_records),
        "duplicate_work_ids_removed": dup_wid_count,
        "duplicate_dois_removed": dup_doi_count,
        "duplicate_abstract_hashes_removed": dup_hash_count,
        "total_duplicates_removed": dup_wid_count + dup_doi_count + dup_hash_count,
        "capped_by_max_per_field": capped_count,
    }
    conflict_stats = {
        "conflicting_work_ids": len(conflicting_wids),
        "conflicting_dois": len(conflicting_dois),
        "conflicting_abstract_hashes": len(conflicting_hashes),
        "conflicting_records_quarantined": quarantined_count,
    }
    return cleaned, dedup_stats, conflict_stats, dict(raw_valid_per_field)


# -----------------------------------------------------------------------------
# C. Read-Only Overlap Audit Against Version 1
# -----------------------------------------------------------------------------
def load_v1_overlap_index(v1_cleaned_path):
    """Read v1 `cleaned_dataset.jsonl` read-only and extract identity sets."""
    work_ids = set()
    dois = set()
    abstract_hashes = set()
    record_count = 0

    if not v1_cleaned_path or not os.path.isfile(v1_cleaned_path):
        return {
            "available": False,
            "path": v1_cleaned_path,
            "record_count": 0,
            "work_ids": work_ids,
            "dois": dois,
            "abstract_hashes": abstract_hashes,
        }

    with open(v1_cleaned_path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            record_count += 1
            wid = normalize_openalex_work_id(rec.get("openalex_work_id"))
            if wid:
                work_ids.add(wid)
            doi = normalize_doi(rec.get("doi"))
            if doi:
                dois.add(doi)
            ahash = rec.get("abstract_hash")
            if isinstance(ahash, str) and ahash.strip():
                abstract_hashes.add(ahash.strip())

    return {
        "available": True,
        "path": os.path.basename(v1_cleaned_path),
        "record_count": record_count,
        "work_ids": work_ids,
        "dois": dois,
        "abstract_hashes": abstract_hashes,
    }


def compute_v1_overlap_report(v2_records, v1_cleaned_path):
    """Compare v2 cleaned records against v1 without modifying or dropping anything."""
    idx = load_v1_overlap_index(v1_cleaned_path)
    if not idx["available"]:
        return {
            "v1_dataset_available": False,
            "v1_records_scanned": 0,
            "overlap_by_work_id": 0,
            "overlap_by_doi": 0,
            "overlap_by_abstract_hash": 0,
            "unique_overlapping_v2_records": 0,
            "overlap_rate_pct": 0.0,
            "per_field_overlap": {},
        }

    by_wid = 0
    by_doi = 0
    by_hash = 0
    unique_overlap = 0
    per_field = Counter()

    for rec in v2_records:
        hit_wid = rec["openalex_work_id"] in idx["work_ids"]
        doi = rec.get("doi")
        hit_doi = bool(doi and doi in idx["dois"])
        hit_hash = rec["abstract_hash"] in idx["abstract_hashes"]

        if hit_wid:
            by_wid += 1
        if hit_doi:
            by_doi += 1
        if hit_hash:
            by_hash += 1
        if hit_wid or hit_doi or hit_hash:
            unique_overlap += 1
            per_field[rec["category"]] += 1

    total_v2 = len(v2_records)
    overlap_pct = round((unique_overlap / total_v2) * 100.0, 2) if total_v2 else 0.0

    return {
        "v1_dataset_available": True,
        "v1_records_scanned": idx["record_count"],
        "overlap_by_work_id": by_wid,
        "overlap_by_doi": by_doi,
        "overlap_by_abstract_hash": by_hash,
        "unique_overlapping_v2_records": unique_overlap,
        "overlap_rate_pct": overlap_pct,
        "per_field_overlap": dict(sorted(per_field.items())),
    }


# -----------------------------------------------------------------------------
# D. Stratified 70 / 15 / 15 Splitting & Strict Zero-Leakage Verification
# -----------------------------------------------------------------------------
def verify_split_zero_leakage(train_split, val_split, test_split):
    """Verify zero overlap across all 3 split pairs and all 3 identity keys."""
    def _extract_sets(split):
        wids = {r["openalex_work_id"] for r in split}
        dois = {r["doi"] for r in split if r.get("doi")}
        hashes = {r["abstract_hash"] for r in split}
        return wids, dois, hashes

    t_w, t_d, t_h = _extract_sets(train_split)
    v_w, v_d, v_h = _extract_sets(val_split)
    e_w, e_d, e_h = _extract_sets(test_split)

    report = {
        "train_vs_val": {
            "work_id_overlap": len(t_w & v_w),
            "doi_overlap": len(t_d & v_d),
            "abstract_hash_overlap": len(t_h & v_h),
        },
        "train_vs_test": {
            "work_id_overlap": len(t_w & e_w),
            "doi_overlap": len(t_d & e_d),
            "abstract_hash_overlap": len(t_h & e_h),
        },
        "val_vs_test": {
            "work_id_overlap": len(v_w & e_w),
            "doi_overlap": len(v_d & e_d),
            "abstract_hash_overlap": len(v_h & e_h),
        },
    }

    has_leakage = any(
        val > 0
        for pair in report.values()
        for val in pair.values()
    )
    report["zero_leakage_verified"] = not has_leakage

    if has_leakage:
        raise AppError(
            f"Data leakage detected between Version 2 splits: {report}",
            status_code=500,
            code="V2_SPLIT_LEAKAGE_DETECTED",
        )
    return report


def split_v2_stratified_70_15_15(
    records,
    train_ratio=DEFAULT_V2_TRAIN_RATIO,
    val_ratio=DEFAULT_V2_VAL_RATIO,
    test_ratio=DEFAULT_V2_TEST_RATIO,
    random_seed=DEFAULT_RANDOM_SEED,
):
    """Split cleaned v2 records into stratified Train (70%), Val (15%), Test (15%)."""
    if not records:
        raise AppError("Cannot split an empty dataset.", status_code=400, code="EMPTY_DATASET")

    ratio_sum = float(train_ratio) + float(val_ratio) + float(test_ratio)
    if abs(ratio_sum - 1.0) > 1e-6:
        raise AppError(
            f"Split ratios must sum to 1.0 (got {ratio_sum:.6f}).",
            status_code=400,
            code="INVALID_SPLIT_RATIOS",
        )
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise AppError(
            "All split ratios (train, val, test) must be strictly positive.",
            status_code=400,
            code="INVALID_SPLIT_RATIOS",
        )

    labels = [r["category"] for r in records]
    label_counts = Counter(labels)
    too_small = {k: v for k, v in label_counts.items() if v < 3}
    if too_small:
        raise AppError(
            f"Cannot stratify 3-way split; classes with fewer than 3 samples: {too_small}",
            status_code=400,
            code="INSUFFICIENT_CLASS_SAMPLES",
        )

    indices = list(range(len(records)))
    temp_size = float(val_ratio) + float(test_ratio)

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=temp_size,
        random_state=int(random_seed),
        stratify=labels,
    )

    temp_labels = [labels[i] for i in temp_idx]
    test_share_of_temp = float(test_ratio) / temp_size
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_share_of_temp,
        random_state=int(random_seed),
        stratify=temp_labels,
    )

    train_split = [records[i] for i in sorted(train_idx)]
    val_split = [records[i] for i in sorted(val_idx)]
    test_split = [records[i] for i in sorted(test_idx)]

    leakage_check = verify_split_zero_leakage(train_split, val_split, test_split)
    return train_split, val_split, test_split, leakage_check


# -----------------------------------------------------------------------------
# E. Comprehensive Preparation Pipeline, Report & Visualizations
# -----------------------------------------------------------------------------
def prepare_openalex_v2_dataset(
    raw_records,
    mapping_config,
    v1_cleaned_path=None,
    min_abstract_words=DEFAULT_MIN_ABSTRACT_WORDS,
    year_from=DEFAULT_V2_YEAR_FROM,
    year_to=DEFAULT_V2_YEAR_TO,
    reject_retracted=True,
    max_per_field=None,
    target_per_field=1000,
    train_ratio=DEFAULT_V2_TRAIN_RATIO,
    val_ratio=DEFAULT_V2_VAL_RATIO,
    test_ratio=DEFAULT_V2_TEST_RATIO,
    random_seed=DEFAULT_RANDOM_SEED,
    input_summary=None,
    collection_checkpoints=None,
):
    """Run full Phase B cleaning, overlap audit, 70/15/15 split, and report generation."""
    rejection_reasons = Counter()
    prepared_valid = []

    for raw_work in raw_records:
        prepared, reason = validate_and_prepare_openalex_v2_work(
            raw_work,
            mapping_config=mapping_config,
            min_abstract_words=min_abstract_words,
            year_from=year_from,
            year_to=year_to,
            reject_retracted=reject_retracted,
        )
        if prepared is None:
            rejection_reasons[reason or "unknown_rejection"] += 1
        else:
            prepared_valid.append(prepared)

    cleaned, dedup_stats, conflict_stats, raw_valid_per_field = deduplicate_and_quarantine_v2(
        prepared_valid, max_per_field=max_per_field
    )

    if not cleaned:
        raise AppError(
            "No valid OpenAlex v2 records remained after cleaning.",
            status_code=400,
            code="EMPTY_V2_CLEANED_DATASET",
        )

    train_split, val_split, test_split, leakage_check = split_v2_stratified_70_15_15(
        cleaned,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
    )

    v1_overlap = compute_v1_overlap_report(cleaned, v1_cleaned_path)

    # Field-level coverage across all 26 official OpenAlex fields
    after_counts = Counter(r["category"] for r in cleaned)
    train_counts = Counter(r["category"] for r in train_split)
    val_counts = Counter(r["category"] for r in val_split)
    test_counts = Counter(r["category"] for r in test_split)
    domain_counts = Counter(r["domain_name"] for r in cleaned)
    year_counts = Counter(str(r["publication_year"]) for r in cleaned if r.get("publication_year") is not None)
    source_counts = Counter(r["source_name"] for r in cleaned if r.get("source_name"))

    fields_coverage = {}
    fields_below_target = []
    for label, meta in sorted(
        mapping_config["label_to_meta"].items(),
        key=lambda kv: int(kv[1]["field_id"]),
    ):
        before = int(raw_valid_per_field.get(label, 0))
        after = int(after_counts.get(label, 0))
        shortfall = max(0, int(target_per_field) - after)
        if after == 0:
            status = "missing"
            fields_below_target.append(label)
        elif after < int(target_per_field):
            status = "below_target"
            fields_below_target.append(label)
        else:
            status = "target_met"

        fields_coverage[label] = {
            "field_id": meta["field_id"],
            "display_name": meta["display_name"],
            "domain_id": meta["domain_id"],
            "domain_name": meta["domain_name"],
            "before_cleaning": before,
            "after_cleaning": after,
            "train": int(train_counts.get(label, 0)),
            "val": int(val_counts.get(label, 0)),
            "test": int(test_counts.get(label, 0)),
            "target": int(target_per_field),
            "shortfall": shortfall,
            "status": status,
        }

    records_with_source = sum(1 for r in cleaned if r.get("source_name"))
    word_counts = [len(r["abstract"].split()) for r in cleaned]
    avg_words = round(sum(word_counts) / len(word_counts), 2) if word_counts else 0.0

    # API collection summary from checkpoints if provided
    api_summary = None
    if isinstance(collection_checkpoints, list) and collection_checkpoints:
        exhausted = []
        errored = []
        for cp in collection_checkpoints:
            st = cp.get("status")
            if st == "exhausted":
                exhausted.append(
                    {
                        "field_id": cp.get("field_id"),
                        "display_name": cp.get("display_name"),
                        "valid_unique_count": cp.get("valid_unique_count", 0),
                    }
                )
            elif st in {"error", "failed"}:
                errored.append(
                    {
                        "field_id": cp.get("field_id"),
                        "display_name": cp.get("display_name"),
                        "error": cp.get("last_error"),
                    }
                )
        api_summary = {
            "checkpoint_count": len(collection_checkpoints),
            "exhausted_fields": exhausted,
            "errored_fields": errored,
        }

    report = {
        "dataset_version": "v2",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "weak_supervision_warning": WEAK_SUPERVISION_WARNING,
        "filters": {
            "year_from": year_from,
            "year_to": year_to,
            "min_abstract_words": int(min_abstract_words),
            "reject_retracted": bool(reject_retracted),
            "max_per_field": int(max_per_field) if max_per_field is not None else None,
            "target_per_field": int(target_per_field),
        },
        "counts": {
            "total_raw_records_loaded": len(raw_records),
            "total_rejected_validation": sum(rejection_reasons.values()),
            "valid_before_dedup": len(prepared_valid),
            "total_retained_after_cleaning": len(cleaned),
            "train_count": len(train_split),
            "val_count": len(val_split),
            "test_count": len(test_split),
            "fields_present": len(after_counts),
            "expected_fields": len(mapping_config["label_to_meta"]),
            "avg_abstract_word_count": avg_words,
        },
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "deduplication": dedup_stats,
        "conflicts": conflict_stats,
        "split_config": {
            "train_ratio": float(train_ratio),
            "val_ratio": float(val_ratio),
            "test_ratio": float(test_ratio),
            "random_seed": int(random_seed),
            "stratified": True,
        },
        "leakage_check": leakage_check,
        "v1_overlap": v1_overlap,
        "domains_summary": dict(sorted(domain_counts.items())),
        "publication_year_distribution": dict(sorted(year_counts.items())),
        "source_metadata_coverage": {
            "records_with_source_name": records_with_source,
            "coverage_pct": round((records_with_source / len(cleaned)) * 100.0, 2) if cleaned else 0.0,
            "unique_sources": len(source_counts),
            "top_10_sources": [
                {"source_name": name, "count": cnt}
                for name, cnt in source_counts.most_common(10)
            ],
        },
        "fields_coverage": fields_coverage,
        "fields_below_target": fields_below_target,
        "input_summary": input_summary or {},
        "collection_api_summary": api_summary,
    }

    return cleaned, train_split, val_split, test_split, report


def generate_v2_distribution_charts(report, field_chart_path, year_chart_path):
    """Generate field-distribution and publication-year bar charts using matplotlib."""
    os.makedirs(os.path.dirname(os.path.abspath(field_chart_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(year_chart_path)), exist_ok=True)

    # 1. Per-field horizontal bar chart (all 26 fields, stacked train/val/test)
    fields_cov = report.get("fields_coverage") or {}
    items = sorted(
        fields_cov.items(),
        key=lambda kv: (kv[1]["after_cleaning"], kv[1]["display_name"]),
    )
    names = [meta["display_name"] for _, meta in items]
    train_vals = [meta["train"] for _, meta in items]
    val_vals = [meta["val"] for _, meta in items]
    test_vals = [meta["test"] for _, meta in items]

    fig, ax = plt.subplots(figsize=(11, 8.5), dpi=150)
    y_pos = list(range(len(names)))
    ax.barh(y_pos, train_vals, color="#1e3a5f", label="Train (70%)")
    ax.barh(y_pos, val_vals, left=train_vals, color="#3b82f6", label="Validation (15%)")
    left_test = [t + v for t, v in zip(train_vals, val_vals)]
    ax.barh(y_pos, test_vals, left=left_test, color="#93c5fd", label="Test (15%)")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Unique Usable Papers", fontsize=10)
    ax.set_title(
        f"OpenAlex v2 Dataset — Records per Academic Field (n={report['counts']['total_retained_after_cleaning']:,})",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    target = report.get("filters", {}).get("target_per_field")
    if target:
        ax.axvline(target, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.8, label=f"Target ({target})")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(field_chart_path, format="png", bbox_inches="tight")
    plt.close(fig)

    # 2. Publication-year bar chart
    year_dist = report.get("publication_year_distribution") or {}
    years = sorted(year_dist.keys())
    counts = [year_dist[y] for y in years]

    fig2, ax2 = plt.subplots(figsize=(8.5, 4.5), dpi=150)
    bars = ax2.bar(years, counts, color="#1e3a5f", edgecolor="#ffffff", linewidth=0.5)
    for bar, cnt in zip(bars, counts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts, default=1) * 0.015,
            f"{cnt:,}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax2.set_xlabel("Publication Year", fontsize=10)
    ax2.set_ylabel("Unique Usable Papers", fontsize=10)
    ax2.set_title(
        "OpenAlex v2 Dataset — Publication Year Distribution",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.set_axisbelow(True)
    plt.tight_layout()
    fig2.savefig(year_chart_path, format="png", bbox_inches="tight")
    plt.close(fig2)

    return field_chart_path, year_chart_path
