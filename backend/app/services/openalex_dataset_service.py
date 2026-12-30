from collections import Counter
from datetime import datetime, timezone
import json
import os
import re

from sklearn.model_selection import train_test_split

from app.services.dataset_service import (
    compute_abstract_fingerprint,
    normalize_whitespace,
)
from app.services.text_preprocessor import preprocess_text
from app.utils.errors import AppError

EXPECTED_OPENALEX_FIELD_COUNT = 26
EXPECTED_OPENALEX_DOMAIN_COUNT = 4
DEFAULT_MIN_ABSTRACT_WORDS = 10
DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_SEED = 42

_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
_OPENALEX_URL_RE = re.compile(r"^https?://openalex\.org/", re.IGNORECASE)
_TITLE_CLEAN_RE = re.compile(r"[^a-z0-9\s]+")


# -----------------------------------------------------------------------------
# A. Mapping Loader & Validation
# -----------------------------------------------------------------------------
def extract_openalex_short_id(raw_id):
    """Extract the trailing ID segment from an OpenAlex URL or raw ID string.

    Examples:
      - 'https://openalex.org/fields/17' -> '17'
      - 'https://openalex.org/W2741809807' -> 'W2741809807'
      - 17 -> '17'
    """
    if raw_id is None or isinstance(raw_id, bool):
        return ""
    text = str(raw_id).strip()
    if not text:
        return ""
    if _OPENALEX_URL_RE.match(text):
        return text.rstrip("/").rsplit("/", 1)[-1].strip()
    return text.strip("/").rsplit("/", 1)[-1].strip()


def normalize_openalex_work_id(raw_id):
    """Return canonical uppercase OpenAlex work ID (e.g. 'W2741809807') or ''."""
    short = extract_openalex_short_id(raw_id)
    if not short:
        return ""
    # Normalize trailing/leading whitespace and case for standard W-prefixed IDs
    if short[0].lower() == "w" and short[1:].isdigit():
        return f"W{short[1:]}"
    return short


def normalize_doi(raw_doi):
    """Normalize DOI to lowercase bare identifier (e.g. '10.1000/xyz123') or ''."""
    if raw_doi is None or not isinstance(raw_doi, str):
        return ""
    cleaned = raw_doi.strip()
    if not cleaned:
        return ""
    cleaned = _DOI_PREFIX_RE.sub("", cleaned).strip()
    return cleaned.lower()


def load_openalex_field_mapping(
    mapping_path,
    expected_field_count=EXPECTED_OPENALEX_FIELD_COUNT,
    expected_domain_count=EXPECTED_OPENALEX_DOMAIN_COUNT,
):
    """Load and strictly validate OpenAlex `field_mapping.json`.

    Validates:
      - Exactly 4 domains (unless overridden for synthetic unit tests).
      - Exactly 26 fields (unless overridden for synthetic unit tests).
      - Unique field IDs and unique canonical labels (`oa_field_<id>`).
      - Every field references a valid parent domain with consistent metadata.
    """
    if not mapping_path or not os.path.isfile(mapping_path):
        raise AppError(
            "OpenAlex field mapping configuration file not found.",
            status_code=404,
            code="OPENALEX_MAPPING_NOT_FOUND",
        )

    try:
        with open(mapping_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except json.JSONDecodeError as exc:
        raise AppError(
            f"OpenAlex field mapping JSON is invalid: {exc}",
            status_code=400,
            code="INVALID_OPENALEX_MAPPING",
        ) from exc

    if not isinstance(raw, dict):
        raise AppError(
            "OpenAlex field mapping must be a JSON object.",
            status_code=400,
            code="INVALID_OPENALEX_MAPPING",
        )

    domains = raw.get("domains")
    categories = raw.get("categories")

    if not isinstance(domains, dict) or not domains:
        raise AppError(
            "OpenAlex field mapping must contain a non-empty 'domains' object.",
            status_code=400,
            code="INVALID_OPENALEX_MAPPING",
        )
    if not isinstance(categories, dict) or not categories:
        raise AppError(
            "OpenAlex field mapping must contain a non-empty 'categories' object.",
            status_code=400,
            code="INVALID_OPENALEX_MAPPING",
        )

    if expected_domain_count is not None and len(domains) != expected_domain_count:
        raise AppError(
            f"Expected {expected_domain_count} OpenAlex domains, found {len(domains)}.",
            status_code=400,
            code="INVALID_DOMAIN_COUNT",
        )
    if expected_field_count is not None and len(categories) != expected_field_count:
        raise AppError(
            f"Expected {expected_field_count} OpenAlex fields, found {len(categories)}.",
            status_code=400,
            code="INVALID_FIELD_COUNT",
        )

    normalized_domains = {}
    for domain_key, dom in domains.items():
        if not isinstance(dom, dict):
            raise AppError(
                f"Invalid domain entry for '{domain_key}'.",
                status_code=400,
                code="INVALID_OPENALEX_MAPPING",
            )
        domain_id = extract_openalex_short_id(dom.get("domain_id") or domain_key)
        domain_name = normalize_whitespace(dom.get("display_name"))
        if not domain_id or not domain_name:
            raise AppError(
                f"Domain '{domain_key}' must include non-empty 'domain_id' and 'display_name'.",
                status_code=400,
                code="INVALID_OPENALEX_MAPPING",
            )
        if domain_id in normalized_domains:
            raise AppError(
                f"Duplicate OpenAlex domain_id '{domain_id}'.",
                status_code=400,
                code="DUPLICATE_DOMAIN_ID",
            )
        normalized_domains[domain_id] = {
            "domain_id": domain_id,
            "display_name": domain_name,
            "openalex_domain_url": dom.get("openalex_domain_url")
            or f"https://openalex.org/domains/{domain_id}",
        }

    field_id_to_label = {}
    label_to_display = {}
    label_to_meta = {}
    seen_labels = set()

    for label_key, spec in categories.items():
        if not isinstance(spec, dict):
            raise AppError(
                f"Invalid field entry for '{label_key}'.",
                status_code=400,
                code="INVALID_OPENALEX_MAPPING",
            )
        label = normalize_whitespace(spec.get("label") or label_key)
        field_id = extract_openalex_short_id(spec.get("field_id"))
        display_name = normalize_whitespace(spec.get("display_name"))
        domain_id = extract_openalex_short_id(spec.get("domain_id"))
        domain_name = normalize_whitespace(spec.get("domain_name"))

        if not label or not field_id or not display_name or not domain_id:
            raise AppError(
                f"Field '{label_key}' is missing required fields (label, field_id, display_name, domain_id).",
                status_code=400,
                code="INVALID_OPENALEX_MAPPING",
            )
        if label != label_key:
            raise AppError(
                f"Field key '{label_key}' does not match its 'label' value '{label}'.",
                status_code=400,
                code="INVALID_OPENALEX_MAPPING",
            )
        if label in seen_labels:
            raise AppError(
                f"Duplicate canonical label '{label}'.",
                status_code=400,
                code="DUPLICATE_FIELD_LABEL",
            )
        if field_id in field_id_to_label:
            raise AppError(
                f"Duplicate OpenAlex field_id '{field_id}'.",
                status_code=400,
                code="DUPLICATE_FIELD_ID",
            )
        if domain_id not in normalized_domains:
            raise AppError(
                f"Field '{label}' references unknown domain_id '{domain_id}'.",
                status_code=400,
                code="INVALID_DOMAIN_REFERENCE",
            )
        expected_dom_name = normalized_domains[domain_id]["display_name"]
        if domain_name and domain_name != expected_dom_name:
            raise AppError(
                f"Field '{label}' domain_name '{domain_name}' does not match "
                f"domain '{domain_id}' name '{expected_dom_name}'.",
                status_code=400,
                code="INVALID_DOMAIN_REFERENCE",
            )

        seen_labels.add(label)
        field_id_to_label[field_id] = label
        label_to_display[label] = display_name
        label_to_meta[label] = {
            "label": label,
            "field_id": field_id,
            "display_name": display_name,
            "domain_id": domain_id,
            "domain_name": expected_dom_name,
            "openalex_field_url": spec.get("openalex_field_url")
            or f"https://openalex.org/fields/{field_id}",
            "openalex_domain_url": normalized_domains[domain_id]["openalex_domain_url"],
        }

    return {
        "metadata": {
            "dataset_source": raw.get("dataset_source", "OpenAlex"),
            "license": raw.get("license", "CC0 1.0 Universal"),
            "mapping_policy": raw.get("mapping_policy", "primary_topic_field_id_only"),
            "description": raw.get("description", ""),
        },
        "domains": normalized_domains,
        "categories": categories,
        "field_id_to_label": field_id_to_label,
        "label_to_display": label_to_display,
        "label_to_meta": label_to_meta,
    }


def map_field_id_to_label(raw_field_id, mapping_config):
    """Map an OpenAlex field ID or URL to canonical label `oa_field_<id>` (or None)."""
    field_id = extract_openalex_short_id(raw_field_id)
    if not field_id:
        return None
    return mapping_config["field_id_to_label"].get(field_id)


# -----------------------------------------------------------------------------
# B. Abstract Reconstruction from OpenAlex Inverted Index
# -----------------------------------------------------------------------------
def reconstruct_abstract_from_inverted_index(index):
    """Reconstruct readable abstract text from OpenAlex `abstract_inverted_index`.

    Rules:
      - Returns '' for None, non-dict, or empty/invalid indexes.
      - Validates every position is a non-negative integer (rejects bool/str/float/neg).
      - Skips invalid tokens (non-str or whitespace-only).
      - On duplicate positions, deterministically keeps the first token seen.
      - On missing/gapped positions, orders present positions numerically and
        NEVER invents placeholder words.
    """
    if not isinstance(index, dict) or not index:
        return ""

    positions = {}
    for token, pos_list in index.items():
        if not isinstance(token, str):
            continue
        clean_token = token.strip()
        if not clean_token:
            continue
        if not isinstance(pos_list, (list, tuple)):
            continue

        for pos in pos_list:
            # Reject booleans (bool is subclass of int in Python), floats, strings, negatives
            if isinstance(pos, bool) or not isinstance(pos, int) or pos < 0:
                continue
            if pos not in positions:
                positions[pos] = clean_token

    if not positions:
        return ""

    ordered_words = [positions[pos] for pos in sorted(positions.keys())]
    return normalize_whitespace(" ".join(ordered_words))


# -----------------------------------------------------------------------------
# C. Record Validation & Preparation
# -----------------------------------------------------------------------------
def _compute_title_year_key(title, publication_year):
    if not title or publication_year is None:
        return None
    clean_title = _TITLE_CLEAN_RE.sub(" ", title.lower())
    clean_title = normalize_whitespace(clean_title)
    if not clean_title:
        return None
    return f"{clean_title}::{publication_year}"


def _parse_publication_year(raw_year):
    if raw_year is None or isinstance(raw_year, bool):
        return None
    try:
        year = int(raw_year)
    except (ValueError, TypeError):
        return None
    if year < 1000 or year > 2100:
        return None
    return year


def _parse_topic_score(raw_score):
    if raw_score is None or isinstance(raw_score, bool):
        return None
    try:
        val = float(raw_score)
    except (ValueError, TypeError):
        return None
    return round(val, 6)


def validate_and_prepare_openalex_work(
    raw_work,
    mapping_config,
    min_abstract_words=DEFAULT_MIN_ABSTRACT_WORDS,
    run_nltk_preprocess=False,
):
    """Validate and normalize a single raw OpenAlex work record.

    Returns `(prepared_record, None)` on success, or `(None, rejection_reason)`
    when rejected. Preserves all required OpenAlex metadata and keeps the
    reconstructed `abstract` readable and unmodified.
    """
    if not isinstance(raw_work, dict):
        return None, "invalid_record"

    work_id = normalize_openalex_work_id(raw_work.get("id"))
    if not work_id:
        return None, "missing_work_id"

    primary_topic = raw_work.get("primary_topic")
    if not isinstance(primary_topic, dict):
        return None, "missing_primary_topic"

    field_obj = primary_topic.get("field")
    if not isinstance(field_obj, dict):
        return None, "missing_primary_topic_field"

    raw_field_id = field_obj.get("id")
    field_id = extract_openalex_short_id(raw_field_id)
    if not field_id:
        return None, "missing_primary_topic_field"

    canonical_label = map_field_id_to_label(field_id, mapping_config)
    if not canonical_label:
        return None, "unknown_field_id"

    # Reconstruct readable abstract strictly from abstract_inverted_index
    inv_index = raw_work.get("abstract_inverted_index")
    if not isinstance(inv_index, dict) or not inv_index:
        return None, "missing_abstract"

    abstract = reconstruct_abstract_from_inverted_index(inv_index)
    if not abstract:
        return None, "invalid_abstract_index"

    word_count = len(abstract.split())
    if word_count < int(min_abstract_words):
        return None, "short_abstract"

    field_meta = mapping_config["label_to_meta"][canonical_label]

    domain_obj = primary_topic.get("domain") if isinstance(primary_topic.get("domain"), dict) else {}
    subfield_obj = primary_topic.get("subfield") if isinstance(primary_topic.get("subfield"), dict) else {}

    title = normalize_whitespace(raw_work.get("title") or raw_work.get("display_name") or "")
    doi = normalize_doi(raw_work.get("doi"))
    publication_year = _parse_publication_year(raw_work.get("publication_year"))
    abstract_hash = compute_abstract_fingerprint(abstract)
    title_year_key = _compute_title_year_key(title, publication_year)

    combined_for_nltk = f"{title}. {abstract}".strip(". ") if title else abstract
    processed_text = preprocess_text(combined_for_nltk) if run_nltk_preprocess else ""

    record = {
        # Keys required by existing classification_training_service & evaluation_service
        "abstract": abstract,
        "category": canonical_label,
        "category_name": field_meta["display_name"],
        # Optional NLTK representation stored strictly separately from `abstract`
        "processed_text": processed_text,
        # Full OpenAlex provenance metadata
        "openalex_work_id": work_id,
        "doi": doi or None,
        "title": title,
        "publication_year": publication_year,
        "domain_id": extract_openalex_short_id(domain_obj.get("id")) or field_meta["domain_id"],
        "domain_name": normalize_whitespace(domain_obj.get("display_name")) or field_meta["domain_name"],
        "field_id": field_id,
        "field_name": normalize_whitespace(field_obj.get("display_name")) or field_meta["display_name"],
        "subfield_id": extract_openalex_short_id(subfield_obj.get("id")) or None,
        "subfield_name": normalize_whitespace(subfield_obj.get("display_name")) or None,
        "primary_topic_id": extract_openalex_short_id(primary_topic.get("id")) or None,
        "primary_topic_name": normalize_whitespace(primary_topic.get("display_name")) or None,
        "primary_topic_score": _parse_topic_score(primary_topic.get("score")),
        "abstract_hash": abstract_hash,
        "title_year_key": title_year_key,
        "word_count": word_count,
    }
    return record, None


# -----------------------------------------------------------------------------
# D. Global Deduplication & Conservative Conflict Handling
# -----------------------------------------------------------------------------
def deduplicate_openalex_records(records):
    """Deduplicate validated OpenAlex records globally across all 26 fields.

    Identifier priority:
      1. `openalex_work_id`
      2. normalized `doi`
      3. normalized `abstract_hash`

    Conflict policy (conservative):
      - If two or more records share any of the 3 identifiers above AND have
        conflicting `category` labels, ALL records sharing that conflicting
        identifier are excluded from `deduplicated` and recorded in `conflicts`
        so no arbitrary label is ever silently assigned.

    Title + publication_year audit:
      - Detected among surviving deduplicated records purely as an audit signal;
        distinct papers are NEVER merged based solely on similar titles.
    """
    # Pass 1: gather all labels seen per identifier across the full candidate pool
    labels_by_work_id = {}
    labels_by_doi = {}
    labels_by_hash = {}

    for rec in records:
        wid = rec["openalex_work_id"]
        doi = rec.get("doi")
        ahash = rec["abstract_hash"]
        label = rec["category"]

        labels_by_work_id.setdefault(wid, set()).add(label)
        if doi:
            labels_by_doi.setdefault(doi, set()).add(label)
        labels_by_hash.setdefault(ahash, set()).add(label)

    conflicted_work_ids = {k for k, v in labels_by_work_id.items() if len(v) > 1}
    conflicted_dois = {k for k, v in labels_by_doi.items() if len(v) > 1}
    conflicted_hashes = {k for k, v in labels_by_hash.items() if len(v) > 1}

    # Pass 2: separate conflicts from exact same-label duplicates
    seen_work_ids = set()
    seen_dois = set()
    seen_hashes = set()

    deduplicated = []
    conflicts = []
    dup_counts = {
        "work_id": 0,
        "doi": 0,
        "abstract_hash": 0,
        "total": 0,
    }

    for rec in records:
        wid = rec["openalex_work_id"]
        doi = rec.get("doi")
        ahash = rec["abstract_hash"]

        conflict_reasons = []
        if wid in conflicted_work_ids:
            conflict_reasons.append("work_id")
        if doi and doi in conflicted_dois:
            conflict_reasons.append("doi")
        if ahash in conflicted_hashes:
            conflict_reasons.append("abstract_hash")

        if conflict_reasons:
            conflicts.append(
                {
                    "openalex_work_id": wid,
                    "doi": doi,
                    "category": rec["category"],
                    "conflict_on": conflict_reasons,
                }
            )
            continue

        if wid in seen_work_ids:
            dup_counts["work_id"] += 1
            dup_counts["total"] += 1
            continue
        if doi and doi in seen_dois:
            dup_counts["doi"] += 1
            dup_counts["total"] += 1
            continue
        if ahash in seen_hashes:
            dup_counts["abstract_hash"] += 1
            dup_counts["total"] += 1
            continue

        seen_work_ids.add(wid)
        if doi:
            seen_dois.add(doi)
        seen_hashes.add(ahash)
        deduplicated.append(rec)

    # Audit-only check for duplicate normalized title + publication year
    ty_counter = Counter(
        rec["title_year_key"] for rec in deduplicated if rec.get("title_year_key")
    )
    ty_duplicate_groups = sum(1 for count in ty_counter.values() if count > 1)
    ty_duplicate_records = sum(count for count in ty_counter.values() if count > 1)

    return {
        "records": deduplicated,
        "duplicate_counts": dup_counts,
        "conflicting_label_records": conflicts,
        "title_year_duplicate_audit": {
            "duplicate_groups": ty_duplicate_groups,
            "affected_records": ty_duplicate_records,
            "merged_or_removed": False,
        },
    }


# -----------------------------------------------------------------------------
# E & F. Stratified Splitting, Leakage Checks, and Dataset Report
# -----------------------------------------------------------------------------
def prepare_openalex_dataset(
    raw_records,
    mapping_config,
    test_size=DEFAULT_TEST_SIZE,
    random_seed=DEFAULT_RANDOM_SEED,
    min_abstract_words=DEFAULT_MIN_ABSTRACT_WORDS,
    max_per_field=None,
    run_nltk_preprocess=False,
):
    """Validate, deduplicate, stratified-split (80/20), and report OpenAlex works.

    Does NOT fit TF-IDF, train any model, or fabricate missing counts.
    """
    if not raw_records:
        raise AppError(
            "OpenAlex raw dataset contains 0 records.",
            status_code=400,
            code="EMPTY_DATASET",
        )

    rejection_counts = Counter()
    valid_candidates = []

    for raw_work in raw_records:
        prepared, reason = validate_and_prepare_openalex_work(
            raw_work,
            mapping_config=mapping_config,
            min_abstract_words=min_abstract_words,
            run_nltk_preprocess=run_nltk_preprocess,
        )
        if prepared is None:
            rejection_counts[reason or "invalid_record"] += 1
            continue
        valid_candidates.append(prepared)

    if not valid_candidates:
        raise AppError(
            "No valid OpenAlex records remained after validation.",
            status_code=400,
            code="NO_VALID_RECORDS",
        )

    # Global deduplication BEFORE any balancing or splitting
    dedup_result = deduplicate_openalex_records(valid_candidates)
    unique_records = dedup_result["records"]

    if not unique_records:
        raise AppError(
            "No usable OpenAlex records remained after deduplication and conflict filtering.",
            status_code=400,
            code="NO_VALID_RECORDS",
        )

    # Optional per-field balance cap applied strictly after global dedup
    capped_count = 0
    if max_per_field is not None:
        cap = int(max_per_field)
        balanced = []
        field_seen = Counter()
        for rec in unique_records:
            lbl = rec["category"]
            if field_seen[lbl] >= cap:
                capped_count += 1
                continue
            field_seen[lbl] += 1
            balanced.append(rec)
        cleaned_records = balanced
    else:
        cleaned_records = unique_records

    # Ensure every present field has at least 2 records for stratified 80/20 split
    field_counts = Counter(r["category"] for r in cleaned_records)
    if len(field_counts) < 2:
        raise AppError(
            f"Stratified splitting requires at least 2 fields; found {len(field_counts)}.",
            status_code=400,
            code="INSUFFICIENT_CLASSES",
        )

    too_small = {k: v for k, v in field_counts.items() if v < 2}
    if too_small:
        raise AppError(
            f"Cannot perform stratified split: fields with fewer than 2 records: {too_small}",
            status_code=400,
            code="INSUFFICIENT_CLASS_SAMPLES",
        )

    labels = [r["category"] for r in cleaned_records]
    try:
        train_records, test_records = train_test_split(
            cleaned_records,
            test_size=float(test_size),
            random_state=int(random_seed),
            stratify=labels,
        )
    except ValueError as exc:
        raise AppError(
            f"Stratified split failed with test_size={test_size}: {exc}",
            status_code=400,
            code="STRATIFIED_SPLIT_FAILED",
        ) from exc

    # Explicit post-split zero-leakage verification across all 3 identifiers
    train_work_ids = {r["openalex_work_id"] for r in train_records}
    test_work_ids = {r["openalex_work_id"] for r in test_records}
    work_id_overlap = train_work_ids & test_work_ids

    train_dois = {r["doi"] for r in train_records if r.get("doi")}
    test_dois = {r["doi"] for r in test_records if r.get("doi")}
    doi_overlap = train_dois & test_dois

    train_hashes = {r["abstract_hash"] for r in train_records}
    test_hashes = {r["abstract_hash"] for r in test_records}
    hash_overlap = train_hashes & test_hashes

    if work_id_overlap or doi_overlap or hash_overlap:
        raise AppError(
            "Data leakage detected across train/test splits.",
            status_code=500,
            code="DATA_LEAKAGE_DETECTED",
        )

    train_field_dist = dict(sorted(Counter(r["category"] for r in train_records).items()))
    test_field_dist = dict(sorted(Counter(r["category"] for r in test_records).items()))
    total_field_dist = dict(sorted(field_counts.items()))

    domain_counts = Counter(r["domain_name"] for r in cleaned_records)
    train_domain_counts = Counter(r["domain_name"] for r in train_records)
    test_domain_counts = Counter(r["domain_name"] for r in test_records)

    label_to_meta = mapping_config["label_to_meta"]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": mapping_config["metadata"]["dataset_source"],
        "license": mapping_config["metadata"]["license"],
        "mapping_policy": mapping_config["metadata"]["mapping_policy"],
        "min_abstract_words": int(min_abstract_words),
        "random_seed": int(random_seed),
        "test_size_ratio": float(test_size),
        "train_size_ratio": round(1.0 - float(test_size), 4),
        "nltk_preprocessed": bool(run_nltk_preprocess),
        "tfidf_fitted": False,
        "model_trained": False,
        "counts": {
            "total_raw_records": len(raw_records),
            "valid_before_dedup": len(valid_candidates),
            "invalid_records_removed": sum(rejection_counts.values()),
            "rejection_reasons": dict(sorted(rejection_counts.items())),
            "duplicates_removed": dedup_result["duplicate_counts"],
            "conflicting_label_records_removed": len(dedup_result["conflicting_label_records"]),
            "capped_by_balance_limit": capped_count,
            "final_valid_records": len(cleaned_records),
            "field_count_present": len(total_field_dist),
            "field_count_configured": len(mapping_config["label_to_meta"]),
            "domain_count_present": len(domain_counts),
            "train_count": len(train_records),
            "test_count": len(test_records),
        },
        "conflicting_label_records": dedup_result["conflicting_label_records"],
        "title_year_duplicate_audit": dedup_result["title_year_duplicate_audit"],
        "leakage_check": {
            "work_id_overlap": len(work_id_overlap),
            "doi_overlap": len(doi_overlap),
            "abstract_hash_overlap": len(hash_overlap),
            "passed": (
                len(work_id_overlap) == 0
                and len(doi_overlap) == 0
                and len(hash_overlap) == 0
            ),
        },
        "domains": {
            dom_name: {
                "total": domain_counts[dom_name],
                "train": train_domain_counts.get(dom_name, 0),
                "test": test_domain_counts.get(dom_name, 0),
            }
            for dom_name in sorted(domain_counts.keys())
        },
        "fields": {
            label: {
                "field_id": label_to_meta[label]["field_id"],
                "display_name": label_to_meta[label]["display_name"],
                "domain_id": label_to_meta[label]["domain_id"],
                "domain_name": label_to_meta[label]["domain_name"],
                "total": total_field_dist[label],
                "train": train_field_dist.get(label, 0),
                "test": test_field_dist.get(label, 0),
            }
            for label in total_field_dist
        },
    }

    return cleaned_records, train_records, test_records, report
