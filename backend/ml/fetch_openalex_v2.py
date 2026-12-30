"""Phase B CLI: Resumable OpenAlex Version 2 Works Collector (2018-2026, non-retracted).

Completely separate from v1 (`fetch_openalex_dataset.py`). Never writes to
`data/openalex_classification/`. Reuses read-only auth, retry, atomic checkpoint,
and JSONL helpers from `ml.fetch_openalex_dataset`.

Usage (Windows PowerShell from backend/):
  python ml/fetch_openalex_v2.py --per-field 1000 --resume
  python ml/fetch_openalex_v2.py --field-id 27 --per-field 1000 --dry-run
"""

import argparse
from datetime import datetime, timezone
import json
import os
import sys
import time
import urllib.parse

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.services.openalex_dataset_service import (  # noqa: E402
    DEFAULT_MIN_ABSTRACT_WORDS,
    load_openalex_field_mapping,
)
from app.services.openalex_v2_dataset_service import (  # noqa: E402
    DEFAULT_V2_YEAR_FROM,
    DEFAULT_V2_YEAR_TO,
    validate_and_prepare_openalex_v2_work,
)
from ml.fetch_openalex_dataset import (  # noqa: E402
    OPENALEX_WORKS_ENDPOINT,
    append_raw_records_jsonl,
    atomic_write_json,
    fetch_json_with_retries,
    get_openalex_api_key,
    load_checkpoint,
    resolve_target_field_ids,
)

OPENALEX_V2_SELECT_FIELDS = (
    "id,doi,title,display_name,publication_year,abstract_inverted_index,"
    "primary_topic,primary_location,is_retracted"
)
DEFAULT_MAPPING_PATH = os.path.join(
    BASE_DIR, "data", "openalex_classification", "field_mapping.json"
)
DEFAULT_V2_RAW_DIR = os.path.join(
    BASE_DIR, "data", "openalex_classification_v2", "raw"
)


def build_openalex_v2_works_url(
    field_id,
    cursor="*",
    per_page=200,
    year_from=DEFAULT_V2_YEAR_FROM,
    year_to=DEFAULT_V2_YEAR_TO,
    exclude_retracted=True,
    include_source_fields=True,
):
    """Construct the OpenAlex v2 Works API URL with year and retraction filters."""
    filter_parts = [
        f"primary_topic.field.id:{field_id}",
        "has_abstract:true",
    ]
    if year_from is not None and year_to is not None:
        filter_parts.append(f"publication_year:{int(year_from)}-{int(year_to)}")
    elif year_from is not None:
        filter_parts.append(f"publication_year:>{int(year_from) - 1}")
    elif year_to is not None:
        filter_parts.append(f"publication_year:<{int(year_to) + 1}")
    if exclude_retracted:
        filter_parts.append("is_retracted:false")

    select_fields = (
        OPENALEX_V2_SELECT_FIELDS
        if include_source_fields
        else "id,doi,title,display_name,publication_year,abstract_inverted_index,primary_topic,is_retracted"
    )
    params = urllib.parse.urlencode(
        {
            "filter": ",".join(filter_parts),
            "select": select_fields,
            "per-page": int(per_page),
            "cursor": cursor,
        }
    )
    return f"{OPENALEX_WORKS_ENDPOINT}?{params}"


def load_seen_v2_identifiers_from_jsonl(
    jsonl_path,
    mapping_config,
    min_abstract_words,
    year_from,
    year_to,
    reject_retracted=True,
):
    """Scan existing v2 raw field JSONL to avoid duplicates when resuming."""
    seen_work_ids = set()
    seen_dois = set()
    seen_hashes = set()
    valid_count = 0

    if not os.path.isfile(jsonl_path):
        return seen_work_ids, seen_dois, seen_hashes, 0

    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw_work = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            prepared, _ = validate_and_prepare_openalex_v2_work(
                raw_work,
                mapping_config=mapping_config,
                min_abstract_words=min_abstract_words,
                year_from=year_from,
                year_to=year_to,
                reject_retracted=reject_retracted,
            )
            if prepared is None:
                continue
            wid = prepared["openalex_work_id"]
            doi = prepared.get("doi")
            ahash = prepared["abstract_hash"]
            if wid in seen_work_ids or (doi and doi in seen_dois) or ahash in seen_hashes:
                continue
            seen_work_ids.add(wid)
            if doi:
                seen_dois.add(doi)
            seen_hashes.add(ahash)
            valid_count += 1

    return seen_work_ids, seen_dois, seen_hashes, valid_count


def collect_v2_field(
    field_id,
    mapping_config,
    raw_dir,
    per_field=1000,
    per_page=200,
    year_from=DEFAULT_V2_YEAR_FROM,
    year_to=DEFAULT_V2_YEAR_TO,
    exclude_retracted=True,
    timeout=45.0,
    delay=0.35,
    max_retries=5,
    resume=False,
    min_abstract_words=DEFAULT_MIN_ABSTRACT_WORDS,
    api_key=None,
    urlopen_fn=None,
    sleep_fn=None,
):
    """Collect up to `per_field` valid unique v2 works for one OpenAlex field."""
    if field_id not in mapping_config["field_id_to_label"]:
        raise ValueError(f"Unknown OpenAlex field_id: '{field_id}'")

    label = mapping_config["field_id_to_label"][field_id]
    display_name = mapping_config["label_to_display"][label]
    do_sleep = sleep_fn or time.sleep

    jsonl_path = os.path.join(raw_dir, f"field_{field_id}.jsonl")
    checkpoint_path = os.path.join(raw_dir, "checkpoints", f"field_{field_id}.json")

    cursor = "*"
    pages_fetched = 0
    raw_seen_total = 0
    rejected_total = 0
    duplicates_total = 0
    last_error = None

    if resume:
        existing_cp = load_checkpoint(checkpoint_path)
        if existing_cp:
            cp_status = existing_cp.get("status")
            if cp_status in {"completed", "exhausted"}:
                if int(existing_cp.get("valid_unique_count", 0)) >= per_field or cp_status == "exhausted":
                    return {
                        "field_id": field_id,
                        "display_name": display_name,
                        "status": f"skipped_{cp_status}",
                        "valid_unique_count": int(existing_cp.get("valid_unique_count", 0)),
                        "target_per_field": int(per_field),
                        "pages_fetched": int(existing_cp.get("pages_fetched", 0)),
                    }
            saved_cursor = existing_cp.get("next_cursor")
            if isinstance(saved_cursor, str) and saved_cursor.strip():
                cursor = saved_cursor.strip()
            pages_fetched = int(existing_cp.get("pages_fetched", 0))
            raw_seen_total = int(existing_cp.get("raw_results_seen", 0))
            rejected_total = int(existing_cp.get("rejected_count", 0))
            duplicates_total = int(existing_cp.get("duplicates_skipped", 0))

        seen_work_ids, seen_dois, seen_hashes, valid_count = load_seen_v2_identifiers_from_jsonl(
            jsonl_path, mapping_config, min_abstract_words, year_from, year_to, reject_retracted=exclude_retracted
        )
        if valid_count >= per_field:
            cp_payload = {
                "dataset_version": "v2",
                "field_id": field_id,
                "label": label,
                "display_name": display_name,
                "status": "completed",
                "target_per_field": int(per_field),
                "valid_unique_count": valid_count,
                "next_cursor": cursor,
                "pages_fetched": pages_fetched,
                "raw_results_seen": raw_seen_total,
                "rejected_count": rejected_total,
                "duplicates_skipped": duplicates_total,
                "year_from": year_from,
                "year_to": year_to,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            atomic_write_json(checkpoint_path, cp_payload)
            return {
                "field_id": field_id,
                "display_name": display_name,
                "status": "completed",
                "valid_unique_count": valid_count,
                "target_per_field": int(per_field),
                "pages_fetched": pages_fetched,
            }
    else:
        seen_work_ids, seen_dois, seen_hashes, valid_count = set(), set(), set(), 0
        if os.path.isfile(jsonl_path):
            os.remove(jsonl_path)

    status = "in_progress"
    first_request = True

    while valid_count < per_field:
        if not first_request and delay > 0:
            do_sleep(delay)
        first_request = False

        url = build_openalex_v2_works_url(
            field_id,
            cursor=cursor,
            per_page=per_page,
            year_from=year_from,
            year_to=year_to,
            exclude_retracted=exclude_retracted,
        )
        try:
            payload = fetch_json_with_retries(
                url,
                timeout=timeout,
                max_retries=max_retries,
                api_key=api_key,
                urlopen_fn=urlopen_fn,
                sleep_fn=do_sleep,
            )
        except Exception as exc:
            status = "error"
            last_error = str(exc)
            cp_payload = {
                "dataset_version": "v2",
                "field_id": field_id,
                "label": label,
                "display_name": display_name,
                "status": "error",
                "target_per_field": int(per_field),
                "valid_unique_count": valid_count,
                "next_cursor": cursor,
                "pages_fetched": pages_fetched,
                "raw_results_seen": raw_seen_total,
                "rejected_count": rejected_total,
                "duplicates_skipped": duplicates_total,
                "year_from": year_from,
                "year_to": year_to,
                "last_error": last_error,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            atomic_write_json(checkpoint_path, cp_payload)
            break

        results = payload.get("results")
        if not isinstance(results, list):
            status = "error"
            last_error = f"Unexpected OpenAlex response for field {field_id}: missing 'results' list."
            break

        meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
        next_cursor = meta.get("next_cursor")
        pages_fetched += 1

        accepted_raw = []
        for raw_work in results:
            raw_seen_total += 1
            prepared, _ = validate_and_prepare_openalex_v2_work(
                raw_work,
                mapping_config=mapping_config,
                min_abstract_words=min_abstract_words,
                year_from=year_from,
                year_to=year_to,
                reject_retracted=exclude_retracted,
            )
            if prepared is None or prepared["field_id"] != str(field_id):
                rejected_total += 1
                continue

            wid = prepared["openalex_work_id"]
            doi = prepared.get("doi")
            ahash = prepared["abstract_hash"]

            if wid in seen_work_ids or (doi and doi in seen_dois) or ahash in seen_hashes:
                duplicates_total += 1
                continue

            seen_work_ids.add(wid)
            if doi:
                seen_dois.add(doi)
            seen_hashes.add(ahash)
            accepted_raw.append(raw_work)
            valid_count += 1
            if valid_count >= per_field:
                break

        # Persist raw records (fsync) BEFORE updating checkpoint
        append_raw_records_jsonl(jsonl_path, accepted_raw)

        cursor_exhausted = (
            not results
            or not isinstance(next_cursor, str)
            or not next_cursor.strip()
            or next_cursor.strip() == cursor
        )
        if valid_count >= per_field:
            status = "completed"
        elif cursor_exhausted:
            status = "exhausted"
        else:
            status = "in_progress"

        saved_next_cursor = next_cursor.strip() if isinstance(next_cursor, str) and next_cursor.strip() else None

        cp_payload = {
            "dataset_version": "v2",
            "field_id": field_id,
            "label": label,
            "display_name": display_name,
            "status": status,
            "target_per_field": int(per_field),
            "valid_unique_count": valid_count,
            "next_cursor": saved_next_cursor,
            "pages_fetched": pages_fetched,
            "raw_results_seen": raw_seen_total,
            "rejected_count": rejected_total,
            "duplicates_skipped": duplicates_total,
            "year_from": year_from,
            "year_to": year_to,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(checkpoint_path, cp_payload)

        if status in {"completed", "exhausted"}:
            break
        cursor = saved_next_cursor

    result = {
        "field_id": field_id,
        "display_name": display_name,
        "status": status,
        "valid_unique_count": valid_count,
        "target_per_field": int(per_field),
        "pages_fetched": pages_fetched,
        "raw_results_seen": raw_seen_total,
        "rejected_count": rejected_total,
        "duplicates_skipped": duplicates_total,
    }
    if last_error:
        result["last_error"] = last_error
    return result


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Collect OpenAlex v2 research paper abstracts (2018-2026, non-retracted)."
    )
    parser.add_argument("--per-field", type=int, default=1000, help="Target valid unique records per field (default 1000).")
    parser.add_argument("--per-page", type=int, default=200, help="API page size, 1..200 (default 200).")
    parser.add_argument("--year-from", type=int, default=DEFAULT_V2_YEAR_FROM, help="Start publication year (default 2018).")
    parser.add_argument("--year-to", type=int, default=DEFAULT_V2_YEAR_TO, help="End publication year (default 2026).")
    parser.add_argument("--timeout", type=float, default=45.0, help="HTTP request timeout in seconds (default 45).")
    parser.add_argument("--delay", type=float, default=0.35, help="Delay between requests in seconds (default 0.35).")
    parser.add_argument("--max-retries", type=int, default=5, help="Max retries for HTTP 429/5xx (default 5).")
    parser.add_argument("--field-id", default=None, help="Optional single OpenAlex field ID (e.g., 27).")
    parser.add_argument("--dry-run", action="store_true", help="Print planned URLs without making requests.")
    parser.add_argument("--resume", action="store_true", help="Resume from saved field checkpoints.")
    parser.add_argument("--mapping", default=DEFAULT_MAPPING_PATH, help="Path to field_mapping.json.")
    parser.add_argument("--raw-dir", default=DEFAULT_V2_RAW_DIR, help="Output directory for v2 raw JSONL and checkpoints.")
    parser.add_argument("--min-abstract-words", type=int, default=DEFAULT_MIN_ABSTRACT_WORDS)
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.per_field < 1:
        parser.error("--per-field must be >= 1.")
    if args.per_page < 1 or args.per_page > 200:
        parser.error("--per-page must be between 1 and 200.")
    if args.year_from > args.year_to:
        parser.error("--year-from must be <= --year-to.")

    mapping_config = load_openalex_field_mapping(args.mapping)
    field_ids = resolve_target_field_ids(mapping_config, args.field_id)
    api_key = get_openalex_api_key()

    if args.dry_run:
        print("=== OPENALEX V2 COLLECTOR DRY-RUN ===")
        print(f"OPENALEX_API_KEY configured: {bool(api_key)}")
        print(f"Year filter: {args.year_from}-{args.year_to} | exclude_retracted=True")
        print(f"Fields planned: {len(field_ids)} | Target/field: {args.per_field}")
        print(f"Raw output dir: {args.raw_dir}")
        for fid in field_ids[:3]:
            print(f"  Sample field {fid}: {build_openalex_v2_works_url(fid, per_page=args.per_page, year_from=args.year_from, year_to=args.year_to)}")
        return 0

    if not api_key:
        print("ERROR: OPENALEX_API_KEY is not configured.", file=sys.stderr)
        return 1

    summaries = []
    for idx, fid in enumerate(field_ids, start=1):
        label = mapping_config["field_id_to_label"][fid]
        name = mapping_config["label_to_display"][label]
        print(f"[{idx}/{len(field_ids)}] Field {fid} ({name})...", flush=True)
        summary = collect_v2_field(
            field_id=fid,
            mapping_config=mapping_config,
            raw_dir=args.raw_dir,
            per_field=args.per_field,
            per_page=args.per_page,
            year_from=args.year_from,
            year_to=args.year_to,
            timeout=args.timeout,
            delay=args.delay,
            max_retries=args.max_retries,
            resume=args.resume,
            min_abstract_words=args.min_abstract_words,
            api_key=api_key,
        )
        summaries.append(summary)
        print(
            f"    -> status={summary['status']} | "
            f"valid_unique={summary['valid_unique_count']}/{summary['target_per_field']} | "
            f"pages={summary['pages_fetched']}",
            flush=True,
        )

    total = sum(s["valid_unique_count"] for s in summaries)
    errored = [s["field_id"] for s in summaries if s["status"] == "error"]
    print("\n=== OPENALEX V2 COLLECTION SUMMARY ===")
    print(
        json.dumps(
            {
                "fields_processed": len(summaries),
                "total_valid_unique": total,
                "errored_fields": errored,
            },
            indent=2,
        )
    )
    return 1 if errored else 0


if __name__ == "__main__":
    raise SystemExit(main())
