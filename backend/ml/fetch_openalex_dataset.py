"""Step 3 CLI: Resumable OpenAlex Works Collector (26 academic fields).

Usage examples (Windows PowerShell from backend/):
  # Preview planned requests without network calls or file creation:
  python ml/fetch_openalex_dataset.py --field-id 17 --dry-run

  # Collect one field later (live API):
  python ml/fetch_openalex_dataset.py --field-id 17 --per-field 500 --resume

  # Collect all 26 fields later (live API):
  python ml/fetch_openalex_dataset.py --per-field 500 --per-page 200 --resume

Important:
  - Uses Python standard library `urllib` only (no extra dependencies).
  - Preserves original raw OpenAlex JSON records (including `abstract_inverted_index`).
  - Writes each successful API page to disk (fsync) BEFORE updating its checkpoint.
  - Never fabricates or duplicates papers if a field cannot reach the target.
"""

import argparse
from datetime import datetime, timezone
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.services.openalex_dataset_service import (  # noqa: E402
    DEFAULT_MIN_ABSTRACT_WORDS,
    load_openalex_field_mapping,
    validate_and_prepare_openalex_work,
)

OPENALEX_WORKS_ENDPOINT = "https://api.openalex.org/works"
OPENALEX_SELECT_FIELDS = (
    "id,doi,title,display_name,publication_year,abstract_inverted_index,primary_topic"
)
DEFAULT_MAPPING_PATH = os.path.join(
    BASE_DIR, "data", "openalex_classification", "field_mapping.json"
)
DEFAULT_RAW_DIR = os.path.join(BASE_DIR, "data", "openalex_classification", "raw")
DEFAULT_ENV_PATH = os.path.join(BASE_DIR, ".env")
DEFAULT_USER_AGENT = "ScholarIndex-OpenAlexCollector/1.0 (academic research; Python urllib)"
RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
_PLACEHOLDER_KEY_MARKERS = ("your-openalex-api-key", "your_openalex_api_key", "placeholder", "changeme")


def get_openalex_api_key(env_path=None):
    """Read OPENALEX_API_KEY from environment (or backend/.env) without logging it.

    Returns the trimmed key string if present and non-placeholder, else None.
    """
    resolved_env_path = DEFAULT_ENV_PATH if env_path is None else env_path
    raw_key = os.environ.get("OPENALEX_API_KEY")
    if not raw_key and resolved_env_path and os.path.isfile(resolved_env_path):
        try:
            from dotenv import dotenv_values

            env_vals = dotenv_values(resolved_env_path)
            raw_key = env_vals.get("OPENALEX_API_KEY")
        except Exception:
            raw_key = None

    if not raw_key or not isinstance(raw_key, str):
        return None
    cleaned = raw_key.strip()
    if not cleaned:
        return None
    if any(marker in cleaned.lower() for marker in _PLACEHOLDER_KEY_MARKERS):
        return None
    return cleaned


def build_openalex_works_url(field_id, cursor="*", per_page=200):
    """Construct the official OpenAlex Works API URL for cursor pagination."""
    params = urllib.parse.urlencode(
        {
            "filter": f"primary_topic.field.id:{field_id},has_abstract:true",
            "select": OPENALEX_SELECT_FIELDS,
            "per-page": int(per_page),
            "cursor": cursor,
        }
    )
    return f"{OPENALEX_WORKS_ENDPOINT}?{params}"


def atomic_write_json(target_path, payload):
    """Write JSON atomically using a temporary file in the same directory."""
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


def load_checkpoint(checkpoint_path):
    """Load an existing field checkpoint JSON, or return None if absent."""
    if not os.path.isfile(checkpoint_path):
        return None
    with open(checkpoint_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else None


def load_seen_identifiers_from_jsonl(jsonl_path, mapping_config, min_abstract_words):
    """Scan existing raw field JSONL to prevent duplicate writes when resuming."""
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
            prepared, _ = validate_and_prepare_openalex_work(
                raw_work,
                mapping_config=mapping_config,
                min_abstract_words=min_abstract_words,
                run_nltk_preprocess=False,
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


def append_raw_records_jsonl(jsonl_path, raw_records):
    """Append raw OpenAlex JSON records and flush/fsync before checkpoint updates."""
    if not raw_records:
        return
    os.makedirs(os.path.dirname(os.path.abspath(jsonl_path)), exist_ok=True)
    with open(jsonl_path, "a", encoding="utf-8") as fh:
        for rec in raw_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _parse_retry_after(headers):
    if not headers:
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        seconds = float(str(raw).strip())
        return max(0.0, min(seconds, 120.0))
    except (ValueError, TypeError):
        return None


def fetch_json_with_retries(
    url,
    timeout=45.0,
    max_retries=5,
    user_agent=DEFAULT_USER_AGENT,
    api_key=None,
    urlopen_fn=None,
    sleep_fn=None,
):
    """Fetch JSON via urllib with Bearer auth and bounded backoff on 429 & 5xx.

    Never prints, logs, or includes `api_key` in URLs or raised error messages.
    """
    do_open = urlopen_fn or urllib.request.urlopen
    do_sleep = sleep_fn or time.sleep
    headers = {
        "User-Agent": user_agent,
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    req = urllib.request.Request(url, headers=headers)

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            with do_open(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
            payload = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(payload, dict):
                raise RuntimeError("OpenAlex API returned a non-object JSON response.")
            return payload
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            if status == 401:
                raise RuntimeError(
                    "OpenAlex API request failed with HTTP 401 (Unauthorized). "
                    "Verify that OPENALEX_API_KEY is valid in your environment or backend/.env."
                ) from None
            retryable = status in RETRYABLE_HTTP_CODES
            last_error = RuntimeError(f"OpenAlex API HTTP {status}")
            if not retryable or attempt >= max_retries:
                raise RuntimeError(
                    f"OpenAlex API request failed with HTTP {status} "
                    f"after {attempt + 1} attempt(s)."
                ) from None
            retry_after = _parse_retry_after(getattr(exc, "headers", None))
            wait_seconds = retry_after if retry_after is not None else min(60.0, float(2 ** attempt))
            do_sleep(wait_seconds)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt >= max_retries:
                raise RuntimeError(
                    f"OpenAlex API request failed ({type(exc).__name__}) "
                    f"after {attempt + 1} attempt(s)."
                ) from None
            wait_seconds = min(60.0, float(2 ** attempt))
            do_sleep(wait_seconds)

    raise RuntimeError(f"OpenAlex API request failed: {last_error}")


def collect_field(
    field_id,
    mapping_config,
    raw_dir,
    per_field=500,
    per_page=200,
    timeout=45.0,
    delay=1.0,
    max_retries=5,
    resume=False,
    min_abstract_words=DEFAULT_MIN_ABSTRACT_WORDS,
    api_key=None,
    urlopen_fn=None,
    sleep_fn=None,
):
    """Collect up to `per_field` valid unique raw works for a single OpenAlex field."""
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

    if resume:
        existing_cp = load_checkpoint(checkpoint_path)
        if existing_cp:
            if existing_cp.get("status") in {"completed", "exhausted"}:
                return {
                    "field_id": field_id,
                    "display_name": display_name,
                    "status": f"skipped_{existing_cp['status']}",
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

        seen_work_ids, seen_dois, seen_hashes, valid_count = load_seen_identifiers_from_jsonl(
            jsonl_path, mapping_config, min_abstract_words
        )
        if valid_count >= per_field:
            cp_payload = {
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
        # Fresh run for this field: clear previous JSONL & checkpoint cleanly
        seen_work_ids, seen_dois, seen_hashes, valid_count = set(), set(), set(), 0
        if os.path.isfile(jsonl_path):
            os.remove(jsonl_path)

    status = "in_progress"
    first_request = True

    while valid_count < per_field:
        if not first_request and delay > 0:
            do_sleep(delay)
        first_request = False

        url = build_openalex_works_url(field_id, cursor=cursor, per_page=per_page)
        payload = fetch_json_with_retries(
            url,
            timeout=timeout,
            max_retries=max_retries,
            api_key=api_key,
            urlopen_fn=urlopen_fn,
            sleep_fn=do_sleep,
        )

        results = payload.get("results")
        if not isinstance(results, list):
            raise RuntimeError(
                f"Unexpected OpenAlex response for field {field_id}: missing 'results' list."
            )

        meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
        next_cursor = meta.get("next_cursor")
        pages_fetched += 1

        accepted_raw = []
        for raw_work in results:
            raw_seen_total += 1
            prepared, _ = validate_and_prepare_openalex_work(
                raw_work,
                mapping_config=mapping_config,
                min_abstract_words=min_abstract_words,
                run_nltk_preprocess=False,
            )
            if prepared is None:
                rejected_total += 1
                continue

            # Safety guard: ensure record belongs to the requested field
            if prepared["field_id"] != str(field_id):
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
            # Preserve ORIGINAL raw OpenAlex JSON (including abstract_inverted_index)
            accepted_raw.append(raw_work)
            valid_count += 1

            if valid_count >= per_field:
                break

        # 1. Persist accepted raw works (flush + fsync) BEFORE advancing checkpoint
        append_raw_records_jsonl(jsonl_path, accepted_raw)

        # Determine termination condition honestly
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

        # 2. Atomically persist checkpoint
        cp_payload = {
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
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(checkpoint_path, cp_payload)

        if status in {"completed", "exhausted"}:
            break

        cursor = saved_next_cursor

    return {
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


def resolve_target_field_ids(mapping_config, requested_field_id=None):
    """Return ordered list of field IDs to process, validating optional filter."""
    available = sorted(mapping_config["field_id_to_label"].keys(), key=lambda x: int(x))
    if requested_field_id is None or str(requested_field_id).strip() == "":
        return available

    cleaned = str(requested_field_id).strip()
    if cleaned not in mapping_config["field_id_to_label"]:
        raise ValueError(
            f"Field ID '{cleaned}' is not in field_mapping.json. "
            f"Valid IDs: {', '.join(available)}"
        )
    return [cleaned]


def print_dry_run_plan(field_ids, mapping_config, raw_dir, per_field, per_page, api_key_configured=False):
    """Display planned OpenAlex requests without making network calls or writing files."""
    print("=== OPENALEX COLLECTOR DRY-RUN (NO NETWORK CALLS, NO FILES CREATED) ===")
    print(f"OPENALEX_API_KEY configured: {bool(api_key_configured)} (auth via Authorization Bearer header)")
    print(f"Fields planned: {len(field_ids)}")
    print(f"Target valid unique records per field: {per_field} (max total: {len(field_ids) * per_field})")
    print(f"Page size (per-page): {per_page}")
    print(f"Raw output dir: {raw_dir}")
    print(f"Checkpoints dir: {os.path.join(raw_dir, 'checkpoints')}")
    print()

    for fid in field_ids:
        label = mapping_config["field_id_to_label"][fid]
        display_name = mapping_config["label_to_display"][label]
        initial_url = build_openalex_works_url(fid, cursor="*", per_page=per_page)
        print(f"- Field {fid} ({label} | {display_name})")
        print(f"  Initial URL: {initial_url}")
        print(f"  Output JSONL: {os.path.join(raw_dir, f'field_{fid}.jsonl')}")
        print(f"  Checkpoint:   {os.path.join(raw_dir, 'checkpoints', f'field_{fid}.json')}")


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Collect valid unique OpenAlex research paper abstracts across 26 fields."
    )
    parser.add_argument("--per-field", type=int, default=500, help="Target valid unique records per field (default 500).")
    parser.add_argument("--per-page", type=int, default=200, help="API page size, 1..200 (default 200).")
    parser.add_argument("--timeout", type=float, default=45.0, help="HTTP request timeout in seconds (default 45).")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between requests in seconds (default 1.0).")
    parser.add_argument("--max-retries", type=int, default=5, help="Max retries for HTTP 429/5xx (default 5).")
    parser.add_argument("--field-id", default=None, help="Optional single OpenAlex field ID (e.g., 17).")
    parser.add_argument("--dry-run", action="store_true", help="Show planned requests without downloading.")
    parser.add_argument("--resume", action="store_true", help="Resume from saved field checkpoints.")
    parser.add_argument("--mapping", default=DEFAULT_MAPPING_PATH, help="Path to field_mapping.json.")
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR, help="Directory for raw field JSONL and checkpoints.")
    parser.add_argument(
        "--min-abstract-words",
        type=int,
        default=DEFAULT_MIN_ABSTRACT_WORDS,
        help="Minimum word count required for reconstructed abstracts (default 10).",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.per_field < 1:
        parser.error("--per-field must be >= 1.")
    if args.per_page < 1 or args.per_page > 200:
        parser.error("--per-page must be between 1 and 200.")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0.")
    if args.delay < 0:
        parser.error("--delay must be >= 0.")
    if args.max_retries < 0:
        parser.error("--max-retries must be >= 0.")

    mapping_config = load_openalex_field_mapping(args.mapping)
    try:
        field_ids = resolve_target_field_ids(mapping_config, args.field_id)
    except ValueError as exc:
        parser.error(str(exc))

    api_key = get_openalex_api_key()

    if args.dry_run:
        print_dry_run_plan(
            field_ids=field_ids,
            mapping_config=mapping_config,
            raw_dir=args.raw_dir,
            per_field=args.per_field,
            per_page=args.per_page,
            api_key_configured=bool(api_key),
        )
        return 0

    if not api_key:
        print(
            "ERROR: OPENALEX_API_KEY is not set. "
            "OpenAlex requires an API key for cursor pagination. "
            "Add OPENALEX_API_KEY to backend/.env or your environment and retry.",
            file=sys.stderr,
        )
        return 1

    summaries = []
    for idx, fid in enumerate(field_ids, start=1):
        label = mapping_config["field_id_to_label"][fid]
        name = mapping_config["label_to_display"][label]
        print(f"[{idx}/{len(field_ids)}] Collecting field {fid} ({name})...")
        summary = collect_field(
            field_id=fid,
            mapping_config=mapping_config,
            raw_dir=args.raw_dir,
            per_field=args.per_field,
            per_page=args.per_page,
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
            f"pages={summary['pages_fetched']}"
        )

    total_collected = sum(s["valid_unique_count"] for s in summaries)
    print("\n=== COLLECTION SUMMARY ===")
    print(json.dumps({"fields_processed": len(summaries), "total_valid_unique": total_collected, "fields": summaries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
