"""Phase 8 CLI: Reproducible arXiv Research-Paper Dataset Preparation.

Usage examples (Windows PowerShell from backend/):
  # Option A: Fetch genuine balanced abstracts via official public arXiv API (CC0)
  python ml/prepare_dataset.py --fetch-arxiv-api --per-category 150

  # Option B: Prepare from manually downloaded Kaggle Cornell-University/arxiv snapshot
  python ml/prepare_dataset.py --input data/classification/raw/arxiv-metadata-oai-snapshot.json --max-per-category 1000

Note: This script NEVER trains TF-IDF or Logistic Regression. It only acquires,
cleans, maps, deduplicates, checks leakage, and creates stratified 80/20 splits.
"""

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.services.dataset_service import (  # noqa: E402
    DEFAULT_RANDOM_SEED,
    DEFAULT_TEST_SIZE,
    load_category_mapping,
    load_raw_records,
    prepare_dataset_records,
    save_prepared_dataset,
)

DEFAULT_MAPPING_PATH = os.path.join(BASE_DIR, "data", "classification", "category_mapping.json")
DEFAULT_RAW_DIR = os.path.join(BASE_DIR, "data", "classification", "raw")
DEFAULT_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "classification", "processed")

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def fetch_from_arxiv_api(mapping_config, per_category=150, output_path=None, delay_seconds=3.0):
    """Politely fetch genuine arXiv paper metadata & abstracts from export.arxiv.org.

    Respects arXiv API guidelines (single connection, >=3s delay between requests).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    records = []
    categories = mapping_config["categories"]

    for idx, (label, spec) in enumerate(categories.items(), start=1):
        code = (spec.get("arxiv_codes") or [label])[0]
        params = urllib.parse.urlencode(
            {
                "search_query": f"cat:{code}",
                "start": 0,
                "max_results": per_category,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
        )
        url = f"https://export.arxiv.org/api/query?{params}"
        print(f"[{idx}/{len(categories)}] Fetching up to {per_category} real papers for {code}...")

        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ScholarIndex-FinalYearProject/1.0 (academic research)"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            xml_bytes = resp.read()

        root = ET.fromstring(xml_bytes)
        entries = root.findall("atom:entry", ATOM_NS)
        print(f"    -> received {len(entries)} entries for {code}")

        for entry in entries:
            entry_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
            paper_id = entry_id.rsplit("/", 1)[-1] if entry_id else ""
            title = (entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").strip()
            abstract = (entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").strip()

            primary_el = entry.find("arxiv:primary_category", ATOM_NS)
            primary_term = primary_el.attrib.get("term", "") if primary_el is not None else ""
            all_terms = [
                el.attrib.get("term", "")
                for el in entry.findall("atom:category", ATOM_NS)
                if el.attrib.get("term")
            ]
            # Put primary category FIRST so primary-category mapping is exact
            ordered_cats = []
            if primary_term:
                ordered_cats.append(primary_term)
            for term in all_terms:
                if term != primary_term:
                    ordered_cats.append(term)

            records.append(
                {
                    "id": paper_id,
                    "title": title,
                    "abstract": abstract,
                    "categories": " ".join(ordered_cats),
                }
            )

        if idx < len(categories) and delay_seconds > 0:
            time.sleep(delay_seconds)

    with open(output_path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Saved {len(records)} raw arXiv records to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Prepare genuine arXiv abstracts dataset.")
    parser.add_argument("--input", default=None, help="Path to local JSONL/JSON/CSV arXiv dataset.")
    parser.add_argument("--fetch-arxiv-api", action="store_true", help="Fetch real abstracts via official arXiv API.")
    parser.add_argument("--per-category", type=int, default=150, help="Papers to fetch per category when using API.")
    parser.add_argument("--max-per-category", type=int, default=None, help="Optional cap per class for balanced subsets.")
    parser.add_argument("--max-raw-records", type=int, default=None, help="Optional cap when scanning huge Kaggle snapshot.")
    parser.add_argument("--mapping", default=DEFAULT_MAPPING_PATH, help="Category mapping JSON path.")
    parser.add_argument("--output-dir", default=DEFAULT_PROCESSED_DIR, help="Output directory for prepared splits.")
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE, help="Stratified test ratio (default 0.2).")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="Fixed random seed (default 42).")
    parser.add_argument("--reject-ambiguous", action="store_true", help="Drop papers cross-listed across multiple target classes.")
    parser.add_argument("--skip-nltk", action="store_true", help="Skip NLTK processed_text generation.")
    args = parser.parse_args()

    mapping_config = load_category_mapping(args.mapping)

    if args.fetch_arxiv_api:
        raw_path = os.path.join(DEFAULT_RAW_DIR, "arxiv_api_raw.jsonl")
        input_path = fetch_from_arxiv_api(
            mapping_config,
            per_category=args.per_category,
            output_path=raw_path,
        )
    elif args.input:
        input_path = args.input
    else:
        parser.error("Provide either --input <file> or --fetch-arxiv-api.")

    print(f"Loading raw records from: {input_path}")
    raw_records = load_raw_records(input_path, max_raw_records=args.max_raw_records)

    print("Cleaning, mapping categories, deduplicating, and creating stratified 80/20 split...")
    cleaned, train_split, test_split, report = prepare_dataset_records(
        raw_records,
        mapping_config=mapping_config,
        test_size=args.test_size,
        random_seed=args.seed,
        max_per_category=args.max_per_category,
        reject_ambiguous_multi=args.reject_ambiguous,
        run_nltk_preprocess=not args.skip_nltk,
    )

    save_prepared_dataset(args.output_dir, cleaned, train_split, test_split, report)

    print("\n=== DATASET PREPARATION REPORT ===")
    print(json.dumps(report, indent=2))
    print(f"\nSaved cleaned dataset, train/test splits, and report to: {args.output_dir}")


if __name__ == "__main__":
    main()
