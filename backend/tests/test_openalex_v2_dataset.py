"""Synthetic unit tests for OpenAlex Version 2 dataset pipeline (Phase B)."""

import json
import os
import urllib.parse

import pytest

from app.services.openalex_v2_dataset_service import (
    compute_v1_overlap_report,
    deduplicate_and_quarantine_v2,
    extract_primary_source_metadata,
    generate_v2_distribution_charts,
    prepare_openalex_v2_dataset,
    split_v2_stratified_70_15_15,
    validate_and_prepare_openalex_v2_work,
    verify_split_zero_leakage,
)
from app.utils.errors import AppError
from ml.fetch_openalex_v2 import build_openalex_v2_works_url


def _synthetic_mapping():
    return {
        "metadata": {"dataset_source": "synthetic"},
        "domains": {
            "1": {"domain_id": "1", "display_name": "Physical Sciences"},
            "4": {"domain_id": "4", "display_name": "Health Sciences"},
        },
        "categories": {
            "oa_field_17": {"field_id": "17", "display_name": "Computer Science", "domain_id": "1", "domain_name": "Physical Sciences"},
            "oa_field_27": {"field_id": "27", "display_name": "Medicine", "domain_id": "4", "domain_name": "Health Sciences"},
        },
        "field_id_to_label": {"17": "oa_field_17", "27": "oa_field_27"},
        "label_to_display": {"oa_field_17": "Computer Science", "oa_field_27": "Medicine"},
        "label_to_meta": {
            "oa_field_17": {
                "field_id": "17",
                "display_name": "Computer Science",
                "domain_id": "1",
                "domain_name": "Physical Sciences",
            },
            "oa_field_27": {
                "field_id": "27",
                "display_name": "Medicine",
                "domain_id": "4",
                "domain_name": "Health Sciences",
            },
        },
    }


def _make_work(wid, field_id, year=2022, doi=None, words=None, is_retracted=False, source_name="Journal A"):
    text_words = words or [
        "clinical", "study", "evaluating", "novel", "machine",
        "learning", "algorithms", "across", "patient", "cohorts",
        f"sample{wid}", "results",
    ]
    inv = {}
    for idx, w in enumerate(text_words):
        inv.setdefault(w, []).append(idx)
    return {
        "id": f"https://openalex.org/W{wid}",
        "doi": f"https://doi.org/{doi}" if doi else f"https://doi.org/10.1000/test.{wid}",
        "title": f"Paper Title {wid}",
        "publication_year": year,
        "is_retracted": is_retracted,
        "abstract_inverted_index": inv,
        "primary_topic": {
            "id": f"https://openalex.org/T{wid}",
            "display_name": "Topic Name",
            "score": 0.91,
            "subfield": {"id": "https://openalex.org/subfields/1702", "display_name": "Subfield"},
            "field": {"id": f"https://openalex.org/fields/{field_id}", "display_name": "Field"},
            "domain": {"id": "https://openalex.org/domains/1", "display_name": "Domain"},
        },
        "primary_location": {
            "source": {
                "id": "https://openalex.org/S12345",
                "display_name": source_name,
                "type": "journal",
                "issn_l": "1234-5678",
            }
        } if source_name else None,
    }


def test_source_metadata_extraction():
    raw = _make_work(1, 27, source_name="Lancet Digital Health")
    meta = extract_primary_source_metadata(raw)
    assert meta == {
        "source_id": "S12345",
        "source_name": "Lancet Digital Health",
        "source_type": "journal",
        "source_issn_l": "1234-5678",
    }
    empty = extract_primary_source_metadata({"primary_location": None})
    assert empty["source_name"] is None


def test_retracted_and_year_filters():
    mapping = _synthetic_mapping()
    retracted_work = _make_work(1, 27, year=2023, is_retracted=True)
    rec, reason = validate_and_prepare_openalex_v2_work(retracted_work, mapping)
    assert rec is None
    assert reason == "retracted_work"

    old_work = _make_work(2, 27, year=2015)
    rec, reason = validate_and_prepare_openalex_v2_work(old_work, mapping, year_from=2018, year_to=2026)
    assert rec is None
    assert reason == "out_of_year_range"

    good_work = _make_work(3, 27, year=2024, source_name="BMJ")
    rec, reason = validate_and_prepare_openalex_v2_work(good_work, mapping, year_from=2018, year_to=2026)
    assert reason is None
    assert rec["source_name"] == "BMJ"
    assert rec["title"] == "Paper Title 3"
    assert "Paper Title 3" not in rec["abstract"]
    assert rec["dataset_version"] == "v2"


def test_conflict_quarantine_and_deduplication():
    mapping = _synthetic_mapping()
    raw_list = [
        _make_work(10, 17, doi="10.1000/dup"),
        _make_work(11, 17, doi="10.1000/dup"),  # same DOI, same label -> dup removed
        _make_work(20, 17, doi="10.1000/conflict"),
        _make_work(21, 27, doi="10.1000/conflict"),  # same DOI, different label -> BOTH quarantined
        _make_work(30, 27),
    ]
    prepared = [validate_and_prepare_openalex_v2_work(r, mapping)[0] for r in raw_list]
    cleaned, dedup_stats, conflict_stats, raw_per_field = deduplicate_and_quarantine_v2(prepared)

    assert len(cleaned) == 2
    assert {r["openalex_work_id"] for r in cleaned} == {"W10", "W30"}
    assert dedup_stats["duplicate_dois_removed"] == 1
    assert conflict_stats["conflicting_dois"] == 1
    assert conflict_stats["conflicting_records_quarantined"] == 2
    assert raw_per_field["oa_field_17"] == 3


def test_v1_overlap_report_read_only(tmp_path):
    mapping = _synthetic_mapping()
    w1 = validate_and_prepare_openalex_v2_work(_make_work(100, 17), mapping)[0]
    w2 = validate_and_prepare_openalex_v2_work(_make_work(101, 27), mapping)[0]

    v1_file = tmp_path / "v1_cleaned.jsonl"
    v1_file.write_text(
        json.dumps({"openalex_work_id": "W100", "doi": "10.1000/other", "abstract_hash": "abc"}) + "\n",
        encoding="utf-8",
    )

    overlap = compute_v1_overlap_report([w1, w2], str(v1_file))
    assert overlap["v1_dataset_available"] is True
    assert overlap["overlap_by_work_id"] == 1
    assert overlap["unique_overlapping_v2_records"] == 1
    assert overlap["overlap_rate_pct"] == 50.0
    assert overlap["per_field_overlap"] == {"oa_field_17": 1}


def test_stratified_70_15_15_and_leakage_detection():
    mapping = _synthetic_mapping()
    raw = [_make_work(i, 17 if i % 2 == 0 else 27, year=2018 + (i % 9)) for i in range(1, 41)]
    prepared = [validate_and_prepare_openalex_v2_work(r, mapping)[0] for r in raw]

    train, val, test, leakage = split_v2_stratified_70_15_15(prepared, random_seed=42)
    assert len(train) == 28
    assert len(val) == 6
    assert len(test) == 6
    assert leakage["zero_leakage_verified"] is True

    # Negative check: artificially inject overlap and confirm AppError
    with pytest.raises(AppError) as exc:
        verify_split_zero_leakage(train, val + [train[0]], test)
    assert exc.value.code == "V2_SPLIT_LEAKAGE_DETECTED"


def test_full_prepare_and_charts(tmp_path):
    mapping = _synthetic_mapping()
    raw = [_make_work(i, 17 if i % 2 == 0 else 27, year=2018 + (i % 5)) for i in range(1, 41)]
    raw.append(_make_work(999, 27, year=2023, is_retracted=True))

    cleaned, train, val, test, report = prepare_openalex_v2_dataset(
        raw_records=raw,
        mapping_config=mapping,
        target_per_field=25,
    )
    assert len(cleaned) == 40
    assert report["rejection_reasons"]["retracted_work"] == 1
    assert report["leakage_check"]["zero_leakage_verified"] is True
    assert "weak supervision" in report["weak_supervision_warning"].lower()
    assert report["source_metadata_coverage"]["coverage_pct"] == 100.0

    f_chart = str(tmp_path / "field.png")
    y_chart = str(tmp_path / "year.png")
    generate_v2_distribution_charts(report, f_chart, y_chart)
    assert os.path.isfile(f_chart) and os.path.getsize(f_chart) > 1000
    assert os.path.isfile(y_chart) and os.path.getsize(y_chart) > 1000


def test_v2_collector_url_filters():
    url = build_openalex_v2_works_url(27, cursor="*", per_page=200, year_from=2018, year_to=2026)
    parsed = urllib.parse.urlparse(url)
    qs = urllib.parse.parse_qs(parsed.query)
    assert qs["filter"][0] == "primary_topic.field.id:27,has_abstract:true,publication_year:2018-2026,is_retracted:false"
    assert "primary_location" in qs["select"][0]
    assert "is_retracted" in qs["select"][0]
    assert qs["per-page"][0] == "200"
    assert qs["cursor"][0] == "*"
