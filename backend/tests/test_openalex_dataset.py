import os
import pytest

from app.services.openalex_dataset_service import (
    deduplicate_openalex_records,
    load_openalex_field_mapping,
    normalize_doi,
    normalize_openalex_work_id,
    prepare_openalex_dataset,
    reconstruct_abstract_from_inverted_index,
    validate_and_prepare_openalex_work,
)
from app.utils.errors import AppError

REAL_MAPPING_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "openalex_classification",
        "field_mapping.json",
    )
)


def _make_inverted_index(text):
    idx = {}
    for pos, word in enumerate(text.split()):
        idx.setdefault(word, []).append(pos)
    return idx


def _make_work(
    work_id="https://openalex.org/W100001",
    doi="https://doi.org/10.1000/XYZ.1",
    title="Machine Learning for Clinical Risk Prediction",
    year=2025,
    abstract="This study evaluates supervised machine learning models for predicting clinical outcomes accurately across diverse cohorts.",
    field_id="17",
    field_name="Computer Science",
    domain_id="3",
    domain_name="Physical Sciences",
    subfield_id="1702",
    subfield_name="Artificial Intelligence",
    topic_id="T10001",
    topic_name="Clinical Machine Learning",
    topic_score=0.9123,
    inverted_index=None,
    primary_topic=None,
):
    topic = primary_topic if primary_topic is not None else {
        "id": f"https://openalex.org/topics/{topic_id}",
        "display_name": topic_name,
        "score": topic_score,
        "subfield": {
            "id": f"https://openalex.org/subfields/{subfield_id}",
            "display_name": subfield_name,
        },
        "field": {
            "id": f"https://openalex.org/fields/{field_id}" if field_id is not None else None,
            "display_name": field_name,
        },
        "domain": {
            "id": f"https://openalex.org/domains/{domain_id}",
            "display_name": domain_name,
        },
    }
    return {
        "id": work_id,
        "doi": doi,
        "title": title,
        "publication_year": year,
        "abstract_inverted_index": (
            inverted_index if inverted_index is not None else _make_inverted_index(abstract)
        ),
        "primary_topic": topic,
    }


@pytest.fixture
def mapping_cfg():
    return load_openalex_field_mapping(REAL_MAPPING_PATH)


# -----------------------------------------------------------------------------
# 1. Mapping Loading Tests
# -----------------------------------------------------------------------------
def test_all_26_fields_and_4_domains_load_correctly(mapping_cfg):
    assert len(mapping_cfg["domains"]) == 4
    assert len(mapping_cfg["field_id_to_label"]) == 26
    assert len(mapping_cfg["label_to_display"]) == 26
    assert mapping_cfg["field_id_to_label"]["17"] == "oa_field_17"
    assert mapping_cfg["label_to_display"]["oa_field_17"] == "Computer Science"
    assert mapping_cfg["label_to_meta"]["oa_field_27"]["domain_name"] == "Health Sciences"


# -----------------------------------------------------------------------------
# 2. Abstract Reconstruction Tests
# -----------------------------------------------------------------------------
def test_reconstruct_abstract_correct_order():
    index = {
        "Diabetes": [0],
        "prediction": [1, 5],
        "using": [2],
        "machine": [3],
        "learning": [4],
        "models.": [6],
    }
    assert (
        reconstruct_abstract_from_inverted_index(index)
        == "Diabetes prediction using machine learning prediction models."
    )


def test_reconstruct_abstract_handles_empty_malformed_and_edge_cases():
    assert reconstruct_abstract_from_inverted_index(None) == ""
    assert reconstruct_abstract_from_inverted_index({}) == ""
    assert reconstruct_abstract_from_inverted_index(["not", "a", "dict"]) == ""
    assert reconstruct_abstract_from_inverted_index({"bad": "positions"}) == ""
    assert reconstruct_abstract_from_inverted_index({" ": [0], "": [1]}) == ""

    # Duplicate positions (keeps first), invalid types (bool/float/neg/str), missing gap (pos 2)
    edge = {
        "Alpha": [0, -1, True, 1.5, "2"],
        "Beta": [0, 1],
        "Gamma": [5],
    }
    # Position 0 -> Alpha (kept first), 1 -> Beta, gap 2-4 skipped (no invented words), 5 -> Gamma
    assert reconstruct_abstract_from_inverted_index(edge) == "Alpha Beta Gamma"


# -----------------------------------------------------------------------------
# 3. Normalization & Record Validation Tests
# -----------------------------------------------------------------------------
def test_doi_and_work_id_normalization():
    assert normalize_doi("https://doi.org/10.1000/XYZ.1") == "10.1000/xyz.1"
    assert normalize_doi("http://dx.doi.org/10.1234/ABC") == "10.1234/abc"
    assert normalize_doi("DOI: 10.5555/TEST") == "10.5555/test"
    assert normalize_doi("   ") == ""
    assert normalize_doi(None) == ""

    assert normalize_openalex_work_id("https://openalex.org/W2741809807") == "W2741809807"
    assert normalize_openalex_work_id("w12345") == "W12345"
    assert normalize_openalex_work_id("") == ""


def test_validation_rejects_missing_topic_unknown_field_missing_id_and_short_abstract(mapping_cfg):
    # Missing work ID
    rec, reason = validate_and_prepare_openalex_work(_make_work(work_id=""), mapping_cfg)
    assert rec is None and reason == "missing_work_id"

    # Missing primary topic
    bad_topic = _make_work()
    bad_topic["primary_topic"] = None
    rec, reason = validate_and_prepare_openalex_work(bad_topic, mapping_cfg)
    assert rec is None and reason == "missing_primary_topic"

    # Unknown field ID
    rec, reason = validate_and_prepare_openalex_work(_make_work(field_id="999"), mapping_cfg)
    assert rec is None and reason == "unknown_field_id"

    # Missing abstract
    bad_abs = _make_work()
    bad_abs["abstract_inverted_index"] = None
    rec, reason = validate_and_prepare_openalex_work(bad_abs, mapping_cfg)
    assert rec is None and reason == "missing_abstract"

    # Short abstract (< 10 words)
    rec, reason = validate_and_prepare_openalex_work(
        _make_work(abstract="Too short abstract text here."),
        mapping_cfg,
        min_abstract_words=10,
    )
    assert rec is None and reason == "short_abstract"


def test_valid_record_preserves_all_openalex_and_training_metadata(mapping_cfg):
    rec, reason = validate_and_prepare_openalex_work(_make_work(), mapping_cfg)
    assert reason is None
    assert rec["category"] == "oa_field_17"
    assert rec["category_name"] == "Computer Science"
    assert rec["openalex_work_id"] == "W100001"
    assert rec["doi"] == "10.1000/xyz.1"
    assert rec["publication_year"] == 2025
    assert rec["domain_id"] == "3"
    assert rec["domain_name"] == "Physical Sciences"
    assert rec["field_id"] == "17"
    assert rec["field_name"] == "Computer Science"
    assert rec["subfield_id"] == "1702"
    assert rec["subfield_name"] == "Artificial Intelligence"
    assert rec["primary_topic_id"] == "T10001"
    assert rec["primary_topic_name"] == "Clinical Machine Learning"
    assert rec["primary_topic_score"] == pytest.approx(0.9123)
    assert len(rec["abstract_hash"]) == 64
    assert rec["processed_text"] == ""


# -----------------------------------------------------------------------------
# 4. Deduplication & Conflict Handling Tests
# -----------------------------------------------------------------------------
def test_deduplication_by_work_id_doi_and_abstract_hash(mapping_cfg):
    raw_list = [
        _make_work(work_id="W1", doi="https://doi.org/10.1/a", abstract="Unique research paper one covering neural optimization methods across benchmark tasks clearly."),
        # Duplicate work_id (same label)
        _make_work(work_id="https://openalex.org/W1", doi="https://doi.org/10.1/other", abstract="Different text but identical work identifier should be removed as duplicate."),
        # Duplicate DOI (case-insensitive, same label)
        _make_work(work_id="W2", doi="DOI: 10.1/A", abstract="Different text but identical normalized DOI should be removed as duplicate."),
        # Duplicate abstract hash (same label, different ID & DOI)
        _make_work(work_id="W3", doi="https://doi.org/10.1/b", abstract="  unique research paper one covering neural optimization methods across benchmark tasks clearly.  "),
        # Distinct paper with same title & year (audit only — MUST BE KEPT!)
        _make_work(work_id="W4", doi="https://doi.org/10.1/c", title="Machine Learning for Clinical Risk Prediction", year=2025, abstract="Completely distinct study evaluating tree ensembles across hospital admission cohorts worldwide."),
    ]
    prepared = [validate_and_prepare_openalex_work(w, mapping_cfg)[0] for w in raw_list]
    result = deduplicate_openalex_records(prepared)

    assert len(result["records"]) == 2
    assert [r["openalex_work_id"] for r in result["records"]] == ["W1", "W4"]
    assert result["duplicate_counts"] == {
        "work_id": 1,
        "doi": 1,
        "abstract_hash": 1,
        "total": 3,
    }
    assert len(result["conflicting_label_records"]) == 0
    assert result["title_year_duplicate_audit"]["duplicate_groups"] == 1
    assert result["title_year_duplicate_audit"]["affected_records"] == 2
    assert result["title_year_duplicate_audit"]["merged_or_removed"] is False


def test_conflicting_field_labels_are_excluded_conservatively(mapping_cfg):
    raw_list = [
        _make_work(
            work_id="W10",
            doi="https://doi.org/10.1/conflict",
            field_id="17",
            field_name="Computer Science",
            abstract="Shared abstract content classified under conflicting academic fields must be quarantined.",
        ),
        _make_work(
            work_id="W11",
            doi="https://doi.org/10.1/conflict",
            field_id="27",
            field_name="Medicine",
            domain_id="4",
            domain_name="Health Sciences",
            abstract="Shared abstract content classified under conflicting academic fields must be quarantined.",
        ),
        _make_work(
            work_id="W12",
            doi="https://doi.org/10.1/clean",
            field_id="26",
            field_name="Mathematics",
            abstract="Independent mathematical proof demonstrating convergence guarantees for stochastic gradient descent methods.",
        ),
    ]
    prepared = [validate_and_prepare_openalex_work(w, mapping_cfg)[0] for w in raw_list]
    result = deduplicate_openalex_records(prepared)

    assert [r["openalex_work_id"] for r in result["records"]] == ["W12"]
    assert len(result["conflicting_label_records"]) == 2
    assert {c["openalex_work_id"] for c in result["conflicting_label_records"]} == {"W10", "W11"}


# -----------------------------------------------------------------------------
# 5. Stratified Split, Leakage Check & Report Counts Tests
# -----------------------------------------------------------------------------
def test_prepare_openalex_dataset_stratified_split_zero_leakage_and_report(mapping_cfg):
    raw = []
    # 5 valid unique records each across 2 fields (total 10 valid -> 8 train, 2 test)
    for i in range(5):
        raw.append(
            _make_work(
                work_id=f"W100{i}",
                doi=f"https://doi.org/10.10/cs{i}",
                field_id="17",
                field_name="Computer Science",
                domain_id="3",
                domain_name="Physical Sciences",
                abstract=f"Computer science experiment number {i} evaluates transformer efficiency on long document retrieval benchmarks.",
            )
        )
        raw.append(
            _make_work(
                work_id=f"W200{i}",
                doi=f"https://doi.org/10.10/med{i}",
                field_id="27",
                field_name="Medicine",
                domain_id="4",
                domain_name="Health Sciences",
                abstract=f"Clinical medicine trial number {i} measures patient recovery outcomes under randomized therapeutic protocols.",
            )
        )

    # Add 1 duplicate, 1 invalid field, 1 short abstract
    raw.append(raw[0])
    raw.append(_make_work(work_id="W9999", doi="10.10/bad", field_id="999"))
    raw.append(_make_work(work_id="W9998", doi="10.10/short", abstract="Too short."))

    cleaned, train_split, test_split, report = prepare_openalex_dataset(
        raw,
        mapping_config=mapping_cfg,
        test_size=0.2,
        random_seed=42,
        min_abstract_words=10,
    )

    assert len(cleaned) == 10
    assert len(train_split) == 8
    assert len(test_split) == 2

    # Required training compatibility keys preserved
    for rec in train_split + test_split:
        assert "abstract" in rec and "category" in rec and "category_name" in rec

    # Zero leakage across all 3 identifiers
    assert not ({r["openalex_work_id"] for r in train_split} & {r["openalex_work_id"] for r in test_split})
    assert not ({r["doi"] for r in train_split} & {r["doi"] for r in test_split})
    assert not ({r["abstract_hash"] for r in train_split} & {r["abstract_hash"] for r in test_split})

    # Exact truthful report counts
    assert report["counts"]["total_raw_records"] == 13
    assert report["counts"]["valid_before_dedup"] == 11
    assert report["counts"]["invalid_records_removed"] == 2
    assert report["counts"]["duplicates_removed"]["total"] == 1
    assert report["counts"]["final_valid_records"] == 10
    assert report["counts"]["train_count"] == 8
    assert report["counts"]["test_count"] == 2
    assert report["counts"]["field_count_present"] == 2
    assert report["counts"]["field_count_configured"] == 26
    assert report["min_abstract_words"] == 10
    assert report["random_seed"] == 42
    assert report["test_size_ratio"] == 0.2
    assert report["leakage_check"]["passed"] is True
    assert report["tfidf_fitted"] is False
    assert report["model_trained"] is False


def test_prepare_openalex_dataset_fails_clearly_when_insufficient_for_stratify(mapping_cfg):
    raw = [
        _make_work(work_id="W1", doi="10.1/a", field_id="17", abstract="Unique valid computer science paper abstract with enough words to pass validation."),
        _make_work(work_id="W2", doi="10.1/b", field_id="27", domain_id="4", domain_name="Health Sciences", abstract="Unique valid medicine research paper abstract with enough words to pass validation."),
    ]
    with pytest.raises(AppError) as exc:
        prepare_openalex_dataset(raw, mapping_config=mapping_cfg)
    assert exc.value.code == "INSUFFICIENT_CLASS_SAMPLES"
