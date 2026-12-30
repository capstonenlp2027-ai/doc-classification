import json
import os
import pytest

from app import create_app
from app.config import Config
from app.services.dataset_service import (
    load_category_mapping,
    load_public_dataset_report,
    load_raw_records,
    map_category,
    prepare_dataset_records,
    save_prepared_dataset,
)
from app.utils.errors import AppError

MAPPING_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "classification",
        "category_mapping.json",
    )
)


def _sample_mapping():
    return {
        "metadata": {
            "dataset_source": "Unit Test Fixture",
            "license": "N/A (synthetic test only)",
            "mapping_policy": "primary_category_only_unambiguous",
        },
        "categories": {
            "cs.LG": {"label": "cs.LG", "display_name": "Machine Learning", "arxiv_codes": ["cs.LG"]},
            "cs.CL": {"label": "cs.CL", "display_name": "Natural Language Processing", "arxiv_codes": ["cs.CL"]},
            "cs.CV": {"label": "cs.CV", "display_name": "Computer Vision", "arxiv_codes": ["cs.CV"]},
        },
        "code_to_label": {
            "cs.lg": "cs.LG",
            "cs.cl": "cs.CL",
            "cs.cv": "cs.CV",
        },
        "label_to_display": {
            "cs.LG": "Machine Learning",
            "cs.CL": "Natural Language Processing",
            "cs.CV": "Computer Vision",
        },
    }


def _make_records_for_split():
    """Small synthetic fixture strictly for unit testing (NEVER saved as training data)."""
    records = []
    for i in range(10):
        records.append(
            {
                "id": f"lg-{i}",
                "title": f"Gradient Method {i}",
                "abstract": f"This machine learning study analyzes convergence rate number {i} for stochastic optimization algorithms on large datasets.",
                "categories": "cs.LG stat.ML",
            }
        )
        records.append(
            {
                "id": f"cl-{i}",
                "title": f"Language Model {i}",
                "abstract": f"This computational linguistics paper evaluates transformer parsing experiment {i} across multilingual syntax benchmarks.",
                "categories": "cs.CL",
            }
        )
        records.append(
            {
                "id": f"cv-{i}",
                "title": f"Vision Backbone {i}",
                "abstract": f"This computer vision research measures object detection accuracy {i} for convolutional patch encoders on video frames.",
                "categories": "cs.CV",
            }
        )
    return records


# -----------------------------------------------------------------------------
# 1. Category Mapping & Config Loading
# -----------------------------------------------------------------------------
def test_load_real_category_mapping_has_9_unambiguous_categories():
    cfg = load_category_mapping(MAPPING_PATH)
    assert len(cfg["categories"]) == 9
    expected = {"cs.LG", "cs.CL", "cs.CV", "cs.CR", "cs.SE", "cs.DB", "cs.RO", "quant-ph", "q-bio.QM"}
    assert set(cfg["categories"].keys()) == expected
    assert len(cfg["code_to_label"]) == 9


def test_overlapping_category_mapping_rejected(tmp_path):
    bad_path = tmp_path / "bad_map.json"
    bad_path.write_text(
        json.dumps(
            {
                "categories": {
                    "A": {"arxiv_codes": ["cs.LG"]},
                    "B": {"arxiv_codes": ["cs.LG"]},
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AppError) as exc:
        load_category_mapping(str(bad_path))
    assert exc.value.code == "AMBIGUOUS_CATEGORY_MAPPING"


def test_map_category_handles_valid_outside_missing_and_ambiguous():
    code_map = _sample_mapping()["code_to_label"]

    label, primary, all_codes, reason = map_category("cs.LG stat.ML", code_map)
    assert label == "cs.LG"
    assert primary == "cs.LG"
    assert all_codes == ["cs.LG", "stat.ML"]
    assert reason is None

    # Outside selected categories
    label, _, _, reason = map_category("astro-ph.CO hep-th", code_map)
    assert label is None
    assert reason == "outside_selected_categories"

    # Missing category
    label, _, _, reason = map_category("   ", code_map)
    assert label is None
    assert reason == "missing_category"

    # Cross-listed across two target classes: kept by default, rejected in strict mode
    l_default, _, _, _ = map_category("cs.LG cs.CL", code_map, reject_ambiguous_multi=False)
    assert l_default == "cs.LG"
    l_strict, _, _, reason_strict = map_category("cs.LG cs.CL", code_map, reject_ambiguous_multi=True)
    assert l_strict is None
    assert reason_strict == "ambiguous_cross_listed"


# -----------------------------------------------------------------------------
# 2. Loading, Cleaning, Deduplication & Leakage Prevention
# -----------------------------------------------------------------------------
def test_load_raw_records_jsonl_and_csv(tmp_path):
    jsonl = tmp_path / "papers.jsonl"
    jsonl.write_text(
        '{"id": "1", "title": "A", "abstract": "Valid abstract text here with enough words to pass.", "categories": "cs.LG"}\n'
        'NOT VALID JSON\n',
        encoding="utf-8",
    )
    rows = load_raw_records(str(jsonl))
    assert len(rows) == 2
    assert rows[1].get("_invalid_json_line") is True

    csv_file = tmp_path / "papers.csv"
    csv_file.write_text(
        'id,title,abstract,categories\n'
        '1,Title One,"Sample CSV abstract with enough words to pass validation.",cs.CV\n',
        encoding="utf-8",
    )
    csv_rows = load_raw_records(str(csv_file))
    assert len(csv_rows) == 1
    assert csv_rows[0]["categories"] == "cs.CV"


def test_empty_dataset_rejected():
    with pytest.raises(AppError) as exc:
        prepare_dataset_records([], _sample_mapping())
    assert exc.value.code == "EMPTY_DATASET"


def test_cleaning_tracks_every_removal_stage_and_preserves_original_abstract():
    mapping = _sample_mapping()
    raw = _make_records_for_split()
    # Add invalid JSON line
    raw.append({"_invalid_json_line": True})
    # Add missing abstract
    raw.append({"id": "miss-1", "title": "Empty", "abstract": "   ", "categories": "cs.LG"})
    # Add too-short abstract
    raw.append({"id": "short-1", "title": "Tiny", "abstract": "Only five words right here.", "categories": "cs.LG"})
    # Add out-of-scope category
    raw.append({
        "id": "out-1",
        "title": "Astrophysics",
        "abstract": "This astronomy paper examines galaxy formation and dark matter halos across deep cosmic surveys.",
        "categories": "astro-ph.GA",
    })
    # Add missing category
    raw.append({
        "id": "nocat-1",
        "title": "NoCat",
        "abstract": "This paper has a valid abstract with enough words but completely lacks any category label.",
        "categories": "",
    })
    # Add duplicate abstract (different ID, different case/spacing!)
    raw.append({
        "id": "dup-id-999",
        "title": "Duplicate",
        "abstract": "  THIS machine learning study analyzes convergence rate number 0   for stochastic optimization algorithms on large datasets. ",
        "categories": "cs.LG",
    })

    cleaned, train_split, test_split, report = prepare_dataset_records(
        raw,
        mapping_config=mapping,
        test_size=0.2,
        random_seed=42,
        run_nltk_preprocess=True,
    )

    counts = report["counts"]
    assert counts["invalid_records_removed"] == 1
    assert counts["missing_abstracts_removed"] == 1
    assert counts["short_abstracts_removed"] == 1
    assert counts["excluded_by_category"] == 1
    assert counts["missing_category_removed"] == 1
    assert counts["duplicates_removed"] == 1
    assert counts["final_record_count"] == 30
    assert counts["train_count"] == 24
    assert counts["test_count"] == 6

    # Stratified check: 10 per class -> 8 train / 2 test each
    for code in ("cs.LG", "cs.CL", "cs.CV"):
        assert report["categories"][code]["total"] == 10
        assert report["categories"][code]["train"] == 8
        assert report["categories"][code]["test"] == 2

    # Leakage check & non-ML boundary assertions
    assert report["leakage_check"]["passed"] is True
    assert report["leakage_check"]["duplicate_abstracts_across_splits"] == 0
    assert report["tfidf_fitted"] is False
    assert report["model_trained"] is False

    # Original abstract preserved separately from NLTK processed_text
    sample = cleaned[0]
    assert "This " in sample["abstract"]
    assert sample["processed_text"]
    assert sample["processed_text"] != sample["abstract"]


def test_stratified_split_is_reproducible_with_fixed_seed():
    mapping = _sample_mapping()
    raw = _make_records_for_split()

    _, train_a, test_a, _ = prepare_dataset_records(raw, mapping, random_seed=42, run_nltk_preprocess=False)
    _, train_b, test_b, _ = prepare_dataset_records(raw, mapping, random_seed=42, run_nltk_preprocess=False)

    assert [r["paper_id"] for r in train_a] == [r["paper_id"] for r in train_b]
    assert [r["paper_id"] for r in test_a] == [r["paper_id"] for r in test_b]


# -----------------------------------------------------------------------------
# 3. Dataset Stats API Endpoint (No Server Paths Exposed)
# -----------------------------------------------------------------------------
def test_dataset_stats_endpoint_and_404_when_missing(tmp_path):
    report_path = str(tmp_path / "dataset_report.json")

    class Phase8Config(Config):
        TESTING = True
        CLASSIFICATION_REPORT_PATH = report_path

    client = create_app(Phase8Config).test_client()

    # Before dataset prepared -> 404
    r_missing = client.get("/api/classification/dataset-stats")
    assert r_missing.status_code == 404
    assert r_missing.get_json()["error"]["code"] == "DATASET_NOT_PREPARED"

    # Save a prepared fixture report containing path-like keys to verify stripping
    mapping = _sample_mapping()
    cleaned, train_s, test_s, report = prepare_dataset_records(
        _make_records_for_split(), mapping, run_nltk_preprocess=False
    )
    report["input_path"] = "C:/secret/path/raw.json"
    report["output_dir"] = "C:/secret/path/out"
    save_prepared_dataset(str(tmp_path), cleaned, train_s, test_s, report)

    r_ok = client.get("/api/classification/dataset-stats")
    assert r_ok.status_code == 200
    data = r_ok.get_json()["data"]
    assert data["counts"]["final_record_count"] == 30
    assert data["leakage_check"]["passed"] is True
    # Ensure local filesystem paths are NOT leaked
    assert "input_path" not in data
    assert "output_dir" not in data
    assert "C:/secret" not in json.dumps(data)

    # Also test helper directly
    direct = load_public_dataset_report(report_path)
    assert "input_path" not in direct
