import io
import json
import os
import urllib.error
import pytest

from app.services.openalex_dataset_service import load_openalex_field_mapping
from ml import fetch_openalex_dataset as fetcher
from ml import prepare_openalex_dataset as preparer

REAL_MAPPING_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "openalex_classification",
        "field_mapping.json",
    )
)


def _inv_index(text):
    idx = {}
    for pos, word in enumerate(text.split()):
        idx.setdefault(word, []).append(pos)
    return idx


def _raw_work(
    work_id,
    doi,
    abstract,
    field_id="17",
    field_name="Computer Science",
    domain_id="3",
    domain_name="Physical Sciences",
    year=2025,
):
    return {
        "id": f"https://openalex.org/{work_id}",
        "doi": f"https://doi.org/{doi}" if doi else None,
        "title": f"Paper {work_id}",
        "display_name": f"Paper {work_id}",
        "publication_year": year,
        "abstract_inverted_index": _inv_index(abstract) if abstract is not None else None,
        "primary_topic": {
            "id": f"https://openalex.org/topics/T{work_id}",
            "display_name": f"Topic {work_id}",
            "score": 0.9,
            "subfield": {"id": "https://openalex.org/subfields/1702", "display_name": "AI"},
            "field": {"id": f"https://openalex.org/fields/{field_id}", "display_name": field_name},
            "domain": {"id": f"https://openalex.org/domains/{domain_id}", "display_name": domain_name},
        },
    }


class FakeHTTPResponse:
    def __init__(self, payload):
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._bytes

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


@pytest.fixture
def mapping_cfg():
    return load_openalex_field_mapping(REAL_MAPPING_PATH)


def test_cursor_pagination_dedup_invalid_abstract_and_jsonl_format(tmp_path, mapping_cfg):
    raw_dir = tmp_path / "raw"
    valid_1 = _raw_work("W1", "10.1/a", "Valid computer science research abstract describing transformer attention efficiency across benchmarks.")
    dup_doi = _raw_work("W2", "10.1/A", "Different abstract text but duplicate DOI should be filtered out.")
    bad_abs = _raw_work("W3", "10.1/bad", None)
    short_abs = _raw_work("W4", "10.1/short", "Too short.")
    valid_2 = _raw_work("W5", "10.1/b", "Second unique computer science paper analyzing sparse retrieval and dense vector indexes.")
    valid_3 = _raw_work("W6", "10.1/c", "Third unique computer science study evaluating logistic regression baselines on abstracts.")

    pages = [
        {"meta": {"next_cursor": "CUR_2"}, "results": [valid_1, bad_abs, short_abs]},
        {"meta": {"next_cursor": "CUR_3"}, "results": [dup_doi, valid_2, valid_3]},
    ]
    calls = []

    def fake_urlopen(req, timeout=0):
        calls.append((req.full_url, timeout))
        return FakeHTTPResponse(pages.pop(0))

    summary = fetcher.collect_field(
        field_id="17",
        mapping_config=mapping_cfg,
        raw_dir=str(raw_dir),
        per_field=3,
        per_page=200,
        timeout=30.0,
        delay=0.0,
        resume=False,
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _s: None,
    )

    assert len(calls) == 2
    assert "cursor=%2A" in calls[0][0]
    assert "cursor=CUR_2" in calls[1][0]
    assert "primary_topic.field.id%3A17%2Chas_abstract%3Atrue" in calls[0][0]

    assert summary["status"] == "completed"
    assert summary["valid_unique_count"] == 3
    assert summary["pages_fetched"] == 2
    assert summary["rejected_count"] == 2
    assert summary["duplicates_skipped"] == 1

    jsonl_path = raw_dir / "field_17.jsonl"
    assert jsonl_path.is_file()
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3
    # Original raw abstract_inverted_index preserved verbatim
    assert isinstance(lines[0]["abstract_inverted_index"], dict)
    assert lines[0]["id"] == "https://openalex.org/W1"

    cp = json.loads((raw_dir / "checkpoints" / "field_17.json").read_text(encoding="utf-8"))
    assert cp["status"] == "completed"
    assert cp["valid_unique_count"] == 3
    assert cp["next_cursor"] == "CUR_3"


def test_checkpoint_resume_and_skip_completed_field(tmp_path, mapping_cfg):
    raw_dir = tmp_path / "raw"
    w1 = _raw_work("W10", "10.2/a", "Initial valid paper saved before interruption covering robotics control policies robustly.")
    w2 = _raw_work("W11", "10.2/b", "Resumed valid paper fetched after checkpoint covering planning under uncertainty effectively.")

    # Pre-seed field JSONL and in_progress checkpoint
    raw_dir.mkdir(parents=True)
    (raw_dir / "checkpoints").mkdir(parents=True)
    (raw_dir / "field_17.jsonl").write_text(json.dumps(w1) + "\n", encoding="utf-8")
    (raw_dir / "checkpoints" / "field_17.json").write_text(
        json.dumps(
            {
                "field_id": "17",
                "status": "in_progress",
                "valid_unique_count": 1,
                "next_cursor": "RESUME_CUR",
                "pages_fetched": 1,
            }
        ),
        encoding="utf-8",
    )

    seen_urls = []

    def fake_urlopen(req, timeout=0):
        seen_urls.append(req.full_url)
        # Return w1 again (must be deduplicated!) plus new w2
        return FakeHTTPResponse({"meta": {"next_cursor": "DONE"}, "results": [w1, w2]})

    res = fetcher.collect_field(
        field_id="17",
        mapping_config=mapping_cfg,
        raw_dir=str(raw_dir),
        per_field=2,
        delay=0.0,
        resume=True,
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _s: None,
    )
    assert len(seen_urls) == 1
    assert "cursor=RESUME_CUR" in seen_urls[0]
    assert res["status"] == "completed"
    assert res["valid_unique_count"] == 2
    assert res["duplicates_skipped"] == 1

    # Second resumed run must skip completed field completely (0 HTTP requests)
    res_skip = fetcher.collect_field(
        field_id="17",
        mapping_config=mapping_cfg,
        raw_dir=str(raw_dir),
        per_field=2,
        delay=0.0,
        resume=True,
        urlopen_fn=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("Should not call API")),
    )
    assert res_skip["status"] == "skipped_completed"


def test_http_retry_handling_for_429_and_503_and_fatal_404():
    sleeps = []
    attempts = {"count": 0}

    def flaky_open(_req, timeout=0):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise urllib.error.HTTPError("https://api.openalex.org/works", 429, "Too Many Requests", {"Retry-After": "3"}, io.BytesIO())
        if attempts["count"] == 2:
            raise urllib.error.HTTPError("https://api.openalex.org/works", 503, "Service Unavailable", {}, io.BytesIO())
        return FakeHTTPResponse({"meta": {}, "results": []})

    data = fetcher.fetch_json_with_retries(
        "https://api.openalex.org/works",
        max_retries=3,
        urlopen_fn=flaky_open,
        sleep_fn=lambda s: sleeps.append(s),
    )
    assert data == {"meta": {}, "results": []}
    assert attempts["count"] == 3
    assert sleeps == [3.0, 2.0]  # Retry-After=3 honored, then exponential 2**1=2

    # Non-retryable 404 fails immediately
    with pytest.raises(RuntimeError, match="HTTP 404"):
        fetcher.fetch_json_with_retries(
            "https://api.openalex.org/works",
            max_retries=3,
            urlopen_fn=lambda _r, timeout=0: (_ for _ in ()).throw(
                urllib.error.HTTPError("https://api.openalex.org/works", 404, "Not Found", {}, io.BytesIO())
            ),
            sleep_fn=lambda _s: None,
        )


def test_cursor_exhaustion_reports_actual_shortfall(tmp_path, mapping_cfg):
    raw_dir = tmp_path / "raw"
    w1 = _raw_work("W99", "10.9/only", "Single valid paper available before cursor exhaustion demonstrates honest shortfall reporting.")

    summary = fetcher.collect_field(
        field_id="17",
        mapping_config=mapping_cfg,
        raw_dir=str(raw_dir),
        per_field=50,
        delay=0.0,
        urlopen_fn=lambda _r, timeout=0: FakeHTTPResponse({"meta": {"next_cursor": None}, "results": [w1]}),
        sleep_fn=lambda _s: None,
    )
    assert summary["status"] == "exhausted"
    assert summary["valid_unique_count"] == 1
    assert summary["target_per_field"] == 50


def test_dry_run_makes_no_network_calls_and_creates_no_files(tmp_path, capsys, monkeypatch):
    raw_dir = tmp_path / "dry_raw"
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("Dry-run must not access network!")),
    )
    rc = fetcher.main(["--field-id", "17", "--raw-dir", str(raw_dir), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "DRY-RUN" in out
    assert "Field 17" in out
    assert "primary_topic.field.id%3A17" in out
    assert not raw_dir.exists()


def test_prepare_openalex_dataset_cli_outputs_atomic_files_and_shortfalls(tmp_path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True)

    cs_works = [
        _raw_work(
            f"W10{i}",
            f"10.17/cs{i}",
            f"Computer science study {i} evaluating dense retrieval and sparse keyword fusion algorithms carefully.",
            field_id="17",
            field_name="Computer Science",
            domain_id="3",
            domain_name="Physical Sciences",
        )
        for i in range(5)
    ]
    med_works = [
        _raw_work(
            f"W20{i}",
            f"10.27/med{i}",
            f"Clinical medicine cohort study {i} analyzing longitudinal patient survival outcomes across hospitals.",
            field_id="27",
            field_name="Medicine",
            domain_id="4",
            domain_name="Health Sciences",
        )
        for i in range(5)
    ]

    (raw_dir / "field_17.jsonl").write_text("\n".join(json.dumps(w) for w in cs_works) + "\n", encoding="utf-8")
    (raw_dir / "field_27.jsonl").write_text("\n".join(json.dumps(w) for w in med_works) + "\n", encoding="utf-8")

    rc = preparer.main(
        [
            "--raw-dir",
            str(raw_dir),
            "--output-dir",
            str(out_dir),
            "--max-per-field",
            "500",
            "--test-size",
            "0.2",
            "--seed",
            "42",
        ]
    )
    assert rc == 0

    for name in ("cleaned_dataset.jsonl", "train_split.jsonl", "test_split.jsonl", "dataset_report.json"):
        assert (out_dir / name).is_file()

    train_lines = [json.loads(l) for l in (out_dir / "train_split.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_lines = [json.loads(l) for l in (out_dir / "test_split.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    report = json.loads((out_dir / "dataset_report.json").read_text(encoding="utf-8"))

    assert len(train_lines) == 8
    assert len(test_lines) == 2
    assert report["leakage_check"]["passed"] is True
    assert report["counts"]["field_count_present"] == 2
    assert report["counts"]["field_count_configured"] == 26
    assert report["fields_coverage"]["oa_field_17"]["valid_final_count"] == 5
    assert report["fields_coverage"]["oa_field_17"]["shortfall"] == 495
    assert report["fields_coverage"]["oa_field_17"]["status"] == "below_target"
    assert report["fields_coverage"]["oa_field_11"]["valid_final_count"] == 0
    assert report["fields_coverage"]["oa_field_11"]["status"] == "missing"
    assert len(report["fields_below_target"]) == 26


def test_authenticated_bearer_header_and_no_key_in_url_or_logs(tmp_path, mapping_cfg, capsys, monkeypatch):
    fake_key = "oa_test_secret_key_never_leak_12345"
    raw_dir = tmp_path / "raw"
    w1 = _raw_work("W500", "10.50/auth", "Authenticated OpenAlex work describing semantic document classification with reliable metadata.")
    captured_requests = []

    def fake_urlopen(req, timeout=0):
        captured_requests.append(req)
        return FakeHTTPResponse({"meta": {"next_cursor": None}, "results": [w1]})

    summary = fetcher.collect_field(
        field_id="17",
        mapping_config=mapping_cfg,
        raw_dir=str(raw_dir),
        per_field=1,
        delay=0.0,
        api_key=fake_key,
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _s: None,
    )
    assert summary["status"] == "completed"
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.get_header("Authorization") == f"Bearer {fake_key}"
    assert fake_key not in req.full_url
    assert "api_key=" not in req.full_url

    # Dry-run with key set reports configured=True without revealing the key
    monkeypatch.setenv("OPENALEX_API_KEY", fake_key)
    rc = fetcher.main(["--field-id", "17", "--raw-dir", str(tmp_path / "dry"), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "OPENALEX_API_KEY configured: True" in out
    assert fake_key not in out


def test_missing_api_key_fails_fast_and_401_never_retries(tmp_path, capsys, monkeypatch):
    raw_dir = tmp_path / "raw_no_key"
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    monkeypatch.setattr(fetcher, "DEFAULT_ENV_PATH", str(tmp_path / "nonexistent.env"))
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("Must not call API without key")),
    )

    rc = fetcher.main(["--field-id", "17", "--raw-dir", str(raw_dir)])
    err = capsys.readouterr().err
    assert rc == 1
    assert "OPENALEX_API_KEY" in err
    assert not raw_dir.exists()

    # HTTP 401 fails immediately without retrying and never exposes key
    fake_key = "oa_bad_secret_key_999"
    attempts = {"count": 0}

    def unauthorized_open(_req, timeout=0):
        attempts["count"] += 1
        raise urllib.error.HTTPError(
            "https://api.openalex.org/works", 401, "Unauthorized", {}, io.BytesIO()
        )

    with pytest.raises(RuntimeError, match="HTTP 401") as exc_info:
        fetcher.fetch_json_with_retries(
            "https://api.openalex.org/works",
            max_retries=4,
            api_key=fake_key,
            urlopen_fn=unauthorized_open,
            sleep_fn=lambda _s: None,
        )
    assert attempts["count"] == 1
    assert "OPENALEX_API_KEY" in str(exc_info.value)
    assert fake_key not in str(exc_info.value)


def test_placeholder_api_key_treated_as_missing(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENALEX_API_KEY=your-openalex-api-key-here\n", encoding="utf-8")
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    assert fetcher.get_openalex_api_key(env_path=str(env_file)) is None

    env_file.write_text("OPENALEX_API_KEY=valid_env_file_key_abc\n", encoding="utf-8")
    assert fetcher.get_openalex_api_key(env_path=str(env_file)) == "valid_env_file_key_abc"

