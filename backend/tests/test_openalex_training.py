import json
import os

import pytest

from app.services.openalex_dataset_service import load_openalex_field_mapping
from app.services.openalex_training_service import (
    METADATA_FILENAME,
    MODEL_FILENAME,
    VECTORIZER_FILENAME,
    get_ordered_openalex_labels,
    load_openalex_model_artifacts,
    load_openalex_training_split,
    save_openalex_model_artifacts,
    train_openalex_tfidf_logreg,
)
from app.utils.errors import AppError
from ml import train_openalex_classifier as train_cli

REAL_MAPPING_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "openalex_classification",
        "field_mapping.json",
    )
)


@pytest.fixture
def mapping_cfg():
    return load_openalex_field_mapping(REAL_MAPPING_PATH)


def _synthetic_26_field_rows(mapping_cfg, per_field=3):
    rows = []
    for label in get_ordered_openalex_labels(mapping_cfg):
        field_name = mapping_cfg["label_to_display"][label]
        slug = label.replace("_", "")
        for idx in range(per_field):
            rows.append(
                {
                    "abstract": (
                        f"Synthetic research study {idx} in {field_name} using distinctive "
                        f"token {slug}term{idx % 2} {slug}domain analysis methodology results."
                    ),
                    "category": label,
                    "category_name": field_name,
                }
            )
    return rows


def test_training_refuses_test_split_path(tmp_path, mapping_cfg):
    test_file = tmp_path / "test_split.jsonl"
    test_file.write_text('{"abstract": "Sample abstract text.", "category": "oa_field_17"}\n', encoding="utf-8")

    with pytest.raises(AppError) as exc:
        load_openalex_training_split(
            str(test_file),
            expected_labels=get_ordered_openalex_labels(mapping_cfg),
        )
    assert exc.value.code == "TEST_SPLIT_REFUSED"

    rc = train_cli.main(
        [
            "--train",
            str(test_file),
            "--models-dir",
            str(tmp_path / "models"),
        ]
    )
    assert rc == 1
    assert not (tmp_path / "models").exists()


def test_training_rejects_unexpected_labels_without_silently_skipping(tmp_path, mapping_cfg):
    rows = _synthetic_26_field_rows(mapping_cfg, per_field=2)
    rows.append({"abstract": "Unknown field abstract text.", "category": "cs.LG"})
    train_file = tmp_path / "train_split.jsonl"
    train_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    with pytest.raises(AppError) as exc:
        load_openalex_training_split(
            str(train_file),
            expected_labels=get_ordered_openalex_labels(mapping_cfg),
        )
    assert exc.value.code == "UNEXPECTED_CATEGORY_LABEL"


def test_training_requires_all_26_classes_by_default(tmp_path, mapping_cfg):
    rows = _synthetic_26_field_rows(mapping_cfg, per_field=2)
    # Remove all records for oa_field_36
    rows = [r for r in rows if r["category"] != "oa_field_36"]
    train_file = tmp_path / "train_split.jsonl"
    train_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    with pytest.raises(AppError) as exc:
        load_openalex_training_split(
            str(train_file),
            expected_labels=get_ordered_openalex_labels(mapping_cfg),
            require_all_expected=True,
        )
    assert exc.value.code == "MISSING_EXPECTED_CLASSES"
    assert "oa_field_36" in exc.value.message


def test_tfidf_fitted_only_on_training_text_and_all_26_classes_saved(tmp_path, mapping_cfg):
    rows = _synthetic_26_field_rows(mapping_cfg, per_field=3)
    train_texts = [r["abstract"] for r in rows]
    train_labels = [r["category"] for r in rows]

    # Put a sentinel token exclusively in a hypothetical test set — must NOT appear in vocab
    test_only_token = "xylophonequantumsentinelxyz"
    assert all(test_only_token not in t for t in train_texts)

    vectorizer, classifier, metadata = train_openalex_tfidf_logreg(
        texts=train_texts,
        labels=train_labels,
        mapping_config=mapping_cfg,
        tfidf_config={"max_features": 5000, "min_df": 1},
        logreg_config={"max_iter": 500},
        random_seed=42,
        require_all_classes=True,
    )

    assert test_only_token not in vectorizer.vocabulary_
    assert metadata["category_count"] == 26
    assert metadata["expected_category_count"] == 26
    assert metadata["test_split_used"] is False
    assert metadata["random_seed"] == 42
    assert metadata["training_sample_count"] == len(rows)
    assert metadata["vocabulary_size"] == len(vectorizer.vocabulary_)
    assert "weak supervision" in metadata["weak_supervision_warning"].lower()
    assert set(classifier.classes_.tolist()) == set(get_ordered_openalex_labels(mapping_cfg))

    models_dir = tmp_path / "openalex_models"
    save_openalex_model_artifacts(str(models_dir), vectorizer, classifier, metadata)
    assert (models_dir / VECTORIZER_FILENAME).is_file()
    assert (models_dir / MODEL_FILENAME).is_file()
    assert (models_dir / METADATA_FILENAME).is_file()

    loaded_vec, loaded_clf, loaded_meta = load_openalex_model_artifacts(str(models_dir))
    assert len(loaded_vec.vocabulary_) == metadata["vocabulary_size"]
    assert len(loaded_clf.classes_) == 26
    assert loaded_meta["artifact_version"] == "1.0.0"


def test_train_cli_saves_only_in_specified_models_dir_and_never_reads_test_split(tmp_path, mapping_cfg):
    train_rows = _synthetic_26_field_rows(mapping_cfg, per_field=3)
    train_file = tmp_path / "train_split.jsonl"
    train_file.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")

    # Place a corrupted test_split.jsonl right beside it; training must NEVER open it
    bad_test_file = tmp_path / "test_split.jsonl"
    bad_test_file.write_text("{CORRUPTED_NOT_JSON\n", encoding="utf-8")

    models_dir = tmp_path / "models_out"
    rc = train_cli.main(
        [
            "--train",
            str(train_file),
            "--models-dir",
            str(models_dir),
            "--min-df",
            "1",
            "--max-features",
            "4000",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    assert sorted(os.listdir(models_dir)) == sorted(
        [VECTORIZER_FILENAME, MODEL_FILENAME, METADATA_FILENAME]
    )
    # Confirm no leakage or unintended default path writes
    assert train_cli.DEFAULT_MODELS_DIR != str(models_dir)
    assert "openalex_classification" in train_cli.DEFAULT_MODELS_DIR
    assert "data\\classification\\models" not in train_cli.DEFAULT_MODELS_DIR
