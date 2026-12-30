import json
import os

import numpy as np
import pytest

from app.services.classification_training_service import (
    METADATA_FILENAME,
    MODEL_FILENAME,
    VECTORIZER_FILENAME,
    load_model_artifacts,
    load_public_model_metadata,
    load_training_split,
    save_model_artifacts,
    train_tfidf_logreg,
)
from app.utils.errors import AppError


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


def _synthetic_train_records():
    """Small synthetic fixture strictly for unit testing (NEVER real training data)."""
    return [
        {
            "abstract": "Deep convolutional neural networks perform object detection and image segmentation across benchmark vision datasets.",
            "category": "cs.CV",
            "category_name": "Computer Vision",
        },
        {
            "abstract": "Vision transformers divide photographs into patches for medical radiology classification and detection tasks.",
            "category": "cs.CV",
            "category_name": "Computer Vision",
        },
        {
            "abstract": "Image denoising diffusion models generate realistic visual frames using pixel restoration networks.",
            "category": "cs.CV",
            "category_name": "Computer Vision",
        },
        {
            "abstract": "Gradient descent optimization improves generalization bounds for supervised machine learning regression estimators.",
            "category": "cs.LG",
            "category_name": "Machine Learning",
        },
        {
            "abstract": "Reinforcement learning policy gradient methods train tabular learners with regularization penalties.",
            "category": "cs.LG",
            "category_name": "Machine Learning",
        },
        {
            "abstract": "Statistical boosting algorithms optimize loss functions over high dimensional machine learning features.",
            "category": "cs.LG",
            "category_name": "Machine Learning",
        },
        {
            "abstract": "Transformer language models improve machine translation and syntactic parsing for multilingual NLP benchmarks.",
            "category": "cs.CL",
            "category_name": "Natural Language Processing",
        },
        {
            "abstract": "Question answering and semantic text summarization rely on pretrained lexical token encoders in NLP.",
            "category": "cs.CL",
            "category_name": "Natural Language Processing",
        },
        {
            "abstract": "Tokenization and named entity recognition pipelines extract structured relations from language corpora.",
            "category": "cs.CL",
            "category_name": "Natural Language Processing",
        },
    ]


# -----------------------------------------------------------------------------
# 1. Loading & Validation Tests
# -----------------------------------------------------------------------------
def test_load_training_split_validates_fields_and_labels(tmp_path):
    train_file = tmp_path / "train.jsonl"
    records = _synthetic_train_records() + [
        {"abstract": "   ", "category": "cs.CV"},            # empty abstract
        {"abstract": "Missing category field."},            # missing category
        {"abstract": "Unknown label paper text.", "category": "astro-ph.GA"},  # disallowed label
    ]
    _write_jsonl(train_file, records)

    texts, labels, display_map, summary = load_training_split(
        str(train_file),
        allowed_categories={"cs.CV", "cs.LG", "cs.CL"},
    )
    assert summary["valid_training_records"] == 9
    assert summary["skipped_invalid_records"] == 2
    assert summary["skipped_unknown_labels"] == 1
    assert len(texts) == 9
    assert set(labels) == {"cs.CV", "cs.LG", "cs.CL"}
    assert display_map["cs.CV"] == "Computer Vision"


def test_load_training_split_errors_on_missing_or_empty(tmp_path):
    with pytest.raises(AppError) as e_miss:
        load_training_split(str(tmp_path / "does_not_exist.jsonl"))
    assert e_miss.value.code == "TRAINING_DATA_NOT_FOUND"

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(AppError) as e_empty:
        load_training_split(str(empty_file))
    assert e_empty.value.code == "EMPTY_TRAINING_DATA"

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(AppError) as e_json:
        load_training_split(str(bad_json))
    assert e_json.value.code == "INVALID_TRAINING_JSON"


# -----------------------------------------------------------------------------
# 2. TF-IDF Fit Boundary, Training, Convergence & Reproducibility
# -----------------------------------------------------------------------------
def test_tfidf_fitted_only_on_training_texts():
    records = _synthetic_train_records()
    texts = [r["abstract"] for r in records]
    labels = [r["category"] for r in records]
    display_map = {r["category"]: r["category_name"] for r in records}

    vectorizer, classifier, metadata = train_tfidf_logreg(
        texts,
        labels,
        category_display_map=display_map,
        tfidf_config={"min_df": 1},
        random_seed=42,
    )

    # A term that never appears in training data must NOT exist in the fitted vocabulary
    assert "unseentestonlytokenxyz" not in vectorizer.vocabulary_
    assert "object" in vectorizer.vocabulary_
    assert metadata["training_completed"] is True
    assert metadata["test_split_used"] is False
    assert metadata["convergence"]["converged"] is True
    assert set(classifier.classes_.tolist()) == {"cs.CV", "cs.LG", "cs.CL"}
    assert set(metadata["classes"]) == {"cs.CV", "cs.LG", "cs.CL"}
    assert metadata["label_mapping"]["cs.LG"] == "Machine Learning"

    # Predict label mapping check on unseen phrase (unit smoke check only)
    pred = classifier.predict(vectorizer.transform(["convolutional image segmentation detection"]))[0]
    assert pred in {"cs.CV", "cs.LG", "cs.CL"}


def test_training_is_reproducible_with_same_seed():
    records = _synthetic_train_records()
    texts = [r["abstract"] for r in records]
    labels = [r["category"] for r in records]

    v1, m1, _ = train_tfidf_logreg(texts, labels, tfidf_config={"min_df": 1}, random_seed=42)
    v2, m2, _ = train_tfidf_logreg(texts, labels, tfidf_config={"min_df": 1}, random_seed=42)

    assert v1.vocabulary_ == v2.vocabulary_
    assert np.allclose(m1.coef_, m2.coef_)
    assert np.allclose(m1.intercept_, m2.intercept_)


# -----------------------------------------------------------------------------
# 3. Artifact Persistence, Reload & Missing Artifact Handling
# -----------------------------------------------------------------------------
def test_save_load_and_missing_model_artifacts(tmp_path):
    empty_dir = str(tmp_path / "missing_models")
    with pytest.raises(AppError) as e_miss:
        load_model_artifacts(empty_dir)
    assert e_miss.value.code == "MODEL_ARTIFACTS_MISSING"

    records = _synthetic_train_records()
    texts = [r["abstract"] for r in records]
    labels = [r["category"] for r in records]
    vec, clf, meta = train_tfidf_logreg(texts, labels, tfidf_config={"min_df": 1})

    models_dir = str(tmp_path / "models")
    save_model_artifacts(models_dir, vec, clf, meta)

    assert os.path.isfile(os.path.join(models_dir, VECTORIZER_FILENAME))
    assert os.path.isfile(os.path.join(models_dir, MODEL_FILENAME))
    assert os.path.isfile(os.path.join(models_dir, METADATA_FILENAME))

    loaded_vec, loaded_clf, loaded_meta = load_model_artifacts(models_dir)
    sample = ["transformer language parsing nlp"]
    assert np.allclose(
        clf.predict_proba(vec.transform(sample)),
        loaded_clf.predict_proba(loaded_vec.transform(sample)),
    )
    assert loaded_meta["training_completed"] is True

    public_meta = load_public_model_metadata(models_dir)
    assert "vectorizer_path" not in public_meta
    assert "model_path" not in public_meta
    assert "models_dir" not in public_meta
