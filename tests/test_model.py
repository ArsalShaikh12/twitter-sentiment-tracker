"""
Tests for model.py — train + predict smoke tests.
"""

import pytest
import numpy as np

from sentiment_tracker.data_loader import ensure_nltk_data, load_corpus
from sentiment_tracker.model import train, predict_sentiment, load_artifacts
from sentiment_tracker.preprocessing import TweetCleaner


@pytest.fixture(scope="module", autouse=True)
def download_nltk():
    ensure_nltk_data()


@pytest.fixture(scope="module")
def small_df():
    """A small balanced subset for fast smoke tests."""
    df = load_corpus(pos_limit=200, neg_limit=200)
    return df


@pytest.fixture(scope="module")
def trained(small_df, tmp_path_factory):
    """Train once and share across tests in this module."""
    # Override model paths to a temp dir so tests don't overwrite the real model
    import sentiment_tracker.config as cfg
    tmp = tmp_path_factory.mktemp("models")
    old_m    = cfg.MODEL_PATH
    old_v    = cfg.VECTORIZER_PATH
    old_c    = cfg.CLEANER_PATH
    old_meta = cfg.METADATA_PATH
    cfg.MODEL_PATH      = tmp / "model.joblib"
    cfg.VECTORIZER_PATH = tmp / "vec.joblib"
    cfg.CLEANER_PATH    = tmp / "cleaner.joblib"
    cfg.METADATA_PATH   = tmp / "meta.json"

    result = train(df=small_df, classifier_name="logistic", run_grid_search=False)

    yield result, tmp

    # Restore original paths
    cfg.MODEL_PATH      = old_m
    cfg.VECTORIZER_PATH = old_v
    cfg.CLEANER_PATH    = old_c
    cfg.METADATA_PATH   = old_meta


# ---------------------------------------------------------------------------
# Training smoke tests
# ---------------------------------------------------------------------------

def test_train_returns_required_keys(trained):
    result, _ = trained
    for key in ("classifier", "vectorizer", "accuracy", "macro_f1", "report", "confusion_matrix"):
        assert key in result, f"Missing key: {key}"


def test_train_accuracy_plausible(trained):
    result, _ = trained
    assert result["accuracy"] >= 0.70, f"Accuracy too low: {result['accuracy']}"


def test_train_f1_plausible(trained):
    result, _ = trained
    assert result["macro_f1"] >= 0.70, f"Macro F1 too low: {result['macro_f1']}"


def test_confusion_matrix_shape(trained):
    result, _ = trained
    cm = result["confusion_matrix"]
    assert cm.shape == (2, 2)


def test_confusion_matrix_sum_equals_test_set(trained):
    result, _ = trained
    cm = result["confusion_matrix"]
    from sentiment_tracker import config
    total_test = int(200 * 2 * config.TEST_SIZE)   # approx
    assert abs(cm.sum() - total_test) <= 5, \
        f"CM sum {cm.sum()} doesn't match expected test size ~{total_test}"


# ---------------------------------------------------------------------------
# VADER baseline
# ---------------------------------------------------------------------------

def test_vader_metrics_present(trained):
    result, _ = trained
    vader = result.get("vader_metrics", {})
    assert "accuracy" in vader
    assert "macro_f1" in vader


# ---------------------------------------------------------------------------
# Persistence + inference
# ---------------------------------------------------------------------------

def test_artifacts_saved(trained):
    _, tmp = trained
    import sentiment_tracker.config as cfg
    assert cfg.MODEL_PATH.exists()
    assert cfg.VECTORIZER_PATH.exists()
    assert cfg.CLEANER_PATH.exists()
    assert cfg.METADATA_PATH.exists()


def test_predict_returns_correct_structure(trained):
    _, _ = trained
    results = predict_sentiment(["I love this!", "This is terrible"])
    assert len(results) == 2
    for r in results:
        assert "label" in r
        assert "confidence" in r
        assert r["label"] in ("positive", "negative")
        assert 0.0 <= r["confidence"] <= 1.0


def test_predict_positive_tweet(trained):
    results = predict_sentiment(["Amazing! I love it so much :)"])
    assert results[0]["label"] == "positive"


def test_predict_negative_tweet(trained):
    results = predict_sentiment(["This is awful and I hate it :("])
    assert results[0]["label"] == "negative"


def test_predict_empty_list(trained):
    results = predict_sentiment([])
    assert results == []


def test_predict_single_empty_string(trained):
    """Empty text should not crash."""
    results = predict_sentiment([""])
    assert len(results) == 1


# ---------------------------------------------------------------------------
# TweetCleaner unit
# ---------------------------------------------------------------------------

def test_cleaner_consistent():
    """Same input always produces same output."""
    c = TweetCleaner()
    t1, s1 = c.clean("Running happily through the park :)")
    t2, s2 = c.clean("Running happily through the park :)")
    assert t1 == t2
    assert s1 == s2
