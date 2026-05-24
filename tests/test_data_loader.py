"""
Tests for data_loader.py — corpus loading, demo generation, CSV detection.
"""

import csv
import io
from pathlib import Path

import pandas as pd
import pytest

from sentiment_tracker.data_loader import (
    ensure_nltk_data,
    load_corpus,
    generate_demo,
    load_csv,
    _find_column,
    _coerce_label,
)


@pytest.fixture(scope="module", autouse=True)
def download_nltk():
    ensure_nltk_data()


# ---------------------------------------------------------------------------
# load_corpus
# ---------------------------------------------------------------------------

def test_corpus_shape():
    df = load_corpus()
    assert set(df.columns) >= {"text", "label"}
    assert len(df) == 10_000   # 5k pos + 5k neg


def test_corpus_balanced():
    df = load_corpus()
    assert df["label"].sum() == 5_000
    assert (df["label"] == 0).sum() == 5_000


def test_corpus_limit():
    df = load_corpus(pos_limit=100, neg_limit=100)
    assert len(df) == 200


# ---------------------------------------------------------------------------
# generate_demo
# ---------------------------------------------------------------------------

def test_demo_columns(tmp_path):
    out = tmp_path / "demo.csv"
    df  = generate_demo(output_path=out)
    assert {"text", "label", "timestamp"}.issubset(df.columns)


def test_demo_length(tmp_path):
    from sentiment_tracker import config
    out = tmp_path / "demo.csv"
    df  = generate_demo(output_path=out)
    assert len(df) == config.DEMO_NUM_TWEETS


def test_demo_sentiment_shift(tmp_path):
    """Pre-shift rows should be predominantly negative; post-shift mostly positive."""
    from sentiment_tracker import config
    from datetime import timedelta, datetime
    out = tmp_path / "demo.csv"
    df  = generate_demo(output_path=out)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    start = df["timestamp"].min()
    shift = start + timedelta(days=config.DEMO_SHIFT_DAY)

    pre  = df[df["timestamp"] < shift]["label"].mean()
    post = df[df["timestamp"] >= shift]["label"].mean()

    assert pre < 0.5,  f"Expected pre-shift mostly negative, got mean={pre:.2f}"
    assert post > 0.5, f"Expected post-shift mostly positive, got mean={post:.2f}"


def test_demo_reproducible(tmp_path):
    out1 = tmp_path / "a.csv"
    out2 = tmp_path / "b.csv"
    df1 = generate_demo(output_path=out1, seed=42)
    df2 = generate_demo(output_path=out2, seed=42)
    pd.testing.assert_frame_equal(df1, df2)


# ---------------------------------------------------------------------------
# _find_column
# ---------------------------------------------------------------------------

def test_find_column_exact():
    df = pd.DataFrame({"text": [], "label": []})
    assert _find_column(df, ["text"]) == "text"


def test_find_column_alias():
    df = pd.DataFrame({"tweet": [], "sentiment": []})
    assert _find_column(df, ["text", "tweet"]) == "tweet"


def test_find_column_case_insensitive():
    df = pd.DataFrame({"Text": [], "Label": []})
    assert _find_column(df, ["text"]) == "Text"


def test_find_column_missing_required():
    df = pd.DataFrame({"body": []})
    with pytest.raises(ValueError, match="Could not find"):
        _find_column(df, ["text", "tweet"], required=True)


def test_find_column_missing_optional():
    df = pd.DataFrame({"body": []})
    result = _find_column(df, ["text", "tweet"], required=False)
    assert result is None


# ---------------------------------------------------------------------------
# _coerce_label
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    (1, 1), ("1", 1), ("positive", 1), ("pos", 1), ("good", 1),
    (0, 0), ("0", 0), ("negative", 0), ("neg", 0), ("bad", 0),
    (None, None), ("unknown", None),
])
def test_coerce_label(raw, expected):
    assert _coerce_label(raw) == expected


# ---------------------------------------------------------------------------
# load_csv
# ---------------------------------------------------------------------------

def _write_csv(tmp_path, content: str, filename="test.csv") -> Path:
    p = tmp_path / filename
    p.write_text(content)
    return p


def test_load_csv_basic(tmp_path):
    p = _write_csv(tmp_path, "text,label\nhello world,1\nbad day,0\n")
    df = load_csv(p)
    assert list(df.columns[:2]) == ["text", "label"]
    assert len(df) == 2


def test_load_csv_alias_columns(tmp_path):
    p = _write_csv(tmp_path, "tweet,sentiment,created_at\nhello,1,2024-01-01\n")
    df = load_csv(p)
    assert "text" in df.columns
    assert "timestamp" in df.columns
    assert "label" in df.columns


def test_load_csv_empty_text_dropped(tmp_path):
    p = _write_csv(tmp_path, "text,label\nhello,1\n,0\n   ,1\n")
    df = load_csv(p)
    assert len(df) == 1   # only "hello" row survives


def test_load_csv_missing_file():
    with pytest.raises(FileNotFoundError):
        load_csv(Path("/nonexistent/path.csv"))


def test_load_csv_all_empty_raises(tmp_path):
    p = _write_csv(tmp_path, "text,label\n,1\n  ,0\n")
    with pytest.raises(ValueError, match="All rows had empty text"):
        load_csv(p)
