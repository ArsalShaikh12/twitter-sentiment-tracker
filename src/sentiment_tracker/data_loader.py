"""
data_loader.py — load training corpora, generate the synthetic demo CSV,
and ingest user-supplied CSVs with flexible column detection.

Three entry-points for different data sources
---------------------------------------------
1. load_corpus()      — NLTK twitter_samples (no setup required)
2. generate_demo()    — synthetic timestamped CSV for the trend demo
3. load_csv()         — user-supplied CSV with column auto-detection
"""

from __future__ import annotations

import logging
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import nltk
import numpy as np
import pandas as pd

from . import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# NLTK auto-download
# ---------------------------------------------------------------------------
_REQUIRED_NLTK = [
    "twitter_samples",
    "stopwords",
    "wordnet",
    "omw-1.4",
    "punkt",
    "punkt_tab",
    "vader_lexicon",
    "averaged_perceptron_tagger",
]


def ensure_nltk_data() -> None:
    """
    Download any missing NLTK datasets on first use.

    We check before downloading so repeated runs don't re-download.
    Wraps nltk.download so the rest of the code can import freely.
    """
    for resource in _REQUIRED_NLTK:
        try:
            # nltk.data.find raises LookupError when the resource is absent
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            try:
                nltk.data.find(f"tokenizers/{resource}")
            except LookupError:
                try:
                    nltk.data.find(f"sentiment/{resource}")
                except LookupError:
                    try:
                        nltk.data.find(f"taggers/{resource}")
                    except LookupError:
                        logger.info("Downloading NLTK resource: %s", resource)
                        nltk.download(resource, quiet=True)


# ---------------------------------------------------------------------------
# 1. Training corpus  (NLTK twitter_samples)
# ---------------------------------------------------------------------------

def load_corpus(pos_limit: Optional[int] = None, neg_limit: Optional[int] = None) -> pd.DataFrame:
    """
    Load positive and negative tweets from NLTK's ``twitter_samples`` corpus.

    The corpus ships with 5 000 positive and 5 000 negative real tweets,
    labelled by the dataset curators.  No API key or download beyond NLTK
    itself is required.

    Parameters
    ----------
    pos_limit : int, optional
        Cap on positive examples (default: all 5 000).
    neg_limit : int, optional
        Cap on negative examples (default: all 5 000).

    Returns
    -------
    pd.DataFrame with columns ``text`` (str) and ``label`` (int: 1=pos, 0=neg).
    """
    ensure_nltk_data()
    from nltk.corpus import twitter_samples  # noqa: PLC0415

    pos_tweets = twitter_samples.strings("positive_tweets.json")
    neg_tweets = twitter_samples.strings("negative_tweets.json")

    if pos_limit:
        pos_tweets = pos_tweets[:pos_limit]
    if neg_limit:
        neg_tweets = neg_tweets[:neg_limit]

    pos_df = pd.DataFrame({"text": pos_tweets, "label": 1})
    neg_df = pd.DataFrame({"text": neg_tweets, "label": 0})

    df = pd.concat([pos_df, neg_df], ignore_index=True)
    logger.info(
        "Loaded corpus: %d positive, %d negative tweets",
        len(pos_df), len(neg_df),
    )
    return df


# ---------------------------------------------------------------------------
# 2. Synthetic demo CSV
# ---------------------------------------------------------------------------

def generate_demo(output_path: Optional[Path] = None, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """
    Build a realistic synthetic dataset with timestamps for the trend demo.

    WHY synthetic?
      twitter_samples has no timestamps, so we can't draw a meaningful
      time-series chart from it.  We borrow the *real tweet text* from the
      corpus but assign synthetic timestamps.  This keeps the text authentic
      while letting us engineer a visible sentiment shift — a "product
      launch" event on day ``config.DEMO_SHIFT_DAY`` — so the trend chart
      tells a story rather than showing flat noise.

    The generation strategy
    -----------------------
    * Days 1 – DEMO_SHIFT_DAY   : mostly negative (70 % neg / 30 % pos)
    * Days DEMO_SHIFT_DAY + 1 – DEMO_DAYS : mostly positive (70 % pos / 30 % neg)
    * Timestamps: random hour/minute within each day (realistic scatter)
    * Tweet volume: Poisson-distributed per day (real traffic is bursty)

    Parameters
    ----------
    output_path : Path, optional
        Where to save the CSV.  Defaults to ``config.DEMO_CSV``.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame with columns ``text``, ``label``, ``timestamp``.
    """
    ensure_nltk_data()
    from nltk.corpus import twitter_samples  # noqa: PLC0415

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    pos_tweets = twitter_samples.strings("positive_tweets.json")
    neg_tweets = twitter_samples.strings("negative_tweets.json")

    output_path = output_path or config.DEMO_CSV
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    start = datetime.strptime(config.DEMO_START_DATE, "%Y-%m-%d")
    shift_day = config.DEMO_SHIFT_DAY
    total_days = config.DEMO_DAYS
    n_target = config.DEMO_NUM_TWEETS

    rows: list[dict] = []

    # We'll allocate tweets proportionally across days using a Poisson draw.
    # Poisson(λ) mimics the natural burstiness of tweet traffic.
    daily_lambda = n_target / total_days
    daily_counts = np_rng.poisson(lam=daily_lambda, size=total_days)
    # Normalise so we hit exactly n_target total
    daily_counts = (daily_counts / daily_counts.sum() * n_target).astype(int)
    daily_counts[-1] += n_target - daily_counts.sum()   # fix rounding

    for day_idx in range(total_days):
        day_date = start + timedelta(days=day_idx)
        n_today = int(daily_counts[day_idx])

        # Sentiment mixture shifts at DEMO_SHIFT_DAY
        if day_idx < shift_day:
            # Pre-launch: more negative (simulates product complaints / anticipation)
            pos_frac = 0.30
        else:
            # Post-launch: positive sentiment spike
            pos_frac = 0.70

        n_pos = int(round(n_today * pos_frac))
        n_neg = n_today - n_pos

        day_texts = (
            rng.choices(pos_tweets, k=n_pos) +
            rng.choices(neg_tweets, k=n_neg)
        )
        day_labels = [1] * n_pos + [0] * n_neg

        # Shuffle so positives and negatives aren't clumped
        combined = list(zip(day_texts, day_labels))
        rng.shuffle(combined)

        for text, label in combined:
            # Random time within the day
            hour   = rng.randint(0, 23)
            minute = rng.randint(0, 59)
            second = rng.randint(0, 59)
            ts = day_date.replace(hour=hour, minute=minute, second=second)
            rows.append({"text": text, "label": label, "timestamp": ts})

    df = pd.DataFrame(rows)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df.to_csv(output_path, index=False)
    logger.info(
        "Generated demo CSV: %d tweets over %d days -> %s",
        len(df), total_days, output_path,
    )
    return df


# ---------------------------------------------------------------------------
# 3. User-supplied CSV
# ---------------------------------------------------------------------------

# Column name aliases we recognise automatically.
# The first alias that matches (case-insensitive) wins.
_TEXT_ALIASES      = ["text", "tweet", "content", "body", "message", "post"]
_TIMESTAMP_ALIASES = ["timestamp", "date", "created_at", "time", "datetime", "published_at"]
_LABEL_ALIASES     = ["label", "sentiment", "class", "polarity", "target"]


def _find_column(df: pd.DataFrame, aliases: list[str], required: bool = True) -> Optional[str]:
    """
    Return the first column in *df* whose lower-case name matches an alias.

    Parameters
    ----------
    df       : DataFrame to search.
    aliases  : Ordered list of candidate column names (lower-case).
    required : If True and no match found, raise ValueError.
    """
    lower_cols = {c.lower(): c for c in df.columns}
    for alias in aliases:
        if alias in lower_cols:
            return lower_cols[alias]
    if required:
        raise ValueError(
            f"Could not find a recognised column.  "
            f"Looking for one of {aliases!r} in columns {list(df.columns)!r}.  "
            f"Rename your column to match one of those names."
        )
    return None


def load_csv(
    path: Path,
    text_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
    label_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load a user-supplied CSV, auto-detecting column names.

    Expected minimum schema
    -----------------------
    * A **text** column  (tweet body)
    * A **timestamp** column (optional but needed for trend charts)
    * A **label** column (optional; needed for evaluation, not for scoring)

    All columns are normalised to ``text``, ``timestamp``, ``label`` in the
    returned DataFrame so the rest of the pipeline can use fixed names.

    Parameters
    ----------
    path          : Path to the CSV file.
    text_col      : Override auto-detection for the text column.
    timestamp_col : Override auto-detection for the timestamp column.
    label_col     : Override auto-detection for the label column.

    Returns
    -------
    pd.DataFrame with standardised column names.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"CSV is empty: {path}")

    logger.info("Loaded CSV: %d rows, columns=%s", len(df), list(df.columns))

    # --- text (required) ---
    tcol = text_col or _find_column(df, _TEXT_ALIASES, required=True)
    df = df.rename(columns={tcol: "text"})
    df["text"] = df["text"].fillna("").astype(str)

    # Drop rows with empty text after coercion
    n_before = len(df)
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    if len(df) < n_before:
        logger.warning("Dropped %d empty-text rows", n_before - len(df))

    if df.empty:
        raise ValueError("All rows had empty text — nothing to process.")

    # --- timestamp (optional) ---
    tscol = timestamp_col or _find_column(df, _TIMESTAMP_ALIASES, required=False)
    if tscol:
        df = df.rename(columns={tscol: "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        n_bad = df["timestamp"].isna().sum()
        if n_bad > 0:
            logger.warning("%d rows had unparseable timestamps and will be excluded from trend charts", n_bad)
    else:
        logger.warning("No timestamp column found — trend charts will be unavailable.")

    # --- label (optional) ---
    lcol = label_col or _find_column(df, _LABEL_ALIASES, required=False)
    if lcol:
        df = df.rename(columns={lcol: "label"})
        # Normalise string labels "positive"/"negative" -> 1/0
        df["label"] = df["label"].map(
            lambda v: _coerce_label(v)
        )

    return df


def _coerce_label(value) -> Optional[int]:
    """
    Map a raw label value to 1 (positive) or 0 (negative).

    Accepts integers 0/1, strings "0"/"1", and sentiment words.
    Returns None for unrecognised values (they'll be treated as unlabelled).
    """
    if pd.isna(value):
        return None
    s = str(value).strip().lower()
    if s in {"1", "positive", "pos", "good", "happy"}:
        return 1
    if s in {"0", "negative", "neg", "bad", "sad"}:
        return 0
    try:
        return int(float(s))
    except (ValueError, TypeError):
        return None
