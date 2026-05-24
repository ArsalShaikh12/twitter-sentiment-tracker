"""
config.py — single source of truth for every path, seed, and hyperparameter.

WHY centralise here?
  Scatter magic numbers through files and a future maintainer (or future you)
  has to grep the whole project to change, say, the random seed.  One file
  means one change propagates everywhere automatically.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# ROOT is the "sentiment-tracker/" directory regardless of where the process
# is launched from, because we anchor to this file's location.
ROOT = Path(__file__).resolve().parents[3]  # …/sentiment-tracker/

DATA_DIR    = ROOT / "data"
MODELS_DIR  = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

DEMO_CSV        = DATA_DIR / "demo_tweets.csv"
OOD_EVAL_CSV    = DATA_DIR / "ood_eval.csv"
MODEL_PATH      = MODELS_DIR / "sentiment_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
CLEANER_PATH    = MODELS_DIR / "tweet_cleaner.joblib"
METADATA_PATH   = MODELS_DIR / "model_metadata.json"

# ---------------------------------------------------------------------------
# Preprocessing options
# ---------------------------------------------------------------------------
# Set to False to run the ablation experiment: emoticons are stripped rather
# than mapped to emo_pos/emo_neg.  This removes the distant-supervision label
# leak present in the NLTK twitter_samples corpus.
EMOTICONS_ENABLED = True

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
# A fixed seed makes every training run produce exactly the same split,
# weights, and metrics — essential when comparing experiments.
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# TF-IDF hyperparameters
# ---------------------------------------------------------------------------
TFIDF_PARAMS = {
    # Include individual words (unigrams) AND consecutive word pairs (bigrams).
    # Bigrams capture phrases like "not good" that unigrams would miss.
    "ngram_range": (1, 2),

    # Ignore terms that appear in fewer than 2 documents.
    # Very rare terms are usually noise (typos, weird usernames) and
    # they inflate the feature space without adding generalisation power.
    "min_df": 2,

    # Ignore terms that appear in more than 95 % of documents.
    # These ultra-common words add little discriminative value.
    "max_df": 0.95,

    # Apply log(1 + tf) instead of raw term frequency.
    # Without this, a term appearing 100 times in a doc would count 100×
    # as much as one appearing once — but the 100th occurrence adds much
    # less information than the 1st.  Log compression fixes that.
    "sublinear_tf": True,
}

# ---------------------------------------------------------------------------
# Classifier choice and hyperparameters
# ---------------------------------------------------------------------------
# "logistic"  -> LogisticRegression  (default, probabilistic, fast, great for text)
# "nb"        -> MultinomialNB       (even faster, good with discrete counts)
# "svc"       -> LinearSVC           (often the best accuracy on text; no probabilities)
CLASSIFIER = "logistic"

LOGISTIC_PARAMS = {
    "C": 1.0,           # Inverse regularisation strength; lower = more regularisation
    "max_iter": 1000,   # Enough iterations to guarantee convergence on sparse text
    "random_state": RANDOM_SEED,
}

NB_PARAMS = {
    "alpha": 1.0,       # Laplace smoothing; avoids zero probabilities for unseen terms
}

SVC_PARAMS = {
    "C": 1.0,
    "random_state": RANDOM_SEED,
    "max_iter": 2000,
}

# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------
TEST_SIZE = 0.20   # 80 % train, 20 % test — standard for this corpus size

# ---------------------------------------------------------------------------
# Demo data generation
# ---------------------------------------------------------------------------
DEMO_NUM_TWEETS  = 500    # synthetic tweets spread over DEMO_DAYS days
DEMO_DAYS        = 60     # ~2 months of data
DEMO_SHIFT_DAY   = 35     # the "product launch" event that shifts sentiment
DEMO_START_DATE  = "2024-01-01"

# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
# Default resample frequency for the time-series chart.
# "D" = daily, "W" = weekly.  User can override via CLI.
DEFAULT_RESAMPLE = "D"
ROLLING_WINDOW   = 7      # 7-day rolling average for the smoothing line

COLOR_POSITIVE = "#2ecc71"   # green
COLOR_NEGATIVE = "#e74c3c"   # red
COLOR_NEUTRAL  = "#95a5a6"   # grey
