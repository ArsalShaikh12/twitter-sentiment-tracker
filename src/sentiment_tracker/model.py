"""
model.py — training, evaluation, persistence, and prediction.

Classifier guide
----------------
LogisticRegression (default)
  Fits a weighted sum of features, outputs well-calibrated probabilities.
  Fast, interpretable (coefficient → feature importance), great baseline.
  Best when: you need confidence scores, or interpretability matters.

MultinomialNB
  "Naive" assumption: features are independent given the class.  The
  assumption is wrong for text, but the model is often surprisingly good and
  extremely fast.  Best when: you have very little data or need to train
  in real time (incremental learning via partial_fit).

LinearSVC
  Maximises the margin between classes.  Often the best raw accuracy on text
  but gives no probability estimates (needs CalibratedClassifierCV to do so,
  which slows it down).  Best when: accuracy is paramount and you don't need
  per-prediction confidence.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Optional

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from . import config
from .data_loader import ensure_nltk_data, load_corpus
from .features import fit_vectorizer
from .preprocessing import TweetCleaner

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Classifier factory
# ---------------------------------------------------------------------------

def _build_classifier(name: Optional[str] = None) -> Any:
    """
    Instantiate the classifier specified by *name* (or ``config.CLASSIFIER``).

    LinearSVC is wrapped in CalibratedClassifierCV so predict_proba works.
    """
    name = (name or config.CLASSIFIER).lower()
    if name == "logistic":
        return LogisticRegression(**config.LOGISTIC_PARAMS)
    if name == "nb":
        return MultinomialNB(**config.NB_PARAMS)
    if name == "svc":
        # LinearSVC doesn't have predict_proba; calibrate with isotonic regression
        # so we can still return confidence scores.
        base = LinearSVC(**config.SVC_PARAMS)
        return CalibratedClassifierCV(base, cv=3, method="isotonic")
    raise ValueError(
        f"Unknown classifier '{name}'. Choose from: logistic, nb, svc."
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(
    df: Optional[pd.DataFrame] = None,
    classifier_name: Optional[str] = None,
    run_grid_search: bool = False,
    map_emoticons: bool = True,
    persist: bool = True,
) -> dict[str, Any]:
    """
    Train the sentiment model on *df* (or the built-in corpus if None).

    Steps
    -----
    1. Load data (corpus or supplied DataFrame)
    2. Clean text with TweetCleaner
    3. Stratified train/test split
    4. Fit TF-IDF on training text
    5. Optional GridSearchCV over key hyperparameters
    6. Fit final classifier
    7. Evaluate on held-out test set
    8. Run VADER baseline for comparison
    9. Persist model + vectorizer + metadata (when persist=True)

    Parameters
    ----------
    df               : Pre-loaded DataFrame with ``text`` and ``label`` columns.
                       If None, loads the NLTK twitter_samples corpus.
    classifier_name  : "logistic", "nb", or "svc".  Defaults to config.
    run_grid_search  : If True, run a quick GridSearchCV before the final fit.
    map_emoticons    : If False (ablation mode), emoticons are stripped rather than
                       converted to emo_pos/emo_neg tokens, removing the distant-
                       supervision label leak in the twitter_samples corpus.
    persist          : If False, skip saving artifacts to disk.  Useful for the
                       ablation experiment where we only need in-memory results.

    Returns
    -------
    dict containing trained objects and all metrics.
    """
    ensure_nltk_data()

    # -- 1. Data ----------------------------------------------------------
    if df is None:
        df = load_corpus()

    # Shuffle before splitting so class ordering doesn't bias the split
    df = df.sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)
    labels = df["label"].values
    texts  = df["text"].values

    # -- 2. Clean text ----------------------------------------------------
    logger.info(
        "Cleaning %d tweets (map_emoticons=%s) ...", len(texts), map_emoticons
    )
    cleaner = TweetCleaner(map_emoticons=map_emoticons)
    _, cleaned_texts = cleaner.clean_series(texts)

    # -- 3. Stratified split ----------------------------------------------
    # WHY stratified?  Without it, a random split might, by chance, put all
    # negatives in the test set — the model would appear terrible on negatives
    # while actually never having seen enough of them in training.
    from sklearn.model_selection import train_test_split  # noqa: PLC0415
    (X_train_raw, X_test_raw,
     y_train,     y_test) = train_test_split(
        cleaned_texts, labels,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=labels,
    )
    logger.info("Split: %d train / %d test", len(y_train), len(y_test))

    # -- 4. TF-IDF --------------------------------------------------------
    vectorizer, X_train = fit_vectorizer(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)

    # -- 5. (Optional) GridSearchCV ---------------------------------------
    best_params: dict = {}
    if run_grid_search:
        logger.info("Running GridSearchCV ...")
        clf_name = (classifier_name or config.CLASSIFIER).lower()
        if clf_name == "logistic":
            param_grid = {"C": [0.01, 0.1, 1.0, 5.0, 10.0]}
            base_clf   = LogisticRegression(max_iter=1000, random_state=config.RANDOM_SEED)
        elif clf_name == "nb":
            param_grid = {"alpha": [0.1, 0.5, 1.0, 2.0]}
            base_clf   = MultinomialNB()
        else:   # svc
            param_grid = {"estimator__C": [0.1, 1.0, 5.0]}
            base_clf   = CalibratedClassifierCV(LinearSVC(random_state=config.RANDOM_SEED), cv=3)

        gs = GridSearchCV(
            base_clf, param_grid,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED),
            scoring="f1_macro",
            n_jobs=-1,
            verbose=0,
        )
        gs.fit(X_train, y_train)
        best_params = gs.best_params_
        logger.info("GridSearchCV best params: %s  (f1_macro=%.4f)", best_params, gs.best_score_)

    # -- 6. Fit final classifier ------------------------------------------
    clf = _build_classifier(classifier_name)
    if best_params:
        # For logistic/nb the param names match directly;
        # for SVC they're prefixed with "estimator__" which we strip
        clean_params = {k.replace("estimator__", ""): v for k, v in best_params.items()}
        clf.set_params(**clean_params)

    clf.fit(X_train, y_train)

    # -- 7. Evaluate on test set ------------------------------------------
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]   # P(positive)

    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="macro")
    report_str  = classification_report(y_test, y_pred, target_names=["negative", "positive"])
    # output_dict=True gives us a dict we can slice for per-class metrics
    report_dict = classification_report(
        y_test, y_pred, target_names=["negative", "positive"], output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred)

    logger.info("\n=== ML Model Metrics ===\n%s", report_str)
    logger.info("Accuracy: %.4f  |  Macro F1: %.4f", acc, f1)

    # -- 8. VADER baseline ------------------------------------------------
    # Run on the ablated test set so there's no emoticon leak in the baseline either.
    vader_metrics = _run_vader_baseline(X_test_raw, y_test)

    # -- 9. Persist -------------------------------------------------------
    if persist:
        _save_artifacts(clf, vectorizer, cleaner, {
            "accuracy":         round(acc, 4),
            "macro_f1":         round(f1, 4),
            "report":           report_str,
            "confusion_matrix": cm.tolist(),
            "classifier":       (classifier_name or config.CLASSIFIER),
            "map_emoticons":    map_emoticons,
            "best_params":      best_params,
            "vader_baseline":   vader_metrics,
            "training_samples": len(y_train),
            "test_samples":     len(y_test),
        })

    return {
        "classifier":     clf,
        "vectorizer":     vectorizer,
        "cleaner":        cleaner,
        "map_emoticons":  map_emoticons,
        "y_test":         y_test,
        "y_pred":         y_pred,
        "y_proba":        y_proba,
        "X_test_raw":     X_test_raw,
        "accuracy":       acc,
        "macro_f1":       f1,
        "report":         report_str,
        "report_dict":    report_dict,
        "confusion_matrix": cm,
        "vader_metrics":  vader_metrics,
    }


# ---------------------------------------------------------------------------
# VADER baseline
# ---------------------------------------------------------------------------

def _run_vader_baseline(texts: list[str], y_true) -> dict[str, Any]:
    """
    Run NLTK VADER on the test set and return its classification metrics.

    WHY include a rule-based baseline?
      If our trained model can't beat a simple dictionary lookup, we have a
      problem — either the training data is poor, the model is over-fit, or the
      preprocessing is stripping too much signal.  The baseline is the sanity
      check.

    VADER threshold: compound score > 0 -> positive, <= 0 -> negative.
    """
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer  # noqa: PLC0415
        sia = SentimentIntensityAnalyzer()
    except Exception as exc:
        logger.warning("VADER unavailable (%s), skipping baseline", exc)
        return {}

    preds = []
    for text in texts:
        score = sia.polarity_scores(text)["compound"]
        preds.append(1 if score > 0 else 0)

    acc  = accuracy_score(y_true, preds)
    f1   = f1_score(y_true, preds, average="macro")
    report_str = classification_report(y_true, preds, target_names=["negative", "positive"])

    logger.info("\n=== VADER Baseline Metrics ===\n%s", report_str)
    logger.info("VADER Accuracy: %.4f  |  VADER Macro F1: %.4f", acc, f1)

    return {
        "accuracy":  round(acc, 4),
        "macro_f1":  round(f1, 4),
        "report":    report_str,
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def _save_artifacts(clf, vectorizer, cleaner: TweetCleaner, metadata: dict) -> None:
    """Save model, vectorizer, cleaner, and metadata sidecar."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(clf,        config.MODEL_PATH)
    joblib.dump(vectorizer, config.VECTORIZER_PATH)
    # Persist the cleaner so inference uses exactly the same preprocessing
    # settings (crucially, the same map_emoticons flag) as training did.
    joblib.dump(cleaner,    config.CLEANER_PATH)

    metadata["saved_at"] = datetime.utcnow().isoformat()
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2))

    logger.info("Model saved to:      %s", config.MODEL_PATH)
    logger.info("Vectorizer saved to: %s", config.VECTORIZER_PATH)
    logger.info("Cleaner saved to:    %s", config.CLEANER_PATH)
    logger.info("Metadata saved to:   %s", config.METADATA_PATH)


def load_artifacts() -> tuple[Any, Any, TweetCleaner, dict]:
    """
    Load persisted model, vectorizer, cleaner, and metadata from disk.

    Returns
    -------
    (classifier, vectorizer, cleaner, metadata_dict)
    """
    for p in (config.MODEL_PATH, config.VECTORIZER_PATH, config.METADATA_PATH):
        if not p.exists():
            raise FileNotFoundError(
                f"Artifact not found: {p}.  Run `train` first."
            )

    clf        = joblib.load(config.MODEL_PATH)
    vectorizer = joblib.load(config.VECTORIZER_PATH)
    metadata   = json.loads(config.METADATA_PATH.read_text())

    # Load the persisted cleaner so inference mirrors training preprocessing
    # exactly.  Fall back to a default TweetCleaner for models saved before
    # this feature was added.
    if config.CLEANER_PATH.exists():
        cleaner = joblib.load(config.CLEANER_PATH)
    else:
        map_emoticons = metadata.get("map_emoticons", True)
        cleaner = TweetCleaner(map_emoticons=map_emoticons)

    logger.info(
        "Loaded model (accuracy=%.4f, map_emoticons=%s, trained %s)",
        metadata.get("accuracy", "?"),
        metadata.get("map_emoticons", "?"),
        metadata.get("saved_at", "?"),
    )
    return clf, vectorizer, cleaner, metadata


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict_sentiment(texts: list[str]) -> list[dict[str, Any]]:
    """
    Score a list of raw tweet strings using the persisted model.

    Parameters
    ----------
    texts : Raw (uncleaned) tweet strings.

    Returns
    -------
    List of dicts: {"label": "positive"|"negative", "confidence": float}
    """
    if not texts:
        return []

    clf, vectorizer, cleaner, _ = load_artifacts()

    _, cleaned = cleaner.clean_series(texts)
    X = vectorizer.transform(cleaned)

    preds  = clf.predict(X)
    probas = clf.predict_proba(X)

    results = []
    for pred, proba_row in zip(preds, probas):
        label      = "positive" if pred == 1 else "negative"
        confidence = float(max(proba_row))
        results.append({"label": label, "confidence": round(confidence, 4)})

    return results
