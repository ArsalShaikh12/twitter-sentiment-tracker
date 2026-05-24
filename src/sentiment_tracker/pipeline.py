"""
pipeline.py — orchestrates the full train -> generate-demo -> score -> visualize flow.

Each function corresponds to a CLI subcommand and can be called independently
from Python (useful for notebooks or testing).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from . import config
from .data_loader import generate_demo, load_corpus, load_csv, ensure_nltk_data
from .model import train, load_artifacts, predict_sentiment
from . import visualize

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------

def run_train(
    data_path: Optional[Path] = None,
    classifier: Optional[str] = None,
    grid_search: bool = False,
    no_emoticons: bool = False,
) -> dict:
    """
    Train the model and persist artifacts.

    Parameters
    ----------
    data_path     : Optional path to a labelled CSV (text + label columns).
                    If None, uses the built-in NLTK corpus.
    classifier    : "logistic", "nb", or "svc".
    grid_search   : Run GridSearchCV before final fit.
    no_emoticons  : If True, run in ablation mode — emoticons are stripped
                    rather than mapped to emo_pos/emo_neg tokens.  This
                    removes the distant-supervision label leak present in the
                    twitter_samples corpus and gives a more honest accuracy.

    Returns
    -------
    Training result dict (metrics, objects).
    """
    ensure_nltk_data()

    if data_path:
        logger.info("Loading training data from: %s", data_path)
        df = load_csv(Path(data_path))
        if "label" not in df.columns:
            raise ValueError(
                "Training from a CSV requires a label column.  "
                "Add a 'label' or 'sentiment' column (0/1 or negative/positive)."
            )
    else:
        logger.info("Loading built-in NLTK twitter_samples corpus ...")
        df = load_corpus()

    result = train(
        df=df,
        classifier_name=classifier,
        run_grid_search=grid_search,
        map_emoticons=not no_emoticons,
        persist=True,
    )

    label = "ML without emoticons (ablated)" if no_emoticons else "ML with emoticons"
    print("\n" + "=" * 60)
    print(f"  TRAINING COMPLETE  [{label}]")
    print("=" * 60)
    print(f"  Accuracy : {result['accuracy']:.4f}")
    print(f"  Macro F1 : {result['macro_f1']:.4f}")
    print("\n--- Classification Report (ML model) ---")
    print(result["report"])

    if result.get("vader_metrics"):
        v = result["vader_metrics"]
        print("--- VADER Baseline ---")
        print(f"  Accuracy : {v['accuracy']:.4f}")
        print(f"  Macro F1 : {v['macro_f1']:.4f}")
        print("\n--- Classification Report (VADER) ---")
        print(v["report"])
        delta_f1  = result["macro_f1"] - v["macro_f1"]
        delta_acc = result["accuracy"] - v["accuracy"]
        print(f"\n  ML vs VADER:  dF1={delta_f1:+.4f}  dAccuracy={delta_acc:+.4f}")

    print("=" * 60)

    cm_path = visualize.confusion_heatmap(result["confusion_matrix"])
    print(f"\n  Confusion matrix -> {cm_path}")

    terms_path = visualize.top_terms(result["vectorizer"], result["classifier"])
    if terms_path:
        print(f"  Top terms        -> {terms_path}")

    return result


# ---------------------------------------------------------------------------
# compare  (emoticon ablation experiment)
# ---------------------------------------------------------------------------

def run_comparison(classifier: Optional[str] = None) -> None:
    """
    Train both variants on the identical split/seed and print a side-by-side
    comparison table.

    WHY this matters
    ----------------
    NLTK's twitter_samples corpus uses *distant supervision*: tweets were
    auto-labelled by the presence of :) (positive) or :( (negative) emoticons.
    Our default preprocessing maps those to emo_pos/emo_neg tokens, which are
    essentially the label disguised as a feature.  That is why the model
    achieves 99.45% accuracy — it is mostly reading the label it was given,
    not understanding sentiment.

    The ablated variant strips emoticons entirely so the model must learn from
    actual words.  That accuracy is the honest number.

    Outputs
    -------
    * Printed comparison table (accuracy, macro F1, per-class F1).
    * outputs/top_terms_ablated.html  — top terms without the emoticon shortcut,
      showing the real sentiment vocabulary the model learned.
    """
    ensure_nltk_data()

    print("\n" + "=" * 68)
    print("  EMOTICON ABLATION EXPERIMENT")
    print("=" * 68)
    print(
        "\n  twitter_samples is distant-supervised: tweets were auto-labelled\n"
        "  by :) / :( emoticons. Mapping those to emo_pos/emo_neg leaks the\n"
        "  label into the feature space — that's why baseline accuracy is ~99%.\n"
        "\n  This experiment trains on the same split/seed twice:\n"
        "    (a) WITH emoticons  -> shows the leak\n"
        "    (b) WITHOUT emoticons -> honest accuracy from words alone\n"
    )

    # Load corpus once; both runs shuffle with the same seed, so the
    # train/test document sets are identical — only preprocessing differs.
    df = load_corpus()

    # --- (a) With emoticons — save to disk as the "official" model ----------
    print("[1/2] Training WITH emoticons (persist=True) ...")
    result_with = train(
        df=df,
        classifier_name=classifier,
        map_emoticons=True,
        persist=True,
    )
    print(f"      Accuracy={result_with['accuracy']:.4f}  Macro F1={result_with['macro_f1']:.4f}")

    # --- (b) Without emoticons — in-memory only (don't overwrite the model) -
    print("[2/2] Training WITHOUT emoticons (persist=False) ...")
    result_without = train(
        df=df,
        classifier_name=classifier,
        map_emoticons=False,
        persist=False,
    )
    print(f"      Accuracy={result_without['accuracy']:.4f}  Macro F1={result_without['macro_f1']:.4f}")

    # --- Build the comparison table -----------------------------------------
    # Per-class F1 lives in report_dict under keys "negative" and "positive".
    def _row(result: dict) -> tuple[float, float, float, float]:
        rd = result["report_dict"]
        return (
            result["accuracy"],
            result["macro_f1"],
            rd["positive"]["f1-score"],
            rd["negative"]["f1-score"],
        )

    # VADER baseline from the ablated run (no emoticon shortcuts in text)
    vader = result_without.get("vader_metrics", {})

    w_acc, w_f1, w_pf1, w_nf1 = _row(result_with)
    wo_acc, wo_f1, wo_pf1, wo_nf1 = _row(result_without)
    v_acc  = vader.get("accuracy", float("nan"))
    v_f1   = vader.get("macro_f1", float("nan"))

    # Per-class VADER F1 — extract from VADER's own report
    def _vader_class_f1(result: dict, cls: str) -> float:
        try:
            from sklearn.metrics import classification_report  # noqa: PLC0415
            from nltk.sentiment import SentimentIntensityAnalyzer  # noqa: PLC0415
            sia = SentimentIntensityAnalyzer()
            preds = [1 if sia.polarity_scores(t)["compound"] > 0 else 0
                     for t in result["X_test_raw"]]
            rd = classification_report(
                result["y_test"], preds,
                target_names=["negative", "positive"],
                output_dict=True,
            )
            return rd[cls]["f1-score"]
        except Exception:
            return float("nan")

    v_pf1 = _vader_class_f1(result_without, "positive")
    v_nf1 = _vader_class_f1(result_without, "negative")

    col_w = 38
    num_w = 10

    def _fmt(v: float) -> str:
        return f"{v:.4f}".rjust(num_w)

    sep = "-" * (col_w + num_w * 4 + 2)
    header = (
        f"{'Variant':<{col_w}}"
        f"{'Accuracy':>{num_w}}"
        f"{'Macro F1':>{num_w}}"
        f"{'Pos F1':>{num_w}}"
        f"{'Neg F1':>{num_w}}"
    )

    print("\n" + "=" * 68)
    print("  COMPARISON TABLE")
    print("=" * 68)
    print(header)
    print(sep)
    print(
        f"{'ML with emoticons (label leak):':<{col_w}}"
        f"{_fmt(w_acc)}{_fmt(w_f1)}{_fmt(w_pf1)}{_fmt(w_nf1)}"
    )
    print(
        f"{'ML without emoticons (honest):':<{col_w}}"
        f"{_fmt(wo_acc)}{_fmt(wo_f1)}{_fmt(wo_pf1)}{_fmt(wo_nf1)}"
    )
    print(
        f"{'VADER baseline (rule-based):':<{col_w}}"
        f"{_fmt(v_acc)}{_fmt(v_f1)}{_fmt(v_pf1)}{_fmt(v_nf1)}"
    )
    print(sep)

    honest_gain = wo_f1 - v_f1
    print(
        f"\n  Honest ML improvement over VADER: "
        f"dF1={honest_gain:+.4f}  dAccuracy={wo_acc - v_acc:+.4f}"
    )
    print(
        f"  Emoticon leak inflated Macro F1 by: {w_f1 - wo_f1:+.4f} "
        f"({(w_f1 - wo_f1) / wo_f1 * 100:.1f}% relative)"
    )
    print("=" * 68)

    # --- Generate ablated top-terms chart -----------------------------------
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    ablated_path = visualize.top_terms(
        result_without["vectorizer"],
        result_without["classifier"],
        output_filename="top_terms_ablated.html",
    )
    if ablated_path:
        print(f"\n  Ablated top-terms chart -> {ablated_path}")
        print(
            "  (These are the real sentiment words — no emo_pos/emo_neg shortcut.)\n"
        )


# ---------------------------------------------------------------------------
# evaluate-ood
# ---------------------------------------------------------------------------

def run_evaluate_ood(ood_path: Optional[Path] = None) -> dict:
    """
    Evaluate the persisted model against the hand-labeled OOD probe set.

    WHY OOD evaluation?
      Held-out accuracy on twitter_samples (77%) tells us how well the model
      generalises *within* the same distribution it was trained on.  It says
      nothing about whether the model works on text from a different source.
      This function scores a small set of sentences that were written to be
      stylistically different from the corpus and covers linguistic patterns
      the corpus lacks: sarcasm, multi-clause negation, mixed sentiment, and
      deliberately neutral phrasing.

    The per-example table is sorted by predicted confidence (highest first)
    so that confident-but-wrong predictions — the most instructive failures —
    appear at the top.

    Parameters
    ----------
    ood_path : Path to OOD CSV.  Must have ``text``, ``label``, and ideally
               a ``category`` column.  Defaults to ``config.OOD_EVAL_CSV``.

    Returns
    -------
    dict with accuracy, macro_f1, report, confusion_matrix, and per-row DataFrame.
    """
    ood_path = Path(ood_path) if ood_path else config.OOD_EVAL_CSV
    if not ood_path.exists():
        raise FileNotFoundError(
            f"OOD probe set not found: {ood_path}.  "
            "It should already be at data/ood_eval.csv in the project."
        )

    # Load persisted model (clf + vectorizer + cleaner)
    clf, vectorizer, cleaner, metadata = load_artifacts()
    map_emoticons = metadata.get("map_emoticons", True)
    in_corpus_acc = metadata.get("accuracy", float("nan"))

    SEP = "=" * 68
    sep = "-" * 68

    print(f"\n{SEP}")
    print("  OOD EVALUATION — hand-labeled probe set")
    print(SEP)
    print(
        f"  Model:             {metadata.get('classifier', '?')}  "
        f"(map_emoticons={map_emoticons})"
    )
    print(f"  Trained:           {metadata.get('saved_at', '?')}")
    print(f"  In-corpus accuracy (same distribution): {in_corpus_acc:.4f}")

    if map_emoticons:
        print(
            "\n  WARNING: The persisted model was trained WITH emoticons (label leak).\n"
            "  For an honest OOD comparison run `train --no-emoticons` first.\n"
        )

    # Load OOD CSV
    df = load_csv(ood_path)
    if "label" not in df.columns:
        raise ValueError(
            "OOD CSV must have a 'label' column (0=negative, 1=positive)."
        )
    has_category = "category" in df.columns

    print(f"\n  OOD probe set:     {ood_path}")
    print(f"  Examples:          {len(df)}")
    if has_category:
        cats = df["category"].value_counts().to_dict()
        for cat, n in sorted(cats.items()):
            print(f"    {cat:<20} {n}")

    # Clean and score using the persisted cleaner (mirrors training preprocessing)
    _, cleaned = cleaner.clean_series(df["text"].tolist())
    X = vectorizer.transform(cleaned)
    preds  = clf.predict(X)
    probas = clf.predict_proba(X)

    y_true = df["label"].values
    y_pred = preds
    conf   = [float(max(p)) for p in probas]

    acc        = accuracy_score(y_true, y_pred)
    f1         = f1_score(y_true, y_pred, average="macro")
    report_str = classification_report(
        y_true, y_pred, target_names=["negative", "positive"]
    )
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n{sep}")
    print("  OVERALL METRICS")
    print(sep)
    print(f"  Accuracy : {acc:.4f}  (in-corpus: {in_corpus_acc:.4f})")
    print(f"  Macro F1 : {f1:.4f}")
    print(f"\n{report_str}")

    # --- Category breakdown ------------------------------------------------
    if has_category:
        print(sep)
        print("  ACCURACY BY CATEGORY")
        print(sep)
        cat_col_w = 22
        print(f"  {'Category':<{cat_col_w}}  {'N':>3}  {'Correct':>7}  {'Accuracy':>8}")
        print(f"  {'-'*cat_col_w}  {'---':>3}  {'-------':>7}  {'--------':>8}")
        for cat in sorted(df["category"].unique()):
            mask    = df["category"] == cat
            n       = mask.sum()
            correct = int((y_pred[mask] == y_true[mask]).sum())
            cat_acc = correct / n
            print(
                f"  {cat:<{cat_col_w}}  {n:>3}  {correct:>7}  {cat_acc:>8.2%}"
            )

    # --- Per-example table ------------------------------------------------
    # Build a working DataFrame so we can sort and iterate cleanly
    detail = df[["text"]].copy()
    detail["category"] = df["category"] if has_category else "—"
    detail["true"]     = ["POS" if v == 1 else "NEG" for v in y_true]
    detail["pred"]     = ["POS" if v == 1 else "NEG" for v in y_pred]
    detail["conf"]     = conf
    detail["correct"]  = (y_pred == y_true)

    # Sort: wrong predictions first within each confidence bucket,
    # then by confidence descending — surfaces confident mistakes at the top
    detail = detail.sort_values(
        ["correct", "conf"], ascending=[True, False]
    ).reset_index(drop=True)

    txt_w  = 55   # max chars of text shown
    cat_w  = 14
    print(f"\n{sep}")
    print("  PER-EXAMPLE  (wrong first, then by confidence desc)")
    print(sep)
    header = (
        f"  {'#':>3}  {'Category':<{cat_w}}  "
        f"{'True':>4}  {'Pred':>4}  {'Conf':>6}  Text"
    )
    print(header)
    print(f"  {'-'*3}  {'-'*cat_w}  {'----':>4}  {'----':>4}  {'------':>6}  ----")

    for i, row in enumerate(detail.itertuples(), 1):
        marker   = "" if row.correct else "  <-- WRONG"
        raw_text = str(row.text)
        display  = (raw_text[:txt_w] + "...") if len(raw_text) > txt_w else raw_text
        cat_disp = str(row.category)[:cat_w]
        print(
            f"  {i:>3}  {cat_disp:<{cat_w}}  "
            f"{row.true:>4}  {row.pred:>4}  {row.conf:>6.3f}  "
            f"{display}{marker}"
        )

    # --- Save OOD confusion matrix as HTML --------------------------------
    cm_path = visualize.confusion_heatmap(
        cm, output_filename="confusion_matrix_ood.html"
    )

    print(f"\n{SEP}")
    print(
        f"  OOD accuracy {acc:.4f} vs in-corpus {in_corpus_acc:.4f} "
        f"(gap: {in_corpus_acc - acc:+.4f})"
    )
    print(f"  Confusion matrix (OOD) -> {cm_path}")
    print(SEP)

    return {
        "accuracy":         acc,
        "macro_f1":         f1,
        "report":           report_str,
        "confusion_matrix": cm,
        "detail":           detail,
    }


# ---------------------------------------------------------------------------
# generate-demo
# ---------------------------------------------------------------------------

def run_generate_demo(output_path: Optional[Path] = None) -> Path:
    """
    Create the synthetic timestamped demo CSV.

    This is labelled SYNTHETIC in the data — the text is real (from NLTK corpus)
    but the timestamps and sentiment-shift curve are artificially engineered.
    """
    out = Path(output_path) if output_path else config.DEMO_CSV
    df  = generate_demo(output_path=out)
    print(f"\nGenerated demo CSV: {len(df):,} tweets -> {out}")
    print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"  Positive:   {df['label'].sum():,}  ({df['label'].mean():.1%})")
    print(f"  Negative:   {(~df['label'].astype(bool)).sum():,}")
    return out


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

def run_score(
    input_path: Path,
    output_path: Optional[Path] = None,
    text_col: Optional[str] = None,
    timestamp_col: Optional[str] = None,
) -> Path:
    """
    Load a CSV, score each row with the persisted model, write results.

    Appends ``sentiment`` (0/1) and ``confidence`` columns.
    """
    input_path  = Path(input_path)
    output_path = Path(output_path) if output_path else input_path.with_suffix(".scored.csv")

    df = load_csv(input_path, text_col=text_col, timestamp_col=timestamp_col)

    logger.info("Scoring %d rows ...", len(df))
    results = predict_sentiment(df["text"].tolist())

    df["sentiment"]  = [r["label"] == "positive" for r in results]
    df["sentiment"]  = df["sentiment"].astype(int)
    df["confidence"] = [r["confidence"] for r in results]

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    pos_pct = df["sentiment"].mean() * 100
    print(f"\nScored {len(df):,} tweets -> {output_path}")
    print(f"  Positive: {pos_pct:.1f}%  |  Negative: {100-pos_pct:.1f}%")
    return output_path


# ---------------------------------------------------------------------------
# visualize
# ---------------------------------------------------------------------------

def run_visualize(
    scored_path: Path,
    resample: str = config.DEFAULT_RESAMPLE,
) -> list[Path]:
    """
    Build all Plotly charts from a scored CSV and save to outputs/.

    Returns
    -------
    List of generated HTML file paths.
    """
    scored_path = Path(scored_path)
    df = pd.read_csv(scored_path)

    if "sentiment" not in df.columns:
        raise ValueError(
            "The input CSV must have a 'sentiment' column (0/1).  "
            "Run `score` first to add predictions."
        )

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    paths: list[Path] = []

    if "timestamp" in df.columns and df["timestamp"].notna().any():
        paths.append(visualize.sentiment_trend(df, resample=resample))
        paths.append(visualize.volume_sentiment(df, resample=resample))
    else:
        logger.warning("No timestamp column — skipping trend and volume charts")

    paths.append(visualize.distribution(df))

    try:
        clf, vec, _, _ = load_artifacts()
        p = visualize.top_terms(vec, clf)
        if p:
            paths.append(p)
    except FileNotFoundError:
        logger.info("No trained model found — skipping top-terms chart")

    print("\nGenerated charts:")
    for p in paths:
        print(f"  {p}")
    return paths


# ---------------------------------------------------------------------------
# run-all  (end-to-end demo)
# ---------------------------------------------------------------------------

def run_all(
    classifier: Optional[str] = None,
    resample: str = config.DEFAULT_RESAMPLE,
) -> None:
    """
    Full end-to-end demo:
      1. Train model on NLTK corpus
      2. Generate synthetic demo CSV
      3. Score the demo CSV
      4. Build all visualizations
    """
    print("\n" + "=" * 60)
    print("  SENTIMENT TRACKER — Full Pipeline")
    print("=" * 60)

    print("\n[1/4] Training model ...")
    run_train(classifier=classifier)

    print("\n[2/4] Generating demo data ...")
    demo_path = run_generate_demo()

    print("\n[3/4] Scoring demo data ...")
    scored_path = run_score(demo_path)

    print("\n[4/4] Building visualizations ...")
    chart_paths = run_visualize(scored_path, resample=resample)

    print("\n" + "=" * 60)
    print("  DONE — open these files in your browser:")
    print("=" * 60)
    for p in chart_paths:
        print(f"  {p}")
    print()
