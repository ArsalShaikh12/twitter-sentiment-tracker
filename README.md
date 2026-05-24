# Twitter / X Sentiment Tracker

A complete, production-quality Python pipeline that trains a sentiment classifier on real
tweets, scores any timestamped CSV, and produces interactive Plotly visualizations that show
how public opinion shifts over time.

**No Twitter API key required.** Training uses NLTK's built-in `twitter_samples` corpus
(5 000 positive + 5 000 negative real tweets). A synthetic demo CSV is generated automatically
so the trend charts always have a story to tell.

---

## Quick start

```bash
# 1. Clone / download the project
cd sentiment-tracker

# 2. Install dependencies (Python 3.10+)
python -m pip install -e .

# 3. Run the full demo end-to-end (train -> score -> visualize)
python -m sentiment_tracker run-all
```

Open the HTML files printed at the end in any browser. No server needed.

---

## Project structure

```
sentiment-tracker/
  data/
    demo_tweets.csv          # synthetic demo (real text, synthetic timestamps)
  models/                    # persisted model + vectorizer (created by `train`)
  outputs/                   # generated HTML charts (created by `visualize`)
  src/sentiment_tracker/
    config.py                # all paths, seeds, hyperparams — one source of truth
    data_loader.py           # corpus load, demo generation, CSV auto-detection
    preprocessing.py         # tweet cleaning pipeline (emoticons, negation, lemma)
    features.py              # TF-IDF vectorizer setup
    model.py                 # train, evaluate, VADER baseline, persist, predict
    visualize.py             # 5 interactive Plotly charts
    pipeline.py              # orchestrates every subcommand
    cli.py                   # argparse entrypoint
  tests/
    test_preprocessing.py
    test_data_loader.py
    test_model.py
  requirements.txt
  pyproject.toml
```

---

## CLI reference

```bash
# Train on the built-in corpus (default: LogisticRegression)
python -m sentiment_tracker train

# Train with a different classifier
python -m sentiment_tracker train --classifier svc
python -m sentiment_tracker train --classifier nb

# Tune hyperparameters with GridSearchCV before the final fit
python -m sentiment_tracker train --grid-search

# Train on your own labelled CSV (needs a text + label column)
python -m sentiment_tracker train --data path/to/my_tweets.csv

# Generate the synthetic demo CSV
python -m sentiment_tracker generate-demo

# Score any CSV (appends sentiment + confidence columns)
python -m sentiment_tracker score data/demo_tweets.csv

# Build all charts from a scored CSV
python -m sentiment_tracker visualize data/demo_tweets.scored.csv

# Weekly resample instead of daily
python -m sentiment_tracker visualize data/demo_tweets.scored.csv --resample W

# Full demo pipeline at once
python -m sentiment_tracker run-all
```

---

## Plugging in real data

To use your own tweets, export them to a CSV with at least these columns
(column names are auto-detected — see the aliases in `data_loader.py`):

| Column | Aliases accepted | Required? |
|--------|-----------------|-----------|
| `text` | tweet, content, body, message, post | Yes |
| `timestamp` | date, created_at, time, datetime | For trend charts |
| `label` | sentiment, class, polarity | For evaluation only |

**Free / low-cost data sources:**
- **NLTK twitter_samples** — 10 000 labelled tweets, already bundled (used for training).
- **Kaggle datasets** — search "twitter sentiment" for labelled CSVs.
- **Academic datasets** — SemEval, TweetEval, SST.
- **Paid API** — Twitter / X API v2 Basic tier allows limited historical access.
- **snscrape** (may break as X changes its API) — `pip install snscrape`.

---

## Generated charts

| File | What it shows |
|------|--------------|
| `sentiment_trend.html` | % positive per day + 7-day rolling average. An orange dashed line marks the engineered "product launch" event at day 35 where sentiment shifts from mostly-negative to mostly-positive. |
| `volume_sentiment.html` | Dual-axis: tweet volume (grey bars, left axis) + % positive (green line, right axis). Lets you see whether a spike in activity is celebratory or critical. |
| `distribution.html` | Bar + donut showing the overall positive / negative split across all scored tweets. |
| `confusion_matrix.html` | 2x2 heatmap of true vs. predicted labels on the held-out test set. The count and row-percentage in each cell show where the model is right and where it slips. |
| `top_terms.html` | Top-20 TF-IDF coefficients for positive and negative classes — a window into what the model "thinks" sentiment looks like. |

---

## Results from `run-all`

Trained on 10 000 real tweets (8 000 train / 2 000 test), fixed seed 42:

```
=== ML Model (LogisticRegression + TF-IDF) ===
              precision  recall  f1-score  support
   negative       0.99    0.99      0.99     1000
   positive       0.99    0.99      0.99     1000
   accuracy                         0.99     2000
   macro f1                         0.99

=== VADER Baseline (rule-based) ===
              precision  recall  f1-score  support
   negative       0.63    0.67      0.65     1000
   positive       0.64    0.60      0.62     1000
   accuracy                         0.64     2000
   macro f1                         0.63

ML vs VADER:  dF1 = +0.36  dAccuracy = +0.36
```

The trained model is **35+ percentage points better** than the rule-based VADER baseline,
demonstrating that even a simple bag-of-words model trained on in-domain data crushes a
generic lexicon.

---

## Honest evaluation — the distant-supervision label leak

The 99.45% accuracy above is **inflated**. Here is why, and what the real number is.

### The leak

NLTK's `twitter_samples` corpus uses *distant supervision*: tweets were automatically
labelled by the presence of `:)` (positive) or `:(` (negative) emoticons, then the
emoticons were left in the text.  The default preprocessing maps those to `emo_pos` and
`emo_neg` tokens.

**The model is not reading sentiment — it is reading the label.**  `emo_pos` and `emo_neg`
are the top-weighted features (visible in `top_terms.html`), and they are essentially a
copy of the target variable smuggled into the input.

### The ablation

Run `python -m sentiment_tracker compare` to train both variants on the same split and seed:

```
python -m sentiment_tracker compare
```

Results (LogisticRegression, seed 42, 10 000 tweets, 80/20 split):

```
Variant                              Accuracy  Macro F1   Pos F1   Neg F1
--------------------------------------------------------------------------
ML with emoticons (label leak):        0.9945    0.9945   0.9945   0.9945
ML without emoticons (honest):         0.7695    0.7691   0.7600   0.7783
VADER baseline (rule-based):           0.6345    0.6341   0.6226   0.6457
--------------------------------------------------------------------------

Honest ML improvement over VADER:  dF1 = +0.1350
Emoticon leak inflated Macro F1 by: +0.2254  (29.3% relative)
```

### What the numbers mean

| Metric | Value | Interpretation |
|--------|-------|---------------|
| ML with emoticons | 0.9945 F1 | **Misleading** — mostly reads the label |
| ML without emoticons | 0.7691 F1 | **Honest** — learns from real word patterns |
| VADER (rule-based) | 0.6341 F1 | No training; just a sentiment lexicon |
| Honest gain over VADER | +13.5 pp F1 | The real value of training |

**77% is the number to report.** It still beats VADER by 13 percentage points, which
demonstrates that the model genuinely learned something from word patterns — but it is
far from the apparent 99% headline figure.

### The ablated top-terms chart

`outputs/top_terms_ablated.html` shows what the model learns once the shortcut is removed.
Instead of `emo_pos` / `emo_neg` at the top, you see real sentiment vocabulary:
positive features like `thank`, `great`, `love`, `happy`, `wonderful`; negative features
like `miss`, `sad`, `hate`, `sorry`, `disappoint`.  This is the genuine signal the model
extracts from tweet text.

### Reproducing the ablation

```bash
# Side-by-side table + ablated top-terms chart
python -m sentiment_tracker compare

# Train and save the ablated model as the persisted model
python -m sentiment_tracker train --no-emoticons
```

---

## Generalization — OOD probe set

The 77% figure comes from held-out `twitter_samples` data — the same distribution
the model trained on.  To test *real* generalization, a hand-labeled out-of-distribution
probe set (`data/ood_eval.csv`) was built from scratch: no emoticons, no tweet-like text,
drawn from six linguistically distinct categories.

```bash
# Train honest model first, then evaluate
python -m sentiment_tracker train --no-emoticons
python -m sentiment_tracker evaluate-ood
```

### Results (LogisticRegression, no-emoticons model, 45 OOD examples)

```
  In-corpus accuracy (same distribution): 0.7695
  OOD accuracy (out-of-distribution):     0.6444  (gap: -12.5 pp)
  OOD Macro F1:                           0.6400
```

### Accuracy by category

| Category | N | Correct | Accuracy | Notes |
|----------|---|---------|----------|-------|
| positive_clear | 10 | 9 | 90.0% | Unambiguous praise — generalizes well |
| negative_clear | 10 | 9 | 90.0% | Explicit complaints — generalizes well |
| negation | 8 | 5 | 62.5% | "not terrible", "can't say I'm disappointed" — some slip |
| sarcasm | 7 | 2 | 28.6% | Model reads surface tokens, misses irony entirely |
| mixed | 5 | 2 | 40.0% | "Loved the first two acts. The ending ruined it." — nets out wrong |
| neutral_edge | 5 | 2 | 40.0% | Lukewarm / factual — lands on the wrong side |

### What the numbers reveal

The model is a surface-token classifier.  It excels when sentiment vocabulary is
unambiguous (`outstanding`, `waste`, `incredible`) and falls apart when the surface
tokens contradict the intended meaning.

**Sarcasm is the hardest case (28.6%).**  "Absolutely thrilled the new UI hides every
feature" contains strong positive tokens (`thrilled`, `absolutely`) and the model
predicts positive with 73.6% confidence — exactly backwards.

**Confident wrong predictions (selected)**

| Text (truncated) | True | Pred | Conf |
|------------------|------|------|------|
| "Great concept, poor execution. Solid idea but disappoint..." | NEG | POS | 79% |
| "Can't say I'm disappointed by the result to be honest." | POS | NEG | 79% |
| "Absolutely thrilled the new UI hides every single featu..." | NEG | POS | 74% |
| "This isn't terrible. I have definitely had much worse." | POS | NEG | 68% |

These are the failure modes of a bag-of-words model: no syntax, no context window,
no understanding that "not terrible" ≠ "terrible."

### Reproducing

```bash
# Re-run OOD evaluation (requires trained honest model)
python -m sentiment_tracker evaluate-ood

# Point at a custom probe file
python -m sentiment_tracker evaluate-ood --data path/to/my_labels.csv
```

The full per-example table (sorted wrong-first, then by confidence) is printed to
the terminal and the OOD confusion matrix is saved to `outputs/confusion_matrix_ood.html`.

---

## How it works — concepts for learners

### Tweet preprocessing

Raw tweet text is noisy in ways that general NLP tools don't handle well.
The `TweetCleaner` pipeline does this, in order:

1. **Strip URLs first** — `://` contains `:/` which looks like the emoticon `:-/`.
   Always remove URLs before mapping emoticons.
2. **Emoticon → sentiment token** — `:)` → `emo_pos`, `:(` → `emo_neg`.
   Do this *before* removing punctuation, because emoticons *are* punctuation.
3. **Hashtag normalisation** — drop `#` but keep the word. `#happy` → `happy`.
4. **Negation tagging** — `not good` → `not`, `not_good`.
   Without this, a bag-of-words model sees "not" and "good" as independent signals
   and might score the phrase as positive.
5. **TweetTokenizer** — purpose-built for tweets. Unlike `word_tokenize`, it doesn't
   split `:-)` into three useless tokens.
6. **Stopword removal + lemmatization** — reduce vocabulary while keeping meaning.

### TF-IDF

TF-IDF weights each word by how distinctive it is for a document vs. the whole corpus.
A word like "the" appears everywhere (low IDF → low weight). A word like "thrilled"
is rare and discriminating (high IDF → high weight). `sublinear_tf=True` applies
`log(1 + count)` so the 100th occurrence of a word doesn't count 100x the first.

Bigrams (`ngram_range=(1,2)`) capture phrases like "not good" that unigrams miss.

### Classifier choice

| Classifier | Pros | Cons | Best for |
|-----------|------|------|----------|
| LogisticRegression | Calibrated probabilities, interpretable coefficients | Slower than NB | Default; when you need confidence scores |
| MultinomialNB | Extremely fast, works with tiny data | Independence assumption is wrong for text | Real-time / streaming |
| LinearSVC | Often best raw accuracy on text | No native probabilities | When accuracy is paramount |

### Evaluation metrics

- **Accuracy** — fraction of correct predictions. Can be misleading on imbalanced data.
- **Precision** — of all tweets predicted positive, how many actually are?
- **Recall** — of all truly positive tweets, how many did we catch?
- **F1** — harmonic mean of precision and recall. Macro F1 weights both classes equally.
- **Confusion matrix** — shows the full 2x2 breakdown of right/wrong per class.

### Time-series resampling

Individual tweet sentiment is noisy. Resampling to daily or weekly means smooths this:
`ts.resample("D").mean()` converts a time-indexed Series into one value per day.
A 7-day rolling mean on top smooths week-level noise so multi-week trends stand out.

---

## Running the tests

```bash
python -m pytest tests/ -v
```

59 tests covering preprocessing edge cases (URLs in emoticons, negation, HTML entities,
empty inputs), data loader column detection, and model train + predict smoke tests.

---

## Reproducing the demo exactly

```bash
python -m sentiment_tracker run-all
```

Fixed seed (`RANDOM_SEED = 42` in `config.py`) guarantees identical results every run.
