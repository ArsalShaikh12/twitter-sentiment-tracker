"""
features.py — TF-IDF vectorizer setup and utilities.

WHY TF-IDF instead of raw counts or embeddings?
------------------------------------------------
* Raw counts: "the" appears 50× in a document — but it's not 50× as important
  as a term appearing once.  Counts lie about term importance.

* TF-IDF (Term Frequency × Inverse Document Frequency):
  - TF: how often the term appears in THIS document (log-compressed)
  - IDF: how rare the term is across ALL documents (log-compressed)
  Result: common words like "the" get low IDF and therefore low overall weight;
  distinctive words like "thrilled" or "awful" get high weight.

* Embeddings (Word2Vec, BERT, etc.) capture semantic meaning ("good" ≈ "great")
  but require much more data, compute, and infrastructure.  For a first-cut
  sentiment classifier on 10 k labelled examples, TF-IDF + LogisticRegression
  is hard to beat on the accuracy-to-complexity trade-off.

WHY bigrams?
  Unigrams miss "not good" (contains "not" + "good", both common).  Bigrams
  capture the pair as a single feature.  Trigrams add diminishing returns and
  explode the vocabulary.  (1,2) is the Goldilocks range for short texts.
"""

from __future__ import annotations

import logging
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer

from . import config

logger = logging.getLogger(__name__)


def build_vectorizer(**overrides) -> TfidfVectorizer:
    """
    Construct a TfidfVectorizer with project defaults from ``config``.

    Parameters
    ----------
    **overrides : Any keyword argument accepted by TfidfVectorizer;
                  these take precedence over the config defaults.

    Returns
    -------
    An *unfitted* TfidfVectorizer ready for ``fit_transform``.

    Example
    -------
    >>> vec = build_vectorizer(min_df=5)
    >>> X_train = vec.fit_transform(train_texts)
    """
    params = {**config.TFIDF_PARAMS, **overrides}
    logger.debug("Building TF-IDF vectorizer with params: %s", params)
    return TfidfVectorizer(**params)


def fit_vectorizer(texts: Iterable[str], **overrides) -> tuple[TfidfVectorizer, object]:
    """
    Build and fit a vectorizer on the given texts.

    Parameters
    ----------
    texts     : Iterable of cleaned tweet strings.
    **overrides : Passed through to ``build_vectorizer``.

    Returns
    -------
    (fitted_vectorizer, X_sparse_matrix)
    """
    vec = build_vectorizer(**overrides)
    X = vec.fit_transform(texts)
    logger.info(
        "TF-IDF fitted: %d documents, %d features",
        X.shape[0], X.shape[1],
    )
    return vec, X
