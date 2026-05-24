"""
preprocessing.py — tweet-specific text cleaning pipeline.

WHY does tweet text need special treatment?
  Tweets are dense with signal that standard NLP pipelines throw away:
  emoticons carry strong sentiment (:) vs :()), hashtags are content words
  (not markup), retweet prefixes are noise, and the vocabulary is informal.
  We handle each of these explicitly before handing off to a standard
  tokenizer + lemmatizer.

Pipeline order matters
----------------------
  1. Handle emojis/emoticons  BEFORE removing punctuation (they ARE punctuation)
  2. Strip URLs / mentions    (no semantic value for sentiment)
  3. Strip HTML entities      (&amp; -> &, then discard)
  4. Hashtag normalisation    (#happy -> happy)
  5. (Optional) negation tagging  BEFORE stopword removal
  6. Lowercase
  7. Tokenize with TweetTokenizer
  8. Remove stopwords + leftover punctuation
  9. Lemmatize
"""

from __future__ import annotations

import html
import logging
import re
from typing import Optional

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Emoticon / emoji -> sentiment token map
#
# WHY map emoticons before removing punctuation?
#   :) is made of punctuation characters.  A naive punctuation strip turns
#   "I love this :)" into "I love this" — erasing a strong positive signal.
#   By replacing them first we get "I love this emo_pos", preserving the
#   signal in a form the TF-IDF vectorizer can use.
# ---------------------------------------------------------------------------
EMOTICON_MAP: dict[str, str] = {
    # Positive
    ":)"  : "emo_pos", ":D"  : "emo_pos", ":-)" : "emo_pos",
    ":-))" : "emo_pos", ";)"  : "emo_pos", "=)"  : "emo_pos",
    "xD"  : "emo_pos", "XD"  : "emo_pos", "^_^" : "emo_pos",
    "❤"   : "emo_pos", "😊"  : "emo_pos", "😁"  : "emo_pos",
    "😄"  : "emo_pos", "😍"  : "emo_pos", "🎉"  : "emo_pos",
    "👍"  : "emo_pos", "💪"  : "emo_pos", "🙂"  : "emo_pos",
    "😂"  : "emo_pos", "🤣"  : "emo_pos",
    # Negative
    ":("  : "emo_neg", ":-(" : "emo_neg", ":/"  : "emo_neg",
    ":-/" : "emo_neg", ":("  : "emo_neg", ":'(" : "emo_neg",
    ";("  : "emo_neg", ">:(" : "emo_neg",
    "😢"  : "emo_neg", "😭"  : "emo_neg", "😠"  : "emo_neg",
    "😡"  : "emo_neg", "💔"  : "emo_neg", "👎"  : "emo_neg",
    "😞"  : "emo_neg", "😔"  : "emo_neg", "😣"  : "emo_neg",
}

# Sort by length descending so multi-char emoticons (e.g. ":-)") match before
# their sub-sequences (e.g. ":)").  We'll build a single compiled regex.
_EMOTICON_PATTERN = re.compile(
    "|".join(re.escape(e) for e in sorted(EMOTICON_MAP, key=len, reverse=True))
)

# Negation words — after these we tag the next N tokens as "not_<token>"
_NEGATION_WORDS = {"not", "no", "never", "neither", "nor", "nobody", "nothing",
                   "nowhere", "hardly", "scarcely", "barely", "doesn't", "isn't",
                   "wasn't", "shouldn't", "wouldn't", "couldn't", "won't",
                   "can't", "don't"}
_NEGATION_SCOPE = 3   # how many tokens to tag after a negation word

# Punctuation / number characters to strip
_PUNCT_RE = re.compile(r"[^a-z\s_]")   # keep only letters, whitespace, underscore
                                         # (underscores join emo_pos / not_good)

# URL regex (catches http, https, www, and bare domain fragments)
_URL_RE = re.compile(
    r"http\S+|www\.\S+",
    re.IGNORECASE,
)

# @mention
_MENTION_RE = re.compile(r"@\w+")

# Retweet prefix "RT" at start or as standalone token
_RT_RE = re.compile(r"\bRT\b")


class TweetCleaner:
    """
    Configurable cleaning pipeline for tweet text.

    All boolean flags are keyword arguments so callers can toggle individual
    steps without subclassing.

    Parameters
    ----------
    map_emoticons      : Replace emoticons with emo_pos/emo_neg tokens.
    handle_negation    : Tag tokens following negation words (not_X).
    use_lemmatization  : Apply WordNetLemmatizer (slightly slower but better).
    remove_stopwords   : Strip NLTK English stopwords.
    min_token_length   : Drop tokens shorter than this after cleaning.
    """

    def __init__(
        self,
        *,
        map_emoticons:     bool = True,
        handle_negation:   bool = True,
        use_lemmatization: bool = True,
        remove_stopwords:  bool = True,
        min_token_length:  int  = 2,
    ) -> None:
        self.map_emoticons    = map_emoticons
        self.handle_negation  = handle_negation
        self.use_lemmatization = use_lemmatization
        self.remove_stopwords = remove_stopwords
        self.min_token_length = min_token_length

        # TweetTokenizer is purpose-built for tweets:
        #   - Preserves emoticons (unlike word_tokenize which splits ":)")
        #   - Normalises repeated characters ("soooo" -> "sooo" with strip_handles)
        #   - Handles contractions gracefully
        # WHY not word_tokenize?  It splits ":-)" into [':', '-', ')'] — three
        # useless tokens instead of one emoticon we've already converted.
        self._tokenizer = TweetTokenizer(preserve_case=False, reduce_len=True)

        self._lemmatizer = WordNetLemmatizer() if use_lemmatization else None

        if remove_stopwords:
            # Keep negation words even when removing stopwords, because they
            # change meaning ("good" vs "not good" vs "never good").
            raw_stops = set(stopwords.words("english"))
            if handle_negation:
                raw_stops -= _NEGATION_WORDS
            self._stopwords = raw_stops
        else:
            self._stopwords = set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def clean(self, text: str) -> tuple[list[str], str]:
        """
        Clean a single tweet.

        Parameters
        ----------
        text : Raw tweet string.

        Returns
        -------
        (tokens, joined_string) — tokens for inspection, joined string for TF-IDF.
        """
        if not isinstance(text, str) or not text.strip():
            return [], ""

        # 1. Strip URLs, @mentions, bare "RT" FIRST — before emoticon mapping,
        #    because "://" in URLs contains the emoticon ":/" and would be
        #    incorrectly converted to "emo_neg" if emoticons ran first.
        text = _URL_RE.sub(" ", text)
        text = _MENTION_RE.sub(" ", text)
        text = _RT_RE.sub(" ", text)

        # 2. Emoticons — two modes, both run BEFORE punctuation stripping:
        #    map_emoticons=True  : replace with emo_pos/emo_neg tokens (preserves signal)
        #    map_emoticons=False : strip entirely (ablation — removes distant-supervision
        #                          label leak present in twitter_samples corpus)
        #    In both cases the emoticon regex must fire here; if we let raw ":)" reach
        #    the punct stripper it might leave residual fragments depending on the tokenizer.
        if self.map_emoticons:
            text = _EMOTICON_PATTERN.sub(lambda m: f" {EMOTICON_MAP[m.group()]} ", text)
        else:
            text = _EMOTICON_PATTERN.sub(" ", text)

        # 3. Decode HTML entities (&amp; -> &, then the & gets stripped later)
        text = html.unescape(text)

        # 4. Hashtag: remove '#' but keep the word
        text = text.replace("#", "")

        # 5. Lowercase (TweetTokenizer does this when preserve_case=False,
        #    but we want it before the punct regex below)
        text = text.lower()

        # 6. Tokenize with TweetTokenizer
        tokens = self._tokenizer.tokenize(text)

        # 7. Negation tagging
        #    WHY is this useful?  "not good" has the opposite sentiment of "good".
        #    Without tagging, TF-IDF sees two independent tokens; with tagging it
        #    sees "not" and "not_good" — the bigram implicitly captures the pair,
        #    but the explicit tag ensures it works even with unigrams-only.
        #    Tradeoff: increases vocabulary size and may overfit on small data.
        if self.handle_negation:
            tokens = self._apply_negation(tokens)

        # 8. Remove punctuation / numbers from individual tokens
        cleaned = []
        for tok in tokens:
            # Preserve compound tokens like emo_pos, not_good (contain underscore)
            if "_" in tok:
                cleaned.append(tok)
                continue
            tok = _PUNCT_RE.sub("", tok)
            if tok:
                cleaned.append(tok)

        # 9. Remove stopwords and short tokens
        cleaned = [
            t for t in cleaned
            if t not in self._stopwords and len(t) >= self.min_token_length
        ]

        # 10. Lemmatize — reduce "running"/"runs"/"ran" -> "run"
        if self._lemmatizer:
            cleaned = [self._lemmatizer.lemmatize(t) for t in cleaned]

        return cleaned, " ".join(cleaned)

    def clean_series(self, texts) -> tuple[list[list[str]], list[str]]:
        """
        Clean an iterable of texts (e.g. a pandas Series).

        Returns parallel lists: (all_token_lists, all_joined_strings).
        Empty / NaN rows produce ([], "") rather than raising.
        """
        all_tokens, all_strings = [], []
        for text in texts:
            toks, joined = self.clean(text if isinstance(text, str) else "")
            all_tokens.append(toks)
            all_strings.append(joined)
        return all_tokens, all_strings

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_negation(self, tokens: list[str]) -> list[str]:
        """
        Tag up to ``_NEGATION_SCOPE`` tokens after each negation word.

        Example: ["i", "do", "not", "like", "this"] ->
                 ["i", "do", "not", "not_like", "not_this"]

        The negation word itself is kept so the vectorizer also sees "not"
        (which may already be in a bigram like "not good").
        """
        result = []
        negate_remaining = 0
        for tok in tokens:
            if tok in _NEGATION_WORDS:
                result.append(tok)
                negate_remaining = _NEGATION_SCOPE
            elif negate_remaining > 0:
                result.append(f"not_{tok}")
                negate_remaining -= 1
                # Reset on sentence-boundary punctuation
                if tok in {".", "!", "?", ",", ";"}:
                    negate_remaining = 0
            else:
                result.append(tok)
        return result


# ---------------------------------------------------------------------------
# Module-level default instance (convenience)
# ---------------------------------------------------------------------------
_default_cleaner: Optional[TweetCleaner] = None


def get_default_cleaner() -> TweetCleaner:
    """Return (and lazily initialise) a shared TweetCleaner with default settings."""
    global _default_cleaner
    if _default_cleaner is None:
        _default_cleaner = TweetCleaner()
    return _default_cleaner


def clean_text(text: str) -> str:
    """One-shot convenience: clean a single text and return the joined string."""
    _, joined = get_default_cleaner().clean(text)
    return joined
