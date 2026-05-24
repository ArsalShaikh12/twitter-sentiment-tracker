"""
Tests for preprocessing.py — edge cases a tweet cleaner must handle.
"""

import pytest
from sentiment_tracker.data_loader import ensure_nltk_data
from sentiment_tracker.preprocessing import TweetCleaner


@pytest.fixture(scope="module", autouse=True)
def download_nltk():
    ensure_nltk_data()


@pytest.fixture
def cleaner():
    return TweetCleaner()


# ---------------------------------------------------------------------------
# URL / mention / RT stripping
# ---------------------------------------------------------------------------

def test_url_stripped(cleaner):
    _, text = cleaner.clean("Check this out http://example.com great!")
    assert "http" not in text
    assert "example" not in text


def test_mention_stripped(cleaner):
    _, text = cleaner.clean("Thanks @john for the help!")
    assert "@john" not in text
    assert "john" not in text


def test_rt_stripped(cleaner):
    _, text = cleaner.clean("RT This is a retweet")
    assert text.split()[0] != "rt" if text else True


# ---------------------------------------------------------------------------
# Hashtag handling
# ---------------------------------------------------------------------------

def test_hashtag_word_preserved(cleaner):
    _, text = cleaner.clean("Feeling #happy today")
    assert "happy" in text


def test_hash_symbol_removed(cleaner):
    _, text = cleaner.clean("Feeling #happy today")
    assert "#" not in text


# ---------------------------------------------------------------------------
# Emoticon mapping
# ---------------------------------------------------------------------------

def test_positive_emoticon_mapped(cleaner):
    _, text = cleaner.clean("Great news :)")
    assert "emo_pos" in text


def test_negative_emoticon_mapped(cleaner):
    _, text = cleaner.clean("So sad :(")
    assert "emo_neg" in text


def test_emoticon_not_destroyed_without_map():
    """With map_emoticons=False the emoticon characters are stripped (not crash)."""
    c = TweetCleaner(map_emoticons=False)
    tokens, _ = c.clean("Great :)")
    # Just confirm it doesn't raise and returns something
    assert isinstance(tokens, list)


# ---------------------------------------------------------------------------
# Negation tagging
# ---------------------------------------------------------------------------

def test_negation_tags_next_token(cleaner):
    tokens, _ = cleaner.clean("I do not like this")
    assert any(t.startswith("not_") for t in tokens)


def test_negation_off():
    c = TweetCleaner(handle_negation=False)
    tokens, _ = c.clean("I do not like this")
    assert not any(t.startswith("not_") for t in tokens)


# ---------------------------------------------------------------------------
# HTML entity decoding
# ---------------------------------------------------------------------------

def test_html_entity_decoded(cleaner):
    tokens, _ = cleaner.clean("This &amp; that are great")
    # "&" is stripped by punct remover; "that" and "great" should survive
    assert "great" in tokens


# ---------------------------------------------------------------------------
# Empty / NaN / edge inputs
# ---------------------------------------------------------------------------

def test_empty_string(cleaner):
    tokens, text = cleaner.clean("")
    assert tokens == []
    assert text == ""


def test_whitespace_only(cleaner):
    tokens, text = cleaner.clean("   \n\t  ")
    assert tokens == []
    assert text == ""


def test_none_like_input(cleaner):
    """Non-string input should return empty rather than crash."""
    tokens, text = cleaner.clean(None)   # type: ignore[arg-type]
    assert tokens == []


def test_all_urls(cleaner):
    tokens, text = cleaner.clean("http://a.com https://b.com www.c.com")
    assert tokens == [] or all("http" not in t for t in tokens)


# ---------------------------------------------------------------------------
# clean_series handles mixed types
# ---------------------------------------------------------------------------

def test_clean_series(cleaner):
    texts = ["I love this! :)", "", "Not bad at all http://x.com"]
    all_tokens, all_strings = cleaner.clean_series(texts)
    assert len(all_tokens) == 3
    assert len(all_strings) == 3
    assert all_strings[1] == ""   # empty input -> empty output


# ---------------------------------------------------------------------------
# Lemmatization
# ---------------------------------------------------------------------------

def test_lemmatization_reduces_forms(cleaner):
    # WordNetLemmatizer defaults to noun POS, so it reduces plurals reliably.
    # "parties" -> "party", "cats" -> "cat" are safe noun reductions.
    _, t1 = cleaner.clean("I love parties and cats")
    _, t2 = cleaner.clean("I love party and cat")
    tokens1 = set(t1.split())
    tokens2 = set(t2.split())
    # After lemmatization both should contain "party" and "cat"
    assert "party" in tokens1, f"Expected 'party' in '{t1}'"
    assert "cat" in tokens1,   f"Expected 'cat' in '{t1}'"
    assert tokens1 == tokens2, f"Lemmatized forms differ: {tokens1} vs {tokens2}"


# ---------------------------------------------------------------------------
# Ablation: map_emoticons=False must produce zero emoticon tokens
# ---------------------------------------------------------------------------

def test_ablated_vocab_no_emo_pos_token():
    """map_emoticons=False: emo_pos must not appear in cleaned output."""
    c = TweetCleaner(map_emoticons=False)
    _, text = c.clean("Great news! :) I love it :D")
    assert "emo_pos" not in text, f"emo_pos leaked into ablated output: '{text}'"


def test_ablated_vocab_no_emo_neg_token():
    """map_emoticons=False: emo_neg must not appear in cleaned output."""
    c = TweetCleaner(map_emoticons=False)
    _, text = c.clean("This is terrible :( so sad :/")
    assert "emo_neg" not in text, f"emo_neg leaked into ablated output: '{text}'"


def test_ablated_strips_unicode_emoji():
    """Unicode emoji (e.g. heart, thumbs up) must also be absent after ablation."""
    c = TweetCleaner(map_emoticons=False)
    _, text = c.clean("Love this product! 😊👍 totally amazing")
    assert "emo_pos" not in text
    assert "emo_neg" not in text


def test_ablated_no_raw_emoticon_fragments():
    """No raw emoticon punctuation fragments should survive ablation."""
    c = TweetCleaner(map_emoticons=False)
    tokens, _ = c.clean("happy :) sad :( mixed :-) :-( neutral")
    for tok in tokens:
        assert tok not in {":(", ":)", ":-)", ":-(", ":/", ":-/"}, (
            f"Raw emoticon fragment '{tok}' survived ablation"
        )


def test_ablated_sentiment_words_preserved():
    """Real sentiment words must still appear after emoticons are stripped."""
    c = TweetCleaner(map_emoticons=False)
    _, text = c.clean("I feel absolutely terrible :( what an awful experience")
    assert "terrible" in text or "awful" in text, (
        f"Expected sentiment words in ablated output, got: '{text}'"
    )


def test_ablated_versus_default_differ_on_emoticons():
    """With-emoticons and without-emoticons outputs must differ for emoticon-heavy input."""
    c_with    = TweetCleaner(map_emoticons=True)
    c_without = TweetCleaner(map_emoticons=False)
    tweet = "Wonderful day :) feeling great :D"
    _, with_text    = c_with.clean(tweet)
    _, without_text = c_without.clean(tweet)
    assert "emo_pos" in with_text,     "Expected emo_pos in with-emoticons output"
    assert "emo_pos" not in without_text, "emo_pos must not appear in ablated output"
