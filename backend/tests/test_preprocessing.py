"""Tests for the shared preprocessing module."""

from preprocessing import (
    clean_faq_text,
    normalize_elongations,
    normalize_text,
    preprocess_text,
    tokenize,
)


def test_preprocess_strips_html_and_lowercases():
    result = preprocess_text("<b>GREAT</b> product<br/>Loved it!")
    assert "great" in result
    assert "loved" in result
    assert "<" not in result
    assert result == result.lower()


def test_preprocess_expands_contractions_and_keeps_negation():
    # "don't" -> "do not" and "isn't" -> "is not"; then stopwords drop
    # "do" and "is" while the negation words are preserved.
    result = preprocess_text("I don't like it, it isn't good.")
    assert result == "not like not good"
    assert "don't" not in result
    assert "isn't" not in result


def test_preprocess_removes_urls_emails_and_stopwords():
    result = preprocess_text(
        "This is the best snack, visit https://example.com or email me@test.com!"
    )
    tokens = result.split()
    assert "http" not in result
    assert "example" not in result
    assert "test" not in tokens
    assert "@" not in result
    assert "best" in tokens
    assert "snack" in tokens
    assert "the" not in tokens
    assert "is" not in tokens


def test_preprocess_empty_input():
    assert preprocess_text("") == ""
    assert preprocess_text(None) == ""


def test_normalize_text_lowercases_and_collapses_whitespace():
    assert normalize_text("  Cheese   BEEF\nBurger ") == "cheese beef burger"


def test_tokenize_returns_offsets():
    text = "I want 2 cheese-burgers, please!"
    tokens = tokenize(text)
    assert [t for t, _, _ in tokens] == ["I", "want", "2", "cheese-burgers", ",", "please", "!"]
    assert all(text[start:end] == token for token, start, end in tokens)


def test_normalize_elongations():
    assert (
        normalize_elongations("The burger was baaaaad but the service was goooood.")
        == "The burger was bad but the service was good."
    )
    assert (
        normalize_elongations("Amaaaazing food, sloooow service, terrrrible price")
        == "amazing food, slow service, terrible price"
    )
    assert normalize_elongations("soooo tasty") == "so tasty"
    assert normalize_elongations("good food") == "good food"


def test_clean_faq_text_applies_synonyms_and_drops_filler_words():
    assert clean_faq_text("Can I pick up my order?") == "pickup order"
    assert clean_faq_text("Do you offer refunds?") == "offer refund"
    assert clean_faq_text("How much is delivery?") == "how much delivery"
    assert clean_faq_text("I want to reserve a table") == "want reserve table"
    # Only filler words: keep them instead of returning an empty string.
    assert clean_faq_text("is it?") == "is it"
