"""Unit tests for the aspect-based sentiment analyzer (used by the reviews pipeline)."""

import pytest

from aspect_sentiment import analyze_aspects

SAMPLE = "The burger was baaaaad but the service was good."


def test_aspect_terms_and_categories():
    result = analyze_aspects(SAMPLE)
    assert result["text"] == SAMPLE
    assert result["normalized_text"] == "The burger was bad but the service was good."

    terms = {t["term"]: t for t in result["terms"]}
    assert terms["burger"]["sentiment"] == "negative"
    assert terms["burger"]["confidence"] > 0.9
    assert terms["service"]["sentiment"] == "positive"
    assert terms["service"]["confidence"] > 0.9

    categories = {c["category"]: c for c in result["categories"]}
    assert set(categories) == {"food", "service"}
    assert categories["food"]["sentiment"] == "negative"
    assert categories["service"]["sentiment"] == "positive"
    for category in result["categories"]:
        assert 0.0 <= category["detection_score"] <= 1.0
        assert 0.0 <= category["confidence"] <= 1.0


def test_threshold_filters_categories():
    default = analyze_aspects(SAMPLE)
    low = analyze_aspects(SAMPLE, 0.0)
    high = analyze_aspects(SAMPLE, 0.99)
    assert len(default["categories"]) == 2
    assert len(low["categories"]) == 5
    assert high["categories"] == []
    # Terms are not affected by the category threshold.
    assert low["terms"] == default["terms"] == high["terms"]


def test_review_over_token_limit_raises():
    # ~3,000 characters, well over the 512-token limit of the model.
    with pytest.raises(ValueError, match="too long"):
        analyze_aspects("The food was great. " * 150)
