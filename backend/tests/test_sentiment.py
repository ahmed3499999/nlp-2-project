"""Unit tests for the sentiment analyzer (used by the reviews pipeline)."""

import pytest

from sentiment import analyze_review


def test_analyze_positive_review():
    result = analyze_review(
        "This product is absolutely amazing! I love it and will buy again."
    )
    assert result["sentiment"] == "positive"
    assert result["label"] == 1
    assert result["confidence"] > 0.8
    assert result["probabilities"]["positive"] == pytest.approx(result["confidence"])
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)


def test_analyze_negative_review():
    result = analyze_review(
        "Terrible quality. It broke after one day and customer service was awful."
    )
    assert result["sentiment"] == "negative"
    assert result["label"] == 0
    assert result["confidence"] > 0.8
    assert result["probabilities"]["negative"] == pytest.approx(result["confidence"])
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
