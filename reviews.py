"""Customer reviews: analyze with both sentiment models, store, and aggregate.

Submitting a review runs it through the TF-IDF sentiment analyzer
(``sentiment.py``) and the BERT aspect-based analyzer (``aspect_sentiment.py``),
stores the combined result in the ``reviews`` table and returns it. The
aggregate endpoint summarises all stored reviews.
"""

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

import db
from aspect_sentiment import (
    CATEGORIES,
    SENTIMENTS,
    AspectCategory,
    AspectTerm,
    Category,
    analyze_aspects,
)
from sentiment import SentimentResponse, analyze_review

MAX_TEXT_LENGTH = 5000

ReviewText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT_LENGTH),
]


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class ReviewRequest(BaseModel):
    text: ReviewText = Field(
        description="Review text to analyze and store.",
        examples=["The burger was baaaaad but the service was good."],
    )


class AspectAnalysis(BaseModel):
    normalized_text: str = Field(
        description="Review text after collapsing stretched words (e.g. 'baaaaad' -> 'bad')."
    )
    terms: list[AspectTerm] = Field(description="Aspect terms found in the review.")
    categories: list[AspectCategory] = Field(
        description="Aspect categories detected in the review."
    )


class ReviewResponse(BaseModel):
    id: int = Field(description="Stored review id.", examples=[1])
    text: str = Field(description="Original review text.")
    created_at: str = Field(description="UTC timestamp when the review was stored.")
    sentiment: SentimentResponse = Field(description="Overall review sentiment.")
    aspects: AspectAnalysis = Field(description="Aspect terms and categories with their sentiment.")


class SentimentAggregate(BaseModel):
    positive: int = Field(ge=0)
    negative: int = Field(ge=0)
    average_confidence: float | None = Field(
        ge=0.0, le=1.0, description="Null when there are no reviews."
    )


class CategoryAggregate(BaseModel):
    category: Category
    mentions: int = Field(ge=0, description="Reviews where this category was detected.")
    positive: int = Field(ge=0)
    negative: int = Field(ge=0)
    neutral: int = Field(ge=0)
    conflict: int = Field(ge=0)
    average_confidence: float | None = Field(
        ge=0.0, le=1.0, description="Average polarity confidence; null when never detected."
    )
    average_detection_score: float | None = Field(
        ge=0.0, le=1.0, description="Average detection score; null when never detected."
    )


class TermAggregate(BaseModel):
    term: str = Field(examples=["burger"])
    mentions: int = Field(ge=0)
    positive: int = Field(ge=0)
    negative: int = Field(ge=0)
    neutral: int = Field(ge=0)
    conflict: int = Field(ge=0)


class ReviewAggregate(BaseModel):
    total_reviews: int = Field(ge=0)
    sentiment: SentimentAggregate
    categories: list[CategoryAggregate] = Field(
        description="Every aspect category, in model order, with zero counts when never detected."
    )
    terms: list[TermAggregate] = Field(description="Detected aspect terms, most mentioned first.")


# ---------------------------------------------------------------------------
# Analysis + storage
# ---------------------------------------------------------------------------


def create_review(text: str) -> dict:
    """Analyze a review with both models, store the result and return it."""
    sentiment = analyze_review(text)
    aspects = analyze_aspects(text)
    aspects.pop("text", None)  # the review text is already in the response
    saved = db.save_review(text, sentiment, aspects)
    return {
        "id": saved["id"],
        "text": text,
        "created_at": saved["created_at"],
        "sentiment": sentiment,
        "aspects": aspects,
    }


def list_reviews() -> list[dict]:
    """Return saved reviews with their individual sentiment and aspect analysis, newest first."""
    rows = db.list_reviews()
    return [
        {
            "id": row["id"],
            "text": row["text"],
            "created_at": row["created_at"],
            "sentiment": {
                "sentiment": row["sentiment"],
                "label": row["label"],
                "confidence": row["confidence"],
                "probabilities": row["probabilities"],
            },
            "aspects": {
                "normalized_text": row["normalized_text"],
                "terms": row["terms"],
                "categories": row["categories"],
            },
        }
        for row in reversed(rows)
    ]


def aggregate_reviews() -> dict:
    """Aggregate sentiment and aspect results over all stored reviews."""
    rows = db.list_reviews()
    total = len(rows)

    categories = {
        name: {
            "category": name,
            "mentions": 0,
            **{sentiment: 0 for sentiment in SENTIMENTS},
            "confidence": 0.0,
            "detection_score": 0.0,
        }
        for name in CATEGORIES
    }
    terms: dict[str, dict] = {}
    for row in rows:
        for category in row["categories"]:
            entry = categories[category["category"]]
            entry["mentions"] += 1
            entry[category["sentiment"]] += 1
            entry["confidence"] += category["confidence"]
            entry["detection_score"] += category["detection_score"]
        for term in row["terms"]:
            name = " ".join(term["term"].lower().split())
            if not name:
                continue
            entry = terms.setdefault(
                name, {"term": name, "mentions": 0, **{s: 0 for s in SENTIMENTS}}
            )
            entry["mentions"] += 1
            entry[term["sentiment"]] += 1

    category_rows = []
    for entry in categories.values():
        mentions = entry["mentions"]
        category_rows.append(
            {
                "category": entry["category"],
                "mentions": mentions,
                **{sentiment: entry[sentiment] for sentiment in SENTIMENTS},
                "average_confidence": round(entry["confidence"] / mentions, 4) if mentions else None,
                "average_detection_score": (
                    round(entry["detection_score"] / mentions, 4) if mentions else None
                ),
            }
        )

    return {
        "total_reviews": total,
        "sentiment": {
            "positive": sum(row["sentiment"] == "positive" for row in rows),
            "negative": sum(row["sentiment"] == "negative" for row in rows),
            "average_confidence": (
                round(sum(row["confidence"] for row in rows) / total, 4) if total else None
            ),
        },
        "categories": category_rows,
        "terms": sorted(terms.values(), key=lambda entry: (-entry["mentions"], entry["term"])),
    }
