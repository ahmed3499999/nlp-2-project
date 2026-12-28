"""Customer complaints: classify, store and summarize."""

from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

import db
from complaint_classifier import classify_text

MAX_TEXT_LENGTH = 5000

CATEGORIES = (
    "cancellation",
    "cold_food",
    "courier_problem",
    "late_delivery",
    "missing_item",
    "payment_issue",
    "refund_request",
    "wrong_order",
)

Category = Literal[
    "cancellation",
    "cold_food",
    "courier_problem",
    "late_delivery",
    "missing_item",
    "payment_issue",
    "refund_request",
    "wrong_order",
]

ComplaintText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT_LENGTH),
]


class ComplaintRequest(BaseModel):
    text: ComplaintText = Field(
        description="Complaint text to categorize and store.",
        examples=["My order arrived 40 minutes late and the fries were cold."],
    )


class ComplaintResponse(BaseModel):
    id: int = Field(description="Stored complaint id.", examples=[1])
    text: str = Field(description="Original complaint text.")
    category: Category = Field(
        description="Category predicted from complaint text by the trained classifier.",
        examples=["late_delivery"],
    )
    created_at: str = Field(description="UTC timestamp when the complaint was stored.")


class CategoryCount(BaseModel):
    category: Category
    count: int = Field(ge=0, description="Stored complaints in this category.")


class ComplaintSummary(BaseModel):
    total_complaints: int = Field(ge=0)
    categories: list[CategoryCount] = Field(
        description="Every category, in fixed order, with zero counts when unused."
    )


def classify_complaint(text: str) -> str:
    """Classify complaint text using the trained embedding model."""
    return classify_text(text)


def create_complaint(text: str) -> dict:
    """Classify a complaint, store it and return it."""
    category = classify_complaint(text)
    saved = db.save_complaint(text, category)
    return {
        "id": saved["id"],
        "text": text,
        "category": category,
        "created_at": saved["created_at"],
    }


def summarize_complaints() -> dict:
    """Count stored complaints per category."""
    rows = db.list_complaints()
    counts = Counter(row["category"] for row in rows)
    return {
        "total_complaints": len(rows),
        "categories": [
            {"category": category, "count": counts.get(category, 0)}
            for category in CATEGORIES
        ],
    }
