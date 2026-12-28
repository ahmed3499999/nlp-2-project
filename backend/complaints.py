"""Customer complaint categorization, storage, and aggregation.

The current classifier is a transparent, deterministic keyword baseline. It is
intended to replace the old random placeholder while a labeled complaint dataset
and a validated learned model are prepared. Ambiguous or unsupported text is
rejected so the API does not silently assign a misleading category.
"""

import re
from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

import db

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

# Patterns are category-specific; multiword phrases carry more weight than a
# broad single word. Keep this table small and auditable until labeled examples
# support a supervised classifier.
_CATEGORY_PATTERNS = {
    "cancellation": (
        (r"\bcancel(?:led|ed|ling|lation)?\b", 3),
        (r"\bstop (?:the )?order\b", 3),
    ),
    "cold_food": (
        (r"\bcold\b|\blukewarm\b|\bfrozen\b", 2),
        (r"\bsoggy\b|\bstale\b|\bmelted\b", 2),
        (r"\bfood (?:was )?cold\b", 3),
    ),
    "courier_problem": (
        (r"\bcourier\b|\bdriver\b|\bdelivery person\b", 2),
        (r"\b(?:rude|unprofessional) driver\b", 3),
        (r"\b(?:left|dumped) (?:it|the order) outside\b", 3),
        (r"\b(?:wrong address|never called|could not reach)\b", 2),
    ),
    "late_delivery": (
        (r"\blate\b|\bdelayed\b|\boverdue\b", 2),
        (r"\b(?:still waiting|has not arrived|hasn't arrived)\b", 3),
        (r"\btook (?:too long|\d+ minutes?)\b", 2),
    ),
    "missing_item": (
        (r"\bmissing\b|\bforgot(?:ten)?\b|\bomitted\b", 2),
        (r"\bnot (?:in|included with) (?:the )?(?:bag|order)\b", 3),
        (r"\b(?:left out|wasn't included|was not included)\b", 3),
    ),
    "payment_issue": (
        (r"\bcharged (?:twice|again|incorrectly)\b", 3),
        (r"\bdouble[- ]charged\b|\bovercharged\b", 3),
        (r"\bpayment\b|\bbilling\b|\bcredit card\b|\bdebit card\b", 2),
        (r"\bcharge\b|\btransaction\b", 1),
    ),
    "refund_request": (
        (r"\brefund(?:ed)?\b|\breimburse(?:ment|d)?\b", 3),
        (r"\bmoney back\b|\bcompensation\b", 3),
    ),
    "wrong_order": (
        (r"\bwrong (?:order|item|dish|meal)\b", 3),
        (r"\bincorrect (?:order|item)\b|\bnot what i ordered\b", 3),
        (r"\b(?:received|got) the wrong\b|\bitems? were swapped\b", 3),
    ),
}
_COMPILED_PATTERNS = {
    category: tuple((re.compile(pattern), weight) for pattern, weight in patterns)
    for category, patterns in _CATEGORY_PATTERNS.items()
}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class ComplaintRequest(BaseModel):
    text: ComplaintText = Field(
        description="Complaint text to categorize and store.",
        examples=["My order arrived 40 minutes late and the fries were cold."],
    )


class ComplaintResponse(BaseModel):
    id: int = Field(description="Stored complaint id.", examples=[1])
    text: str = Field(description="Original complaint text.")
    category: Category = Field(
        description="Predicted category from complaint text.",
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


# ---------------------------------------------------------------------------
# Classification + storage
# ---------------------------------------------------------------------------


def classify_complaint(text: str) -> str:
    """Return the highest-scoring category or reject unsupported complaint text.

    Scores are lexical evidence weights, not probabilities. Ties are resolved
    with a fixed category order for repeatable API behavior.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("complaint text must not be empty")

    normalized = " ".join(text.lower().split())
    scores = {}
    for category, patterns in _COMPILED_PATTERNS.items():
        scores[category] = sum(
            weight for pattern, weight in patterns if pattern.search(normalized)
        )

    best_score = max(scores.values(), default=0)
    if best_score == 0:
        raise ValueError(
            "Could not identify a supported complaint category. "
            "Please include details about the order issue."
        )
    return next(category for category in CATEGORIES if scores[category] == best_score)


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
