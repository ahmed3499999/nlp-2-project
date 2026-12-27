"""Review sentiment analysis: TF-IDF / Logistic Regression inference.

Used internally by ``reviews.py``; there is no standalone sentiment route.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
from pydantic import BaseModel, Field

from preprocessing import preprocess_text

MODEL_PATH = Path(
    os.getenv("SENTIMENT_MODEL_PATH")
    or Path(__file__).resolve().parent / "tfidf_logistic_regression.joblib"
)


# ---------------------------------------------------------------------------
# Result schema (embedded in the reviews response)
# ---------------------------------------------------------------------------


class SentimentProbabilities(BaseModel):
    negative: float = Field(ge=0.0, le=1.0)
    positive: float = Field(ge=0.0, le=1.0)


class SentimentResponse(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Predicted sentiment label.",
        examples=["positive"],
    )
    label: Literal[0, 1] = Field(
        description="Predicted class id (0 = negative, 1 = positive).",
        examples=[1],
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model probability for the predicted sentiment.",
        examples=[0.98],
    )
    probabilities: SentimentProbabilities = Field(
        description="Probability distribution across both sentiments.",
    )


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_artifact():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Sentiment model artifact not found: {MODEL_PATH}")
    artifact = joblib.load(MODEL_PATH)
    return artifact["tfidf"], artifact["model"]


def analyze_review(text: str) -> dict:
    """Predict positive/negative sentiment for a single review."""
    vectorizer, model = _load_artifact()
    proba = model.predict_proba(vectorizer.transform([preprocess_text(text)]))[0]

    classes = [int(c) for c in model.classes_]
    negative_p = float(proba[classes.index(0)])
    positive_p = float(proba[classes.index(1)])
    label = 1 if positive_p >= negative_p else 0
    return {
        "sentiment": "positive" if label == 1 else "negative",
        "label": label,
        "confidence": positive_p if label == 1 else negative_p,
        "probabilities": {"negative": negative_p, "positive": positive_p},
    }
