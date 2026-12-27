"""Aspect-based sentiment analysis (ABSA): result schemas + model inference.

Used internally by ``reviews.py``; there is no standalone ABSA route.

Ported from ``predict.py`` (Urban_Bites_Model.zip): a BERT encoder with four
heads - aspect term extraction (ate), aspect term polarity (atp), aspect
category detection (acd) and aspect category polarity (acp). The model weights
are in ``best_real_validation.pt`` and the offline BERT config/tokenizer in
``bert/``.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from preprocessing import normalize_elongations

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS = BASE_DIR / "best_real_validation.pt"
BERT_DIR = BASE_DIR / "bert"

CATEGORIES = ("food", "service", "price", "ambience", "anecdotes/miscellaneous")
SENTIMENTS = ("positive", "negative", "neutral", "conflict")

Sentiment = Literal["positive", "negative", "neutral", "conflict"]
Category = Literal["food", "service", "price", "ambience", "anecdotes/miscellaneous"]

# ---------------------------------------------------------------------------
# Result schemas (embedded in the reviews response)
# ---------------------------------------------------------------------------


class AspectTerm(BaseModel):
    term: str = Field(description="Aspect term found in the review.", examples=["burger"])
    sentiment: Sentiment = Field(description="Sentiment towards the term.", examples=["negative"])
    confidence: float = Field(ge=0.0, le=1.0, examples=[0.989])


class AspectCategory(BaseModel):
    category: Category = Field(description="Aspect category.", examples=["food"])
    detection_score: float = Field(
        ge=0.0, le=1.0, description="How confident the model is that the category is mentioned."
    )
    sentiment: Sentiment = Field(description="Sentiment towards the category.", examples=["negative"])
    confidence: float = Field(ge=0.0, le=1.0, examples=[0.949])


# ---------------------------------------------------------------------------
# Model loading + inference
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load():
    """Load the model, tokenizer and device once (first ABSA call only)."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"ABSA checkpoint not found: {WEIGHTS}")

    source = str(BERT_DIR) if BERT_DIR.is_dir() else "bert-base-uncased"
    config = AutoConfig.from_pretrained(source, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, local_files_only=True)

    net = torch.nn.Module()
    net.bert = AutoModel.from_config(config)
    for name, size in (("ate", 3), ("atp", 4), ("acd", 5), ("acp", 20)):
        setattr(net, name + "_head", torch.nn.Linear(config.hidden_size, size))

    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return net.to(device).eval(), tokenizer, device


def _spans(tags, offsets):
    start = None
    for i, (tag, (a, b)) in enumerate(zip(tags, offsets)):
        if a == b:
            tag = 0
        if start is not None and tag != 2:
            yield start, i
            start = None
        if tag and start is None:
            start = i
    if start is not None:
        yield start, len(tags)


def _sentiment(logits):
    score, idx = logits.softmax(-1).max(-1)
    return {"sentiment": SENTIMENTS[idx.item()], "confidence": round(score.item(), 4)}


def analyze_aspects(text: str, threshold: float = 0.5) -> dict:
    """Return JSON-ready aspect terms and categories with their sentiment."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter an English review.")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    import torch

    net, tokenizer, device = _load()
    clean = normalize_elongations(text)
    x = tokenizer(clean, return_tensors="pt", return_offsets_mapping=True)
    offsets = x.pop("offset_mapping")[0].tolist()
    if len(offsets) > net.bert.config.max_position_embeddings:
        raise ValueError("Review is too long; split it into shorter sentences.")

    terms, categories = [], []
    with torch.inference_mode():
        h = net.bert(**x.to(device)).last_hidden_state[0]

        tags = net.ate_head(h).argmax(-1).tolist()
        for a, b in _spans(tags, offsets):
            term = clean[offsets[a][0]:offsets[b - 1][1]]
            terms.append({"term": term, **_sentiment(net.atp_head(h[a:b].mean(0)))})

        scores = net.acd_head(h[0]).sigmoid().tolist()
        polarities = net.acp_head(h[0]).reshape(5, 4)
        for i, score in enumerate(scores):
            if score >= threshold:
                categories.append(
                    {
                        "category": CATEGORIES[i],
                        "detection_score": round(score, 4),
                        **_sentiment(polarities[i]),
                    }
                )

    return {
        "text": text,
        "normalized_text": clean,
        "terms": terms,
        "categories": categories,
    }
