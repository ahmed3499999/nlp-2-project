"""Raw-text inference for the trained restaurant complaint category model."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "models" / "complaint_category.joblib"
EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def _load_resources():
    """Load the sentence encoder and classifier once per API process."""
    from complaints import CATEGORIES

    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Complaint classifier artifact is missing: {MODEL_PATH}")

    import joblib
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(EMBED_MODEL_ID)
    classifier = joblib.load(MODEL_PATH)
    model_classes = tuple(str(label) for label in classifier.classes_)
    if set(model_classes) != set(CATEGORIES):
        raise RuntimeError(
            "Complaint classifier classes do not match the API category schema: "
            f"{model_classes}"
        )
    return encoder, classifier


def classify_text(text: str) -> str:
    """Encode raw complaint text and return the trained model's top category."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("complaint text must not be empty")

    encoder, classifier = _load_resources()
    vectors = encoder.encode(
        [QUERY_PREFIX + text.strip()],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return str(classifier.predict(vectors)[0])
