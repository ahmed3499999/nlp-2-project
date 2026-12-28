"""Raw-text complaint classification demo for the trained category model."""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_ID = os.environ.get("EMBED_MODEL_ID", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MODEL_DIR = Path(__file__).resolve().parent


def load_artifact(name: str):
    """Load a Space-local artifact, a project model, or a Hub model artifact."""
    local_paths = (MODEL_DIR / name, MODEL_DIR.parent / "models" / name)
    for local_path in local_paths:
        if local_path.exists():
            return joblib.load(local_path)

    from huggingface_hub import hf_hub_download

    repo_id = os.environ.get("HF_MODEL_REPO", "shaked08/food-support-copilot-classifier")
    return joblib.load(hf_hub_download(repo_id=repo_id, filename=name, repo_type="model"))


encoder = SentenceTransformer(MODEL_ID)
classifier = load_artifact("clf_category.joblib")


def classify_complaint(message: str) -> tuple[str, dict[str, float]]:
    """Return the predicted category and model probability for every category."""
    if not message or not message.strip():
        raise gr.Error("Enter a complaint before classifying it.")

    vector = encoder.encode(
        [QUERY_PREFIX + message.strip()],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    probabilities = classifier.predict_proba(np.asarray(vector, dtype=np.float32))[0]
    scores = {str(label): float(score) for label, score in zip(classifier.classes_, probabilities)}
    return max(scores, key=scores.get), scores


with gr.Blocks(title="Food Support Complaint Classifier") as demo:
    gr.Markdown(
        "# Food Support Complaint Classifier\n"
        "Enter a customer complaint to predict one of the eight support categories. "
        "Scores are model probabilities from a classifier trained on synthetic tickets."
    )
    complaint = gr.Textbox(
        label="Customer complaint",
        placeholder="My order arrived late and the food was cold.",
        lines=4,
    )
    submit = gr.Button("Classify complaint", variant="primary")
    category = gr.Textbox(label="Predicted category", interactive=False)
    scores = gr.Label(label="Category scores", num_top_classes=8)
    submit.click(classify_complaint, inputs=complaint, outputs=[category, scores])
    complaint.submit(classify_complaint, inputs=complaint, outputs=[category, scores])


if __name__ == "__main__":
    demo.launch()
