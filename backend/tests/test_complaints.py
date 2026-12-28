"""Tests for complaint classification, storage, and summaries."""

import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

import complaint_classifier
import complaints
import db
from main import app

client = TestClient(app)

CATEGORIES = [
    "cancellation",
    "cold_food",
    "courier_problem",
    "late_delivery",
    "missing_item",
    "payment_issue",
    "refund_request",
    "wrong_order",
]


def submit(text):
    return client.post("/complaints", json={"text": text})


def stored_complaints():
    conn = sqlite3.connect(db.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute("SELECT * FROM complaints ORDER BY id")]
    finally:
        conn.close()


def summary():
    response = client.get("/complaints/aggregate")
    assert response.status_code == 200
    return response.json()


def test_classifier_encodes_raw_text_and_returns_model_prediction(monkeypatch):
    seen = {}

    class FakeEncoder:
        def encode(self, texts, **kwargs):
            seen["texts"] = texts
            seen["kwargs"] = kwargs
            return np.zeros((1, 384), dtype=np.float32)

    class FakeClassifier:
        classes_ = np.array(CATEGORIES)

        def predict(self, vectors):
            assert vectors.shape == (1, 384)
            return np.array(["payment_issue"])

    monkeypatch.setattr(
        complaint_classifier, "_load_resources", lambda: (FakeEncoder(), FakeClassifier())
    )
    assert complaints.classify_complaint("  I was charged twice.  ") == "payment_issue"
    assert seen["texts"] == [
        "Represent this sentence for searching relevant passages: I was charged twice."
    ]
    assert seen["kwargs"]["normalize_embeddings"] is True


def test_classifier_rejects_blank_text_without_loading_model(monkeypatch):
    monkeypatch.setattr(
        complaint_classifier,
        "_load_resources",
        lambda: pytest.fail("blank input must be rejected before model loading"),
    )
    with pytest.raises(ValueError, match="must not be empty"):
        complaints.classify_complaint("  ")


def test_submit_complaint_stores_text_and_category(monkeypatch):
    monkeypatch.setattr(complaints, "classify_complaint", lambda text: "late_delivery")
    text = "My order arrived 40 minutes late and the fries were cold."
    response = submit(text)
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == 1
    assert body["text"] == text
    assert body["category"] == "late_delivery"
    assert body["created_at"]

    stored = stored_complaints()
    assert len(stored) == 1
    assert stored[0]["id"] == 1
    assert stored[0]["text"] == text
    assert stored[0]["category"] == body["category"]
    assert stored[0]["created_at"] == body["created_at"]


def test_submitted_complaint_uses_classifier_result(monkeypatch):
    monkeypatch.setattr(complaints, "classify_complaint", lambda text: "cold_food")
    body = submit("The pizza was freezing.").json()
    assert body["category"] == "cold_food"
    assert stored_complaints()[0]["category"] == "cold_food"


def test_summary_empty_database():
    body = summary()
    assert body == {
        "total_complaints": 0,
        "categories": [{"category": c, "count": 0} for c in CATEGORIES],
    }


def test_summary_counts_complaints_per_category(monkeypatch):
    labels = iter(["late_delivery", "cold_food", "late_delivery", "refund_request"])
    monkeypatch.setattr(complaints, "classify_complaint", lambda text: next(labels))
    for text in [
        "It arrived an hour late.",
        "The burger was cold.",
        "Still waiting for my food.",
        "I want my money back.",
    ]:
        assert submit(text).status_code == 200

    body = summary()
    assert body["total_complaints"] == 4
    counts = {entry["category"]: entry["count"] for entry in body["categories"]}
    assert counts == {
        "cancellation": 0,
        "cold_food": 1,
        "courier_problem": 0,
        "late_delivery": 2,
        "missing_item": 0,
        "payment_issue": 0,
        "refund_request": 1,
        "wrong_order": 0,
    }
    assert [entry["category"] for entry in body["categories"]] == CATEGORIES


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"text": ""},
        {"text": "   \n\t "},
        {"text": 123},
        {"text": "x" * 5001},
    ],
)
def test_submit_complaint_rejects_invalid_input(payload):
    response = client.post("/complaints", json=payload)
    assert response.status_code == 422
    assert stored_complaints() == []
