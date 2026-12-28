"""Tests for submitting reviews, storing both analyses and the aggregate endpoint."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

import db
from main import app

client = TestClient(app)

SAMPLE = "The burger was baaaaad but the service was good."
OVERPRICED = "Great taste, but way overpriced."
NEGATIVE = "Terrible quality. It broke after one day and customer service was awful."


def submit(text):
    return client.post("/reviews", json={"text": text})


def stored_reviews():
    conn = sqlite3.connect(db.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute("SELECT * FROM reviews ORDER BY id")]
    finally:
        conn.close()


def aggregate():
    response = client.get("/reviews/aggregate")
    assert response.status_code == 200
    return response.json()


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_removed_analyzer_routes_are_gone():
    assert client.post("/sentiment/analyze", json={"text": "good"}).status_code == 404
    assert client.post("/sentiment/analyze/batch", json={"texts": ["good"]}).status_code == 404
    assert client.post("/aspect-sentiment/analyze", json={"text": "good"}).status_code == 404


def test_submit_review_analyzes_and_stores_both_results():
    response = submit(SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == 1
    assert body["text"] == SAMPLE
    assert body["created_at"]

    sentiment = body["sentiment"]
    assert sentiment["sentiment"] == "positive"
    assert sentiment["label"] == 1
    assert sentiment["confidence"] > 0.8
    assert sentiment["probabilities"]["positive"] == pytest.approx(sentiment["confidence"])
    assert sum(sentiment["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)

    aspects = body["aspects"]
    assert aspects["normalized_text"] == "The burger was bad but the service was good."
    terms = {t["term"]: t for t in aspects["terms"]}
    assert terms["burger"]["sentiment"] == "negative"
    assert terms["service"]["sentiment"] == "positive"
    categories = {c["category"]: c for c in aspects["categories"]}
    assert set(categories) == {"food", "service"}
    assert categories["food"]["sentiment"] == "negative"
    assert categories["service"]["sentiment"] == "positive"

    # The stored row holds the same analysis.
    stored = stored_reviews()
    assert len(stored) == 1
    assert stored[0]["id"] == 1
    assert stored[0]["text"] == SAMPLE
    assert stored[0]["sentiment"] == sentiment["sentiment"]
    assert stored[0]["confidence"] == sentiment["confidence"]
    assert "food" in stored[0]["categories"] and "negative" in stored[0]["categories"]
    assert stored[0]["created_at"] == body["created_at"]


def test_submit_review_negative_sentiment():
    body = submit(NEGATIVE).json()
    assert body["sentiment"]["sentiment"] == "negative"
    assert body["sentiment"]["label"] == 0
    assert body["sentiment"]["confidence"] > 0.8
    categories = {c["category"]: c for c in body["aspects"]["categories"]}
    assert categories["service"]["sentiment"] == "negative"


def test_list_reviews_empty_database():
    response = client.get("/reviews")
    assert response.status_code == 200
    assert response.json() == []


def test_list_reviews_returns_stored_analyses_in_order():
    first = submit(SAMPLE).json()
    second = submit(OVERPRICED).json()
    response = client.get("/reviews")
    assert response.status_code == 200
    body = response.json()
    assert [review["id"] for review in body] == [first["id"], second["id"]]
    assert body == [first, second]


def test_aggregate_empty_database():
    body = aggregate()
    assert body["total_reviews"] == 0
    assert body["sentiment"] == {"positive": 0, "negative": 0, "average_confidence": None}
    assert [c["category"] for c in body["categories"]] == [
        "food",
        "service",
        "price",
        "ambience",
        "anecdotes/miscellaneous",
    ]
    assert all(c["mentions"] == 0 and c["average_confidence"] is None for c in body["categories"])
    assert all(c["average_detection_score"] is None for c in body["categories"])
    assert body["terms"] == []


def test_aggregate_combines_stored_analyses():
    first = submit(SAMPLE).json()  # food negative, service positive
    second = submit(OVERPRICED).json()  # food positive, price negative
    third = submit(NEGATIVE).json()  # service negative
    responses = [first, second, third]

    body = aggregate()
    assert body["total_reviews"] == 3

    sentiments = [r["sentiment"] for r in responses]
    assert body["sentiment"]["positive"] == sum(s["sentiment"] == "positive" for s in sentiments)
    assert body["sentiment"]["negative"] == sum(s["sentiment"] == "negative" for s in sentiments)
    assert body["sentiment"]["positive"] + body["sentiment"]["negative"] == 3
    assert body["sentiment"]["average_confidence"] == pytest.approx(
        sum(s["confidence"] for s in sentiments) / 3, abs=1e-4
    )

    categories = {c["category"]: c for c in body["categories"]}
    food = categories["food"]
    assert food["mentions"] == 2
    assert food["positive"] == 1
    assert food["negative"] == 1
    service = categories["service"]
    assert service["mentions"] == 2
    assert service["positive"] == 1
    assert service["negative"] == 1
    price = categories["price"]
    assert price["mentions"] == 1
    assert price["negative"] == 1
    assert categories["ambience"]["mentions"] == 0
    assert categories["ambience"]["average_confidence"] is None
    assert categories["anecdotes/miscellaneous"]["mentions"] == 0

    # Averages are computed from the per-review detections.
    food_detections = [
        c for r in responses for c in r["aspects"]["categories"] if c["category"] == "food"
    ]
    assert food["average_confidence"] == pytest.approx(
        sum(c["confidence"] for c in food_detections) / len(food_detections), abs=1e-4
    )
    assert food["average_detection_score"] == pytest.approx(
        sum(c["detection_score"] for c in food_detections) / len(food_detections), abs=1e-4
    )

    terms = {t["term"]: t for t in body["terms"]}
    assert terms["burger"] == {
        "term": "burger",
        "mentions": 1,
        "positive": 0,
        "negative": 1,
        "neutral": 0,
        "conflict": 0,
    }
    assert terms["service"]["positive"] == 1
    assert terms["taste"]["positive"] == 1
    assert terms["quality"]["negative"] == 1
    assert terms["customer service"]["negative"] == 1
    # All mentioned once: sorted alphabetically.
    assert [t["term"] for t in body["terms"]] == sorted(terms)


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
def test_submit_review_rejects_invalid_input(payload):
    response = client.post("/reviews", json=payload)
    assert response.status_code == 422
    assert stored_reviews() == []


def test_submit_review_over_token_limit_is_rejected_and_not_stored():
    # ~3,000 characters (within the 5,000-char limit) but well over 512 tokens.
    response = submit("The food was great. " * 150)
    assert response.status_code == 422
    assert "too long" in response.json()["detail"].lower()
    assert stored_reviews() == []
