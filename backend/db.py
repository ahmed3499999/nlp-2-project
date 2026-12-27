"""Minimal SQLite storage: orders, bookings, reviews and complaints.

The chatbot saves the summary text it already shows the customer under a
sequential reference (``ORD-0001`` / ``RSV-0001``). Reviews are stored with
the results of both sentiment analyzers, and complaints with their predicted
category. Plain ``sqlite3`` from the standard library only: no ORM, no
migrations. Delete the database file to reset.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("URBAN_BITES_DB", BASE_DIR / "urban_bites.db"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    reference  TEXT UNIQUE,
    text       TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bookings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    reference  TEXT UNIQUE,
    text       TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reviews (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    text            TEXT NOT NULL,
    sentiment       TEXT NOT NULL,
    label           INTEGER NOT NULL,
    confidence      REAL NOT NULL,
    probabilities   TEXT NOT NULL,  -- JSON
    normalized_text TEXT NOT NULL,
    terms           TEXT NOT NULL,  -- JSON
    categories      TEXT NOT NULL,  -- JSON
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS complaints (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    text       TEXT NOT NULL,
    category   TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the database file and tables if they do not exist yet."""
    conn = connect()
    try:
        with conn:
            conn.executescript(_SCHEMA)
    finally:
        conn.close()


def _save(table: str, prefix: str, text: str) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = connect()
    try:
        with conn:
            cur = conn.execute(
                f"INSERT INTO {table} (text, created_at) VALUES (?, ?)", (text, now)
            )
            reference = f"{prefix}-{cur.lastrowid:04d}"
            conn.execute(
                f"UPDATE {table} SET reference = ? WHERE id = ?", (reference, cur.lastrowid)
            )
    finally:
        conn.close()
    return reference


def save_order(text: str) -> str:
    """Store an order summary and return its reference, e.g. 'ORD-0001'."""
    return _save("orders", "ORD", text)


def save_booking(text: str) -> str:
    """Store a table-booking summary and return its reference, e.g. 'RSV-0001'."""
    return _save("bookings", "RSV", text)


def save_review(text: str, sentiment: dict, aspects: dict) -> dict:
    """Store a review with its sentiment + aspect analyses; return id + created_at."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = connect()
    try:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO reviews (
                    text, sentiment, label, confidence, probabilities,
                    normalized_text, terms, categories, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    text,
                    sentiment["sentiment"],
                    sentiment["label"],
                    sentiment["confidence"],
                    json.dumps(sentiment["probabilities"]),
                    aspects["normalized_text"],
                    json.dumps(aspects["terms"]),
                    json.dumps(aspects["categories"]),
                    now,
                ),
            )
    finally:
        conn.close()
    return {"id": cur.lastrowid, "created_at": now}


def list_reviews() -> list[dict]:
    """Return all stored reviews, oldest first, with JSON columns decoded."""
    conn = connect()
    try:
        rows = conn.execute("SELECT * FROM reviews ORDER BY id").fetchall()
    finally:
        conn.close()
    reviews = []
    for row in rows:
        review = dict(row)
        for column in ("probabilities", "terms", "categories"):
            review[column] = json.loads(review[column])
        reviews.append(review)
    return reviews


def save_complaint(text: str, category: str) -> dict:
    """Store a complaint with its category; return id + created_at."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn = connect()
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO complaints (text, category, created_at) VALUES (?, ?, ?)",
                (text, category, now),
            )
    finally:
        conn.close()
    return {"id": cur.lastrowid, "created_at": now}


def list_complaints() -> list[dict]:
    """Return all stored complaints, oldest first."""
    conn = connect()
    try:
        rows = conn.execute("SELECT * FROM complaints ORDER BY id").fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


init_db()
