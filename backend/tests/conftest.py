"""Shared test setup: temporary SQLite database and TF-IDF FAQ mode.

Both environment variables must be set before the app modules are imported:
``db.py`` reads ``URBAN_BITES_DB`` at import time and ``faq.py`` reads
``FAQ_METHOD`` when the retriever is first built. TF-IDF keeps the suite fast;
the BGE-small path is exercised by the live smoke run instead.
"""

import os
import tempfile
from pathlib import Path

_TMP_DIR = Path(tempfile.mkdtemp(prefix="urban_bites_test_"))
os.environ["URBAN_BITES_DB"] = str(_TMP_DIR / "test.db")
os.environ["FAQ_METHOD"] = "tfidf"

import pytest  # noqa: E402

import db  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_database():
    """Give every test an empty database (references restart at 0001)."""
    db.DB_PATH.unlink(missing_ok=True)
    db.init_db()
    yield
