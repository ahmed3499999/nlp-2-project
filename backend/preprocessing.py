"""Shared text preprocessing for Urban Bites features.

All feature-specific cleaning lives here so every feature processes text the
same way. The current logic mirrors ``sentiment_classification.ipynb``.
"""

import html
import re
from functools import lru_cache

import nltk
from bs4 import BeautifulSoup
from nltk.corpus import stopwords

# Preserve negation words because they are important for sentiment analysis.
NEGATION_WORDS = {
    "no",
    "nor",
    "not",
    "never",
    "neither",
    "nobody",
    "nothing",
    "nowhere",
    "cannot",
}

CONTRACTIONS = {
    "can't": "can not",
    "cannot": "can not",
    "won't": "will not",
    "n't": " not",
    "i'm": "i am",
    "it's": "it is",
    "that's": "that is",
    "what's": "what is",
    "there's": "there is",
    "i've": "i have",
    "we've": "we have",
    "they've": "they have",
    "you've": "you have",
    "i'll": "i will",
    "we'll": "we will",
    "they'll": "they will",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "doesn't": "does not",
    "don't": "do not",
    "didn't": "did not",
    "couldn't": "could not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "haven't": "have not",
    "hasn't": "has not",
}

# Match longer contractions first.
CONTRACTION_PATTERN = re.compile(
    r"\b("
    + "|".join(map(re.escape, sorted(CONTRACTIONS, key=len, reverse=True)))
    + r")\b",
    flags=re.IGNORECASE,
)

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b")
# Keep letters, numbers, sentiment punctuation (! ? '), and whitespace.
_DISALLOWED_PATTERN = re.compile(r"[^a-z0-9!?'\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


@lru_cache(maxsize=1)
def _get_stop_words() -> frozenset[str]:
    try:
        words = stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = stopwords.words("english")
    return frozenset(words) - NEGATION_WORDS


def preprocess_text(text: str | None) -> str:
    """Clean raw text into the normalized form expected by the models."""
    if not text:
        return ""

    # Decode HTML entities, then strip HTML tags.
    text = html.unescape(str(text))
    text = BeautifulSoup(text, "html.parser").get_text(" ")

    text = text.lower()
    text = _URL_PATTERN.sub(" ", text)
    text = _EMAIL_PATTERN.sub(" ", text)

    # Expand contractions, e.g. "don't" -> "do not".
    text = CONTRACTION_PATTERN.sub(
        lambda match: CONTRACTIONS[match.group(0).lower()], text
    )

    text = _DISALLOWED_PATTERN.sub(" ", text)
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()

    stop_words = _get_stop_words()
    tokens = [word for word in text.split() if word not in stop_words]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Chatbot helpers
# ---------------------------------------------------------------------------

_TOKEN_PATTERN = re.compile(r"\w+(?:['\-]\w+)*|[^\w\s]")


def normalize_text(text: str) -> str:
    """Lowercase text and collapse whitespace (used for dictionary keys)."""
    return " ".join(text.lower().split())


def tokenize(text: str) -> list[tuple[str, int, int]]:
    """Split text into (token, start, end) spans, keeping punctuation."""
    return [(m.group(), m.start(), m.end()) for m in _TOKEN_PATTERN.finditer(text)]


# ---------------------------------------------------------------------------
# Aspect sentiment (ABSA) helpers
# ---------------------------------------------------------------------------

_ELONGATION_RULES = [
    (re.compile(r"\b" + pattern + r"\b", re.I), word)
    for pattern, word in [
        ("ba{2,}d", "bad"),
        ("go{3,}d", "good"),
        ("so{2,}", "so"),
        ("slo{2,}w", "slow"),
        ("ter{3,}ible", "terrible"),
        ("ama{2,}zing", "amazing"),
    ]
]


def normalize_elongations(text: str) -> str:
    """Collapse stretched words like 'baaaaad' / 'amaaaazing' before ABSA inference."""
    for pattern, word in _ELONGATION_RULES:
        text = pattern.sub(word, text)
    return text


# ---------------------------------------------------------------------------
# FAQ helpers (ported from faq.py)
# ---------------------------------------------------------------------------

# Words with the same meaning are mapped to one form; filler words are dropped.
_FAQ_SYNONYMS = [
    (r"money back|reimburs\w*|refunds?|refunded", "refund"),
    (r"meat ?free|meatless|without meat|veggie|vegetarians?|veg", "vegetarian"),
    (r"take ?away|take ?out|collect\w*|pick ?up|pickup", "pickup"),
    (r"book(ing|ings|ed)?|reserv\w+", "reserve"),
    (r"chang(e|ing)|edit(ing)?|alter|adjust|updat(e|ing)|modif\w+", "modify"),
    (r"cancel\w*", "cancel"),
    (r"fees?|charges?|costs?|price", "cost"),
    (r"deliv\w*|deliever\w*|send|ship\w*", "delivery"),
]
_FAQ_STOP = set(
    "a an the is are am be do does you your i we my me it to of for on in at with can could "
    "may will would there please any".split()
)


def clean_faq_text(text: str) -> str:
    """Normalize an FAQ question: lowercase, synonyms, filler words removed."""
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    text = re.sub(r"\bu\b", "you", text)
    text = re.sub(r"\br\b", "are", text)
    for pattern, word in _FAQ_SYNONYMS:
        text = re.sub(rf"\b(?:{pattern})\b", word, text)
    words = text.split()
    return " ".join([w for w in words if w not in _FAQ_STOP] or words)
