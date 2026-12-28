"""Task 5 - FAQ retrieval for Urban Bites (BGE-small embeddings, TF-IDF as backup).

Ports the Task 5 notebook logic (``../task5_bge.py``): the index combines
``faq_data/`` with price questions generated from the menu, and the patterns
below let the chatbot tell FAQ questions apart from order/booking requests
(``is_question``, ``REQUEST``, ``BOOKING``, ``FAQ_INTENTS``). The chatbot calls
``faq_answer`` for those questions at any point in the conversation, even while
an order or booking is in progress (it then resumes the pending question).
Only the chatbot uses this module (no API route).

The retriever is built when this module is imported, i.e. at backend startup
(loading BGE-small takes ~25-40s on a cold start, so the server takes a bit longer
to start but the first FAQ question is instant). Set ``FAQ_METHOD=tfidf`` to
skip BGE-small and use the TF-IDF backup instead.
"""

import json
import os
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_union

from preprocessing import clean_faq_text as clean

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "faq_data"
MENU_PATH = BASE_DIR / "chatbot_data" / "reference" / "menu_dictionary.csv"
FALLBACK = "I'm not sure. Please contact support@urbanbites.example or +20 100 000 0000."

# Task 5 routing rules (same patterns as task5_bge.py).
FAQ_INTENTS = {"ask_faq", "ask_menu"}
QUESTION = re.compile(
    r"\?\s*$|^(what|whats|when|where|which|who|why|how|do|does|is|are|can|could|may|will|any)\b",
    re.I,
)
REQUEST = re.compile(r"\b((can|could|may) (i|we) (get|have)|i want|i'd like|gimme)\b", re.I)
BOOKING = re.compile(r"\b(book|reserve)\b.*\btable\b|\btable for\b", re.I)


def read(name):
    return pd.read_csv(DATA_DIR / name, encoding="utf-8-sig", keep_default_na=False)


def is_question(text):
    return bool(QUESTION.search(text.strip()))


# Foods customers may ask about that are not on the menu. Update this if the menu changes.
NOT_ON_MENU = ("salad", "pasta", "soup", "sushi", "seafood", "fish", "shrimp", "steak", "taco",
               "noodle", "rice", "kebab", "pancake", "waffle", "coffee", "donut", "hot dog")
DEFAULTS = {"bge": {"low": 0.82, "high": 0.87}, "tfidf": {"low": 0.32, "high": 0.60}}
MARGIN = 0.03   # two answers this close are both shown


def missing_food(text):
    low = text.lower()
    if re.search(r"\b(have|serve|sell|offer|menu|contain|any|is there|are there)\b", low):
        for food in NOT_ON_MENU:
            if re.search(rf"\b{food}(s|es)?\b(?! shop)", low):
                return food
    return None


def menu_prices(menu):
    """Price questions generated from the menu (faq.csv does not cover them)."""
    return pd.DataFrame(
        [
            (
                f"MENU-{r.product_id}",
                f"How much is the {r.product_name}?",
                f"{r.product_name} costs {r.price} EGP.",
            )
            for r in menu.itertuples()
        ],
        columns=["faq_id", "question", "answer"],
    )


class Retriever:
    def __init__(self):
        kb = read("faq.csv").set_index("faq_id")
        menu = pd.read_csv(MENU_PATH, encoding="utf-8-sig", keep_default_na=False)
        self.kb = pd.concat([kb, menu_prices(menu).set_index("faq_id")])
        official = self.kb.reset_index()[["faq_id", "question"]].rename(columns={"question": "text"})
        self.index = pd.concat([official, read("variations.csv")], ignore_index=True)
        model = None
        if os.environ.get("FAQ_METHOD") != "tfidf":
            try:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer("BAAI/bge-small-en-v1.5")
            except Exception as error:  # not installed, or the model cannot be downloaded
                print(f"BGE-small unavailable ({type(error).__name__}); using TF-IDF, which is much less accurate.")
        if model:
            self.method = "bge"
            self.encode = lambda texts: model.encode([t.lower() for t in texts], normalize_embeddings=True)
        else:
            self.method = "tfidf"
            self.vectorizer = make_union(
                TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))
            self.vectorizer.fit([clean(t) for t in self.index.text])
            self.encode = self._tfidf
        self.matrix = self.encode(list(self.index.text))
        config = DATA_DIR / "config.json"
        saved = json.loads(config.read_text()) if config.exists() else {}
        zones = saved.get(self.method, DEFAULTS[self.method])
        self.low, self.high = zones["low"], zones["high"]

    def _tfidf(self, texts):
        m = self.vectorizer.transform([clean(t) for t in texts]).toarray()
        length = ((m ** 2).sum(axis=1, keepdims=True)) ** 0.5
        length[length == 0] = 1
        return m / length

    def search(self, question, k=3):
        """Best cosine score per FAQ, highest first."""
        scores = self.matrix @ self.encode([question])[0]
        best = self.index.assign(score=scores).groupby("faq_id").score.max()
        return best.nlargest(k)

    def ask(self, question, low=None, high=None):
        low = self.low if low is None else low
        high = self.high if high is None else high
        food = missing_food(question)
        if food:
            return {"faq_id": "F34", "score": 1.0,
                    "answer": f"Sorry, {food} is not on our menu. {self.kb.loc['F34', 'answer']}"}
        top = self.search(question, 2)
        fid, score = top.index[0], float(top.iloc[0])
        # "NONE" examples are out-of-scope questions; matching one means fallback
        if fid == "NONE" or score < low:
            return {"faq_id": "NONE", "answer": FALLBACK, "score": round(score, 3)}
        answer = self.kb.loc[fid, "answer"]
        other, second = top.index[1], float(top.iloc[1])
        if score < high:  # middle zone: not sure enough to answer directly
            answer = f"Did you mean: {self.kb.loc[fid, 'question']}\n{answer}"
        elif other != "NONE" and second >= high and score - second < MARGIN:
            answer = "I found two possible answers:\n" + "\n".join(
                f"- {self.kb.loc[i, 'question']} {self.kb.loc[i, 'answer']}" for i in (fid, other))
        return {"faq_id": fid, "answer": answer, "score": round(score, 3)}


_retriever = Retriever()
search = _retriever.search
ask = _retriever.ask


def faq_answer(text):
    """Official answer, or None when nothing matches well enough."""
    result = ask(text)
    return None if result["faq_id"] == "NONE" else result["answer"]
