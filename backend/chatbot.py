"""Urban Bites order & table-booking chatbot.

Ported from ``Baseline_Chatbot (1).ipynb``: a TF-IDF + Logistic Regression
intent classifier, a rule/feature-based NER model, and a slot-filling dialog
manager for food orders and table bookings.

Confirming an order or booking stores its summary text in SQLite (``db.py``)
and returns a reference. FAQ questions (``faq.py``) are answered from the FAQ
retriever at any point in the conversation - including mid-order/booking, in
which case the pending question is asked again afterwards - unless the message
is an order or booking request.

Conversation state is stateless on the server: every reply returns the updated
state, which the client sends back with the next message.
"""

import copy
import json
import random
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import joblib
import pandas as pd
from pydantic import BaseModel, Field, StringConstraints
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

import db
from faq import (
    BOOKING as BOOKING_RE,
    FAQ_INTENTS,
    REQUEST as REQUEST_RE,
    faq_answer,
    is_question,
)
from preprocessing import normalize_text as norm, tokenize

random.seed(42)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "chatbot_data"
MODELS_DIR = BASE_DIR / "chatbot_models"

MAX_MESSAGE_LENGTH = 1000

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

ChatMessage = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE_LENGTH),
]


class ChatState(BaseModel):
    flow: Literal["order", "booking"] | None = None
    slots: dict[str, str | int] = Field(default_factory=dict)
    items: list[dict[str, Any]] = Field(default_factory=list)
    unclear: list[dict[str, Any]] = Field(default_factory=list)
    waiting: str | None = None
    notes: list[str] = Field(default_factory=list)


class ChatRequest(BaseModel):
    message: ChatMessage = Field(
        description="User message to the chatbot.",
        examples=["I want 2 cheese burgers and a coke"],
    )
    state: ChatState | None = Field(
        default=None,
        description=(
            "Conversation state returned by the previous reply. "
            "Omit (or pass null) to start a new conversation."
        ),
    )


class ChatResponse(BaseModel):
    reply: str = Field(
        description="Chatbot reply.",
        examples=["Delivery, pickup or dine-in?"],
    )
    state: ChatState = Field(
        description="Updated conversation state. Send it back unchanged with the next message."
    )
    reference: str | None = Field(
        default=None,
        description=(
            "Reference of the order ('ORD-0001') or booking ('RSV-0001') just "
            "recorded; null on all other turns."
        ),
        examples=["ORD-0001"],
    )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

read = lambda p: pd.read_csv(DATA_DIR / p, encoding="utf-8-sig", keep_default_na=False)
jsonl = lambda s: [
    json.loads(line)
    for line in open(DATA_DIR / f"task2_entities/{s}.jsonl", encoding="utf-8")
]

t1 = {s: read(f"task1_intent/{s}.csv") for s in ["train", "validation", "test"]}
t2 = {s: jsonl(s) for s in ["train", "validation", "test"]}
menu = read("reference/menu_dictionary.csv").set_index("product_id")
aliases = read("reference/product_aliases.csv")
lexicon = read("reference/menu_entity_lexicon.csv")
rules = read("reference/product_modifier_rules.csv")
ambiguous = read("reports/ambiguous_aliases.csv")

# ---------------------------------------------------------------------------
# Shared text helpers
# ---------------------------------------------------------------------------

NUMBERS = {
    w: i for i, w in enumerate("one two three four five six seven eight nine ten".split(), 1)
}
NUM = r"(?:\d{1,2}|" + "|".join(NUMBERS) + r")"

FOODS = {norm(a): p for a, p in zip(aliases.alias, aliases.canonical_product_id)}
FOODS.update({norm(n): p for p, n in menu.product_name.items()})
MODS = {
    norm(r.phrase): r.canonical_id
    for r in lexicon[lexicon.entity_type == "MODIFIER"].itertuples()
}


def find_phrases(text, table):
    """Longest non-overlapping dictionary matches; a plural 's' or 'es' is allowed."""
    found = []
    for phrase in sorted(table, key=len, reverse=True):
        for m in re.finditer(rf"\b{re.escape(phrase)}(?:es|s)?\b", text, re.I):
            if not any(a < m.end() and m.start() < b for a, b, _ in found):
                found.append((m.start(), m.end(), phrase))
    return sorted(found)


# ---------------------------------------------------------------------------
# Intent model (Task 1 baseline)
# ---------------------------------------------------------------------------


def train_intent_model():
    train_df = t1["train"]
    extra_df = pd.DataFrame(
        {
            "text": [r["text"] for r in t2["train"]],
            "intent": [r["intent"] for r in t2["train"]],
        }
    )
    X_train = pd.concat(
        [train_df["text"]] + [extra_df["text"]] * 15, ignore_index=True
    )
    y_train = pd.concat(
        [train_df["project_intent"]] + [extra_df["intent"]] * 15, ignore_index=True
    )

    model = make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
        ),
        LogisticRegression(C=5, max_iter=2000),
    )
    model.fit(X_train, y_train)
    return model


# ---------------------------------------------------------------------------
# NER model (Task 2 baseline)
# ---------------------------------------------------------------------------


def features(text):
    toks = tokenize(text)
    marks = {}
    for tag, table in [("FOOD", FOODS), ("MOD", MODS)]:
        for a, b, _ in find_phrases(text, table):
            inside = [i for i, (_, s, e) in enumerate(toks) if a <= s and e <= b]
            for k, i in enumerate(inside):
                marks[i] = ("B-" if k == 0 else "I-") + tag
    words = [t.lower() for t, _, _ in toks]
    rows = []
    for i, (tok, _, _) in enumerate(toks):
        f = {
            "word": words[i],
            "shape": re.sub(r"\d", "9", re.sub(r"[A-Z]", "X", re.sub(r"[a-z]", "x", tok))),
            "menu": marks.get(i, "O"),
            "number": words[i].isdigit() or words[i] in NUMBERS,
            "has_street_before": "street" in words[max(0, i - 4):i],
            "has_to_before": "to" in words[max(0, i - 6):i],
        }
        for d in (-3, -2, -1, 1, 2, 3):
            f[f"w{d}"] = words[i + d] if 0 <= i + d < len(words) else "<pad>"
        rows.append(f)
    return toks, rows


POOL = {
    "FOOD": list(FOODS),
    "QUANTITY": list(NUMBERS)[:6] + ["1", "2", "3", "4", "5"],
    "DATE": ["today", "tomorrow", "Monday", "Tuesday", "Friday", "Sunday", "next Saturday", "March 3"],
    "TIME": ["1 PM", "5 pm", "7:15 pm", "10 pm", "12:30 PM"],
    "NUMBER_OF_PEOPLE": ["2 people", "6 guests", "three people", "five", "4"],
}


def augment(r, copies=6):
    out = []
    for _ in range(copies):
        text, spans, shift = r["text"], [], 0
        for a, b, label in r["entities"]:
            old = r["text"][a:b]
            new = random.choice(POOL[label]) if label in POOL else old
            text = text[: a + shift] + new + text[b + shift:]
            spans.append([a + shift, a + shift + len(new), label])
            shift += len(new) - len(old)
        if random.random() < 0.5:
            text = text.lower()
        out.append({"text": text, "entities": spans})
    return out


def bio(r):
    return [
        next(
            (
                ("B-" if s == a else "I-") + l
                for a, b, l in r["entities"]
                if a <= s and e <= b
            ),
            "O",
        )
        for _, s, e in tokenize(r["text"])
    ]


def train_ner_model():
    train_rows = t2["train"] + [x for r in t2["train"] for x in augment(r)]
    X = [f for r in train_rows for f in features(r["text"])[1]]
    y = [t for r in train_rows for t in bio(r)]
    model = make_pipeline(DictVectorizer(), LogisticRegression(C=5, max_iter=3000))
    model.fit(X, y)
    return model


# ---------------------------------------------------------------------------
# Load models (train + cache on first run)
# ---------------------------------------------------------------------------


def _load_or_train_models():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    intent_path = MODELS_DIR / "intent_model.joblib"
    ner_path = MODELS_DIR / "ner_model.joblib"

    if intent_path.is_file():
        intent_model = joblib.load(intent_path)
    else:
        print("Training intent model (first run only)...")
        intent_model = train_intent_model()
        joblib.dump(intent_model, intent_path)

    if ner_path.is_file():
        ner_model = joblib.load(ner_path)
    else:
        print("Training NER model (first run only)...")
        ner_model = train_ner_model()
        joblib.dump(ner_model, ner_path)

    return intent_model, ner_model


intent_model, ner_model = _load_or_train_models()


def predict_entities(text):
    toks, rows = features(text)
    spans = []
    if rows:
        for (_, s, e), tag in zip(toks, ner_model.predict(rows)):
            prefix, _, label = tag.partition("-")
            if prefix == "I" and spans and spans[-1][2] == label:
                spans[-1][1] = e
            elif label:
                spans.append([s, e, label])
    return spans


# ---------------------------------------------------------------------------
# Dialog manager
# ---------------------------------------------------------------------------

DATE_RE = r"\b(?:today|tonight|tomorrow|tmrw|(?:next |this )?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|(?:january|february|march|april|may|june|july|august|september|october|november|december) \d{1,2})\b"
TIME_RE = r"\b(?:\d{1,2}(?::\d{2})?\s?(?:am|pm)|(?:[01]?\d|2[0-3]):[0-5]\d)\b"
ORDER_TYPES = {
    r"deliver\w*": "delivery",
    r"take ?away|pick ?up": "pickup",
    r"dine[- ]?in|eat[- ]?in": "dine-in",
}
PAYMENTS = {r"cash": "cash", r"card|visa|mastercard": "card", r"online": "online"}
CATEGORY = {
    "burger": "Burgers",
    "pizza": "Pizza",
    "wrap": "Sandwiches & Wraps",
    "sandwich": "Sandwiches & Wraps",
    "shawarma": "Sandwiches & Wraps",
    "drink": "Beverages",
    "dessert": "Desserts",
}
ASK_ALIAS = {
    norm(r.alias): [r.mapped_to] + r.also_matches.split(";")
    for r in ambiguous.itertuples()
    if norm(r.alias) not in {norm(n) for n in menu.product_name}
}
ALLOWED = set(
    zip(
        rules.product_id[rules.allowed.astype(str) == "True"],
        rules.modifier_id[rules.allowed.astype(str) == "True"],
    )
)

to_int = lambda s: NUMBERS.get(s.lower()) or (int(s) if s.isdigit() else None)
first = lambda table, text: next(
    (v for k, v in table.items() if re.search(rf"\b(?:{k})\b", text, re.I)), None
)


def parse_items(text):
    """Return (clear items, unclear items that need a question)."""
    matches = find_phrases(text, FOODS)
    items, unclear, previous = [], [], 0
    for i, (a, b, phrase) in enumerate(matches):
        before = text[previous:a].lower()
        after = text[b:matches[i + 1][0] if i + 1 < len(matches) else len(text)]
        q = re.findall(rf"\b({NUM}|an?)\b", before[-25:])
        item = dict(
            qty=(to_int(q[-1]) or 1) if q else 1,
            size=first({"large": "large", "regular": "regular"}, before[-15:]),
            mods=[(p, MODS[p]) for _, _, p in find_phrases(after, MODS)],
            said=text[a:b],
        )
        if phrase in ASK_ALIAS:
            unclear.append({**item, "options": ASK_ALIAS[phrase]})
        else:
            items.append({**item, "pid": FOODS[phrase]})
        previous = b
    covered = [(a, b) for a, b, _ in matches + find_phrases(text, MODS)]
    for word, category in CATEGORY.items():
        for m in re.finditer(rf"\b{word}s?\b", text, re.I):
            if not any(a <= m.start() < b for a, b in covered):
                q = re.findall(rf"\b({NUM}|an?)\b", text[: m.start()][-25:].lower())
                unclear.append(
                    dict(
                        qty=(to_int(q[-1]) or 1) if q else 1,
                        size=None,
                        mods=[],
                        said=m.group(),
                        options=list(menu.index[menu.category == category]),
                    )
                )
    return items, unclear


def parse_details(text, waiting=None):
    d = {}
    spans = predict_entities(text)
    model = {l: text[a:b] for a, b, l in spans}
    if m := re.search(DATE_RE, text, re.I):
        d["date"] = m.group()
    if m := re.search(TIME_RE, text, re.I):
        d["time"] = m.group()
    elif waiting == "time" and (m := re.fullmatch(r"\s*(?:at )?(\d{1,2})\s*", text)):
        d["time"] = m.group(1) + " (please confirm AM/PM)"
    if v := first(ORDER_TYPES, text):
        d["order_type"] = v
    if v := first(PAYMENTS, text):
        d["payment"] = v
    m = re.search(rf"\b({NUM})\s*(?:people|persons|guests)\b", text, re.I) or re.search(
        rf"\b(?:table for|for|we are)\s+({NUM})\b(?!\s*(?::|am|pm))", text, re.I
    )
    if m:
        d["people"] = to_int(m.group(1))
    elif waiting == "people" and (m := re.fullmatch(rf"\s*({NUM})\s*", text, re.I)):
        d["people"] = to_int(m.group(1))
    stop = r"(?!(?:i|and|pay|cash|card|please|pls)\b)"
    if m := re.search(
        rf"\b\d{{1,4}}\s(?:[a-z]+\s){{1,4}}?street\b(?:,\s*{stop}[a-z]+(?:\s{stop}[a-z]+){{0,2}})?",
        text,
        re.I,
    ):
        d["address"] = m.group()
    elif "ADDRESS" in model:
        d["address"] = model["ADDRESS"]
    elif waiting == "address" and len(text.split()) >= 2:
        d["address"] = text.strip()
    return d


class Bot:
    QUESTIONS = {
        "items": "What would you like to order?",
        "order_type": "Delivery, pickup or dine-in?",
        "address": "What is the delivery address?",
        "payment": "How will you pay: cash, card or online?",
        "people": "For how many people?",
        "date": "Which day?",
        "time": "What time?",
    }

    def __init__(self):
        self.reference = None
        self.reset()

    def reset(self):
        self.flow, self.slots, self.items, self.unclear, self.waiting, self.notes = (
            None,
            {},
            [],
            [],
            None,
            [],
        )

    def snapshot(self) -> dict:
        """Return a JSON-serializable copy of the conversation state."""
        return copy.deepcopy(
            {
                "flow": self.flow,
                "slots": self.slots,
                "items": self.items,
                "unclear": self.unclear,
                "waiting": self.waiting,
                "notes": self.notes,
            }
        )

    def restore(self, state: dict) -> None:
        """Restore conversation state produced by snapshot()."""
        state = copy.deepcopy(state)
        self.flow = state.get("flow") or None
        self.slots = state.get("slots") or {}
        self.items = state.get("items") or []
        self.unclear = state.get("unclear") or []
        self.waiting = state.get("waiting") or None
        self.notes = state.get("notes") or []
        if self.waiting == "choose" and not self.unclear:
            self.waiting = None

    def add_items(self, items, unclear):
        for it in items:
            pid = it["pid"]
            name = menu.product_name[pid]
            bad = [p for p, mid in it["mods"] if (pid, mid) not in ALLOWED]
            if bad:
                self.notes.append(
                    f"Sorry, '{', '.join(bad)}' is not available for {name}."
                )
            it["mods"] = [p for p, mid in it["mods"] if (pid, mid) in ALLOWED]
            if (
                it["size"] == "large"
                and "Large" not in menu.size_options[pid]
                and pid != "P019"
            ):
                self.notes.append(f"{name} comes in one size only.")
                it["size"] = None
            self.items.append(it)
        self.unclear += unclear

    def reply(self, text):
        text = text.strip()
        low = text.lower()
        self.reference = None
        if not text:
            return "Please type a message."
        # FAQ (Task 5): question-like messages, or ask_faq/ask_menu messages when no
        # flow is open, are answered from the FAQ unless they request food or a table.
        # If an order/booking is in progress, the pending question is asked again.
        if (
            not REQUEST_RE.search(text)
            and not BOOKING_RE.search(text)
            and (
                is_question(text)
                or (self.flow is None and intent_model.predict([text])[0] in FAQ_INTENTS)
            )
        ):
            answer = faq_answer(text)
            if answer:
                return answer if self.flow is None else f"{answer}\n{self.next_step()}"
        if re.fullmatch(
            r"(cancel|reset|start over|stop)( (the |my )?(order|booking|reservation))?[.!]?",
            low,
        ):
            self.reset()
            return "Cancelled. You can start a new order or table booking."
        if self.flow is None and re.fullmatch(
            r"(hi|hello|hey|good (morning|evening))[ !.]*", low
        ):
            return "Hello! I can take a food order or book a table."
        if re.fullmatch(r"(bye|goodbye|thanks|thank you)[ !.]*", low):
            return "You are welcome!"

        if self.waiting == "confirm":
            if re.fullmatch(
                r"(yes|yeah|yep|ok|okay|confirm|sure)[ !.,]*(please)?[.!]?", low
            ):
                summary_text = self.summary()
                if self.flow == "order":
                    self.reference = db.save_order(summary_text)
                    reply = f"Order recorded. Reference: {self.reference}."
                else:
                    self.reference = db.save_booking(summary_text)
                    reply = f"Booking request recorded. Reference: {self.reference}."
                self.reset()
                return reply
            if re.fullmatch(r"(no|nope)( thanks)?[ !.]*", low):
                self.reset()
                return "Okay, I discarded it. Tell me again what you need."

        if self.waiting == "choose":
            options = self.unclear[0]["options"]
            pick = (
                options[int(low) - 1]
                if low.isdigit() and 1 <= int(low) <= len(options)
                else next(
                    (p for p in options if menu.product_name[p].lower() in low), None
                )
            )
            if pick is None:
                return self.ask_choice()
            item = self.unclear.pop(0)
            self.add_items([{**item, "pid": pick}], [])
            return self.next_step()

        items, unclear = parse_items(text)
        if self.flow is None:
            intent = intent_model.predict([text])[0]
            booking = intent == "make_reservation" or bool(BOOKING_RE.search(text))
            # Unanswered questions must not start an order flow; food/table requests do.
            asking = (
                is_question(text) and not REQUEST_RE.search(text) and not BOOKING_RE.search(text)
            )
            if booking:
                self.flow = "booking"
            elif not asking and (
                items
                or (
                    intent == "place_order"
                    and re.search(r"\b(order|food|eat|hungry|deliver\w*)\b", low)
                )
                or (
                    unclear
                    and re.search(r"\b(want|order|get|gimme|have|like)\b", low)
                )
            ):
                self.flow = "order"
            else:
                # Not an order or booking request: answer from the FAQ if possible.
                answer = faq_answer(text)
                if answer:
                    return answer
                return "Sorry, I did not understand. I can take a food order or book a table."

        details = parse_details(text, self.waiting)
        self.slots.update(details)
        if self.flow == "order" and "address" in details:
            self.slots.setdefault("order_type", "delivery")
        if self.flow == "order":
            self.add_items(items, unclear)
        if not (details or items or unclear) and self.waiting and self.waiting != "items":
            return "Sorry, I did not get that. " + (
                self.QUESTIONS.get(self.waiting) or "Please answer yes or no."
            )
        return self.next_step()

    def ask_choice(self):
        it = self.unclear[0]
        lines = [
            f"{i}. {menu.product_name[p]} ({menu.price[p]} EGP)"
            for i, p in enumerate(it["options"], 1)
        ]
        return f"Which one do you mean by '{it['said']}'?\n" + "\n".join(lines)

    def next_step(self):
        notes, self.notes = " ".join(self.notes), []
        say = lambda msg: f"{notes}\n{msg}".strip()
        if self.unclear:
            self.waiting = "choose"
            return say(self.ask_choice())
        if self.flow == "order":
            needed = (
                ["items", "order_type"]
                + (["address"] if self.slots.get("order_type") == "delivery" else [])
                + ["payment"]
            )
        else:
            needed = ["people", "date", "time"]
        for slot in needed:
            if not (self.items if slot == "items" else self.slots.get(slot)):
                self.waiting = slot
                return say(self.QUESTIONS[slot])
        self.waiting = "confirm"
        return say(self.summary() + "\nIs this correct? (yes / no)")

    def summary(self):
        s = self.slots
        if self.flow == "booking":
            return f"Table for {s['people']}, {s['date']} at {s['time']} (availability not checked)."
        lines, total, unpriced = [], 0, False
        for it in self.items:
            pid = it["pid"]
            large = it["size"] == "large" and "Large" in menu.size_options[pid]
            label = ("large " if large else "") + menu.product_name[pid]
            lines.append(
                f"- {it['qty']} x {label}" + (f" ({', '.join(it['mods'])})" if it["mods"] else "")
            )
            if large:
                unpriced = True
            else:
                total += it["qty"] * int(menu.price[pid])
        where = s["order_type"] + (
            f" to {s['address']}" if s["order_type"] == "delivery" else ""
        )
        when = " ".join(x for x in (s.get("date"), s.get("time")) if x)
        note = "\nLarge-size prices are not in the menu yet." if unpriced else ""
        return (
            "Your order:\n"
            + "\n".join(lines)
            + f"\n{where}, pay by {s['payment']}"
            + (f", {when}" if when else "")
            + (f"\nListed items total: {total} EGP, before any extra charges." if total else "")
            + note
        )


# ---------------------------------------------------------------------------
# API entry point
# ---------------------------------------------------------------------------


def chatbot_reply(message: str, state: ChatState | None = None) -> dict:
    """Run one conversation turn and return the reply, updated state and reference."""
    bot = Bot()
    if state is not None:
        bot.restore(state.model_dump())
    reply = bot.reply(message)
    return {"reply": reply, "state": bot.snapshot(), "reference": bot.reference}
