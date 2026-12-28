"""Task 5 - FAQ retrieval with BGE-small. Used by the notebook only."""
import re
from pathlib import Path
import pandas as pd

MODEL = "BAAI/bge-small-en-v1.5"
FAQ_INTENTS = {"ask_faq", "ask_menu"}
QUESTION = re.compile(r"\?\s*$|^(what|whats|when|where|which|who|why|how|do|does|is|are|can|could|may|will|any)\b", re.I)
REQUEST = re.compile(r"\b((can|could|may) (i|we) (get|have)|i want|i'd like|gimme)\b", re.I)
BOOKING = re.compile(r"\b(book|reserve)\b.*\btable\b|\btable for\b", re.I)


def load_faq(*folders):
    """Read faq.csv, plus variations.csv beside it, from the first folder that has it."""
    read = lambda p: pd.read_csv(p, encoding="utf-8-sig", keep_default_na=False)
    for folder in map(Path, folders):
        for path in sorted(folder.rglob("faq.csv")):
            kb = read(path)
            table = kb[["faq_id", "question", "answer"]]
            extra = path.with_name("variations.csv")
            if extra.exists():
                # Other wordings of each question. "NONE" rows are out-of-scope examples.
                more = read(extra).rename(columns={"text": "question"})
                more["answer"] = more.faq_id.map(kb.set_index("faq_id").answer).fillna("")
                table = pd.concat([table, more[["faq_id", "question", "answer"]]], ignore_index=True)
            print(f"FAQ file: {path} ({len(kb)} answers, {len(table)} wordings)")
            return table
    raise FileNotFoundError(f"faq.csv not found in: {', '.join(map(str, folders))}. "
                            "Upload faq.csv and variations.csv from backend/faq_data.")


def menu_prices(menu):
    """Price questions, which faq.csv does not cover."""
    return pd.DataFrame([(f"How much is the {r.product_name}?", f"{r.product_name} costs {r.price} EGP.")
                         for r in menu.itertuples()], columns=["question", "answer"])


class FAQRetriever:
    def __init__(self, faq, threshold=0.82, encoder=None):
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(MODEL)
        self.encoder, self.threshold = encoder, threshold
        self.faq = faq.reset_index(drop=True)
        # Question-to-question matching, so no retrieval instruction prefix is added.
        self.vectors = self._encode(self.faq.question.tolist())

    def _encode(self, texts):
        return self.encoder.encode(texts, normalize_embeddings=True)

    def search(self, text):
        """Best match as (score, question, answer)."""
        scores = self.vectors @ self._encode([text])[0]
        i = int(scores.argmax())
        return float(scores[i]), self.faq.question[i], self.faq.answer[i]

    def answer(self, text):
        score, _, answer = self.search(text)
        return answer if answer and score >= self.threshold else None


def with_faq(bot_class, retriever, intent_model):
    """Return a Bot that answers FAQ questions, then resumes any open order or booking."""
    base = getattr(bot_class, "faq_base", bot_class)  # safe to re-run the cell

    class FAQBot(base):
        faq_base = base

        def reply(self, text):
            t = text.strip()
            question = bool(QUESTION.search(t))
            wanted = question or (bool(t) and self.flow is None
                                  and intent_model.predict([t])[0] in FAQ_INTENTS)
            if wanted and not REQUEST.search(t) and not BOOKING.search(t):
                found = retriever.answer(t)
                if found:
                    return found if self.flow is None else f"{found}\n{self.next_step()}"
            return super().reply(text)

    return FAQBot
