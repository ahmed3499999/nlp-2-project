# Urban Bites Backend

FastAPI backend for Urban Bites. All routes live in `main.py`, each feature is its own module next to it, and shared text preprocessing lives in `preprocessing.py`.

> Project-wide documentation: [root README](../README.md) (overview + quick start), [docs/API.md](../docs/API.md) (full API reference), [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md) (NLP pipelines and design). This file is the backend feature reference with example payloads.

Features:
- **Reviews** (`reviews.py`): each submitted review is analyzed by the sentiment model (`sentiment.py` + `tfidf_logistic_regression.joblib`, preprocessing from `../sentiment_classification.ipynb`) and the aspect-based model (`aspect_sentiment.py` + `best_real_validation.pt` + `bert/`, a BERT multi-head model ported from the team's `predict.py`), stored in SQLite, and summarized by an aggregate endpoint.
- **Complaints** (`complaints.py` + `complaint_classifier.py`): raw complaint text is embedded with BGE and classified into one of eight categories by the trained logistic-regression model; results are stored in SQLite and summarized per category.
- **Order & table-booking chatbot** (`chatbot.py` + `chatbot_data/` + `chatbot_models/`), ported from `../Baseline_Chatbot (1).ipynb`. Confirmed orders/bookings are saved to a small SQLite database (`db.py`), and FAQ questions are answered from the Task 5 retriever (`faq.py` + `faq_data/` + menu prices, BGE-small embeddings, ported from `../Baseline_Chatbot_Task5.ipynb` + `../task5_bge.py`) at any point in the conversation.

## Run

From the `backend/` folder:

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

- Swagger UI: http://127.0.0.1:8000/docs
- Health check: `GET /health`

## Review endpoints

Submitting a review runs it through both analyzers — overall sentiment (TF-IDF + logistic regression) and aspect-based sentiment (BERT: aspect terms and categories) — stores the combined result in the `reviews` table of `urban_bites.db`, and returns it. There are no standalone sentiment / aspect / batch routes; the analyzers are only used by this pipeline.

### `POST /reviews`

```json
{ "text": "The burger was baaaaad but the service was good." }
```

Response:

```json
{
  "id": 1,
  "text": "The burger was baaaaad but the service was good.",
  "created_at": "2026-12-27T23:34:23+00:00",
  "sentiment": {
    "sentiment": "positive",
    "label": 1,
    "confidence": 0.8695162440495057,
    "probabilities": { "negative": 0.13048375595049433, "positive": 0.8695162440495057 }
  },
  "aspects": {
    "normalized_text": "The burger was bad but the service was good.",
    "terms": [
      { "term": "burger", "sentiment": "negative", "confidence": 0.989 },
      { "term": "service", "sentiment": "positive", "confidence": 0.9925 }
    ],
    "categories": [
      { "category": "food", "detection_score": 0.827, "sentiment": "negative", "confidence": 0.949 },
      { "category": "service", "detection_score": 0.9322, "sentiment": "positive", "confidence": 0.9561 }
    ]
  }
}
```

- Sentiment: `label` `0` = negative, `1` = positive; `confidence` is the probability of the predicted class.
- Aspect categories: `food`, `service`, `price`, `ambience`, `anecdotes/miscellaneous`; each aspect has its own sentiment (`positive`, `negative`, `neutral`, `conflict`). Categories need a detection score of at least 0.5 to be returned; terms are always returned.
- `normalized_text` is the review after collapsing stretched words (`baaaaad` -> `bad`, `amaaaazing` -> `amazing`, ...).
- The BERT model accepts up to 512 tokens; longer reviews return `422` with a `detail` asking to split the review, and nothing is stored.
- The BERT model loads lazily on the **first** review submission (can take 30–70s); later requests take milliseconds. Tested with torch 2.9.0, transformers 5.5.4, tokenizers 0.22.1.

### `GET /reviews`

Lists every stored review, oldest first, in the same shape as the `POST /reviews` response (sentiment + aspect analysis included). Returns `[]` when no reviews have been stored. The management page uses it to show each individual review.

### `GET /reviews/aggregate`

Aggregates the stored analyses over every review. With an empty database it returns zero counts, `null` averages and an empty `terms` list.

```json
{
  "total_reviews": 3,
  "sentiment": { "positive": 2, "negative": 1, "average_confidence": 0.8191 },
  "categories": [
    { "category": "food", "mentions": 2, "positive": 1, "negative": 1, "neutral": 0, "conflict": 0,
      "average_confidence": 0.8549, "average_detection_score": 0.7828 },
    { "category": "service", "mentions": 2, "positive": 1, "negative": 1, "neutral": 0, "conflict": 0,
      "average_confidence": 0.9668, "average_detection_score": 0.8901 },
    { "category": "price", "mentions": 1, "positive": 0, "negative": 1, "neutral": 0, "conflict": 0,
      "average_confidence": 0.9304, "average_detection_score": 0.7352 },
    { "category": "ambience", "mentions": 0, "positive": 0, "negative": 0, "neutral": 0, "conflict": 0,
      "average_confidence": null, "average_detection_score": null },
    { "category": "anecdotes/miscellaneous", "mentions": 0, "positive": 0, "negative": 0, "neutral": 0, "conflict": 0,
      "average_confidence": null, "average_detection_score": null }
  ],
  "terms": [
    { "term": "burger", "mentions": 1, "positive": 0, "negative": 1, "neutral": 0, "conflict": 0 },
    { "term": "customer service", "mentions": 1, "positive": 0, "negative": 1, "neutral": 0, "conflict": 0 },
    { "term": "quality", "mentions": 1, "positive": 0, "negative": 1, "neutral": 0, "conflict": 0 },
    { "term": "service", "mentions": 1, "positive": 1, "negative": 0, "neutral": 0, "conflict": 0 },
    { "term": "taste", "mentions": 1, "positive": 1, "negative": 0, "neutral": 0, "conflict": 0 }
  ]
}
```

- `sentiment`: count of reviews per overall label and the average confidence of the predicted label.
- `categories`: every category in model order; `mentions` = reviews where it was detected, then counts per sentiment, the average polarity confidence and the average detection score. Averages are `null` when the category was never detected.
- `terms`: detected aspect terms (lowercased, duplicates merged), most mentioned first, then alphabetical.

## Complaint endpoints

The complaint route uses the trained category classifier from the Antigravity support-ticket work. It embeds raw complaint text with `BAAI/bge-small-en-v1.5` and the project query prefix, then predicts one of the eight categories with the saved logistic-regression model in `backend/models/complaint_category.joblib`. The encoder loads on the first complaint and is cached for later requests. The embedding model is downloaded from Hugging Face on first use unless it is already cached.

The model was evaluated on synthetic tickets with an 80/20 stratified split (random state 42): **99.21% accuracy** and **99.20% macro-F1**. These results do not establish performance on real customer complaints; validate it on labeled restaurant data before relying on its predictions operationally. The API returns the predicted category, not a calibrated confidence score.

Categories: `cancellation`, `cold_food`, `courier_problem`, `late_delivery`, `missing_item`, `payment_issue`, `refund_request`, `wrong_order`.

### `POST /complaints`

```json
{ "text": "My order arrived 40 minutes late and the fries were cold." }
```

Response:

```json
{
  "id": 1,
  "text": "My order arrived 40 minutes late and the fries were cold.",
  "category": "late_delivery",
  "created_at": "2026-12-28T00:10:00+00:00"
}
```

The complaint text and its predicted category are saved in the `complaints` table.

### `GET /complaints/aggregate`

Counts stored complaints per category. With an empty database every count is `0`.

```json
{
  "total_complaints": 4,
  "categories": [
    { "category": "cancellation", "count": 0 },
    { "category": "cold_food", "count": 1 },
    { "category": "courier_problem", "count": 0 },
    { "category": "late_delivery", "count": 2 },
    { "category": "missing_item", "count": 0 },
    { "category": "payment_issue", "count": 0 },
    { "category": "refund_request", "count": 1 },
    { "category": "wrong_order", "count": 0 }
  ]
}
```

## Chatbot endpoint

### `POST /chatbot/message`

The chatbot keeps **no session on the server**. Each reply returns the updated `state`; send it back with the next message to continue the conversation. Omit it (or send `null`) to start a new conversation.

```json
{ "message": "I want 2 cheese burgers and a coke" }
```

Response:

```json
{
  "reply": "Delivery, pickup or dine-in?",
  "state": {
    "flow": "order",
    "slots": {},
    "items": [
      { "qty": 2, "size": null, "mods": [], "said": "cheese burgers", "pid": "P002" },
      { "qty": 1, "size": null, "mods": [], "said": "coke", "pid": "P029" }
    ],
    "unclear": [],
    "waiting": "order_type",
    "notes": []
  },
  "reference": null
}
```

Next turn — pass the previous `state` back:

```json
{ "message": "delivery", "state": { "...": "state from previous reply" } }
```

When the user confirms with `yes`, the summary text is saved to the `orders` (or `bookings`) table in `urban_bites.db` and the reply carries its reference:

```json
{
  "reply": "Order recorded. Reference: ORD-0001.",
  "state": { "flow": null, "slots": {}, "items": [], "unclear": [], "waiting": null, "notes": [] },
  "reference": "ORD-0001"
}
```

`reference` is `null` on every other turn. Orders get `ORD-0001`, `ORD-0002`, ...; bookings get `RSV-0001`, ... Nothing reads these records back yet — there is no order lookup/tracking endpoint.

How it behaves:
- **Order flow**: items → order type (delivery / pickup / dine-in) → address (delivery only) → payment → confirm (`yes` / `no`).
- **Booking flow**: people → date → time → confirm.
- Typing `cancel`, `reset` or `start over` clears the conversation.
- Ambiguous items (e.g. "a burger") are answered with numbered options.
- **FAQ** (Task 5 routing): question-like messages (ending in `?` or starting with what/when/where/which/who/why/how/do/does/is/are/can/could/may/will/any), and messages whose intent is `ask_faq`/`ask_menu` when no flow is open (e.g. "opening hours", "vegetarian options"), are answered from the FAQ knowledge base. The index also includes price questions generated from the menu (`"how much is the Cheese Beef Burger?"` → `"Cheese Beef Burger costs 180 EGP."`). Food/table requests such as `"can I get a burger"` or `"book a table for 4"` still go to the order/booking flow.
- **FAQ mid-flow**: a FAQ question asked during an order or booking is answered without losing the flow, and the pending question is asked again (e.g. `"what pizzas do you have?"` → answer + `"For how many people?"`). Questions with no confident FAQ match fall through to the normal bot logic; in particular, an unanswered question never starts an order flow.
- There is no separate FAQ endpoint.
- If the database file is deleted, it is recreated empty on the next start.

### Validation rules

- Reviews: 1–5,000 characters after stripping whitespace, at most 512 tokens for the aspect model.
- Complaints: 1–5,000 characters after stripping whitespace.
- Chatbot messages: 1–1,000 characters after stripping whitespace.
- Invalid input returns `422`.

## Tests

From the `backend/` folder:

```bash
python -m pytest
```

The first ABSA test loads the BERT model, so the suite takes longer on a cold start. Tests use a temporary SQLite database and force the FAQ retriever into its TF-IDF mode (`FAQ_METHOD=tfidf`) to stay fast; the BGE-small path is what runs normally.

## Layout

```
backend/
  main.py                 # FastAPI app + all routes
  preprocessing.py        # shared text preprocessing (sentiment, chatbot, ABSA, FAQ helpers)
  reviews.py              # review pipeline: submit (analyze + store), list, aggregate
  complaints.py           # complaint schemas, storage, and summaries
  complaint_classifier.py # lazy BGE encoder + trained category-model inference
  models/complaint_category.joblib # trained eight-class classifier
  sentiment.py            # sentiment analyzer: result schema + TF-IDF/LR inference
  aspect_sentiment.py     # ABSA analyzer: result schemas + BERT inference
  chatbot.py              # chatbot feature: schemas, intent/NER models, Bot, entry point
  faq.py                  # FAQ retriever (BGE-small + menu prices) + Task 5 question/request/booking rules; loaded at startup, called by the chatbot only
  db.py                   # SQLite storage: orders, bookings, reviews, complaints (stdlib sqlite3)
  tfidf_logistic_regression.joblib   # sentiment model
  best_real_validation.pt # ABSA weights (438 MB)
  bert/                   # offline BERT config + tokenizer for ABSA
  chatbot_data/           # reference tables, reports, task1_intent, task2_entities
  chatbot_models/         # intent_model.joblib, ner_model.joblib (trained on first run if missing)
  faq_data/               # faq.csv, variations.csv (price questions are generated from chatbot_data/reference/menu_dictionary.csv)
  urban_bites.db          # created on first run (orders, bookings, analyzed reviews, complaints)
  tests/                  # feature + preprocessing tests
```

- Set `SENTIMENT_MODEL_PATH` to override the sentiment artifact location (`backend/tfidf_logistic_regression.joblib`).
- Set `URBAN_BITES_DB` to use a different SQLite file path.
- If `chatbot_models/` is deleted, `chatbot.py` retrains both models from `chatbot_data/` on the next start (~15s).
- The FAQ retriever (`BAAI/bge-small-en-v1.5`) loads **at startup** along with the chatbot models, so the server takes ~25–40s longer to start on a cold run (plus a one-time model download if it is not cached yet), but the first FAQ question is instant. Set `FAQ_METHOD=tfidf` to use the TF-IDF backup instead of BGE-small (starts immediately).

> The sentiment artifact was pickled with scikit-learn 1.6.1 and the complaint classifier with 1.7.0; loading them under 1.8.0 works (verified) but logs an `InconsistentVersionWarning`. Re-saving the artifacts in the target environment removes the warning. The chatbot models were trained and saved locally with scikit-learn 1.8.0.
