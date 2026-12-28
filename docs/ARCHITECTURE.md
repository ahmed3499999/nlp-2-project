# Architecture & NLP Pipelines

This document explains how the Urban Bites backend and frontend are put together, how each model is used, and the reasoning/limitations behind the design. For HTTP schemas and examples see [API.md](API.md); for quick-start commands see the root [README.md](../README.md).

## Contents

- [System overview](#system-overview)
- [Request flows](#request-flows)
- [Backend modules](#backend-modules)
- [NLP components](#nlp-components)
  - [Shared preprocessing](#shared-preprocessing)
  - [Overall review sentiment](#overall-review-sentiment)
  - [Aspect-based sentiment analysis (ABSA)](#aspect-based-sentiment-analysis-absa)
  - [Complaint category classifier](#complaint-category-classifier)
  - [Chatbot: intent, NER and dialog](#chatbot-intent-ner-and-dialog)
  - [FAQ retrieval (Task 5)](#faq-retrieval-task-5)
- [Persistence](#persistence)
- [Frontend](#frontend)
- [Testing strategy](#testing-strategy)
- [Design decisions](#design-decisions)
- [Known limitations & future work](#known-limitations--future-work)

## System overview

```
┌──────────────────────────────────────────────────────────────────┐
│  frontend/frontend  (static HTML/CSS/JS, no build step)          │
│  index.html + app.js       manage.html + manage.js               │
│  customer: chat, review, complaint                               │
│  manager:  review list + aggregate, complaint counts             │
└───────────────────────────┬──────────────────────────────────────┘
                            │ HTTP JSON (fetch), CORS opened by backend
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  FastAPI app — backend/main.py                                   │
│  GET  /health                                                    │
│  POST /reviews   GET /reviews   GET /reviews/aggregate           │
│  POST /complaints               GET /complaints/aggregate        │
│  POST /chatbot/message                                           │
├──────────────────────────────────────────────────────────────────┤
│  reviews.py ──► sentiment.py (TF-IDF + LR)                       │
│             └─► aspect_sentiment.py (BERT 4-head ABSA)           │
│  complaints.py ──► complaint_classifier.py (BGE-small + LR)      │
│  chatbot.py ──► intent_model.joblib, ner_model.joblib (sklearn)  │
│             ├─► faq.py (BGE-small embeddings, TF-IDF fallback)   │
│             └─► db.save_order / db.save_booking                  │
│  db.py ──► SQLite urban_bites.db (stdlib sqlite3)                │
├──────────────────────────────────────────────────────────────────┤
│  Models & data: joblib/pt weights, chatbot_data/, faq_data/,     │
│  bert/ offline config; BGE-small from Hugging Face cache         │
└──────────────────────────────────────────────────────────────────┘
```

## Request flows

### Review submission — `POST /reviews`

1. Pydantic validates `text` (stripped, 1–5,000 chars).
2. `reviews.create_review` calls `sentiment.analyze_review(text)`:
   - `preprocessing.preprocess_text` cleans text → the cached TF-IDF vectorizer/model artifact predicts `P(negative)`, `P(positive)`.
3. `aspect_sentiment.analyze_aspects(text)`:
   - normalizes elongated words (`normalize_elongations`), tokenizes to ≤ 512 tokens, runs the BERT encoder + 4 heads, extracts term spans, term polarities, category detection scores/polarities.
4. `db.save_review` stores the original text, sentiment fields and JSON-encoded aspects in `reviews`.
5. The endpoint returns the combined `ReviewResponse` (id, timestamp, sentiment, aspects).

### Listing & aggregate — `GET /reviews`, `GET /reviews/aggregate`

- `GET /reviews` reads `reviews` rows oldest-first and rebuilds the same response objects (JSON columns decoded by `db.list_reviews`).
- `GET /reviews/aggregate` folds over all rows: counts overall labels, sums per-category polarity/detection scores, averages over mentions, and merges lowercased term mentions sorted by count then alphabetically. All five categories are always present in model order.

### Complaint submission — `POST /complaints`

1. Pydantic validates `text` (stripped, 1–5,000 chars).
2. `complaints.create_complaint` calls `complaint_classifier.classify_text(text)`:
   - lazily loads (once) `SentenceTransformer("BAAI/bge-small-en-v1.5")` and `models/complaint_category.joblib`,
   - validates the model’s class set equals the API’s 8 categories,
   - encodes `"Represent this sentence for searching relevant passages: " + text` normalized, predicts with the logistic-regression model.
3. `db.save_complaint` stores text + category, and the response returns `{id, text, category, created_at}`.
4. `GET /complaints/aggregate` counts `db.list_complaints()` with a `Counter` and emits all 8 categories in fixed order.

### Chatbot turn — `POST /chatbot/message`

1. Pydantic validates `message` (1–1,000 chars) and optional `state` (`ChatState`).
2. `chatbot.chatbot_reply` creates a `Bot`, restores the supplied state (or starts fresh), calls `bot.reply(message)`, and returns `{reply, state: bot.snapshot(), reference}`.
3. Inside `Bot.reply`, ordered decision logic:
   - **FAQ routing** — if not a request/booking and (question-like or idle with FAQ intent), try `faq_answer`; if found, return the answer (plus `next_step()` if a flow is active, keeping state). If no confident match, continue.
   - **cancel/reset** — clear state.
   - **greeting/thanks** — canned replies.
   - **confirmation waiting** — on `yes`-like input, save `summary()` via `db.save_order` / `db.save_booking` and return the reference; on `no`-like input, cancel.
   - **slot filling** — parse items/details with NER + deterministic rules; unclear items ask a numbered choice; otherwise advance the flow and ask the next missing slot.
   - **idle routing** — decide booking vs order (intent `make_reservation` / booking regex; menu items, `place_order` + food/order words, or unclear item with request verbs) vs fallback message. Unanswered questions never start an order flow.

### Frontend data load

- `manage.js` runs `GET /reviews/aggregate`, `GET /reviews` and `GET /complaints/aggregate` in parallel; failures are isolated per request (the page labels the connection and shows per-section empty states).
- `app.js` keeps chat `state` in memory across sends; resets only on page reload or `cancel`.

## Backend modules

| File | Responsibility | Key exports |
|---|---|---|
| `main.py` | FastAPI app, CORS, all routes with plain decorators | `app` |
| `preprocessing.py` | Shared text cleaning: HTML/URL/email stripping, contraction expansion, negation-preserving stopword removal, elongation normalization, chatbot tokenization/normalization, FAQ synonym cleaning | `preprocess_text`, `normalize_text`, `tokenize`, `normalize_elongations`, `clean_faq_text` |
| `sentiment.py` | TF-IDF + LR inference; Pydantic response schemas | `analyze_review`, `SentimentResponse` |
| `aspect_sentiment.py` | BERT multi-head ABSA inference (lazy load, CPU/GPU); schemas | `analyze_aspects`, `AspectTerm`, `AspectCategory`, `CATEGORIES`, `SENTIMENTS` |
| `reviews.py` | Review pipeline: analyze + store, list stored, aggregate; schemas | `create_review`, `list_stored_reviews`, `aggregate_reviews` |
| `complaints.py` | Complaint schemas, category enum, create + summarize | `create_complaint`, `summarize_complaints`, `CATEGORIES` |
| `complaint_classifier.py` | Lazy BGE-small encoder + saved LR prediction | `classify_text` |
| `chatbot.py` | Intent/NER training (fallback) + loading, menu alias parsing, dialog `Bot`, `chatbot_reply` | `chatbot_reply`, `ChatState`, `ChatRequest`, `ChatResponse` |
| `faq.py` | Builds FAQ index (FAQ + variations + menu prices), BGE-small encoding or TF-IDF fallback, threshold logic, Task 5 routing regexes | `faq_answer`, `ask`, `search`, `is_question`, `REQUEST`, `BOOKING`, `FAQ_INTENTS` |
| `db.py` | Minimal SQLite layer, schema init, save/list helpers | `save_order`, `save_booking`, `save_review`, `list_reviews`, `save_complaint`, `list_complaints` |

Module boundaries: `main.py` only does routing/HTTP error mapping; each feature owns its schemas and logic; only `preprocessing.py` transforms text for multiple models; only `db.py` touches SQLite.

## NLP components

### Shared preprocessing

**`preprocess_text`** (overall sentiment — mirrors `sentiment_classification.ipynb`):

1. HTML-unescape and strip tags with BeautifulSoup.
2. Lowercase; remove URLs and e-mail addresses.
3. Expand contractions using a curated map (`don't` → `do not`, `can't` → `can not`, …), longest match first.
4. Keep only `[a-z0-9!?'\s]`; collapse whitespace.
5. Drop NLTK English stopwords **except negation words** (`no`, `not`, `never`, `nor`, `neither`, `nobody`, `nothing`, `nowhere`, `cannot`) because they flip sentiment.

**`normalize_elongations`** (ABSA input, `normalized_text`): collapses a small rule list (`ba{2,}d` → `bad`, `go{3,}d` → `good`, `ama{2,}zing` → `amazing`, `terrible`, `slow`, `so`). Case and punctuation are otherwise preserved so term spans can be cut from the normalized text with tokenizer offsets.

**Chatbot** uses `normalize_text` (lowercase + whitespace) for menu/alias lookup and `tokenize` (words with internal apostrophes/hyphens plus standalone punctuation) for NER spans.

**FAQ cleaning** (`clean_faq_text`, TF-IDF fallback only): lowercases, normalizes chat spelling (`u` → `you`, `r` → `are`), maps synonym groups (refund, vegetarian, pickup, reserve, modify, cancel, cost, delivery) and drops filler words; falls back to the original tokens if everything was removed.

### Overall review sentiment

- **Model:** TF-IDF vectorizer + logistic regression, loaded from `backend/tfidf_logistic_regression.joblib` (`{"tfidf": ..., "model": ...}`, pickled with scikit-learn 1.6.1, ~6.5 MB). Path overridable with `SENTIMENT_MODEL_PATH`.
- **Training:** `sentiment_classification.ipynb` at the repository root.
- **Inference:** preprocess → transform → `predict_proba`; probabilities are mapped explicitly to classes `0 = negative`, `1 = positive`; returns label, confidence (max probability), and both probabilities.
- **Loading:** lazy `@lru_cache` on the first review.
- **Scope:** binary positive/negative only; aspect-level polarity comes from the ABSA model.

### Aspect-based sentiment analysis (ABSA)

- **Model:** BERT encoder (`bert-base-uncased` config offline in `backend/bert/`) with four linear heads, ported from the team’s `predict.py`:
  - `ate_head` — BIO aspect-term extraction (3 tags)
  - `atp_head` — aspect-term polarity (4 classes: positive, negative, neutral, conflict)
  - `acd_head` — aspect-category detection (5 categories, sigmoid)
  - `acp_head` — category polarity (5 × 4 logits)
- **Weights:** `backend/best_real_validation.pt` (~438 MB, Git LFS, loaded with `weights_only=True`). Device: CUDA when available, else CPU.
- **Inference details:**
  - `normalize_elongations` first.
  - Tokenizer with offset mapping; if the sequence exceeds the model’s 512-position limit, raises `ValueError("Review is too long; split it into shorter sentences.")` → API `422`, nothing stored.
  - Terms come from contiguous BIO spans (`B`/`I` tags) after ignoring special tokens; term sentiment is predicted from the mean hidden state over the span.
  - Categories use the `[CLS]` representation: `sigmoid(acd_head) ≥ 0.5` to be returned; category polarity is a softmax over 4 classes.
  - Scores are rounded to 4 decimals.
- **Categories:** `food`, `service`, `price`, `ambience`, `anecdotes/miscellaneous` (fixed order). **Sentiments:** `positive`, `negative`, `neutral`, `conflict`.
- **Loading:** lazy `@lru_cache` on the first review (30–70 s CPU).
- **Pre-existing note:** `anecdotes/miscellaneous` keeps its slash in the API/UI enum; the frontend maps it to “Other”.

### Complaint category classifier

- **Pipeline:** `BAAI/bge-small-en-v1.5` sentence encoder (384-d, L2-normalized) → scikit-learn `LogisticRegression` artifact `backend/models/complaint_category.joblib` (~25 KB, pickled with scikit-learn 1.7.0).
- **Preprocessing:** raw text is prefixed with the BGE query instruction `"Represent this sentence for searching relevant passages: "`; no other cleaning is applied.
- **Classes (8, fixed order):** `cancellation`, `cold_food`, `courier_problem`, `late_delivery`, `missing_item`, `payment_issue`, `refund_request`, `wrong_order`.
- **Safety checks:** on load, model classes must match `complaints.CATEGORIES` or a `RuntimeError` is raised; empty text raises `ValueError`.
- **Loaded:** lazily on first complaint, cached per process (`@lru_cache`).
- **Metadata:** `backend/models/complaint_category_meta.json` records model type, sklearn version, embedding model, prefix, validation and classes.
- **Evaluation:** 99.21% accuracy and 99.20% macro-F1 on synthetic food-delivery support tickets (80/20 stratified split, random_state=42). This is optimistic for real complaints; the API intentionally returns only the predicted class (no calibrated confidence).

### Chatbot: intent, NER and dialog

**Intent classifier (Task 1 baseline)**

- Pipeline: union of word TF-IDF (1–2 grams, sublinear TF) and character TF-IDF (`char_wb`, 3–5 grams) → logistic regression (`C=5`, `max_iter=2000`).
- Trained on the 15,875-row Task 1 training set (`chatbot_data/task1_intent/train.csv`, 12 intents: `ask_faq`, `ask_menu`, `payment_inquiry`, `track_order`, `modify_order`, `modify_reservation`, `submit_complaint`, `cancel_reservation`, `make_reservation`, `give_feedback`, `place_order`, `cancel_order`).
- In the API it is used for routing only: detecting `make_reservation` when idle and `ask_faq`/`ask_menu` for FAQ routing when no flow is open; order/booking item parsing relies mostly on deterministic menu rules.
- Artifact: `chatbot_models/intent_model.joblib` (~3.2 MB).

**NER model (Task 2 baseline)**

- Token-level features: lowercased word, character shape (digits→`9`, upper→`X`, lower→`x`), menu-match marker from `product_aliases.csv`/modifier rules (`B-/I-FOOD`, `B-/I-MOD`), `number` flag (digits or number words), address context flags (`street`/`to` before), and word windows at offsets ±1..±3.
- `DictVectorizer` → logistic regression (`C=5`, `max_iter=3000`) predicting BIO tags.
- Trained on 240 Task 2 sentences plus 6 augmented copies each (slot-value swaps from small pools for FOOD/QUANTITY/DATE/TIME/NUMBER_OF_PEOPLE, random lowercasing); 10 entity labels: `FOOD`, `QUANTITY`, `DATE`, `TIME`, `NUMBER_OF_PEOPLE`, `ORDER_TYPE`, `PAYMENT_METHOD`, `MODIFIER`, `ADDRESS`, `SIZE`.
- Artifact: `chatbot_models/ner_model.joblib` (~0.23 MB).
- If `chatbot_models/` is missing, both models are retrained at import/startup (~15 s) and saved.

**Menu reference tables**

- `menu_dictionary.csv` — 32 products (`product_id`, name, category, description, ingredients, price in EGP, size options, vegetarian flag, allergens, customizable, availability, notes). Used by the chatbot for names/prices/applicable modifiers/sizes, by the FAQ for generated price questions, and by the frontend indirectly through replies.
- `product_aliases.csv` — 134 alias → canonical product mappings (`coke` → Cola, `cheese burger` → Cheese Beef Burger, …).
- `product_modifier_rules.csv` — allowed product/modifier pairs; `menu_entity_lexicon.csv`; `ambiguous_aliases.csv` — aliases that map to multiple products and must be clarified with numbered options.

**Dialog manager (`Bot`)**

- Rule/feature-based slot filling over a small state machine (`flow`, `waiting`), completely serializable into `ChatState`.
- Deterministic regex + NER parsing (`parse_items`, `parse_details`) extracts quantities, sizes, modifiers, order type, payment method, address, people/date/time; notes are collected when a modifier/size is unavailable for a product.
- Items use `pid`s and are shown back using the menu names; summary lines include `Qty x Product`, fulfilment/payment and listed items total (before extras).
- Confirmation stores the exact summary text in SQLite (`orders` or `bookings`) and returns a sequential reference; no customer identity, phone or payment data is collected.

### FAQ retrieval (Task 5)

**Index** (`faq.Retriever`, built once at import/startup):

- `faq_data/faq.csv` — 50 official answers (`faq_id`, category, question, answer, status) across 10 categories.
- `faq_data/variations.csv` — 703 alternative wordings (`faq_id`, text, source), including `NONE` rows representing out-of-scope questions.
- `menu_prices(menu)` — 32 generated price questions (`MENU-P001`…): `"How much is the <product_name>?"` → `"<product_name> costs <price> EGP."`.
- `kb`: 82 answer rows (50 FAQ + 32 menu prices). `index`: 785 question rows (82 official + 703 variations).

**Matching**

- **Default: BGE-small** (`BAAI/bge-small-en-v1.5`). Encoded lowercase, L2-normalized; retrieval compares question-to-question with cosine similarity (no query instruction prefix). The best score per `faq_id` is taken, top 2 kept.
- **TF-IDF fallback** (`FAQ_METHOD=tfidf`, or when BGE is unavailable): union of word (1–2) and char (`char_wb` 3–5) TF-IDF over `clean_faq_text` with L2 normalization; much less accurate. The server also automatically falls back if loading BGE raises (e.g. no internet on first run).
- **Thresholds** (`DEFAULTS`): BGE `low=0.82`, `high=0.87`; TF-IDF `low=0.32`, `high=0.60`; margin `0.03`. Overridable via `backend/faq_data/config.json` (`{"bge": {...}, "tfidf": {...}}`).
- **Decision zones:**
  - best match is `NONE` or score `< low` → out of scope; `faq_answer` returns `None` (bot falls back to its own logic/message).
  - `low ≤ score < high` → `Did you mean: <question>\n<answer>`.
  - two different FAQs both `≥ high` and within `margin 0.03` → `I found two possible answers:\n- …\n- …`.
  - otherwise → direct official answer.
- **Not-on-menu guard:** `missing_food(text)` checks `NOT_ON_MENU` words (salad, pasta, soup, sushi, seafood, fish, shrimp, steak, taco, noodle, rice, kebab, pancake, waffle, coffee, donut, hot dog) when the message contains a have/serve/sell/offer/menu/contain/any/is-there phrase; returns `F34`-based `Sorry, <food> is not on our menu. …` without a vector search.

**Task 5 routing port** (from `Baseline_Chatbot_Task5.ipynb` / `task5_bge.py`):

- Regexes live in `faq.py` (`QUESTION`, `REQUEST`, `BOOKING`, `FAQ_INTENTS`) and are imported by `chatbot.py`.
- The notebook’s `FAQBot.reply` behavior is reproduced in `Bot.reply`: answer FAQ questions mid-flow and append `next_step()`; when idle also route `ask_faq`/`ask_menu` intents; never FAQ-answer food/table requests; do not start an order flow from an unanswered question.
- The notebook files (`Baseline_Chatbot_Task5.ipynb`, `task5_bge.py`) remain in the repository root as the Task 5 artifacts; `backend/faq.py` is the production port.

## Persistence

- `db.py` uses only the standard-library `sqlite3` with a small schema; `init_db()` runs at import.
- Path from `URBAN_BITES_DB` (default `backend/urban_bites.db`); tests point it at a temp file before import.
- Tables: `orders`, `bookings`, `reviews`, `complaints` (columns in [API.md#storage](API.md#storage)).
- References are generated after insert by `ORD-`/`RSV-` + zero-padded row id (`ORD-0001`).
- Reviews store both the sentiment probability map and the aspects’ terms/categories as JSON text, decoded by `db.list_reviews`.
- Bookings/orders store only the human-readable summary text shown to the customer (no normalized structured columns), since there is no order-management API.

## Frontend

- Location: `frontend/frontend/`. No framework/bundler; each page loads its own CSS and JS (`defer`).
- **Customer page** (`index.html`, `app.js`):
  - Chat UI with welcome message, four quick replies, message history and state kept in the `chatState` variable; displays the backend reply (which already contains booking/order references).
  - Review form: star picker (validated client-side, not sent) + textarea (min 5 chars client-side) → `POST /reviews`; shows overall sentiment and aspect categories from the response, plus a note that the star rating is not stored.
  - Complaint form: textarea → `POST /complaints`; shows the stored id and mapped human-readable category; button disabled while the request is in flight.
  - All requests use `fetch` with a 120 s `AbortController` timeout and surface JSON `detail` messages on `422`.
- **Management page** (`manage.html`, `manage.js`):
  - Stat cards: total orders (`—`, no API), complaints logged, reviews analyzed, average sentiment confidence.
  - Orders panel: explicit placeholder; states that there is no listing/status/kitchen-dispatch endpoint.
  - Complaints panel: total complaints, categories with complaints, all 8 category cards with counts and proportional bars (fixed order from the backend).
  - Reviews panel: individual review cards from `GET /reviews` (sentiment pill, confidence, aspect category tags, detected term tags) with All/Positive/Neutral/Negative filter, aggregate summary from `GET /reviews/aggregate` (counts, confidence, aspect breakdown, top terms). The filter applies to both the review list and the aggregate cards.
  - HTML is escaped with `escapeHtml` before insertion into `innerHTML`.
- **Styling:** RTL-era legacy layout rules were later forced to LTR/English with DM Sans / Manrope webfonts (imported from Google Fonts, with graceful fallback when blocked). `styles.css` holds shared customer/management styles; `manage.css` adds dashboard, review-record and complaint styles. Both pages are responsive (breakpoints at 760/430 px plus 860 px for the 3-card choice grid).
- **Backend URL** is a top-of-file constant in both JS files (`API_BASE_URL`); CORS is handled by FastAPI middleware.

## Testing strategy

`backend/tests/` — **67 pytest tests**, configured by `pytest.ini` (`pythonpath = .`, `testpaths = tests`):

- `conftest.py` sets `URBAN_BITES_DB` to a temp directory and `FAQ_METHOD=tfidf` before app import, then provides an `autouse` fixture that deletes/recreates the temp database for every test (ids restart at 1).
- Model tests exercise real artifacts where practical:
  - TF-IDF sentiment on positive/negative/neutral-ish samples,
  - BERT ABSA on sample reviews (first load is the slow part),
  - complaint classifier through `POST /complaints` (BGE-small real inference; specific category expectations for late/cold, duplicate charge and missing item examples),
  - chatbot/FAQ through the HTTP client with TF-IDF FAQ mode.
- Schema/validation tests cover blank/oversized/non-string bodies, over-token reviews, removed legacy routes (`/sentiment/analyze`, batch, `/aspect-sentiment/analyze` → 404).
- In addition to pytest, live smoke checks were run with uvicorn and the real BGE-small FAQ/complaint models to verify the default (non-TF-IDF) production path, multi-turn HTTP chat, and the management endpoints.
- Frontend has no automated test harness; it was verified manually in Chromium against the running backend (chat quick replies, multi-turn order with mid-flow FAQ, booking confirmation, review and complaint forms, management panels).

## Design decisions

- **All HTTP routes in `backend/main.py`** using plain FastAPI decorators, one module per feature next to it, shared text cleaning in `preprocessing.py`.
- **Stateless chatbot**: state travels with the client as JSON, so no session store is needed and the API can be restarted freely.
- **Minimal persistence**: stdlib `sqlite3`, no ORM, no migrations, one file; deleting it resets the app.
- **No standalone model routes**: sentiment, ABSA and FAQ models are internal to the review and chatbot pipelines (fewer inconsistent paths, matches the requested API surface).
- **BGE-small over MiniLM** for FAQ retrieval (Task 5 change), with tuned thresholds and a TF-IDF fallback so startup works offline or in tests.
- **Complaint model replaces the random placeholder** with the trained BGE + LR pipeline from the `new_faq` work; endpoint contract (category in, no confidence) and 8-category fixed order preserved.
- **Task 5 notebook logic ported to the backend** rather than leaving it notebook-only: menu price questions are part of the FAQ index, routing regexes are shared, FAQ questions are answered mid-flow and the pending slot question is repeated.
- **`GET /reviews` added** when integrating the frontend, because the management page listed individual reviews and the original backend only had `POST /reviews` and `GET /reviews/aggregate`.
- **Honest UI for missing backend features**: orders management, star-rating persistence and complaint-text listing are visibly marked as unavailable instead of being faked in the browser.

## Known limitations & future work

- **Complaint model generalization:** evaluated on synthetic tickets (99.21% accuracy / 99.20% macro-F1, 80/20 split). Needs validation on real labeled complaints; adding a confidence/abstention mechanism would help.
- **No order/bookings read API:** confirmed orders and bookings are write-only from the API’s perspective. A future `GET /orders` / `GET /bookings` (with status updates/kitchen dispatch) would activate the management Orders panel; the SQLite rows currently store only summary text, so structured columns would be needed for filtering/searching.
- **Star ratings not stored:** would require a `rating` column and request field in `reviews.py` / `db.py` plus frontend submit.
- **No complaint list endpoint:** only category counts are exposed; adding paginated complaint records (with text + category + timestamp) would complete the management view.
- **Item editing:** an order cannot remove/change items mid-flow; `reset` restarts.
- **FAQ routing heuristics:** `request`/question regexes can misfire on unusual phrasings (“I want to know when you open” is treated as a request because of “I want”); unmatched questions fall back safely.
- **FAQ retrieval scope:** out-of-scope questions still sometimes land in the medium-confidence “Did you mean…” zone (e.g. `will the burger make me sick?`), which is a property of the embedding thresholds; threshold changes should be re-validated.
- **Model cold starts / downloads:** BGE-small is downloaded from Hugging Face on first use; FAQ loads it at startup, the complaint classifier on first request; the BERT ABSA model is loaded lazily on first review. An offline deployment should pre-populate the Hugging Face cache or set `HF_HUB_OFFLINE=1` with a cached model.
- **scikit-learn version drift:** artifacts pickled with 1.6.1/1.7.0 emit `InconsistentVersionWarning` under 1.8.0 (works, but re-saving in the runtime version is recommended).
- **Security/deployment:** CORS is wide open, there is no auth/rate limiting, and the SQLite file and model weights sit in the backend folder; fine for a local/course demo, needs hardening for production.
- **Frontend:** plain JS without automated tests; the brand font relies on Google Fonts (falls back to system fonts offline).
