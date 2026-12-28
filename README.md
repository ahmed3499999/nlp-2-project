# Urban Bites — Restaurant Assistant, Review Analysis & Complaint Triage

An end-to-end NLP project for a restaurant: a **FastAPI backend** with trained models and SQLite storage, plus a plain **HTML/CSS/JS frontend** (customer page + restaurant management page).

- **Chat ordering & table booking** — a stateless conversational assistant that takes food orders and table bookings over several messages and returns a reference (`ORD-0001`, `RSV-0001`, …) when the customer confirms.
- **FAQ assistant** — BGE-small semantic search over the restaurant FAQ, variations and generated menu price questions; answers questions at any point in the conversation (even mid-order) without losing the pending flow.
- **Review analysis** — every submitted review is scored by a TF-IDF sentiment model and by a BERT aspect-based sentiment model (terms + categories), stored, and summarized.
- **Complaint triage** — complaint text is classified into one of 8 categories by a BGE-small + logistic-regression model, stored, and counted per category.
- **Restaurant dashboard** — individual reviews with their NLP analysis, aggregate sentiment/aspect summaries, and complaint category counts (orders panel is an honest placeholder — see [Known limitations](#known-limitations)).

## Documentation map

| Document | What it covers |
|---|---|
| **README.md** (this file) | Project overview, quick start, structure, models, tests, limitations |
| [docs/API.md](docs/API.md) | Full HTTP API reference: request/response schemas, examples, errors, enums, storage |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the NLP pipelines work, module responsibilities, design decisions |
| [backend/README.md](backend/README.md) | Backend feature reference with example payloads |
| [frontend/frontend/README.md](frontend/frontend/README.md) | Frontend pages, API integration and missing-backend notes |
| Swagger UI (`/docs` on a running backend) | Interactive API explorer generated from the Pydantic schemas |

## Features

| Feature | Customer page | Management page | Backend module |
|---|---|---|---|
| Order food via chat | ✅ | — | `chatbot.py` + `db.py` |
| Book a table via chat | ✅ | — | `chatbot.py` + `db.py` |
| FAQ: menu, prices, delivery, hours, etc. | ✅ (also mid-flow) | — | `faq.py` |
| Submit a review (sentiment + aspects) | ✅ | — | `reviews.py`, `sentiment.py`, `aspect_sentiment.py` |
| List individual reviews & filter by sentiment | — | ✅ (`GET /reviews`) | `reviews.py` |
| Review aggregate analysis | — | ✅ (`GET /reviews/aggregate`) | `reviews.py` |
| Submit a complaint (category classifier) | ✅ | — | `complaints.py`, `complaint_classifier.py` |
| Complaint counts for all 8 categories | — | ✅ (`GET /complaints/aggregate`) | `complaints.py` |
| List / dispatch orders | — | placeholder (no API) | — |

## Architecture at a glance

```
Browser — frontend/frontend
  index.html + app.js          manage.html + manage.js
        │  fetch JSON (CORS enabled on the backend)   │
        └──────────────────────┬──────────────────────┘
                               ▼
                    FastAPI  backend/main.py
        ┌──────────────────────┼──────────────────────┐
        ▼                      ▼                      ▼
   chatbot.py              reviews.py            complaints.py
   ├─ faq.py               ├─ sentiment.py       └─ complaint_classifier.py
   ├─ intent_model.joblib  └─ aspect_sentiment.py     (BGE-small + LR)
   ├─ ner_model.joblib        (BERT multi-head)
   └─ db.save_order / db.save_booking
        │                      │                      │
        └──────────────────────┴──────────────────────┘
                               ▼
              SQLite  backend/urban_bites.db  (db.py)
```

More detail (request flows, model internals, thresholds, storage schema) is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

- **Backend:** Python 3.12, FastAPI, Pydantic v2, Uvicorn, stdlib `sqlite3`
- **ML/NLP:** scikit-learn, joblib, pandas, PyTorch, Transformers (BERT), sentence-transformers (BGE-small), NLTK + BeautifulSoup
- **Frontend:** vanilla HTML, CSS and JavaScript (Fetch API), no build step and no framework
- **Models used**
  - Sentiment: TF-IDF + logistic regression (`tfidf_logistic_regression.joblib`)
  - Aspect-based sentiment: BERT with four heads (`best_real_validation.pt`, offline config in `bert/`)
  - Complaint categories: `BAAI/bge-small-en-v1.5` embeddings + logistic regression (`models/complaint_category.joblib`)
  - Chatbot intent: TF-IDF (word + char) + logistic regression (`chatbot_models/intent_model.joblib`)
  - Chatbot NER: dictionary-feature + logistic-regression BIO tagger (`chatbot_models/ner_model.joblib`)
  - FAQ retrieval: `BAAI/bge-small-en-v1.5` embeddings (TF-IDF fallback)

## Repository layout

```
urban_bites/
├── README.md                     # this file
├── docs/
│   ├── API.md                    # API reference
│   └── ARCHITECTURE.md           # NLP pipelines & design
├── backend/
│   ├── main.py                   # FastAPI app + all routes
│   ├── preprocessing.py          # shared text cleaning (sentiment, ABSA, chatbot, FAQ)
│   ├── reviews.py                # review pipeline: create, list, aggregate
│   ├── complaints.py             # complaint schemas, storage, aggregate
│   ├── complaint_classifier.py   # lazy BGE-small + LR complaint inference
│   ├── sentiment.py              # TF-IDF/LR sentiment inference
│   ├── aspect_sentiment.py       # BERT multi-head ABSA inference
│   ├── chatbot.py                # intent/NER models, slot-filling bot, entry point
│   ├── faq.py                    # BGE-small FAQ retriever + question/request/booking rules
│   ├── db.py                     # SQLite storage (orders, bookings, reviews, complaints)
│   ├── models/                   # complaint_category.joblib + meta.json
│   ├── chatbot_models/           # intent_model.joblib, ner_model.joblib
│   ├── chatbot_data/             # menu reference tables, intent/NER datasets
│   ├── faq_data/                 # faq.csv (50 answers) + variations.csv (703 wordings)
│   ├── bert/                     # offline BERT config + tokenizer
│   ├── tests/                    # pytest suite (67 tests)
│   ├── requirements.txt
│   ├── pytest.ini
│   ├── README.md                 # backend reference
│   └── urban_bites.db            # created at runtime (git-ignored)
├── frontend/
│   └── frontend/
│       ├── index.html, styles.css, app.js       # customer page
│       ├── manage.html, manage.css, manage.js   # management page
│       └── README.md
├── sentiment_classification.ipynb   # sentiment model training notebook
├── Baseline_Chatbot (1).ipynb       # Task 1/2 chatbot notebook (intent + NER + dialog)
├── Baseline_Chatbot_Task5.ipynb     # Task 5 notebook (chatbot + FAQ retrieval)
└── task5_bge.py                     # Task 5 FAQ helper used by the notebook
```

Model weights: `best_real_validation.pt` (~438 MB) is stored with **Git LFS**. Install Git LFS before cloning (`git lfs install`) so the real weights are pulled instead of a pointer file.

## Quick start

### 1. Backend (port 8000)

Prerequisites: Python 3.12 and internet access on first run (Hugging Face downloads BGE-small, ~130 MB, if it is not cached).

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

- API base URL: <http://127.0.0.1:8000>
- Swagger UI: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/health>

Startup notes:

- At startup the chatbot intent/NER models and the FAQ retriever are loaded. Loading **BGE-small** makes a cold start take roughly 25–40 s (longer on the very first run while the model downloads); after that, FAQ answers are instant.
- The **complaint classifier** loads BGE-small + the logistic-regression artifact on the **first complaint** request and caches it.
- The **review pipeline** loads the TF-IDF sentiment artifact on first use and the BERT aspect model on the **first review submission** (30–70 s); later reviews take milliseconds.
- To skip BGE-small for the FAQ and start immediately, set `FAQ_METHOD=tfidf`. The FAQ then uses a TF-IDF fallback, which is much less accurate (the complaint classifier still uses BGE-small).

### 2. Frontend (port 5500, or open the HTML files directly)

The pages are static and call `http://127.0.0.1:8000` (configured in `app.js` and `manage.js`).

```powershell
cd frontend\frontend
python -m http.server 5500 --bind 127.0.0.1
```

- Customer page: <http://127.0.0.1:5500/index.html>
- Management page: <http://127.0.0.1:5500/manage.html>

You can also open `frontend/frontend/index.html` / `manage.html` directly in a browser; the backend allows cross-origin requests (`CORS: *`) for local development. The in-app preview iframe of some editors blocks cross-origin requests, so use a normal browser tab or the static server above.

Quick things to try:

1. On the customer page, click **Show me the menu**, **Ask a price**, or **Book a table**; ask `when do you open?` in the middle of an order and watch the pending question get re-asked.
2. Write a short review (the first one warms up the BERT model) and check the toast message for sentiment + aspects.
3. Submit a complaint like `My order arrived 40 minutes late and the fries were cold.` → predicted category `late_delivery`.
4. Open the management page: the review list, aggregate analysis and complaint counts update from the same SQLite database.

### 3. Tests

```powershell
cd backend
python -m pytest -q
```

The suite uses a temporary SQLite database and forces `FAQ_METHOD=tfidf` for speed, but still runs the real TF-IDF sentiment, BERT aspect and complaint classifier paths on a few tests (first run is slower). See [Testing](#testing).

## Configuration

| Setting | Where | Default | Purpose |
|---|---|---|---|
| `URBAN_BITES_DB` | env var (read by `db.py`) | `backend/urban_bites.db` | Path to the SQLite database file |
| `FAQ_METHOD` | env var (read by `faq.py`) | unset → BGE-small | Set to `tfidf` to skip BGE-small and use the TF-IDF FAQ fallback |
| `SENTIMENT_MODEL_PATH` | env var (read by `sentiment.py`) | `backend/tfidf_logistic_regression.joblib` | Override the sentiment artifact location |
| `API_BASE_URL` | top of `frontend/frontend/app.js` and `manage.js` | `http://127.0.0.1:8000` | Backend URL used by the pages |

Optional: a `backend/faq_data/config.json` file with `{"bge": {"low": ..., "high": ...}, "tfidf": {...}}` overrides the FAQ confidence thresholds without code changes.

## API summary

Full request/response reference: [docs/API.md](docs/API.md). All bodies and responses are JSON.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check → `{"status": "ok"}` |
| `POST` | `/reviews` | Analyze a review (sentiment + aspects), store it, return the combined result |
| `GET` | `/reviews` | List stored reviews with their saved analyses (oldest first) |
| `GET` | `/reviews/aggregate` | Aggregate sentiment, aspect categories and terms over all stored reviews |
| `POST` | `/complaints` | Classify a complaint into one of 8 categories and store it |
| `GET` | `/complaints/aggregate` | Total complaints + count per category (all 8, fixed order) |
| `POST` | `/chatbot/message` | Send a chatbot message; returns reply, updated state and optional booking/order reference |

There are deliberately **no** standalone sentiment/aspect/batch/FAQ routes — those models are used only inside the review and chatbot pipelines.

### Chatbot at a glance

`POST /chatbot/message` is stateless: send `{"message": "..."}` to start and pass the returned `state` back with every following message. `reference` is non-null only when a confirmed order (`ORD-0001`, …) or booking (`RSV-0001`, …) is saved.

- **Order flow:** items → delivery/pickup/dine-in → address (delivery only) → payment (cash/card/online) → confirm (`yes`/`no`)
- **Booking flow:** people → date → time → confirm
- `cancel`, `reset`, `start over` clear the conversation
- Ambiguous items (e.g. `a burger`) return numbered options
- **FAQ questions** are answered at any point (route: question mark/question word, or `ask_faq`/`ask_menu` intent when no flow is open) unless the message is a food/table request (`can I get…`, `I want…`, `book a table…`); mid-flow the pending question is appended after the answer
- Menu price questions (`how much is the Cheese Beef Burger?`) are generated from `menu_dictionary.csv` and included in the FAQ index
- Out-of-menu foods (`sushi`, `pasta`, `salad`, …) get a “not on our menu” answer instead of a wrong FAQ match
- `state` fields: `flow`, `slots`, `items`, `unclear`, `waiting`, `notes`

Example order conversation:

```text
You: I want 2 cheese burgers and a coke
Bot: Delivery, pickup or dine-in?
You: pickup
Bot: How will you pay: cash, card or online?
You: card
Bot: Your order:
     - 2 x Cheese Beef Burger
     - 1 x Cola
     pickup, pay by card
     Listed items total: 395 EGP, before any extra charges.
     Is this correct? (yes / no)
You: yes
Bot: Order recorded. Reference: ORD-0001.        (reference: "ORD-0001")
```

Example FAQ mid-flow:

```text
You: I want to book a table
Bot: For how many people?
You: what pizzas do you have?
Bot: Margherita, Chicken, Pepperoni, Mushroom and BBQ Chicken pizza.
     For how many people?
```

## NLP models

| Feature | Encoder / features | Classifier | Artifact | Loaded | Output |
|---|---|---|---|---|---|
| Review sentiment | Preprocessed text → TF-IDF | Logistic regression | `backend/tfidf_logistic_regression.joblib` (6.5 MB, sklearn 1.6.1) | Lazy (first review) | `positive`/`negative`, label 0/1, confidence, probabilities |
| Aspect sentiment (ABSA) | BERT-base encoder (offline `bert/`) | 4 linear heads: term extraction, term polarity, category detection, category polarity | `backend/best_real_validation.pt` (438 MB, Git LFS) | Lazy (first review) | aspect terms + 5 categories with sentiment/confidence; categories need detection score ≥ 0.5 |
| Complaint category | `BAAI/bge-small-en-v1.5` (384-d, query prefix) | Logistic regression | `backend/models/complaint_category.joblib` (25 KB, sklearn 1.7.0) + `meta.json` | Lazy (first complaint) | one of 8 categories (no confidence) |
| Chatbot intent | TF-IDF word 1–2 + char 3–5 grams | Logistic regression | `backend/chatbot_models/intent_model.joblib` | At startup (retrains if missing) | 12 intents (used for booking / order / FAQ routing) |
| Chatbot NER | word, shape, menu-match, numeric, context features | Logistic regression over BIO tags | `backend/chatbot_models/ner_model.joblib` | At startup (retrains if missing) | 10 entity types (FOOD, QUANTITY, DATE, TIME, …) |
| FAQ retrieval | `BAAI/bge-small-en-v1.5` embeddings, cosine similarity | — | downloaded from Hugging Face on first run | At startup (eager) | FAQ answer, clarification or fallback; TF-IDF fallback via `FAQ_METHOD=tfidf` |

Model details, thresholds and evaluation caveats are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#nlp-components).

### Data

- **SQLite** (`backend/urban_bites.db`, created on first run): `orders`, `bookings`, `reviews`, `complaints`. Delete the file to reset all data.
- **Menu:** `backend/chatbot_data/reference/menu_dictionary.csv` — 32 products across Burgers, Sides, Beverages, Pizza, Sandwiches & Wraps and Desserts; `product_aliases.csv` (134 aliases), `menu_entity_lexicon.csv`, `product_modifier_rules.csv`, `ambiguous_aliases.csv`.
- **Chatbot training data:** Task 1 intents (`chatbot_data/task1_intent/`, 15,875 train rows, 12 intents), Task 2 entities (`chatbot_data/task2_entities/`, 300 JSONL rows, 10 entity labels).
- **FAQ:** `backend/faq_data/faq.csv` (50 answers in 10 categories) + `variations.csv` (703 alternative wordings, including `NONE` out-of-scope examples) + 32 price questions generated from the menu (index = 785 rows).
- **Notebooks:** `sentiment_classification.ipynb` (sentiment training), `Baseline_Chatbot (1).ipynb` (intent/NER/dialog baseline), `Baseline_Chatbot_Task5.ipynb` + `task5_bge.py` (FAQ retrieval in the notebook; the backend port lives in `faq.py`).
- The original CSV/jsonl training data are not all required at runtime: the chatbot loads pre-trained `.joblib` files and only retrains from `chatbot_data/` if `chatbot_models/` is deleted (~15 s). The notebooks expect their original datasets if you want to retrain from scratch.

## Testing

```powershell
cd backend
python -m pytest -q
```

- **67 tests pass.**
- `tests/conftest.py` points `URBAN_BITES_DB` at a temporary SQLite file and sets `FAQ_METHOD=tfidf` before importing the app; every test starts with a fresh empty database.
- Coverage by file:
  - `test_preprocessing.py` — contractions, HTML/URL stripping, negation handling, elongation normalization, FAQ cleaning
  - `test_sentiment.py` — TF-IDF/LR inference, probability/label consistency, validation
  - `test_aspect_sentiment.py` — BERT ABSA terms/categories, elongation normalization, token-limit error
  - `test_reviews.py` — `POST /reviews` store + response, `GET /reviews`, validation (blank/too long/over 512 tokens, nothing stored), aggregate math and empty DB
  - `test_complaints.py` — category schema, encoder/prediction path, store + response, aggregate ordering and counts, validation
  - `test_faq.py` — Task 5 question/request/booking patterns, generated menu price questions, retriever lookup
  - `test_chatbot.py` — order and booking flows, references, cancel, FAQ by question and by intent, menu price questions, FAQ mid-flow resuming, unanswered questions never starting a flow, food request still starting an order
- The first ABSA test loads the 438 MB BERT model and the complaint tests embed with BGE-small, so the suite takes noticeably longer on a cold start (roughly 1–3 minutes depending on cache/CPU).

## Known limitations

- **Complaint classifier quality:** 99.21% accuracy / 99.20% macro-F1 was measured on *synthetic* food-delivery support tickets (80/20 split, random state 42). Real customer complaints may perform differently; validate on labeled restaurant data before operational use. The API returns only the predicted category (no calibrated confidence).
- **No order management API:** confirmed orders and bookings are stored in SQLite and the customer gets a reference, but there is no endpoint to list, look up, track, update or dispatch orders. The management page’s Orders table is therefore an empty placeholder by design.
- **No complaint text listing:** `GET /complaints/aggregate` returns only counts per category; there is no endpoint to list individual complaints.
- **Star ratings are not stored:** the customer page collects 1–5 stars for the intended UX, but `POST /reviews` accepts only review text and the page tells the user so after submission.
- **Single-item editing:** items cannot be removed or changed once added; typing `reset` starts over.
- **scikit-learn version warnings:** the sentiment artifact was pickled with scikit-learn 1.6.1 and the complaint classifier with 1.7.0; loading them under 1.8.0 works but logs `InconsistentVersionWarning`. Re-saving the artifacts in the target environment removes the warning.
- **First-run downloads / latency:** BGE-small comes from Hugging Face on first use (needs internet); the first review can take 30–70 s and the first complaint up to ~65 s on an uncached machine.
- **Development-only CORS:** the backend allows all origins (`*`); tighten this before any public deployment.

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Server takes ~25–40 s to accept requests | BGE-small FAQ model loading at startup; wait for `GET /health` to return `ok`. Set `FAQ_METHOD=tfidf` for a fast start. |
| First review times out (30–70 s) / frontend aborts | BERT aspect model loading; the frontend waits up to 120 s. Warm it with one review or increase the client timeout. |
| BGE download error at startup | No internet/Hugging Face access; FAQ falls back to TF-IDF automatically. The complaint classifier still needs BGE-small for its first request. |
| Frontend says “backend unavailable” | Backend not running on `http://127.0.0.1:8000`; start it from `backend/` and check `API_BASE_URL`. |
| Frontend fetches fail inside an embedded preview | Preview iframes often block cross-origin requests. Open `http://127.0.0.1:5500/index.html` in a normal browser tab. |
| `best_real_validation.pt` is a tiny pointer file | Git LFS was not installed when cloning: `git lfs install && git lfs pull`. |
| Want to reset all data | Stop the backend and delete `backend/urban_bites.db` (or point `URBAN_BITES_DB` elsewhere). |
| `InconsistentVersionWarning` from scikit-learn | Expected when loading 1.6.x/1.7.0 artifacts in 1.8.x; harmless, or re-save the artifacts locally. |
