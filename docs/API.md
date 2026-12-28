# Urban Bites API Reference

Base URL (local): `http://127.0.0.1:8000`

- Interactive documentation: [`/docs`](http://127.0.0.1:8000/docs) (Swagger UI) and `/redoc`
- Machine-readable schema: `/openapi.json`
- All request bodies and responses are JSON (`Content-Type: application/json`).
- CORS is open for local development (`allow_origins=["*"]`, all methods and headers).

## Contents

- [Conventions & errors](#conventions--errors)
- [Endpoint summary](#endpoint-summary)
- [Health](#health)
- [Reviews](#reviews)
  - [POST /reviews](#post-reviews)
  - [GET /reviews](#get-reviews)
  - [GET /reviews/aggregate](#get-reviewsaggregate)
- [Complaints](#complaints)
  - [POST /complaints](#post-complaints)
  - [GET /complaints/aggregate](#get-complaintsaggregate)
- [Chatbot](#chatbot)
  - [POST /chatbot/message](#post-chatbotmessage)
- [Enumerations & limits](#enumerations--limits)
- [Storage](#storage)
- [Client examples](#client-examples)

## Conventions & errors

Validation is handled by Pydantic. On invalid input the API returns `422 Unprocessable Entity` and stores nothing.

Body/schema validation errors use FastAPI’s standard shape:

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": ["body", "text"],
      "msg": "String should have at least 1 character",
      "input": ""
    }
  ]
}
```

Errors raised by the review/ABSA pipeline return a string `detail`:

```json
{ "detail": "Review is too long; split it into shorter sentences." }
```

All timestamps (`created_at`) are UTC ISO-8601 strings with second precision, e.g. `"2026-12-28T00:10:00+00:00"`.

## Endpoint summary

| Method | Path | Request body | Success response |
|---|---|---|---|
| `GET` | `/health` | — | `200` `{"status": "ok"}` |
| `POST` | `/reviews` | `ReviewRequest` | `200` `ReviewResponse` |
| `GET` | `/reviews` | — | `200` `ReviewResponse[]` |
| `GET` | `/reviews/aggregate` | — | `200` `ReviewAggregate` |
| `POST` | `/complaints` | `ComplaintRequest` | `200` `ComplaintResponse` |
| `GET` | `/complaints/aggregate` | — | `200` `ComplaintSummary` |
| `POST` | `/chatbot/message` | `ChatRequest` | `200` `ChatResponse` |

There are no `/sentiment/*`, `/aspect-sentiment/*`, batch or standalone FAQ routes; those models run only inside the pipelines above.

## Health

### `GET /health`

Liveness probe.

**Response `200`**

```json
{ "status": "ok" }
```

## Reviews

Submitting a review runs it synchronously through both analyzers, stores the combined result in the `reviews` table and returns it.

### `POST /reviews`

**Request body**

| Field | Type | Rules | Description |
|---|---|---|---|
| `text` | string | required, stripped, 1–5,000 characters, ≤ 512 BERT tokens | Review text to analyze and store |

```json
{ "text": "The burger was baaaaad but the service was good." }
```

**Response `200` — `ReviewResponse`**

| Field | Type | Description |
|---|---|---|
| `id` | integer | Stored review id (autoincrement, starts at 1) |
| `text` | string | Original review text as submitted (after trim) |
| `created_at` | string | UTC timestamp when stored |
| `sentiment` | object | Overall sentiment analysis |
| `sentiment.sentiment` | `"positive"` \| `"negative"` | Predicted overall label |
| `sentiment.label` | `0` \| `1` | `0` = negative, `1` = positive |
| `sentiment.confidence` | number 0–1 | Probability of the predicted label |
| `sentiment.probabilities` | object | `{"negative": float, "positive": float}` summing to 1 |
| `aspects` | object | Aspect-based sentiment analysis |
| `aspects.normalized_text` | string | Review after collapsing stretched words (`baaaaad` → `bad`) |
| `aspects.terms` | array | Aspect terms found (always returned) |
| `aspects.terms[].term` | string | Term text as it appears in `normalized_text` |
| `aspects.terms[].sentiment` | `"positive"` \| `"negative"` \| `"neutral"` \| `"conflict"` | Polarity towards the term |
| `aspects.terms[].confidence` | number 0–1 | Polarity confidence (4 decimals) |
| `aspects.categories` | array | Aspect categories detected with score ≥ 0.5 |
| `aspects.categories[].category` | enum | One of `food`, `service`, `price`, `ambience`, `anecdotes/miscellaneous` |
| `aspects.categories[].detection_score` | number 0–1 | Confidence that the category is mentioned (4 decimals) |
| `aspects.categories[].sentiment` | enum | Polarity towards the category |
| `aspects.categories[].confidence` | number 0–1 | Polarity confidence (4 decimals) |

```json
{
  "id": 1,
  "text": "The burger was baaaaad but the service was good.",
  "created_at": "2026-12-28T00:15:42+00:00",
  "sentiment": {
    "sentiment": "positive",
    "label": 1,
    "confidence": 0.8695,
    "probabilities": { "negative": 0.1305, "positive": 0.8695 }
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

**Errors**

| Status | Cause |
|---|---|
| `422` | Missing/blank text, text > 5,000 characters, non-string text |
| `422` | Review exceeds the BERT 512-token limit → `detail: "Review is too long; split it into shorter sentences."` |

**Notes**

- The overall sentiment model uses cleaned text (HTML stripped, contractions expanded, negation words kept, stopwords removed); the aspect model uses the original casing/punctuation with elongation normalization only, so `normalized_text` can differ from the review text.
- Stretched words are normalized for ABSA but the original `text` is stored/returned.
- The first review loads the BERT aspect model (30–70 s on CPU); the frontend allows up to 120 s.

### `GET /reviews`

Returns all stored reviews, **oldest first**, each in the same `ReviewResponse` shape as `POST /reviews` (with sentiment + aspects). Returns `[]` when the database is empty.

```json
[
  {
    "id": 1,
    "text": "The burger was baaaaad but the service was good.",
    "created_at": "2026-12-28T00:15:42+00:00",
    "sentiment": { "...": "..." },
    "aspects": { "...": "..." }
  }
]
```

Used by the management page to list individual reviews and filter them by overall sentiment.

### `GET /reviews/aggregate`

Aggregates the stored analyses over every review. With an empty database it returns zero counts, `null` averages and an empty `terms` list.

**Response `200` — `ReviewAggregate`**

| Field | Type | Description |
|---|---|---|
| `total_reviews` | integer ≥ 0 | Number of stored reviews |
| `sentiment.positive` | integer ≥ 0 | Reviews with overall label positive |
| `sentiment.negative` | integer ≥ 0 | Reviews with overall label negative |
| `sentiment.average_confidence` | number \| null | Mean confidence of the predicted overall label; `null` when empty |
| `categories` | array | All 5 categories in fixed order: `food`, `service`, `price`, `ambience`, `anecdotes/miscellaneous` |
| `categories[].category` | enum | Category name |
| `categories[].mentions` | integer ≥ 0 | Reviews in which the category was detected |
| `categories[].positive` / `negative` / `neutral` / `conflict` | integer ≥ 0 | Reviews where the category had that polarity |
| `categories[].average_confidence` | number \| null | Mean polarity confidence across detections; `null` when never detected |
| `categories[].average_detection_score` | number \| null | Mean detection score across detections; `null` when never detected |
| `terms` | array | Detected aspect terms, lowercase, whitespace-collapsed duplicates merged; sorted by `mentions` desc then alphabetically |
| `terms[].term` | string | Normalized term |
| `terms[].mentions` | integer ≥ 0 | Number of reviews mentioning the term |
| `terms[].positive` / `negative` / `neutral` / `conflict` | integer ≥ 0 | Count of reviews where the term had that polarity |

```json
{
  "total_reviews": 2,
  "sentiment": { "positive": 2, "negative": 0, "average_confidence": 0.8312 },
  "categories": [
    { "category": "food", "mentions": 2, "positive": 1, "negative": 1, "neutral": 0, "conflict": 0,
      "average_confidence": 0.8549, "average_detection_score": 0.7828 },
    { "category": "service", "mentions": 1, "positive": 1, "negative": 0, "neutral": 0, "conflict": 0,
      "average_confidence": 0.9561, "average_detection_score": 0.9322 },
    { "category": "price", "mentions": 1, "positive": 1, "negative": 0, "neutral": 0, "conflict": 0,
      "average_confidence": 0.9, "average_detection_score": 0.7 },
    { "category": "ambience", "mentions": 0, "positive": 0, "negative": 0, "neutral": 0, "conflict": 0,
      "average_confidence": null, "average_detection_score": null },
    { "category": "anecdotes/miscellaneous", "mentions": 0, "positive": 0, "negative": 0, "neutral": 0, "conflict": 0,
      "average_confidence": null, "average_detection_score": null }
  ],
  "terms": [
    { "term": "burger", "mentions": 1, "positive": 0, "negative": 1, "neutral": 0, "conflict": 0 }
  ]
}
```

## Complaints

The classifier embeds raw complaint text (with the BGE query prefix) using `BAAI/bge-small-en-v1.5` and predicts one of eight categories with a saved logistic-regression model. It loads lazily on the first complaint and is cached for later requests.

### `POST /complaints`

**Request body**

| Field | Type | Rules | Description |
|---|---|---|---|
| `text` | string | required, stripped, 1–5,000 characters | Complaint text to categorize and store |

```json
{ "text": "My order arrived 40 minutes late and the fries were cold." }
```

**Response `200` — `ComplaintResponse`**

| Field | Type | Description |
|---|---|---|
| `id` | integer | Stored complaint id |
| `text` | string | Original complaint text (after trim) |
| `category` | enum | Predicted category (no confidence score is returned) |
| `created_at` | string | UTC timestamp when stored |

```json
{
  "id": 1,
  "text": "My order arrived 40 minutes late and the fries were cold.",
  "category": "late_delivery",
  "created_at": "2026-12-28T00:20:05+00:00"
}
```

Predicted category for reference examples:

| Complaint | Category |
|---|---|
| `My order arrived 40 minutes late and the fries were cold.` | `late_delivery` (the model selects a single top class) |
| `I was charged twice for one order.` | `payment_issue` |
| `My drink was missing from the bag.` | `missing_item` |

**Errors**

| Status | Cause |
|---|---|
| `422` | Missing/blank text, text > 5,000 characters, non-string text |
| `422` | Classifier rejected empty text (`ValueError`) |

**Notes**

- Model evaluation: 99.21% accuracy / 99.20% macro-F1 on synthetic food-delivery support tickets (80/20 stratified split, random_state=42). This does not establish performance on real complaints.
- First request loads BGE-small (several seconds when cached, much longer on first download; later requests are fast).

### `GET /complaints/aggregate`

Counts stored complaints per category. Categories are **always returned in this fixed order** with zero counts when unused:

`cancellation`, `cold_food`, `courier_problem`, `late_delivery`, `missing_item`, `payment_issue`, `refund_request`, `wrong_order`.

**Response `200` — `ComplaintSummary`**

| Field | Type | Description |
|---|---|---|
| `total_complaints` | integer ≥ 0 | Total stored complaints |
| `categories` | array of 8 | `{ "category": enum, "count": integer ≥ 0 }` in the fixed order above |

Empty database:

```json
{
  "total_complaints": 0,
  "categories": [
    { "category": "cancellation", "count": 0 },
    { "category": "cold_food", "count": 0 },
    { "category": "courier_problem", "count": 0 },
    { "category": "late_delivery", "count": 0 },
    { "category": "missing_item", "count": 0 },
    { "category": "payment_issue", "count": 0 },
    { "category": "refund_request", "count": 0 },
    { "category": "wrong_order", "count": 0 }
  ]
}
```

## Chatbot

### `POST /chatbot/message`

The chatbot keeps **no session on the server**. Every reply returns the updated `state`; pass it back with the next message to continue the conversation. Omit it (or send `null`) to start a new conversation.

**Request body — `ChatRequest`**

| Field | Type | Rules | Description |
|---|---|---|---|
| `message` | string | required, stripped, 1–1,000 characters | User message |
| `state` | object \| null | optional | State returned by the previous reply |

```json
{ "message": "I want 2 cheese burgers and a coke", "state": null }
```

**Response `200` — `ChatResponse`**

| Field | Type | Description |
|---|---|---|
| `reply` | string | Bot reply text |
| `state` | object | Updated conversation state to send back next turn |
| `reference` | string \| null | Non-null only when an order (`ORD-0001`, …) or booking (`RSV-0001`, …) is confirmed and stored |

**State object — `ChatState`**

| Field | Type | Description |
|---|---|---|
| `flow` | `"order"` \| `"booking"` \| `null` | Active flow, or `null` when idle |
| `slots` | object | Collected booking/order details (`people`, `date`, `time`, `order_type`, `address`, `payment`, plus item-level `size`/`mods` notes where relevant) |
| `items` | array | Order items: `{ "qty": int, "size": null \| "large"?, "mods": [...], "said": "cheese burgers", "pid": "P002" }` |
| `unclear` | array | Ambiguous items awaiting a numbered choice |
| `waiting` | string \| null | Slot the bot is currently asking for: `items`, `order_type`, `address`, `payment`, `people`, `date`, `time`, `confirm`, `choose`, or `null` |
| `notes` | array of string | Notices such as unavailable modifiers or single-size products |

**Turn example**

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

**Confirmation example**

```json
{
  "reply": "Order recorded. Reference: ORD-0001.",
  "state": { "flow": null, "slots": {}, "items": [], "unclear": [], "waiting": null, "notes": [] },
  "reference": "ORD-0001"
}
```

`reference` is `null` on every other turn. Orders are stored in the `orders` table under `ORD-0001`, `ORD-0002`, … and bookings in `bookings` under `RSV-0001`, `RSV-0002`, …. Nothing reads these records back yet — there is no lookup/tracking endpoint.

#### Conversation behavior

- **Order flow:** items → order type (`delivery` / `pickup` / `dine-in`) → address (delivery only) → payment (`cash` / `card` / `online`) → confirm (`yes` / `no`). Confirmation shows the item lines, fulfilment/payment summary and listed items total.
- **Booking flow:** people → date → time → confirm. All-in-one booking messages like `Book a table for 4 tomorrow at 8 pm` fill all slots and go straight to confirmation.
- **Cancel:** `cancel`, `reset`, `start over` or `stop` (optionally followed by `my order` / `the booking` / `the reservation`) clears the state.
- **Greetings/thanks:** `hi`/`hello`/`hey` → greeting; `bye`/`thanks`/`thank you` → `You are welcome!`
- **Ambiguous items:** e.g. `a burger` → numbered options; the next reply with a number/name resolves it.
- **Missing items in the menu:** items not in the menu dictionary are not silently ordered.
- **FAQ routing (Task 5 rules):**
  - A message is treated as a question when it ends with `?` or starts with `what/whats/when/where/which/who/why/how/do/does/is/are/can/could/may/will/any` (case-insensitive).
  - With no open flow, messages whose intent is `ask_faq` or `ask_menu` are also sent to the FAQ even without a question mark (e.g. `opening hours`, `vegetarian options`, `menu`).
  - Messages matching a food/table request (`can I get…`, `can I have…`, `may I…`, `I want…`, `I'd like…`, `gimme…`, `book … table`, `table for …`) are **not** answered by the FAQ, so requests like `can I get a burger?` start the order flow.
  - If an order/booking is in progress, a FAQ question is answered and the pending question is appended on the next line, e.g. `We open daily at 12 PM.\nDelivery, pickup or dine-in?`. State is preserved.
  - If no FAQ answer is confident enough, the normal bot logic runs (and an unanswered question never starts an order flow).
- **FAQ matching zones** (BGE-small defaults): score `< 0.82` → fallback; `0.82 ≤ score < 0.87` → prefixed `Did you mean: <question>\n<answer>`; two answers within `0.03` above `0.87` → both listed; otherwise direct answer.
- **FAQ knowledge base:** 50 FAQ answers (10 categories), 703 alternative wordings (including `NONE` out-of-scope examples), and 32 price questions generated from the menu (`How much is the <product>?` → `<product> costs <price> EGP.`). Products not on the menu (`sushi`, `pasta`, `salad`, …) get a “Sorry, X is not on our menu.” reply.
- Sample FAQ exchanges:
  - `when do you open?` → `We open daily at 12 PM.`
  - `how much is delivery?` → `Delivery costs 25 EGP.`
  - `do you accept cash?` → `Yes, cash is accepted.`
  - `how much is the Cheese Beef Burger?` → `Cheese Beef Burger costs 180 EGP.`
  - `do you have sushi?` → `Sorry, sushi is not on our menu. We serve burgers, pizza, sandwiches and wraps, sides, desserts and beverages. Other dishes, such as salads or pasta, are not on the menu.`
  - `asdf qwerty` → `Sorry, I did not understand. I can take a food order or book a table.`
  - Unanswered mid-flow question: `Sorry, I did not get that. For how many people?` (flow kept)
- There is no separate FAQ endpoint.

## Enumerations & limits

| Name | Values |
|---|---|
| Overall sentiment | `positive`, `negative` |
| Aspect sentiment | `positive`, `negative`, `neutral`, `conflict` |
| Aspect categories (fixed order) | `food`, `service`, `price`, `ambience`, `anecdotes/miscellaneous` |
| Complaint categories (fixed order) | `cancellation`, `cold_food`, `courier_problem`, `late_delivery`, `missing_item`, `payment_issue`, `refund_request`, `wrong_order` |
| Chat intents (classifier) | `ask_faq`, `ask_menu`, `payment_inquiry`, `track_order`, `modify_order`, `modify_reservation`, `submit_complaint`, `cancel_reservation`, `make_reservation`, `give_feedback`, `place_order`, `cancel_order` |
| Chat entity labels | `QUANTITY`, `FOOD`, `ORDER_TYPE`, `DATE`, `TIME`, `PAYMENT_METHOD`, `MODIFIER`, `ADDRESS`, `SIZE`, `NUMBER_OF_PEOPLE` |

| Input | Limit |
|---|---|
| Review text | 1–5,000 characters after stripping; ≤ 512 BERT tokens |
| Complaint text | 1–5,000 characters after stripping |
| Chat message | 1–1,000 characters after stripping |

Invalid input returns `422`.

## Storage

SQLite database created automatically on backend import (path via `URBAN_BITES_DB`, default `backend/urban_bites.db`). Plain `sqlite3`; no ORM or migrations. Delete the file to reset all data.

| Table | Columns |
|---|---|
| `orders` | `id`, `reference` (`ORD-0001`, unique), `text` (order summary shown to the customer), `created_at` |
| `bookings` | `id`, `reference` (`RSV-0001`, unique), `text`, `created_at` |
| `reviews` | `id`, `text`, `sentiment`, `label`, `confidence`, `probabilities` (JSON), `normalized_text`, `terms` (JSON), `categories` (JSON), `created_at` |
| `complaints` | `id`, `text`, `category`, `created_at` |

## Client examples

Python (`httpx`):

```python
import httpx

BASE = "http://127.0.0.1:8000"

print(httpx.get(f"{BASE}/health").json())

# Chat: keep and resend `state`
state = None
for message in ["I want 2 cheese burgers and a coke", "when do you open?", "pickup", "card", "yes"]:
    body = httpx.post(f"{BASE}/chatbot/message", json={"message": message, "state": state}, timeout=120).json()
    state = body["state"]
    print(body["reply"], "| reference:", body["reference"])

# Review (first call may take 30-70s to load BERT)
review = httpx.post(f"{BASE}/reviews", json={"text": "Great taste, but way overpriced."}, timeout=180).json()
print(review["sentiment"]["sentiment"], review["aspects"]["categories"])

# Complaint (first call loads BGE-small)
complaint = httpx.post(f"{BASE}/complaints", json={"text": "I was charged twice for one order."}, timeout=180).json()
print(complaint["category"])

print(httpx.get(f"{BASE}/reviews").json())
print(httpx.get(f"{BASE}/reviews/aggregate").json())
print(httpx.get(f"{BASE}/complaints/aggregate").json())
```

cURL (bash / WSL):

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/chatbot/message \
  -H "Content-Type: application/json" \
  -d '{"message": "how much is the Cola?"}'
curl -X POST http://127.0.0.1:8000/complaints \
  -H "Content-Type: application/json" \
  -d '{"text": "My drink was missing from the bag."}'
curl http://127.0.0.1:8000/complaints/aggregate
```
