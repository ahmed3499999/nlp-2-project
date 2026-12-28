# Urban Bites Frontend

English, responsive customer and restaurant-management pages for the Urban Bites FastAPI backend. No fabricated menu, order, customer, or review records are included — everything shown comes from the live backend.

> Project-wide documentation: [root README](../../README.md) (overview + quick start), [docs/API.md](../../docs/API.md) (full API reference), [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md) (architecture and NLP pipelines).

## Run

1. Start the backend from `backend/` on port 8000 (see `backend/README.md`):
   ```bash
   uvicorn main:app --reload
   ```
   The backend already allows cross-origin requests from local pages.
2. Open `index.html` for the customer experience or `manage.html` for restaurant management directly in a browser (or serve this folder with any static server, e.g. `python -m http.server`).

Both pages use `http://127.0.0.1:8000` as the local FastAPI base URL; change `API_BASE_URL` in `app.js` and `manage.js` if the backend runs elsewhere. The first review may take 30–70 seconds while the BERT aspect model loads, and the first complaint loads the BGE-small encoder, so requests time out after 120 seconds.

## Customer page (`index.html`)

- **Chatbot** — `POST /chatbot/message` with `{ "message": "...", "state": null }`. The client keeps and resends the returned `state`, so orders and table bookings complete over several messages, and shows the reference (`ORD-0001`, `RSV-0001`, …) returned on confirmation. Questions about the menu, prices, delivery and opening hours are answered by the FAQ at any point, even in the middle of an order or booking. Quick replies give one-click examples (start an order, show the menu, ask a price, book a table).
- **Review form** — `POST /reviews` with `{ "text": "..." }` and shows the returned overall sentiment and aspect categories. The backend does not accept or store the star rating; the page collects a star choice for the intended workflow and says so after submission.
- **Complaint form** — `POST /complaints` with `{ "text": "..." }` and shows the stored complaint id and its predicted category (one of the eight categories: cancellation, cold food, courier problem, late delivery, missing item, payment issue, refund request, wrong order).

## Management page (`manage.html`)

- **Orders** — empty placeholder. The chatbot saves confirmed orders (`ORD-…`) and bookings (`RSV-…`) to SQLite, but the backend has no order-list, order-status, search, or kitchen-dispatch endpoint, so the page does not call fictional routes.
- **Complaints** — `GET /complaints/aggregate` supplies the total number of complaints and the count per category for all eight categories in fixed order; shown as a stat card and per-category bars.
- **Reviews** — `GET /reviews` lists every stored review with its sentiment confidence, aspect categories and detected terms (filterable by overall sentiment). `GET /reviews/aggregate` supplies the review total, positive/negative counts, average confidence, aspect breakdown and frequently mentioned terms.
- **Not provided by the backend** — listing individual complaint texts, order listing/status/dispatch, and customer star ratings. The UI notes these gaps instead of fabricating data.

## Files

- `index.html`, `styles.css`, `app.js`: English customer page and API client.
- `manage.html`, `manage.css`, `manage.js`: English management page with review analysis, aggregate summary and complaint category counts.

Keep large model weights and training datasets in the backend repository; they are not needed in this frontend folder.
