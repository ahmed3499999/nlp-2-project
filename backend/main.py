"""Urban Bites API entry point. Each feature lives in its own module next to this file."""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from chatbot import ChatRequest, ChatResponse, chatbot_reply
from complaints import (
    ComplaintRequest,
    ComplaintResponse,
    ComplaintSummary,
    create_complaint,
    summarize_complaints,
)
from reviews import (
    ReviewAggregate,
    ReviewRequest,
    ReviewResponse,
    aggregate_reviews,
    create_review,
    list_stored_reviews,
)

app = FastAPI(title="Urban Bites API", version="0.1.0")

# Wide-open CORS for local frontend development; tighten before deploying.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/reviews", response_model=ReviewResponse)
def reviews_create(payload: ReviewRequest):
    """Analyze a review (overall sentiment + aspect-based) and store the result."""
    try:
        return create_review(payload.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/reviews", response_model=list[ReviewResponse])
def reviews_list():
    """List stored reviews with their stored sentiment and aspect analyses."""
    return list_stored_reviews()


@app.get("/reviews/aggregate", response_model=ReviewAggregate)
def reviews_aggregate():
    """Aggregate sentiment and aspect analysis results over all stored reviews."""
    return aggregate_reviews()


@app.post("/complaints", response_model=ComplaintResponse)
def complaints_create(payload: ComplaintRequest):
    """Classify a complaint with the trained model and store it."""
    try:
        return create_complaint(payload.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/complaints/aggregate", response_model=ComplaintSummary)
def complaints_aggregate():
    """Count stored complaints per category."""
    return summarize_complaints()


@app.post("/chatbot/message", response_model=ChatResponse)
def chatbot_message(payload: ChatRequest):
    """Send a message to the ordering / table-booking chatbot.

    The response includes the updated `state`; pass it back with the next
    message to continue the conversation, or omit it to start fresh.
    """
    return chatbot_reply(payload.message, payload.state)
