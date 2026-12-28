"""Tests for the chatbot feature and the /chatbot/message endpoint."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

import chatbot
import db
from main import app

client = TestClient(app)


def post(message, state=None):
    return client.post("/chatbot/message", json={"message": message, "state": state})


def converse(messages):
    state, replies, references = None, [], []
    for message in messages:
        response = post(message, state)
        assert response.status_code == 200, response.text
        body = response.json()
        replies.append(body["reply"])
        references.append(body["reference"])
        state = body["state"]
    return replies, state, references


def rows(table):
    conn = sqlite3.connect(db.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY id")]
    finally:
        conn.close()


def test_chatbot_order_flow():
    replies, state, references = converse(
        [
            "hi",
            "I want 2 cheese burgers and a coke",
            "delivery",
            "12 Nile Street, Dokki",
            "cash",
            "yes",
        ]
    )
    assert replies[0].startswith("Hello!")
    assert replies[1] == "Delivery, pickup or dine-in?"
    assert replies[2] == "What is the delivery address?"
    assert replies[3] == "How will you pay: cash, card or online?"
    assert "2 x Cheese Beef Burger" in replies[4]
    assert "1 x Cola" in replies[4]
    assert "delivery to 12 Nile Street, Dokki, pay by cash" in replies[4]
    assert "395 EGP" in replies[4]
    assert "Is this correct?" in replies[4]
    assert references[:5] == [None, None, None, None, None]
    assert replies[5] == "Order recorded. Reference: ORD-0001."
    assert references[5] == "ORD-0001"
    # State resets after confirmation.
    assert state == {
        "flow": None,
        "slots": {},
        "items": [],
        "unclear": [],
        "waiting": None,
        "notes": [],
    }
    # The summary shown to the customer is what gets saved, as plain text.
    saved = rows("orders")
    assert len(saved) == 1
    assert saved[0]["reference"] == "ORD-0001"
    assert saved[0]["text"] == replies[4].removesuffix("\nIs this correct? (yes / no)")
    assert "2 x Cheese Beef Burger" in saved[0]["text"]
    assert "delivery to 12 Nile Street, Dokki, pay by cash" in saved[0]["text"]
    assert "395 EGP" in saved[0]["text"]
    assert saved[0]["created_at"]
    assert rows("bookings") == []


def test_chatbot_booking_flow():
    replies, state, references = converse(
        ["I want to book a table", "4", "tomorrow", "8 pm", "yes"]
    )
    assert replies[0] == "For how many people?"
    assert replies[1] == "Which day?"
    assert replies[2] == "What time?"
    assert "Table for 4, tomorrow at 8 pm" in replies[3]
    assert "Is this correct?" in replies[3]
    assert replies[4] == "Booking request recorded. Reference: RSV-0001."
    assert references[4] == "RSV-0001"
    assert state["flow"] is None
    saved = rows("bookings")
    assert len(saved) == 1
    assert saved[0]["reference"] == "RSV-0001"
    assert saved[0]["text"] == "Table for 4, tomorrow at 8 pm (availability not checked)."
    assert saved[0]["created_at"]
    assert rows("orders") == []


def test_chatbot_one_shot_booking():
    replies, state, references = converse(["book a table for 6 people on Friday at 9:00 pm"])
    assert "Table for 6, Friday at 9:00 pm" in replies[0]
    assert "Is this correct?" in replies[0]
    assert state["flow"] == "booking"
    assert state["waiting"] == "confirm"
    assert state["slots"]["people"] == 6
    assert references == [None]
    assert rows("bookings") == []


def test_chatbot_one_shot_delivery_order():
    replies, state, references = converse(
        ["send 3 beef shawarma to 9 Nile Street, Dokki, I pay cash"]
    )
    assert "3 x Beef Shawarma Wrap" in replies[0]
    assert "delivery to 9 Nile Street" in replies[0]
    assert "pay by cash" in replies[0]
    assert state["waiting"] == "confirm"
    assert references == [None]
    assert rows("orders") == []


def test_chatbot_ambiguous_item_choice():
    replies, _, _ = converse(["can I get a burger", "2", "pickup", "card"])
    assert "Which one do you mean by 'burger'?" in replies[0]
    assert "Cheese Beef Burger" in replies[0]
    assert replies[1] == "Delivery, pickup or dine-in?"
    assert replies[2] == "How will you pay: cash, card or online?"
    assert "1 x Cheese Beef Burger" in replies[3]
    assert "pickup, pay by card" in replies[3]


def test_chatbot_unknown_message():
    replies, _, references = converse(["asdf qwerty"])
    assert "did not understand" in replies[0]
    assert references == [None]
    assert rows("orders") == []


def test_chatbot_declined_confirmation_is_not_saved():
    replies, state, references = converse(
        [
            "I want 2 cheese burgers and a coke",
            "delivery",
            "12 Nile Street, Dokki",
            "cash",
            "no",
        ]
    )
    assert replies[4] == "Okay, I discarded it. Tell me again what you need."
    assert state["flow"] is None
    assert state["items"] == []
    assert references[4] is None
    assert rows("orders") == []


def test_chatbot_answers_faq_questions():
    for question, expected in [
        ("when do you open?", "We open daily at 12 PM."),
        ("how much is delivery?", "Delivery costs 25 EGP."),
        ("do you accept cash?", "Yes, cash is accepted."),
        ("do you have sushi?", "Sorry, sushi is not on our menu."),
        ("what is the status of my order", "Call +20 100 000 0000 to ask about the status of your order."),
    ]:
        body = post(question).json()
        assert expected in body["reply"], (question, body["reply"])
        assert body["reference"] is None
        assert body["state"]["flow"] is None


def test_chatbot_answers_faq_by_intent_without_question_mark():
    # No "?" and no question word: routed to the FAQ by the ask_faq / ask_menu intent.
    for message, expected in [
        ("opening hours", "We open daily at 12 PM."),
        ("vegetarian options", "Yes, we offer Margherita Pizza, Mushroom Pizza, and several sides."),
        ("menu", "We serve burgers, pizza, sandwiches and wraps"),
    ]:
        body = post(message).json()
        assert expected in body["reply"], (message, body["reply"])
        assert body["reference"] is None
        assert body["state"]["flow"] is None


def test_chatbot_menu_price_questions():
    for question, expected in [
        ("how much is the Cheese Beef Burger?", "Cheese Beef Burger costs 180 EGP."),
        ("How much is the Cola?", "Cola costs 35 EGP."),
        ("how much is the Double Beef Burger?", "Double Beef Burger costs 225 EGP."),
    ]:
        body = post(question).json()
        assert body["reply"] == expected, (question, body["reply"])
        assert body["reference"] is None


def test_chatbot_faq_mid_booking_resumes_flow():
    first = post("I want to book a table").json()
    assert first["reply"] == "For how many people?"
    asked = post("what pizzas do you have?", first["state"]).json()
    assert asked["reply"] == (
        "Margherita, Chicken, Pepperoni, Mushroom and BBQ Chicken pizza.\n"
        "For how many people?"
    )
    assert asked["state"]["flow"] == "booking"
    assert asked["state"]["waiting"] == "people"
    assert asked["reference"] is None

    state = asked["state"]
    for message, reply in [("4", "Which day?"), ("tomorrow", "What time?")]:
        body = post(message, state).json()
        assert body["reply"] == reply
        state = body["state"]
    confirm = post("8 pm", state).json()
    assert "Table for 4, tomorrow at 8 pm" in confirm["reply"]
    done = post("yes", confirm["state"]).json()
    assert done["reply"] == "Booking request recorded. Reference: RSV-0001."
    assert done["reference"] == "RSV-0001"


def test_chatbot_faq_and_price_mid_order_resumes_flow():
    first = post("I want 2 cheese burgers and a coke").json()
    assert first["reply"] == "Delivery, pickup or dine-in?"

    hours = post("when do you open?", first["state"]).json()
    assert hours["reply"] == "We open daily at 12 PM.\nDelivery, pickup or dine-in?"
    assert hours["state"]["flow"] == "order"
    assert hours["state"]["waiting"] == "order_type"
    assert hours["state"]["items"] == first["state"]["items"]
    assert hours["reference"] is None

    price = post("how much is the Cola?", hours["state"]).json()
    assert price["reply"] == "Cola costs 35 EGP.\nDelivery, pickup or dine-in?"
    assert price["state"]["waiting"] == "order_type"

    body = post("pickup", price["state"]).json()
    assert body["reply"] == "How will you pay: cash, card or online?"
    body = post("card", body["state"]).json()
    assert "2 x Cheese Beef Burger" in body["reply"]
    assert "1 x Cola" in body["reply"]
    assert "pickup, pay by card" in body["reply"]


def test_chatbot_unanswered_question_mid_flow_keeps_flow():
    first = post("I want to book a table").json()
    body = post("who won the football match?", first["state"]).json()
    assert body["reply"] == "Sorry, I did not get that. For how many people?"
    assert body["state"]["flow"] == "booking"
    assert body["state"]["waiting"] == "people"


def test_chatbot_unanswered_item_question_does_not_start_order_flow(monkeypatch):
    monkeypatch.setattr(chatbot, "faq_answer", lambda text: None)
    body = post("do you have the burger with bacon?").json()
    assert body["reply"] == "Sorry, I did not understand. I can take a food order or book a table."
    assert body["state"]["flow"] is None
    assert body["state"]["unclear"] == []


def test_chatbot_food_request_question_still_starts_order_flow():
    # "can I get ..." is a request, so it is not answered by the FAQ.
    body = post("can I get a burger?").json()
    assert "Which one do you mean by 'burger'?" in body["reply"]
    assert body["state"]["flow"] == "order"
    assert body["reference"] is None


def test_chatbot_cancel_resets_conversation():
    replies, state, references = converse(["I want 2 cheese burgers and a coke", "cancel"])
    assert replies[0] == "Delivery, pickup or dine-in?"
    assert replies[1].startswith("Cancelled")
    assert state["flow"] is None
    assert state["items"] == []
    assert references[1] is None
    assert rows("orders") == []
    # A new conversation starts cleanly afterwards.
    assert post("hi", state).json()["reply"].startswith("Hello!")


def test_chatbot_conversations_are_independent():
    a = post("book a table for 4").json()
    b = post("I want 2 cheese burgers and a coke").json()
    assert a["reply"] == "Which day?"
    assert a["state"]["flow"] == "booking"
    assert b["reply"] == "Delivery, pickup or dine-in?"
    assert b["state"]["flow"] == "order"

    a2 = post("tomorrow", a["state"]).json()
    b2 = post("pickup", b["state"]).json()
    assert a2["reply"] == "What time?"
    assert a2["state"]["flow"] == "booking"
    assert b2["reply"] == "How will you pay: cash, card or online?"
    assert b2["state"]["flow"] == "order"
    assert b2["state"]["slots"]["order_type"] == "pickup"


def test_chatbot_without_state_starts_fresh():
    first = post("I want 2 cheese burgers and a coke").json()
    assert first["state"]["flow"] == "order"
    fresh = post("hi").json()
    assert fresh["reply"].startswith("Hello!")
    assert fresh["state"]["flow"] is None


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": ""},
        {"message": "   \n\t "},
        {"message": "x" * 1001},
        {"message": 123},
        {"message": "hi", "state": {"flow": "bogus"}},
        {"message": "hi", "state": {"slots": {"people": [1, 2]}}},
    ],
)
def test_chatbot_rejects_invalid_input(payload):
    response = client.post("/chatbot/message", json=payload)
    assert response.status_code == 422
