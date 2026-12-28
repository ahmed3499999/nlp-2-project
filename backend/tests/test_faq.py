"""Tests for the FAQ routing patterns and menu price questions (Task 5 logic)."""

import pandas as pd

import faq


def test_is_question_matches_task5_question_patterns():
    for text in [
        "when do you open?",
        "  what time do you close  ?",
        "which pizzas are vegetarian",
        "why is delivery late",
        "do you deliver",
    ]:
        assert faq.is_question(text), text
    for text in ["delivery cost", "I want 2 cheese burgers", "menu", "hi"]:
        assert not faq.is_question(text), text


def test_request_and_booking_patterns():
    assert faq.REQUEST.search("can I get a burger")
    assert faq.REQUEST.search("I'd like 2 cheese burgers")
    assert faq.REQUEST.search("gimme a cola")
    assert not faq.REQUEST.search("what pizzas do you have?")
    assert faq.BOOKING.search("book a table for 4")
    assert faq.BOOKING.search("table for two tomorrow")
    assert not faq.BOOKING.search("do you have sushi?")


def test_menu_prices_builds_questions_from_the_menu():
    menu = pd.read_csv(faq.MENU_PATH, encoding="utf-8-sig", keep_default_na=False)
    prices = faq.menu_prices(menu)
    assert list(prices.columns) == ["faq_id", "question", "answer"]
    assert len(prices) == len(menu)
    burger = prices[prices.faq_id == "MENU-P002"].iloc[0]
    assert burger["question"] == "How much is the Cheese Beef Burger?"
    assert burger["answer"] == "Cheese Beef Burger costs 180 EGP."


def test_price_questions_are_in_the_retriever():
    assert faq.faq_answer("How much is the Cola?") == "Cola costs 35 EGP."
    assert "How much is the Cola?" in set(faq._retriever.kb["question"])
