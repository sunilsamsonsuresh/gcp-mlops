"""Phase 4 checks for retrieval, citation checking and cost arithmetic. No Gemini calls."""

import csv

import pytest

from app import llm_usage
from app.config import DATA_DIR
from app.drafting_agent import cites_only
from app.prediction_log import COLUMNS as LOG_COLUMNS
from app.retriever import guess_topic, retrieve


def test_retrieve_examples():
    assert retrieve("My parcel is late and tracking has not moved")["doc_id"] == "KB-002"
    assert retrieve("I cannot log in, the password reset email never arrives")["doc_id"] == "KB-013"
    assert retrieve("How long do refunds take?")["topic"] == "refund"


def test_no_keyword_falls_back_to_product_quality():
    assert guess_topic("Keyboard feels great to type on") == "product_quality"


def test_retrieval_topic_accuracy_on_test_split():
    """The retrieved doc should have the message's true topic for most test messages.
    Measured value when written: 0.85. The bar is 0.80, so a clear drop fails."""
    with open(DATA_DIR / "messages.csv", newline="", encoding="utf-8") as f:
        test = [row for row in csv.DictReader(f) if row["split"] == "test"]
    correct = sum(retrieve(row["text"])["topic"] == row["topic"] for row in test)
    assert correct / len(test) >= 0.80


def test_cites_only():
    assert cites_only("We are sorry. A refund takes 5 days. [KB-009]", "KB-009")
    assert not cites_only("We are sorry. A refund takes 5 days.", "KB-009")               # no citation
    assert not cites_only("See [KB-009] and [KB-010].", "KB-009")                        # extra doc
    assert not cites_only("See [KB-010].", "KB-009")                                     # wrong doc


def test_cost_arithmetic():
    # 400 input * 0.30 / 1M + 100 output * 2.50 / 1M = 0.00012 + 0.00025
    assert llm_usage.cost_usd("gemini-2.5-flash", 400, 100, 0) == pytest.approx(0.00037)
    # thinking tokens are billed at the output price
    assert llm_usage.cost_usd("gemini-2.5-flash", 0, 0, 1000) == pytest.approx(0.0025)
    with pytest.raises(ValueError):
        llm_usage.cost_usd("unknown-model", 1, 1, 0)


def test_budget_guard(tmp_path, monkeypatch):
    usage_file = tmp_path / "llm_usage.csv"
    usage_file.write_text("timestamp,purpose,model,input_tokens,output_tokens,thinking_tokens,cost_usd\n"
                          "t,draft,gemini-2.5-flash,0,0,0,5.0\n")
    monkeypatch.setattr(llm_usage, "USAGE_FILE", usage_file)
    with pytest.raises(RuntimeError):
        llm_usage.check_budget()


def test_prediction_log_header_matches_columns():
    with open(DATA_DIR / "prediction_log.csv", encoding="utf-8") as f:
        assert f.readline().strip() == ",".join(LOG_COLUMNS)
