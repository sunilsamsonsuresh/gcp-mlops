"""Phase 3 and 4 checks that do not call Gemini.

The full graph with real Gemini calls is checked by scripts/run_rag_drafting.py.
"""

import pytest

from app import orchestrator
from app.config import MODELS_DIR
from app.model_registry import live_version
from app.sentiment_agent import analyze_sentiment
from app.sentiment_model import LABELS

needs_model = pytest.mark.skipif(
    not (MODELS_DIR / "sentiment-v1" / "model.safetensors").exists(), reason="sentiment-v1 not trained"
)


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch):
    """Tests never send traces to LangSmith."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")


def test_classify_intent():
    assert orchestrator.classify_intent({"text": "Where is my parcel?"})["intent"] == "analyze"
    assert orchestrator.classify_intent({"text": "   "})["intent"] == "reject"
    assert orchestrator.classify_intent({"text": "x" * 3000})["intent"] == "reject"


@needs_model
def test_sentiment_agent_output():
    result = analyze_sentiment("The parcel arrived early, thank you!")
    assert result["sentiment"] in LABELS
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["is_sarcastic"] == (result["sentiment"] == "sarcastic_negative")
    assert result["model_version"] == live_version()


@needs_model
def test_empty_message_is_rejected_but_has_model_version():
    result = orchestrator.handle_message("", message_id="T-2")
    assert result["intent"] == "reject"
    assert "sentiment" not in result  # the model did not run
    assert "draft" not in result      # Gemini was not called
    assert result["model_version"] == live_version()
    assert result["trace_id"]


def review(is_sarcastic=False, confidence=0.95, cites_doc=True):
    return orchestrator.review_gate({"is_sarcastic": is_sarcastic, "confidence": confidence, "cites_doc": cites_doc})


def test_review_gate():
    assert review() == {"human_review": False, "review_reasons": []}
    assert review(is_sarcastic=True)["review_reasons"] == ["sarcastic_negative"]
    assert review(confidence=0.79)["human_review"] is True
    assert review(confidence=0.80)["human_review"] is False  # the threshold itself passes
    assert review(cites_doc=False)["human_review"] is True
    assert len(review(is_sarcastic=True, confidence=0.5, cites_doc=False)["review_reasons"]) == 3
