"""Phase 2 checks: the trained v1 model loads, predicts, and its saved metrics are real.

These tests need models/sentiment-v1/. They are skipped if it is not trained yet:
  .venv/bin/python scripts/train.py --version sentiment-v1 --status live
"""

import json

import pandas as pd
import pytest

from app import model_registry
from app.config import DATA_DIR, MODELS_DIR
from app.sentiment_model import LABELS, compute_metrics, load_model, predict

V1_DIR = MODELS_DIR / "sentiment-v1"
needs_v1 = pytest.mark.skipif(not (V1_DIR / "model.safetensors").exists(), reason="sentiment-v1 not trained")


@pytest.fixture(scope="module")
def v1():
    return load_model("sentiment-v1")


@needs_v1
def test_v1_predicts_valid_labels(v1):
    tokenizer, model = v1
    results = predict(tokenizer, model, ["The parcel came on time.", "Is shipping free?"])
    assert len(results) == 2
    for result in results:
        assert result["label"] in LABELS
        assert 0.0 <= result["confidence"] <= 1.0


@needs_v1
def test_saved_metrics_match_a_fresh_evaluation(v1):
    """Predict the golden set again and check we get the same numbers as metrics.json."""
    tokenizer, model = v1
    golden = pd.read_csv(DATA_DIR / "golden_set.csv")
    predicted = [p["label"] for p in predict(tokenizer, model, list(golden["text"]))]
    saved = json.loads((V1_DIR / "metrics.json").read_text())
    assert compute_metrics(list(golden["true_sentiment"]), predicted) == saved["metrics"]


@needs_v1
def test_exactly_one_live_model_and_it_exists():
    """v1 was live in Phase 2. The Phase 5 gate may promote a newer version."""
    statuses = [entry["status"] for entry in model_registry.load_registry()["models"].values()]
    assert statuses.count("live") == 1
    assert (MODELS_DIR / model_registry.live_version() / "model.safetensors").exists()


def test_compute_metrics_on_a_small_example():
    """Worked by hand: 4 messages, 1 sarcastic message wrongly predicted as positive.

    sarcastic_negative: 1 true, 0 predicted correctly        -> F1 0.0
    positive: 1 true + 1 wrong prediction -> precision 0.5, recall 1.0 -> F1 0.6667
    negative and neutral: correct                            -> F1 1.0 each
    macro F1 = (0.6667 + 1 + 1 + 0) / 4 = 0.6667
    """
    true = ["positive", "negative", "neutral", "sarcastic_negative"]
    pred = ["positive", "negative", "neutral", "positive"]
    metrics = compute_metrics(true, pred)
    assert metrics["sarcastic_f1"] == 0.0
    assert metrics["f1_per_label"]["positive"] == 0.6667
    assert metrics["golden_f1"] == 0.6667
    assert metrics["accuracy"] == 0.75


def test_registry_allows_only_one_live(tmp_path, monkeypatch):
    monkeypatch.setattr(model_registry, "REGISTRY_PATH", tmp_path / "registry.json")
    model_registry.register_model("a", {}, status="live")
    model_registry.register_model("b", {}, status="challenger")
    with pytest.raises(ValueError):
        model_registry.register_model("b", {}, status="live")
    assert model_registry.live_version() == "a"
