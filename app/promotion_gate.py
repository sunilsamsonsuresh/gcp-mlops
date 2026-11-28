"""Promotion gate: decide if a challenger model may replace the live model.

Rules (all must pass):
  golden F1            challenger > live
  golden sarcastic F1  challenger > live
  test F1              challenger >= live   (test set: neither model trained on it)
  test sarcastic F1    challenger >= live

Why the test rules: the challenger may have trained on golden mistakes, so its
golden score is optimistic. The test set shows if it is really better.
"""

import pandas as pd

from app.config import DATA_DIR
from app.model_registry import load_registry, save_registry
from app.sentiment_model import compute_metrics, load_model, predict

RULES = [
    # (name, split, metric, rule)
    ("golden F1 improves", "golden", "golden_f1", "greater"),
    ("golden sarcastic F1 improves", "golden", "sarcastic_f1", "greater"),
    ("test F1 not worse", "test", "golden_f1", "greater_or_equal"),
    ("test sarcastic F1 not worse", "test", "sarcastic_f1", "greater_or_equal"),
]


def evaluate(version, split):
    """F1 metrics of one model version on one split of data/messages.csv."""
    rows = pd.read_csv(DATA_DIR / "messages.csv").query("split == @split")
    tokenizer, model = load_model(version)
    predicted = [p["label"] for p in predict(tokenizer, model, list(rows.text))]
    return compute_metrics(list(rows.true_sentiment), predicted)


def decide(live_metrics, challenger_metrics):
    """Apply RULES. Each argument is {"golden": metrics, "test": metrics}.
    Returns (promote: bool, checks: list of dicts)."""
    checks = []
    for name, split, metric, rule in RULES:
        live, challenger = live_metrics[split][metric], challenger_metrics[split][metric]
        passed = challenger > live if rule == "greater" else challenger >= live
        checks.append({"check": name, "live": live, "challenger": challenger, "passed": passed})
    return all(check["passed"] for check in checks), checks


def promote(new_live):
    """Make new_live the live version. The old live version becomes 'retired'."""
    registry = load_registry()
    for version, entry in registry["models"].items():
        if entry["status"] == "live":
            entry["status"] = "retired"
    registry["models"][new_live]["status"] = "live"
    save_registry(registry)
