"""Sentiment agent: runs a BERT model on one message.

It returns the sentiment, the confidence, is_sarcastic and the model version.
By default it uses the live version from the registry. Evals can ask for a
specific version (for example the challenger, sentiment-v2).
Each model loads once, on first use, and then stays in memory.

In LangSmith this shows as the "sentiment_agent" step of the graph trace.
The model call itself has no separate span.
"""

from functools import lru_cache

from app.model_registry import live_version
from app.sentiment_model import load_model, predict


@lru_cache(maxsize=2)  # room for live + challenger during evals
def _load(version):
    return load_model(version)


def analyze_sentiment(text, version=None):
    version = version or live_version()
    if version is None:
        raise RuntimeError("No live model in models/registry.json. Train one with scripts/train.py.")
    tokenizer, model = _load(version)
    result = predict(tokenizer, model, [text])[0]
    return {
        "sentiment": result["label"],
        "confidence": result["confidence"],
        "is_sarcastic": result["label"] == "sarcastic_negative",
        "model_version": version,
    }
