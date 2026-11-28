"""Append predictions to data/prediction_log.csv (Phase 6 moves this to BigQuery)."""

import csv
from datetime import datetime, timezone

from app.config import DATA_DIR

LOG_FILE = DATA_DIR / "prediction_log.csv"
COLUMNS = [
    "timestamp", "message_id", "model_version", "predicted_sentiment", "true_sentiment",
    "confidence", "is_sarcastic", "retrieved_doc_id", "trace_id", "latency_ms", "human_review",
]


def log_prediction(result, latency_ms, true_sentiment=""):
    """Write one row from a handle_message() result. true_sentiment is known only for labelled data."""
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "message_id": result.get("message_id", ""),
        "model_version": result.get("model_version", ""),
        "predicted_sentiment": result.get("sentiment", ""),
        "true_sentiment": true_sentiment,
        "confidence": result.get("confidence", ""),
        "is_sarcastic": result.get("is_sarcastic", ""),
        "retrieved_doc_id": result.get("retrieved_doc_id", ""),
        "trace_id": result.get("trace_id", ""),
        "latency_ms": latency_ms,
        "human_review": result.get("human_review", ""),
    }
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=COLUMNS).writerow(row)
