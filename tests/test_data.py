"""Phase 1 checks on the synthetic data files in data/.

Run scripts/build_data.py first if the files are missing.
"""

import csv
import re

import pytest
from collections import Counter

from app.config import DATA_DIR

LABELS = {"positive", "negative", "neutral", "sarcastic_negative"}
TOPICS = {"delivery", "pricing", "refund", "account", "product_quality"}


def read_csv(name):
    with open(DATA_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_split_sizes():
    messages = read_csv("messages.csv")
    assert len(messages) == 1000
    assert Counter(row["split"] for row in messages) == {"train": 800, "golden": 100, "test": 100}


def test_label_counts_per_split():
    """Train and test use a realistic mix. Golden has extra sarcastic messages."""
    counts = Counter((row["split"], row["true_sentiment"]) for row in read_csv("messages.csv"))
    expected = {
        "train": {"positive": 200, "negative": 240, "neutral": 240, "sarcastic_negative": 120},
        "golden": {"positive": 21, "negative": 22, "neutral": 22, "sarcastic_negative": 35},
        "test": {"positive": 25, "negative": 30, "neutral": 30, "sarcastic_negative": 15},
    }
    for split, labels in expected.items():
        for label, count in labels.items():
            assert counts[(split, label)] == count, (split, label)


def test_golden_has_35_sarcastic_negatives():
    golden = read_csv("golden_set.csv")
    assert len(golden) == 100
    assert sum(row["true_sentiment"] == "sarcastic_negative" for row in golden) == 35


def test_golden_file_matches_golden_rows_in_messages():
    golden_in_messages = [row for row in read_csv("messages.csv") if row["split"] == "golden"]
    assert read_csv("golden_set.csv") == golden_in_messages


def test_values_are_valid():
    messages = read_csv("messages.csv")
    for row in messages:
        assert row["text"].strip(), f"Empty text in {row['message_id']}"
        assert row["true_sentiment"] in LABELS
        assert row["topic"] in TOPICS
        # is_sarcastic must be True exactly for sarcastic negatives.
        assert row["is_sarcastic"] == str(row["true_sentiment"] == "sarcastic_negative")


def test_ids_and_texts_are_unique():
    """Unique texts mean no message leaks from train into golden or test."""
    messages = read_csv("messages.csv")
    assert len({row["message_id"] for row in messages}) == 1000
    assert len({row["text"].strip().lower() for row in messages}) == 1000


def test_no_personal_data_patterns():
    """Simple guard: no emails, no web links, no long digit runs like phone numbers."""
    pattern = re.compile(r"@|https?://|www\.|\d{6,}")
    rows = read_csv("messages.csv") + read_csv("knowledge_base.csv")
    for row in rows:
        assert not pattern.search(row["text"]), row["text"]


def test_knowledge_base():
    docs = read_csv("knowledge_base.csv")
    assert len(docs) == 20
    assert len({doc["doc_id"] for doc in docs}) == 20
    assert Counter(doc["topic"] for doc in docs) == {topic: 4 for topic in TOPICS}
    assert all(doc["text"].strip() and doc["title"].strip() for doc in docs)


def test_prediction_log_header():
    """The log starts with only a header (Phase 1). From Phase 4 on, runs add rows below it."""
    with open(DATA_DIR / "prediction_log.csv", encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert lines[:1] == [
        "timestamp,message_id,model_version,predicted_sentiment,true_sentiment,"
        "confidence,is_sarcastic,retrieved_doc_id,trace_id,latency_ms,human_review"
    ]


def test_training_guard_blocks_golden_and_test_data():
    import pandas as pd
    from scripts.train import check_no_holdout_leak

    messages = pd.read_csv(DATA_DIR / "messages.csv")
    train_rows = messages[messages["split"] == "train"]
    check_no_holdout_leak(train_rows, messages)  # the real training data is clean

    golden_row = messages[messages["split"] == "golden"].head(1)
    with pytest.raises(ValueError):
        check_no_holdout_leak(pd.concat([train_rows, golden_row]), messages)

    copied_text = golden_row.assign(message_id="NEW-1", split="train")  # same text, new id
    with pytest.raises(ValueError):
        check_no_holdout_leak(pd.concat([train_rows, copied_text]), messages)
