"""Build the synthetic data files for the project (Phase 1).

Input (written by hand for this project, no real personal data):
  data/raw/<label>.csv   one file per label, columns: topic, text

Output files (in data/):
  messages.csv        1000 messages: 800 train, 100 golden, 100 test
  golden_set.csv      the 100 golden messages (copy of the golden rows)
  knowledge_base.csv  20 help docs for RAG, 4 per topic
  prediction_log.csv  header only, filled in by later phases

Run from the project root:
  .venv/bin/python scripts/build_data.py

The split uses a fixed random seed, so the same input always gives the same files.
"""

import csv
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"

SEED = 42
SOURCES = ["email", "chat", "review", "social"]
LABELS = ["positive", "negative", "neutral", "sarcastic_negative"]

# How many messages of each label go to golden and test. The rest go to train.
#   Train (800):  realistic mix, about 25% positive, 30% negative, 30% neutral, 15% sarcastic.
#   Golden (100): extra sarcastic messages on purpose (35), because sarcasm is the hard case.
#   Test (100):   same realistic mix as train. Not used until the final checks.
HOLDOUT_COUNTS = {
    "golden": {"positive": 21, "negative": 22, "neutral": 22, "sarcastic_negative": 35},
    "test": {"positive": 25, "negative": 30, "neutral": 30, "sarcastic_negative": 15},
}

# 20 synthetic help docs for RAG, 4 per topic. "The shop" is a made-up store.
D, P, R, A, Q = "delivery", "pricing", "refund", "account", "product_quality"
KNOWLEDGE_BASE = [
    (D, "Delivery times", "Standard delivery takes 3 to 5 working days. Express delivery takes 1 to 2 working days. Orders placed after 2pm ship the next working day."),
    (D, "Late or missing parcels", "If tracking has not updated for 5 working days, contact support. We open a search with the courier. If the parcel is not found within 10 working days, we send a replacement or a full refund."),
    (D, "Damaged parcels", "If a parcel arrives damaged, take a photo of the box and the item within 48 hours and send it to support. We replace the item or refund it at no cost."),
    (D, "Changing the delivery address", "You can change the delivery address in your order page until the order ships. After it ships, the courier cannot change the address."),
    (P, "Prices and tax", "All prices on the website and in the app include tax. The price you pay is the price shown at checkout."),
    (P, "Shipping fees", "Standard shipping is free on orders over 40. Below 40, standard shipping costs 4.99. Express shipping costs 9.99. All fees show before you pay."),
    (P, "Double charges", "If you see two charges for one order, one is usually a temporary hold that your bank removes in 3 to 5 days. If both charges stay after 5 days, contact support for a refund of the extra charge."),
    (P, "Discount codes and sales", "One discount code can be used per order. Sale prices apply at checkout. If a sale price was not applied, contact support within 14 days and we refund the difference."),
    (R, "Refund timelines", "We process refunds within 5 working days after we receive your return. Your bank may need 3 to 7 more days to show the money."),
    (R, "How to return an item", "Start a return from your order page within 30 days of delivery. Print the free return label and drop the parcel at any courier point. The original box is not required."),
    (R, "Refunds for faulty items", "Faulty items can be returned within 12 months for a full refund or a replacement. Send a short description or photo of the fault to support."),
    (R, "Refunds to closed cards", "If the original card is closed, the bank normally passes the refund to your new card. If that fails, support can send the refund as store credit or by bank transfer."),
    (A, "Password reset", "Use the Forgot password link on the login page. The reset email arrives within 10 minutes and the link is valid for 1 hour. Check your spam folder if it does not arrive."),
    (A, "Locked accounts", "After 5 failed login attempts the account locks for 30 minutes for your safety. Support can unlock it sooner after a short identity check."),
    (A, "Updating account details", "You can change your email, phone number, addresses and billing details in Account settings. Changes save immediately."),
    (A, "Login problems in the app", "If the app logs you out often, update the app to the latest version and clear its cache. If the problem continues, contact support with your app version."),
    (Q, "Product warranty", "All electrical products have a 2 year warranty. Clothing and home goods have a 1 year warranty against manufacturing faults."),
    (Q, "Colour and size differences", "Colours can look slightly different on screens. If the item is not as described, you can return it free within 30 days. Size guides are on each product page."),
    (Q, "Care instructions", "Follow the care label to keep items in good condition. Most clothing should be washed at 30 degrees. Washing hotter can cause shrinking or fading."),
    (Q, "Reporting a quality problem", "If a product breaks during normal use, report it in your order page with a photo. Quality reports are reviewed by our product team within 3 working days."),
]

MESSAGE_COLUMNS = ["message_id", "text", "true_sentiment", "source", "topic", "is_sarcastic", "split"]

PREDICTION_LOG_COLUMNS = [
    "timestamp", "message_id", "model_version", "predicted_sentiment", "true_sentiment",
    "confidence", "is_sarcastic", "retrieved_doc_id", "trace_id", "latency_ms", "human_review",
]


def read_raw(label):
    with open(RAW_DIR / f"{label}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def assign_splits():
    """Shuffle each label's messages with a fixed seed, then cut them into golden, test and train."""
    rng = random.Random(SEED)
    rows_by_split = {"train": [], "golden": [], "test": []}
    for label in LABELS:
        rows = read_raw(label)
        rng.shuffle(rows)
        n_golden = HOLDOUT_COUNTS["golden"][label]
        n_test = HOLDOUT_COUNTS["test"][label]
        parts = {
            "golden": rows[:n_golden],
            "test": rows[n_golden:n_golden + n_test],
            "train": rows[n_golden + n_test:],
        }
        for split, part in parts.items():
            rows_by_split[split] += [{**row, "label": label} for row in part]
    return rows_by_split


def build_message_rows():
    """Flat list of messages with ids: train first, then golden, then test."""
    messages = []
    for split, rows in assign_splits().items():
        for row in rows:
            number = len(messages) + 1
            messages.append({
                "message_id": f"MSG-{number:04d}",
                "text": row["text"],
                "true_sentiment": row["label"],
                "source": SOURCES[number % len(SOURCES)],  # simple rotation
                "topic": row["topic"],
                "is_sarcastic": row["label"] == "sarcastic_negative",
                "split": split,
            })
    return messages


def write_csv(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows):>4} rows to {path.name}")


def main():
    messages = build_message_rows()
    golden = [row for row in messages if row["split"] == "golden"]
    knowledge_base = [
        {"doc_id": f"KB-{i:03d}", "title": title, "text": text, "topic": topic}
        for i, (topic, title, text) in enumerate(KNOWLEDGE_BASE, start=1)
    ]

    write_csv(DATA_DIR / "messages.csv", MESSAGE_COLUMNS, messages)
    write_csv(DATA_DIR / "golden_set.csv", MESSAGE_COLUMNS, golden)
    write_csv(DATA_DIR / "knowledge_base.csv", ["doc_id", "title", "text", "topic"], knowledge_base)
    write_csv(DATA_DIR / "prediction_log.csv", PREDICTION_LOG_COLUMNS, [])


if __name__ == "__main__":
    main()
