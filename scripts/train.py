"""Train a BERT sentiment model locally, evaluate it on the golden set, and register it.

Example:
  .venv/bin/python scripts/train.py --version sentiment-v1 --data-version data_v1 --status live

Training data comes from a frozen data version (data/versions/<name>.csv),
made with scripts/create_data_version.py. The model records which version it used.

Rule: golden and test messages are never used for training. check_no_holdout_leak()
stops the script if any of them is in the training data.

Steps:
  1. Read the training rows from the data version.
  2. Fine-tune a small pretrained BERT model (DistilBERT) on them, on the CPU.
  3. Save the model to models/<version>/.
  4. Load the saved model again, predict the golden set, and compute metrics.
  5. Write metrics.json and golden_predictions.csv, and add the version to the registry.

We train on the CPU with a fixed seed, so the same data gives the same model
and the same metrics on this computer. This is slower than the Apple GPU but
reproducible, and with 800 short messages it takes about 2 minutes.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Let this script import the "app" package from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR, MODELS_DIR  # noqa: E402
from app.data_versions import fingerprint, load_version  # noqa: E402
from app.model_registry import register_model  # noqa: E402
from app.sentiment_model import LABELS, MAX_LENGTH, compute_metrics, load_model, predict  # noqa: E402

BASE_MODEL = "distilbert-base-uncased"
SEED = 42
EPOCHS = 10
BATCH_SIZE = 8
LEARNING_RATE = 5e-5


def check_no_holdout_leak(train_rows, messages):
    """Stop with an error if any golden or test message is in the training data.

    Checks both the message_id and the text (lowercase), so a copied message
    with a new id is also caught.
    """
    holdout = messages[messages["split"].isin(["golden", "test"])]
    leaked_ids = set(train_rows["message_id"]) & set(holdout["message_id"])
    leaked_texts = set(train_rows["text"].str.strip().str.lower()) & set(holdout["text"].str.strip().str.lower())
    if leaked_ids or leaked_texts:
        raise ValueError(f"Golden/test data found in training data: {len(leaked_ids)} ids, "
                         f"{len(leaked_texts)} texts. Golden and test data must never be used for training.")


def train(train_rows, output_dir):
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)

    label_to_id = {label: i for i, label in enumerate(LABELS)}
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=label_to_id,
    )

    encoded = tokenizer(list(train_rows["text"]), padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    labels = torch.tensor([label_to_id[label] for label in train_rows["true_sentiment"]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for epoch in range(1, EPOCHS + 1):
        order = torch.randperm(len(labels))  # new shuffle each epoch, seeded above
        total_loss = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            output = model(
                input_ids=encoded["input_ids"][batch],
                attention_mask=encoded["attention_mask"][batch],
                labels=labels[batch],
            )
            output.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += output.loss.item() * len(batch)
        print(f"Epoch {epoch:2d}/{EPOCHS}  average loss {total_loss / len(labels):.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True, help="for example sentiment-v1")
    parser.add_argument("--data-version", required=True, help="for example data_v1")
    parser.add_argument("--status", choices=["live", "challenger"], default="challenger")
    args = parser.parse_args()

    messages = pd.read_csv(DATA_DIR / "messages.csv")
    train_rows = load_version(args.data_version)
    golden_rows = messages[messages["split"] == "golden"]
    check_no_holdout_leak(train_rows, messages)
    output_dir = MODELS_DIR / args.version

    print(f"Training {args.version} on {args.data_version} ({len(train_rows)} messages), base model {BASE_MODEL}")
    train(train_rows, output_dir)

    # Evaluate the model as saved on disk. This also proves that it loads.
    tokenizer, model = load_model(args.version)
    predictions = predict(tokenizer, model, list(golden_rows["text"]))
    predicted_labels = [p["label"] for p in predictions]
    metrics = compute_metrics(list(golden_rows["true_sentiment"]), predicted_labels)

    golden_out = golden_rows[["message_id", "text", "true_sentiment"]].copy()
    golden_out["predicted_sentiment"] = predicted_labels
    golden_out["confidence"] = [p["confidence"] for p in predictions]
    golden_out.to_csv(output_dir / "golden_predictions.csv", index=False)

    details = {
        "version": args.version,
        "base_model": BASE_MODEL,
        "trained_on": date.today().isoformat(),
        "data_version": args.data_version,
        "data_fingerprint": fingerprint(train_rows),
        "training_rows": len(train_rows),
        "eval_set": "golden",
        "eval_rows": len(golden_rows),
        "settings": {"seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
                     "learning_rate": LEARNING_RATE, "max_length": MAX_LENGTH, "device": "cpu"},
        "metrics": metrics,
    }
    (output_dir / "metrics.json").write_text(json.dumps(details, indent=2) + "\n")

    register_model(args.version, {
        "path": f"models/{args.version}",
        "trained_on": details["trained_on"],
        "data_version": details["data_version"],
        "data_fingerprint": details["data_fingerprint"],
        "golden_f1": metrics["golden_f1"],
        "sarcastic_f1": metrics["sarcastic_f1"],
    }, status=args.status)

    print(json.dumps(metrics, indent=2))
    print(f"Saved to {output_dir} and registered as {args.status}")


if __name__ == "__main__":
    main()
