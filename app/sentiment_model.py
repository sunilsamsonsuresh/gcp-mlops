"""Load a trained sentiment model, predict, and compute metrics.

Training is in scripts/train.py. This file holds only what other parts of the
project need at run time and at evaluation time.
"""

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import MODELS_DIR

# The order sets the class number the model uses for each label (0, 1, 2, 3).
LABELS = ["positive", "negative", "neutral", "sarcastic_negative"]

# Our messages are short. 64 tokens is enough and keeps training fast.
MAX_LENGTH = 64


def load_model(version):
    """Load the tokenizer and model saved in models/<version>/."""
    path = MODELS_DIR / version
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Train it with scripts/train.py.")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.eval()  # turn off dropout, so predictions are stable
    return tokenizer, model


def predict(tokenizer, model, texts):
    """Return one dict per text: {"label": ..., "confidence": ...}.

    confidence is the model's probability for the chosen label (0 to 1).
    """
    batch = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    with torch.no_grad():
        probabilities = torch.softmax(model(**batch).logits, dim=-1)
    confidences, class_ids = probabilities.max(dim=-1)
    return [
        {"label": model.config.id2label[int(class_id)], "confidence": round(float(confidence), 4)}
        for class_id, confidence in zip(class_ids, confidences)
    ]


def compute_metrics(true_labels, predicted_labels):
    """Metrics used to compare model versions.

    golden_f1    : macro F1 over the 4 labels (each label counts the same).
    sarcastic_f1 : F1 for the sarcastic_negative label only.
    """
    per_label_f1 = f1_score(true_labels, predicted_labels, labels=LABELS, average=None, zero_division=0)
    return {
        "golden_f1": round(float(f1_score(true_labels, predicted_labels, labels=LABELS, average="macro", zero_division=0)), 4),
        "sarcastic_f1": round(float(per_label_f1[LABELS.index("sarcastic_negative")]), 4),
        "accuracy": round(float(accuracy_score(true_labels, predicted_labels)), 4),
        "f1_per_label": {label: round(float(f1), 4) for label, f1 in zip(LABELS, per_label_f1)},
        # Rows are true labels, columns are predicted labels, both in LABELS order.
        "confusion_matrix": confusion_matrix(true_labels, predicted_labels, labels=LABELS).tolist(),
    }
