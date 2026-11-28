"""Named training data versions: data/versions/<name>.csv plus data/versions/index.json."""

import hashlib
import json

import pandas as pd

from app.config import DATA_DIR

VERSIONS_DIR = DATA_DIR / "versions"
INDEX_FILE = VERSIONS_DIR / "index.json"
COLUMNS = ["message_id", "text", "true_sentiment", "topic", "source", "is_sarcastic"]


def fingerprint(rows):
    """A short fingerprint of the exact rows (text + label, in order).
    If any text or label changes, the fingerprint changes."""
    content = "\n".join(f"{text}\t{label}" for text, label in zip(rows["text"], rows["true_sentiment"]))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]


def load_index():
    return json.loads(INDEX_FILE.read_text()) if INDEX_FILE.exists() else {}


def load_version(name):
    """Read a data version and check it was not changed since it was created."""
    index = load_index()
    if name not in index:
        raise ValueError(f"Unknown data version {name}. Create it with scripts/create_data_version.py.")
    rows = pd.read_csv(VERSIONS_DIR / f"{name}.csv")
    if fingerprint(rows) != index[name]["fingerprint"]:
        raise ValueError(f"{name}.csv was changed after it was created. Data versions must stay frozen.")
    return rows
