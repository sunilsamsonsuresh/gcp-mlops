"""Create a frozen, named training data version (data_v1, data_v2, ...).

  .venv/bin/python scripts/create_data_version.py --name data_v1
      -> the train split of data/messages.csv

  .venv/bin/python scripts/create_data_version.py --name data_v2 --base data_v1 --add new_labelled.csv
      -> data_v1 plus new labelled rows (same columns as data/versions/data_v1.csv)

Each version is saved as data/versions/<name>.csv and never changes after that.
data/versions/index.json records its row count, label counts and fingerprint.
A model's registry entry names the data version it was trained on.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR  # noqa: E402
from app.data_versions import COLUMNS, INDEX_FILE, VERSIONS_DIR, fingerprint, load_index  # noqa: E402
from scripts.train import check_no_holdout_leak  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="for example data_v1")
    parser.add_argument("--base", help="existing version to start from")
    parser.add_argument("--add", help="CSV file with new labelled rows to add to the base")
    args = parser.parse_args()

    index = load_index()
    if args.name in index:
        sys.exit(f"{args.name} already exists. Versions are frozen: pick a new name.")

    messages = pd.read_csv(DATA_DIR / "messages.csv")
    if args.base:
        rows = pd.read_csv(VERSIONS_DIR / f"{args.base}.csv")
        if args.add:
            rows = pd.concat([rows, pd.read_csv(args.add)[COLUMNS]], ignore_index=True)
        based_on = f"{args.base}" + (f" + {Path(args.add).name}" if args.add else "")
    else:
        rows = messages.loc[messages["split"] == "train", COLUMNS]
        based_on = "data/messages.csv, split=train"

    check_no_holdout_leak(rows, messages)  # golden and test data never go into training data

    VERSIONS_DIR.mkdir(exist_ok=True)
    rows.to_csv(VERSIONS_DIR / f"{args.name}.csv", index=False)
    index[args.name] = {
        "created": date.today().isoformat(),
        "based_on": based_on,
        "rows": len(rows),
        "label_counts": rows["true_sentiment"].value_counts().to_dict(),
        "fingerprint": fingerprint(rows),
    }
    INDEX_FILE.write_text(json.dumps(index, indent=2) + "\n")
    print(f"Created {args.name}: {len(rows)} rows, fingerprint {index[args.name]['fingerprint']}")


if __name__ == "__main__":
    main()
