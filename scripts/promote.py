"""Run the promotion gate: may the challenger replace the live model? (Phase 5)

  .venv/bin/python scripts/promote.py --challenger sentiment-v2

Evaluates both models on the golden and test splits (local BERT only, no LLM
cost), applies the rules in app/promotion_gate.py, prints the decision, and
records it in models/promotion_log.csv. The registry changes only if the
challenger passes every rule.
"""

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import MODELS_DIR  # noqa: E402
from app.model_registry import live_version  # noqa: E402
from app.promotion_gate import decide, evaluate, promote  # noqa: E402

LOG_FILE = MODELS_DIR / "promotion_log.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--challenger", required=True)
    args = parser.parse_args()

    live = live_version()
    if live == args.challenger:
        sys.exit(f"{args.challenger} is already live.")
    metrics = {version: {split: evaluate(version, split) for split in ("golden", "test")}
               for version in (live, args.challenger)}
    should_promote, checks = decide(metrics[live], metrics[args.challenger])

    print(f"Live: {live}   Challenger: {args.challenger}\n")
    print(f"{'check':32} {'live':>8} {'challenger':>11}  result")
    for c in checks:
        print(f"{c['check']:32} {c['live']:>8} {c['challenger']:>11}  {'PASS' if c['passed'] else 'FAIL'}")

    if should_promote:
        promote(args.challenger)
        decision = f"PROMOTED: {args.challenger} is now live, {live} is retired"
    else:
        decision = f"BLOCKED: {live} stays live, {args.challenger} stays challenger"
    print(f"\n{decision}")

    new_file = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", "live", "challenger", "decision", "checks"])
        writer.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), live, args.challenger,
                         "promoted" if should_promote else "blocked",
                         "; ".join(f"{c['check']}={c['live']}->{c['challenger']}" for c in checks)])


if __name__ == "__main__":
    main()
