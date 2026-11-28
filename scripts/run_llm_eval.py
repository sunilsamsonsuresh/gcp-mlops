"""LLM eval: run the golden set through the full graph with one model version,
and let Gemini judge every draft (Phase 5).

  .venv/bin/python scripts/run_llm_eval.py --version sentiment-v1
  .venv/bin/python scripts/run_llm_eval.py --version sentiment-v1 --limit 3   # small test run

Writes:
  data/eval_results.csv  one row per message (schema: schemas/eval_results.json, for BigQuery)
  data/eval_summary.csv  one row per eval run
"""

import argparse
import csv
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR, require  # noqa: E402
from app.judge_agent import judge_reply  # noqa: E402
from app.llm_usage import total_cost_usd  # noqa: E402
from app.orchestrator import handle_message  # noqa: E402
from app.retriever import load_knowledge_base  # noqa: E402
from app.sentiment_model import compute_metrics  # noqa: E402

RESULT_COLUMNS = [
    "eval_run_id", "timestamp", "model_version", "message_id", "true_sentiment", "predicted_sentiment",
    "confidence", "retrieved_doc_id", "draft", "cites_doc", "human_review", "judge_score", "judge_reason",
    "judge_passed", "judge_model", "trace_id",
]
SUMMARY_COLUMNS = [
    "eval_run_id", "timestamp", "model_version", "messages", "golden_f1", "sarcastic_f1", "mean_judge_score",
    "judge_pass_rate", "cites_doc_rate", "human_review_rate", "llm_cost_usd",
]


def append_rows(path, columns, rows):
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--limit", type=int, help="only the first N golden messages (for a small test run)")
    args = parser.parse_args()

    golden = pd.read_csv(DATA_DIR / "golden_set.csv")
    if args.limit:
        golden = golden.head(args.limit)
    docs = {doc["doc_id"]: doc for doc in load_knowledge_base()}
    run_id = f"eval-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cost_before = total_cost_usd()

    rows = []
    for i, msg in enumerate(golden.itertuples(), start=1):
        result = handle_message(msg.text, message_id=msg.message_id, model_version=args.version)
        verdict = judge_reply(msg.text, docs[result["retrieved_doc_id"]], result["draft"])
        rows.append({
            "eval_run_id": run_id, "timestamp": timestamp, "model_version": result["model_version"],
            "message_id": msg.message_id, "true_sentiment": msg.true_sentiment,
            "predicted_sentiment": result["sentiment"], "confidence": result["confidence"],
            "retrieved_doc_id": result["retrieved_doc_id"], "draft": result["draft"],
            "cites_doc": result["cites_doc"], "human_review": result["human_review"],
            "judge_score": verdict["judge_score"], "judge_reason": verdict["judge_reason"],
            "judge_passed": verdict["judge_passed"], "judge_model": require("GEMINI_MODEL"),
            "trace_id": result["trace_id"],
        })
        print(f"{i:3}/{len(golden)} {msg.message_id} true={msg.true_sentiment:18} "
              f"pred={result['sentiment']:18} judge={verdict['judge_score']} cites={result['cites_doc']}")

    results = pd.DataFrame(rows)
    metrics = compute_metrics(list(results.true_sentiment), list(results.predicted_sentiment))
    summary = {
        "eval_run_id": run_id, "timestamp": timestamp, "model_version": args.version, "messages": len(results),
        "golden_f1": metrics["golden_f1"], "sarcastic_f1": metrics["sarcastic_f1"],
        "mean_judge_score": round(results.judge_score.mean(), 3),
        "judge_pass_rate": round(results.judge_passed.mean(), 3),
        "cites_doc_rate": round(results.cites_doc.mean(), 3),
        "human_review_rate": round(results.human_review.mean(), 3),
        "llm_cost_usd": round(total_cost_usd() - cost_before, 6),
    }
    append_rows(DATA_DIR / "eval_results.csv", RESULT_COLUMNS, rows)
    append_rows(DATA_DIR / "eval_summary.csv", SUMMARY_COLUMNS, [summary])

    print("\nSummary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"  total LLM cost so far: {total_cost_usd():.4f} USD")


if __name__ == "__main__":
    main()
