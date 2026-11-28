"""Run 5 golden messages through the full graph with real Gemini Flash calls (Phase 4).

  .venv/bin/python scripts/run_rag_drafting.py

Picks 2 sarcastic messages plus 1 positive, 1 negative and 1 neutral message
from the golden set. For each message it prints the route, sentiment, retrieved
doc, draft and human review decision, and writes a row to the prediction log.
At the end it prints the LLM cost so far and checks the LangSmith traces.
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR  # noqa: E402
from app.llm_usage import total_cost_usd  # noqa: E402
from app.orchestrator import handle_message  # noqa: E402
from app.prediction_log import log_prediction  # noqa: E402
from app.trace_check import check_traces, tracing_is_on  # noqa: E402

PHASE_4_COST_LIMIT_USD = 1.00


def pick_messages():
    golden = pd.read_csv(DATA_DIR / "golden_set.csv")
    counts = {"sarcastic_negative": 2, "positive": 1, "negative": 1, "neutral": 1}
    return pd.concat([golden[golden.true_sentiment == label].head(n) for label, n in counts.items()])


def main():
    cost_before = total_cost_usd()
    results = []
    for row in pick_messages().itertuples():
        start = time.perf_counter()
        result = handle_message(row.text, message_id=row.message_id)
        latency_ms = round((time.perf_counter() - start) * 1000)
        log_prediction(result, latency_ms, true_sentiment=row.true_sentiment)
        results.append(result)

        print(f"\n{row.message_id}  {row.text}")
        print(f"  true={row.true_sentiment}  predicted={result['sentiment']}  conf={result['confidence']}  "
              f"model={result['model_version']}")
        print(f"  topic true={row.topic}  guessed={result['guessed_topic']}  "
              f"doc={result['retrieved_doc_id']} ({result['retrieved_doc_title']})")
        print(f"  draft: {result['draft']}")
        print(f"  cites only {result['retrieved_doc_id']}: {result['cites_doc']}   "
              f"human_review={result['human_review']} {result['review_reasons']}   latency={latency_ms} ms")

    cost_after = total_cost_usd()
    print(f"\nLLM cost of this run: {cost_after - cost_before:.6f} USD")
    print(f"LLM cost so far (all runs): {cost_after:.6f} USD  "
          f"(Phase 4 limit {PHASE_4_COST_LIMIT_USD} USD: {'OK' if cost_after < PHASE_4_COST_LIMIT_USD else 'OVER'})")

    if tracing_is_on():
        check_traces([r["trace_id"] for r in results])


if __name__ == "__main__":
    main()
