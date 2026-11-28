"""Send one new customer message through the full system and show the result.

  .venv/bin/python scripts/ask.py "My parcel is two weeks late"

Prints the sentiment, retrieved doc, Gemini draft, human review decision and
the LangSmith trace id. One message costs about 0.003 USD (one Gemini call).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.orchestrator import handle_message  # noqa: E402
from app.prediction_log import log_prediction  # noqa: E402
from app.trace_check import check_traces, tracing_is_on  # noqa: E402


def main():
    if len(sys.argv) != 2:
        sys.exit('Usage: .venv/bin/python scripts/ask.py "your message"')
    start = time.perf_counter()
    result = handle_message(sys.argv[1], message_id="ASK")
    latency_ms = round((time.perf_counter() - start) * 1000)
    log_prediction(result, latency_ms)

    if result["intent"] == "reject":
        print(f"Rejected: {result['reject_reason']}")
        return
    print(f"Sentiment:    {result['sentiment']} (confidence {result['confidence']}, model {result['model_version']})")
    print(f"Help doc:     {result['retrieved_doc_id']} {result['retrieved_doc_title']}")
    print(f"Draft:        {result['draft']}")
    print(f"Human review: {result['human_review']} {result['review_reasons']}")
    print(f"Latency:      {latency_ms} ms   Cost: {result['draft_cost_usd']} USD")
    print(f"Trace id:     {result['trace_id']}")
    if tracing_is_on():
        check_traces([result["trace_id"]])


if __name__ == "__main__":
    main()
