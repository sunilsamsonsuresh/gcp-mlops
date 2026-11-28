"""Track Gemini token use and cost, and stop before the project budget is spent.

Every Gemini call adds one row to data/llm_usage.csv. The total cost is the sum
of that file, so it covers all phases and all runs.

Prices: Vertex AI pricing page, standard tier, prompts up to 200K tokens,
read on 2026-11-27 (https://cloud.google.com/vertex-ai/generative-ai/pricing).
Thinking tokens are billed at the output price.
"""

import csv
from datetime import datetime, timezone

from app.config import DATA_DIR

BUDGET_USD = 5.00  # hard limit for the whole project

# USD per 1 million tokens: (input, output).
# We call Gemini through the "global" location (GEMINI_LOCATION), so the global price applies.
# gemini-3.8-flash has an introductory price until 31 Dec 2026, then the standard price.
PRICES_PER_MILLION = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.1-flash-lite": (0.25, 1.50),
}
STANDARD_PRICES_FROM_2027 = {"gemini-3.8-flash": (1.50, 7.50)}

USAGE_FILE = DATA_DIR / "llm_usage.csv"
COLUMNS = ["timestamp", "purpose", "model", "input_tokens", "output_tokens", "thinking_tokens", "cost_usd"]


def cost_usd(model, input_tokens, output_tokens, thinking_tokens):
    """Cost of one call. Example: 400 input + 100 output tokens on gemini-2.5-flash
    = 400 * 0.30 / 1M + 100 * 2.50 / 1M = 0.00012 + 0.00025 = 0.00037 USD."""
    if model not in PRICES_PER_MILLION:
        raise ValueError(f"No price for {model}. Add it to PRICES_PER_MILLION first.")
    input_price, output_price = PRICES_PER_MILLION[model]
    if model in STANDARD_PRICES_FROM_2027 and datetime.now(timezone.utc).year >= 2027:
        input_price, output_price = STANDARD_PRICES_FROM_2027[model]
    return (input_tokens * input_price + (output_tokens + thinking_tokens) * output_price) / 1_000_000


def total_cost_usd():
    if not USAGE_FILE.exists():
        return 0.0
    with open(USAGE_FILE, newline="", encoding="utf-8") as f:
        return sum(float(row["cost_usd"]) for row in csv.DictReader(f))


def check_budget():
    """Call before every Gemini request. Stops the program if the budget is used up."""
    spent = total_cost_usd()
    if spent >= BUDGET_USD:
        raise RuntimeError(f"LLM budget used up: {spent:.4f} of {BUDGET_USD} USD. No more Gemini calls.")


def log_usage(purpose, model, usage_metadata):
    """Write one row for a finished Gemini call and return its cost in USD.

    usage_metadata is the token count object that Gemini returns with each response.
    """
    input_tokens = usage_metadata.prompt_token_count or 0
    output_tokens = usage_metadata.candidates_token_count or 0
    thinking_tokens = usage_metadata.thoughts_token_count or 0
    cost = cost_usd(model, input_tokens, output_tokens, thinking_tokens)

    new_file = not USAGE_FILE.exists()
    with open(USAGE_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "purpose": purpose, "model": model, "input_tokens": input_tokens,
            "output_tokens": output_tokens, "thinking_tokens": thinking_tokens, "cost_usd": f"{cost:.8f}",
        })
    return cost
