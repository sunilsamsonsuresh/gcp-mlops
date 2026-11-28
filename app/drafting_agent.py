"""Drafting agent: Gemini Flash writes a reply, using only the retrieved help doc.

The reply must cite the doc as [KB-xxx], and no other doc. cites_only() checks
this after the call, so a reply that breaks the rule goes to human review.

Needs in .env: GCP_PROJECT_ID, GEMINI_LOCATION, GEMINI_MODEL.
Needs Google Cloud login on this computer: gcloud auth application-default login
"""

import re
from functools import lru_cache

from google import genai
from google.genai import types
from langsmith import traceable

from app.config import require
from app.llm_usage import check_budget, log_usage

SYSTEM_PROMPT = """You write short reply drafts for the customer support team of an online shop.
Rules:
- Use only facts from the HELP DOC. Do not add any other policy, time, amount or promise.
- If the customer asks a question or reports a problem that the help doc does not answer, say that a support agent will follow up. Do not say this to a customer who only gives praise.
- Match the tone to the customer sentiment: apologise if it is negative or sarcastic, thank them if it is positive.
- Maximum 80 words. Plain text. No names, no signature.
- End with the citation [{doc_id}] exactly once. Do not cite anything else."""

# Thinking tokens count toward this limit. With 300, thinking used about 288 tokens
# and the reply was cut off. Later runs used up to 980 thinking tokens, so we allow
# 2048. We pay only for tokens actually used, not for the limit.
MAX_OUTPUT_TOKENS = 2048


@lru_cache(maxsize=1)
def _client():
    """One Gemini client on Vertex AI, created on first use."""
    return genai.Client(vertexai=True, project=require("GCP_PROJECT_ID"), location=require("GEMINI_LOCATION"))


def cites_only(draft, doc_id):
    """True if the draft cites doc_id and no other knowledge base doc."""
    return set(re.findall(r"KB-\d{3}", draft)) == {doc_id}


# run_type="llm" shows this step as an LLM call in the LangSmith trace.
@traceable(name="gemini_draft", run_type="llm")
def draft_reply(text, sentiment, doc):
    check_budget()
    model = require("GEMINI_MODEL")
    prompt = (
        f"HELP DOC [{doc['doc_id']}] {doc['title']}: {doc['text']}\n\n"
        f"CUSTOMER SENTIMENT: {sentiment}\n"
        f"CUSTOMER MESSAGE: {text}"
    )
    response = _client().models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT.format(doc_id=doc["doc_id"]),
            temperature=0.2,  # low: we want plain, consistent replies
            max_output_tokens=MAX_OUTPUT_TOKENS,
            # LOW is the lowest thinking level this model accepts (MINIMAL gives error 400).
            # A short reply needs little thinking, and thinking tokens cost extra.
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        ),
    )
    cost = log_usage("draft", model, response.usage_metadata)
    draft = (response.text or "").strip()
    return {"draft": draft, "cites_doc": cites_only(draft, doc["doc_id"]), "draft_cost_usd": round(cost, 6)}
