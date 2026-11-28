"""LLM judge: Gemini Flash scores one drafted reply from 1 to 5, with a reason.

A score of 4 or more is a pass. The judge sees the customer message, the help
doc and the draft, so it can check grounding, citation and tone.
Example: a sarcastic complaint that gets a cheerful "Thank you!" reply should
score low, because the tone is wrong.
"""

from google.genai import types
from langsmith import traceable
from pydantic import BaseModel

from app.config import require
from app.drafting_agent import _client
from app.llm_usage import check_budget, log_usage

PASS_SCORE = 4

JUDGE_PROMPT = """You check reply drafts written by a customer support assistant.
Score the DRAFT from 1 (bad) to 5 (excellent) using these rules:
- Grounded: every fact in the draft comes from the HELP DOC. Invented policies, times or amounts are a serious error.
- Cites: the draft ends with the citation [{doc_id}] and cites nothing else.
- Tone: the tone fits the real feeling of the CUSTOMER MESSAGE. Sarcasm is a complaint, so a cheerful thank-you to a sarcastic message is a serious error.
- Helpful: the draft responds to what the customer wrote, or says a support agent will follow up.
Give a short reason (one sentence)."""


class Verdict(BaseModel):
    score: int
    reason: str


@traceable(name="gemini_judge", run_type="llm")
def judge_reply(message, doc, draft):
    check_budget()
    model = require("GEMINI_MODEL")
    prompt = (
        f"HELP DOC [{doc['doc_id']}] {doc['title']}: {doc['text']}\n\n"
        f"CUSTOMER MESSAGE: {message}\n\n"
        f"DRAFT: {draft}"
    )
    response = _client().models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=JUDGE_PROMPT.format(doc_id=doc["doc_id"]),
            temperature=0.0,  # the same input should get the same score
            max_output_tokens=2048,  # thinking tokens count toward this limit
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            response_mime_type="application/json",  # forces the answer into the Verdict shape
            response_schema=Verdict,
        ),
    )
    cost = log_usage("judge", model, response.usage_metadata)
    verdict = response.parsed
    score = min(max(int(verdict.score), 1), 5)  # keep it inside 1..5
    return {"judge_score": score, "judge_reason": verdict.reason,
            "judge_passed": score >= PASS_SCORE, "judge_cost_usd": round(cost, 6)}
