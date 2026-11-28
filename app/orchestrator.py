"""LangGraph orchestrator: receives a message, decides the route, and runs the agents.

The graph (Phase 4):

    START -> classify_intent --(analyze)--> sentiment_agent -> rag_agent -> drafting_agent -> review_gate -> END
                             \\--(reject)---> reject ----------------------------------------------------> END

classify_intent  checks that the message is something we can analyze.
sentiment_agent  runs BERT: sentiment, confidence, is_sarcastic, model_version.
rag_agent        finds the best help doc (topic + keyword) and its doc_id.
drafting_agent   Gemini Flash writes a reply that uses and cites only that doc.
review_gate      decides if a person must check the reply before it is sent.

LangSmith tracing covers the agentic flow: each graph run is one trace, with
one step per node, and the Gemini call as an LLM step. The BERT model call has
no span of its own. Tracing is on when .env has LANGSMITH_TRACING=true and LANGSMITH_API_KEY.
"""

import uuid
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.drafting_agent import draft_reply
from app.model_registry import live_version
from app.retriever import load_knowledge_base, retrieve
from app.sentiment_agent import analyze_sentiment

MAX_MESSAGE_LENGTH = 2000  # characters. Longer texts are not customer messages we expect.

# Below this confidence a person checks the reply. Phase 2 showed that many
# wrong predictions still have high confidence, so sarcasm is a separate rule.
CONFIDENCE_THRESHOLD = 0.80


class MessageState(TypedDict, total=False):
    """The data that moves through the graph. Each node adds fields to it."""
    message_id: str
    text: str
    requested_model_version: str  # optional: evals set this to test a specific version
    intent: str              # "analyze" or "reject"
    reject_reason: str
    sentiment: str
    confidence: float
    is_sarcastic: bool
    model_version: str
    retrieved_doc_id: str
    retrieved_doc_title: str
    guessed_topic: str
    draft: str
    cites_doc: bool
    draft_cost_usd: float
    human_review: bool
    review_reasons: list


def classify_intent(state):
    text = (state.get("text") or "").strip()
    if not text:
        return {"intent": "reject", "reject_reason": "empty message"}
    if len(text) > MAX_MESSAGE_LENGTH:
        return {"intent": "reject", "reject_reason": f"message longer than {MAX_MESSAGE_LENGTH} characters"}
    return {"intent": "analyze"}


def sentiment_agent(state):
    return analyze_sentiment(state["text"], version=state.get("requested_model_version"))


def rag_agent(state):
    doc = retrieve(state["text"])
    return {"retrieved_doc_id": doc["doc_id"], "retrieved_doc_title": doc["title"], "guessed_topic": doc["guessed_topic"]}


def drafting_agent(state):
    doc = next(d for d in load_knowledge_base() if d["doc_id"] == state["retrieved_doc_id"])
    return draft_reply(state["text"], state["sentiment"], doc)


def review_gate(state):
    """A person must check the reply if any of these is true."""
    reasons = []
    if state["is_sarcastic"]:
        reasons.append("sarcastic_negative")
    if state["confidence"] < CONFIDENCE_THRESHOLD:
        reasons.append(f"confidence below {CONFIDENCE_THRESHOLD}")
    if not state["cites_doc"]:
        reasons.append("draft does not cite only the retrieved doc")
    return {"human_review": bool(reasons), "review_reasons": reasons}


def reject(state):
    # No model runs here, so there is no model output. We still record which
    # model version was live, so every response carries a model_version.
    return {"model_version": state.get("requested_model_version") or live_version()}


def route_by_intent(state):
    return state["intent"]  # the name of the next node


def build_graph():
    graph = StateGraph(MessageState)
    for name, node in [("classify_intent", classify_intent), ("sentiment_agent", sentiment_agent),
                       ("rag_agent", rag_agent), ("drafting_agent", drafting_agent),
                       ("review_gate", review_gate), ("reject", reject)]:
        graph.add_node(name, node)

    graph.add_edge(START, "classify_intent")
    graph.add_conditional_edges("classify_intent", route_by_intent, {"analyze": "sentiment_agent", "reject": "reject"})
    graph.add_edge("sentiment_agent", "rag_agent")
    graph.add_edge("rag_agent", "drafting_agent")
    graph.add_edge("drafting_agent", "review_gate")
    graph.add_edge("review_gate", END)
    graph.add_edge("reject", END)
    return graph.compile()


GRAPH = build_graph()


def handle_message(text, message_id=None, model_version=None):
    """Run one message through the graph. Returns the final state plus a trace_id.

    model_version: None uses the live model. Evals pass a version to test it.

    We choose the run id ourselves. In LangSmith the id of the top run is the
    trace id, so we can log it and find this exact trace later.
    """
    trace_id = str(uuid.uuid4())
    result = GRAPH.invoke(
        {"message_id": message_id or "", "text": text, "requested_model_version": model_version or ""},
        config={"run_id": trace_id, "run_name": "sentiment_pipeline",
                "metadata": {"message_id": message_id, "requested_model_version": model_version}},
    )
    return {**result, "trace_id": trace_id}
