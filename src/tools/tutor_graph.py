"""
Tutor answer flow as a LangGraph graph.

  validate → retrieve → route ─┬─ answer_index  (best passage scores >= min_score)
                               ├─ answer_general (no good passage, fallback="llm")
                               └─ refuse         (no good passage, fallback="none")
  every branch → finalize

State holds only plain values, so the graph can be checkpointed or inspected later.
Prompts, retrieval and the model call are the helpers in tools/answer.py.
"""

from typing import Any, Iterator, Literal, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from tools import answer as A
from tools.courses import get_profile
from tools.database import search_content


class TutorState(TypedDict, total=False):
    question: str
    course: str
    grade: int | None
    subject: str
    min_score: float
    fallback: str
    attachment: tuple | None
    passages: list[dict]
    top_score: float | None
    source: str
    reason: str | None
    answer: str | None
    model_used: str | None
    usage: dict
    effort: str | None
    result: dict


def validate(state: TutorState) -> dict:
    A._check_inputs(state["course"], state.get("grade"), state.get("fallback", "llm"))
    return {}


def retrieve(state: TutorState) -> dict:
    profile = get_profile(state["course"])
    hits = search_content(query=state["question"], grade=state.get("grade"),
                          subject=state["subject"], top_k=A.TOP_K,
                          course=profile["retrieval_course"])
    return {
        "passages": hits,
        "top_score": hits[0]["score"] if hits else None,
    }


def route(state: TutorState) -> Literal["answer_index", "answer_general", "refuse"]:
    top = state.get("top_score")
    if top is not None and top >= state.get("min_score", A.MIN_RETRIEVAL_SCORE):
        return "answer_index"
    if state.get("fallback", "llm") == "llm":
        return "answer_general"
    return "refuse"


def _call_model(state: TutorState, source: str) -> dict:
    """Always streams from the model. Each text delta is emitted through the graph's
    stream writer as {"type": "chunk", "text": ...}; when nobody is streaming, the
    writer does nothing and the full text is returned in state."""
    profile = get_profile(state["course"])
    writer = get_stream_writer()
    stream = A._get_client().chat.completions.create(
        **A._request(state["question"], profile, state.get("grade"), state["subject"],
                     state.get("passages", []), source, state.get("attachment")),
        stream=True,
        stream_options={"include_usage": True},
    )
    parts: list[str] = []
    model_used = None
    usage = None
    finish = None
    for chunk in stream:
        model_used = model_used or chunk.model
        if chunk.usage is not None:
            usage = chunk.usage
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        finish = choice.finish_reason or finish
        text = choice.delta.content
        if text:
            parts.append(text)
            writer({"type": "chunk", "text": text})
    if finish == "content_filter":
        return {"source": source, "answer": None, "reason": "The model declined to answer this question."}
    return {
        "source": source,
        "answer": "".join(parts),
        "model_used": model_used,
        "usage": A._usage(usage) if usage is not None else {},
        "effort": A._effort(state.get("attachment")),
    }


def answer_index(state: TutorState) -> dict:
    return _call_model(state, A.SOURCE_INDEX)


def answer_general(state: TutorState) -> dict:
    return _call_model(state, A.SOURCE_LLM)


def refuse(state: TutorState) -> dict:
    return {
        "source": A.SOURCE_NONE,
        "answer": None,
        "reason": (
            "No matching content found for this course, grade and subject, and fallback is disabled."
            if state.get("top_score") is None
            else f"The best matching passage scored {state['top_score']:.4f}, below the "
                 f"{state.get('min_score', A.MIN_RETRIEVAL_SCORE):.4f} threshold, and fallback is disabled."
        ),
    }


def finalize(state: TutorState) -> dict:
    profile = get_profile(state["course"])
    source = state["source"]
    if source == A.SOURCE_NONE or state.get("answer") is None:
        result = A._refusal(state["question"], state["course"], state.get("grade"), state["subject"],
                            state.get("reason") or "The model declined to answer this question.")
    else:
        result = A._result(
            state["question"], state["course"], state.get("grade"), state["subject"],
            answered=True, answer=state["answer"], reason=None,
            sources=A._sources(state.get("passages", [])) if source == A.SOURCE_INDEX else [],
            model_used=state.get("model_used"), source=source,
            label=A._label(source, profile), effort=state.get("effort"), usage=state.get("usage"),
        )
    return {"result": result}


def build_graph():
    g = StateGraph(TutorState)
    g.add_node("validate", validate)
    g.add_node("retrieve", retrieve)
    g.add_node("answer_index", answer_index)
    g.add_node("answer_general", answer_general)
    g.add_node("refuse", refuse)
    g.add_node("finalize", finalize)
    g.add_edge(START, "validate")
    g.add_edge("validate", "retrieve")
    g.add_conditional_edges("retrieve", route,
                            {"answer_index": "answer_index", "answer_general": "answer_general", "refuse": "refuse"})
    for node in ("answer_index", "answer_general", "refuse"):
        g.add_edge(node, "finalize")
    g.add_edge("finalize", END)
    return g.compile()


GRAPH = None


def _graph():
    global GRAPH
    if GRAPH is None:
        GRAPH = build_graph()
    return GRAPH


def _input(question, grade, subject, course, min_score, fallback, attachment) -> dict:
    return {
        "question": question, "course": course, "grade": grade, "subject": subject,
        "min_score": min_score, "fallback": fallback, "attachment": attachment,
    }


def run_tutor(question: str, grade: int | None, subject: str, course: str = "cbse",
              min_score: float = A.MIN_RETRIEVAL_SCORE, fallback: str = "llm",
              attachment: tuple | None = None) -> dict[str, Any]:
    """Run the graph to completion and return the result dict."""
    out = _graph().invoke(_input(question, grade, subject, course, min_score, fallback, attachment))
    return out["result"]


def stream_tutor(question: str, grade: int | None, subject: str, course: str = "cbse",
                 min_score: float = A.MIN_RETRIEVAL_SCORE, fallback: str = "llm",
                 attachment: tuple | None = None) -> Iterator[dict]:
    """Run the graph and yield {"type": "chunk", ...} events as the model writes,
    then one {"type": "done", ...} event with the full result."""
    final = None
    for mode, payload in _graph().stream(
        _input(question, grade, subject, course, min_score, fallback, attachment),
        stream_mode=["custom", "values"],
    ):
        if mode == "custom":
            yield payload
        elif mode == "values" and "result" in payload:
            final = payload["result"]
    yield {"type": "done", **final}
