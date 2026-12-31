"""
Free-form question answering for the tutor, via OpenRouter (qwen/qwen3.8-flash).

answer_question        — non-streaming; returns the full answer
stream_answer_question — streaming; yields text chunks, then a final "done" event

Courses (tools/courses.py): cbse (grade required), jee, neet, ssc, banking, rrb, defence.

Routing:
  1. Retrieve top-k passages for the course from the index (hybrid search).
  2. If the best passage scores at or above min_score, answer only from those
     passages, with citations.  source = "ncert_index"
  3. Otherwise, by `fallback`:
       "llm"  (default) answer from general knowledge, labelled as such.  source = "llm_general"
       "none" refuse without calling the model.                          source = "none"

Effort: TUTOR_EFFORT_TEXT for text questions, TUTOR_EFFORT_IMAGE when an image or PDF is attached.
Caching: OpenRouter/Qwen caching is provider-dependent and automatic. The system prompt
and passages are placed first and kept byte-identical across repeat questions so any
provider-side prefix cache can match; cached token counts are reported in `usage`.
"""

import base64
import sys
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).parent.parent))

from openai import OpenAI

from config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    TUTOR_EFFORT_IMAGE,
    TUTOR_EFFORT_TEXT,
    TUTOR_MAX_TOKENS,
    TUTOR_MODEL,
)
from tools.courses import get_profile
from tools.database import search_content
from tools.generation import _stage_config

# Minimum hybrid-search score of the best passage to answer from the index.
# Scores are RRF scores (about 0.016 for rank 1 with k=60), not cosine similarity,
# so this threshold must be calibrated against real questions before use.
MIN_RETRIEVAL_SCORE = 0.0
TOP_K = 5
FALLBACKS = ("llm", "none")
IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")
ATTACHMENT_TYPES = IMAGE_TYPES + ("application/pdf",)

SOURCE_INDEX = "ncert_index"
SOURCE_LLM = "llm_general"
SOURCE_NONE = "none"
INDEX_LABEL = "From {source} passages"
NONE_LABEL = "Not answered"

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    # OpenRouter speaks the OpenAI chat-completions protocol.
    global _client
    if _client is None:
        if not OPENROUTER_API_KEY:
            raise EnvironmentError("OPENROUTER_API_KEY is not set (add it to .env)")
        _client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)
    return _client


def _check_inputs(course: str, grade: int | None, fallback: str) -> dict:
    if fallback not in FALLBACKS:
        raise ValueError(f"fallback must be one of {FALLBACKS}")
    profile = get_profile(course)
    if profile["requires_grade"] and grade is None:
        raise ValueError(f"grade is required for course '{course}'")
    return profile


def _level_text(profile: dict, grade: int | None, subject: str) -> str:
    if profile["requires_grade"]:
        stage = _stage_config(grade)
        return (
            f"Grade {grade} {subject} ({stage['stage']} stage, NCF 2023).\n"
            f"Tone: {stage['tone']}.\n"
            f"Vocabulary: {stage['vocabulary']}.\n"
            f"Answer length: at most {stage['max_words']} words.\n"
        )
    return f"Subject: {subject}.\n{profile['level']}\n"


def _system_prompt_index(profile: dict, grade: int | None, subject: str) -> str:
    src = profile["source_name"]
    return (
        f"{profile['persona']} {_level_text(profile, grade, subject)}\n"
        "Grounding rules (follow strictly):\n"
        f"- Answer ONLY from the numbered {src} passages in the user message. "
        "Do not use outside knowledge, even if you know the answer.\n"
        f"- If the passages do not contain the answer, say so plainly: "
        f"\"The {src} material provided does not answer this question.\" "
        "Do not guess and do not fill gaps.\n"
        "- Cite the passages you used in square brackets, e.g. [2] or [1][3], "
        "immediately after the sentence they support.\n"
        "- If the question is not about the subject, say so and stop.\n\n"
        "Formatting: Markdown. Use LaTeX ($...$, $$...$$) for maths and mhchem "
        "($\\ce{H2O}$) for chemical formulas. Bold key terms on first use."
    )


def _system_prompt_general(profile: dict, grade: int | None, subject: str) -> str:
    scope = (
        f"Stay within the CBSE Grade {grade} {subject} syllabus level. "
        "If the question goes beyond that level, say so and give the level-appropriate part."
        if profile["requires_grade"]
        else "Stay within the level of this exam's syllabus. "
             "If the question goes beyond it, say so and give the exam-relevant part."
    )
    return (
        f"{profile['persona']} {_level_text(profile, grade, subject)}\n"
        "No passage in the course's question bank matched this question, so answer from general knowledge.\n"
        f"- {scope}\n"
        f"- Start the answer with this exact line: \"{profile['general_label']}\"\n"
        "- Do not cite passages and do not claim the answer is from a textbook or exam paper.\n"
        "- If the question is not about the subject, say so and stop.\n\n"
        "Formatting: Markdown. Use LaTeX ($...$, $$...$$) for maths and mhchem "
        "($\\ce{H2O}$) for chemical formulas. Bold key terms on first use."
    )


def _passage_text(passages: list[dict]) -> str:
    blocks = []
    for i, p in enumerate(passages, start=1):
        blocks.append(f"[{i}] (Chapter {p['chapter']}, {p['topic']})\n{p['text']}")
    return "Passages:\n\n" + "\n\n---\n\n".join(blocks)


def _attachment_part(data_bytes: bytes, mime: str) -> dict:
    """Content part for a fetched image or PDF (sent inline to the model, never stored)."""
    if mime not in ATTACHMENT_TYPES:
        raise ValueError(f"attachment type must be one of {ATTACHMENT_TYPES}")
    data = base64.b64encode(data_bytes).decode("ascii")
    if mime == "application/pdf":
        return {"type": "file", "file": {"filename": "upload.pdf", "file_data": f"data:{mime};base64,{data}"}}
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def _route(question: str, profile: dict, grade: int | None, subject: str,
           min_score: float, fallback: str) -> tuple[list[dict], str, str | None]:
    """Return (passages, source, refusal_reason). source == SOURCE_NONE means do not call the model."""
    hits = search_content(query=question, grade=grade, subject=subject, top_k=TOP_K,
                          course=profile["retrieval_course"])
    if hits and hits[0]["score"] >= min_score:
        return hits, SOURCE_INDEX, None
    if fallback == "llm":
        return [], SOURCE_LLM, None
    if not hits:
        reason = "No matching content found for this course, grade and subject, and fallback is disabled."
    else:
        reason = (
            f"The best matching passage scored {hits[0]['score']:.4f}, below the "
            f"{min_score:.4f} threshold, and fallback is disabled."
        )
    return [], SOURCE_NONE, reason


def _request(question: str, profile: dict, grade: int | None, subject: str,
             passages: list[dict], source: str, attachment: tuple[bytes, str] | None) -> dict:
    """Arguments for chat.completions.create. The system prompt and passages come first
    so the prefix is stable across repeat questions."""
    if source == SOURCE_INDEX:
        system = _system_prompt_index(profile, grade, subject)
        text = f"{_passage_text(passages)}\n\nStudent question: {question}"
    else:
        system = _system_prompt_general(profile, grade, subject)
        text = f"Student question: {question}"

    if attachment is None:
        user_content = text
        effort = TUTOR_EFFORT_TEXT
    else:
        user_content = [{"type": "text", "text": text}, _attachment_part(*attachment)]
        effort = TUTOR_EFFORT_IMAGE

    return dict(
        model=TUTOR_MODEL,
        max_tokens=TUTOR_MAX_TOKENS,
        reasoning={"effort": effort},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
    )


def _usage(usage) -> dict:
    details = getattr(usage, "prompt_tokens_details", None)
    return {
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "cache_read_tokens": getattr(details, "cached_tokens", None) if details else None,
    }


def _label(source: str, profile: dict) -> str:
    if source == SOURCE_INDEX:
        return INDEX_LABEL.format(source=profile["source_name"])
    if source == SOURCE_LLM:
        return profile["general_label"]
    return NONE_LABEL


def _result(question: str, course: str, grade: int | None, subject: str, *, answered: bool,
            answer: str | None, reason: str | None, sources: list[dict], model_used: str | None,
            source: str, label: str, effort: str | None = None, usage: dict | None = None) -> dict:
    return {
        "question": question,
        "course": course,
        "grade": grade,
        "subject": subject,
        "answered": answered,
        "answer": answer,
        "reason": reason,
        "sources": sources,
        "model_used": model_used,
        "reasoning_effort": effort,
        "source": source,
        "label": label,
        "usage": usage or {},
    }


def _refusal(question: str, course: str, grade: int | None, subject: str, reason: str) -> dict:
    return _result(question, course, grade, subject, answered=False, answer=None, reason=reason,
                   sources=[], model_used=None, source=SOURCE_NONE, label=NONE_LABEL)


def _sources(passages: list[dict]) -> list[dict]:
    return [
        {
            "ref": i,
            "source_file": p["source_file"],
            "chunk_index": p["chunk_index"],
            "chapter": p["chapter"],
            "topic": p["topic"],
            "score": p["score"],
        }
        for i, p in enumerate(passages, start=1)
    ]


def _effort(attachment) -> str:
    return TUTOR_EFFORT_IMAGE if attachment is not None else TUTOR_EFFORT_TEXT


def answer_question(
    question: str,
    grade: int | None,
    subject: str,
    course: str = "cbse",
    min_score: float = MIN_RETRIEVAL_SCORE,
    fallback: str = "llm",
    attachment: tuple[bytes, str] | None = None,
) -> dict:
    """Answer a free-form question for a course. Non-streaming.
    attachment: optional (bytes, mime_type) of a student image or PDF, fetched from a resource URL."""
    from tools.tutor_graph import run_tutor  # graph imports helpers from this module

    return run_tutor(question, grade, subject, course=course, min_score=min_score,
                     fallback=fallback, attachment=attachment)


def stream_answer_question(
    question: str,
    grade: int | None,
    subject: str,
    course: str = "cbse",
    min_score: float = MIN_RETRIEVAL_SCORE,
    fallback: str = "llm",
    attachment: tuple[bytes, str] | None = None,
) -> Iterator[dict]:
    """Streaming variant, run through the tutor graph. Yields {"type": "chunk", "text": ...}
    events as text arrives, then one {"type": "done", ...} event with the full result."""
    from tools.tutor_graph import stream_tutor  # graph imports helpers from this module

    yield from stream_tutor(question, grade, subject, course=course, min_score=min_score,
                            fallback=fallback, attachment=attachment)
