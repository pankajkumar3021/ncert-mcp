"""
All model calls in this project go through OpenRouter (OpenAI-compatible API).

  generate(...)         one text completion, optionally JSON mode
  generate_stream(...)  the same, yielding text pieces as they arrive
  embed(texts)          embeddings for ingestion and query, EMBED_DIM floats each

Models are set in config.py (LLM_MODEL_FAST, LLM_MODEL_TAG, EMBED_MODEL).
"""

import sys
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).parent))

from openai import OpenAI

from config import (
    EMBED_DIM,
    EMBED_MODEL,
    LLM_MODEL_FAST,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
)

_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        if not OPENROUTER_API_KEY:
            raise EnvironmentError("OPENROUTER_API_KEY is not set (add it to .env)")
        _client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)
    return _client


def _kwargs(prompt: str, model: str, temperature: float, json_mode: bool, max_tokens: int | None) -> dict:
    kw = dict(model=model, messages=[{"role": "user", "content": prompt}], temperature=temperature)
    if json_mode:
        kw["response_format"] = {"type": "json_object"}
    if max_tokens:
        kw["max_tokens"] = max_tokens
    return kw


def generate(prompt: str, model: str = LLM_MODEL_FAST, temperature: float = 0.2,
             json_mode: bool = False, max_tokens: int | None = None) -> str:
    response = client().chat.completions.create(**_kwargs(prompt, model, temperature, json_mode, max_tokens))
    return response.choices[0].message.content or ""


def generate_stream(prompt: str, model: str = LLM_MODEL_FAST, temperature: float = 0.2,
                    json_mode: bool = False, max_tokens: int | None = None) -> Iterator[str]:
    stream = client().chat.completions.create(
        **_kwargs(prompt, model, temperature, json_mode, max_tokens), stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts. Returned vectors are in input order."""
    response = client().embeddings.create(model=EMBED_MODEL, input=texts, dimensions=EMBED_DIM)
    return [d.embedding for d in sorted(response.data, key=lambda d: d.index)]


def embed_one(text: str) -> list[float]:
    return embed([text])[0]
