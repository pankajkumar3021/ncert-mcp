"""
Content pipeline: Source → chunk → tag (optional, LLM) → embed → SQLite (content, sqlite-vec, FTS5).

Sources are pluggable (see src/ingestion/). Each Document carries its course,
so NCERT, Hugging Face datasets, question banks and exam prep can share one store.

Usage:
  python pipeline.py                                  # NCERT text cache (default)
  python pipeline.py --sources ncert_text --grades 7 8
  python pipeline.py --sources hf_dataset --subject "Social Studies"
  python pipeline.py --sources ncert_text --limit 3   # testing

New sources that need settings (e.g. a question SQLite database) are built in
code and passed to run_pipeline(), see ingestion/sqlite_questions.py.

Cost: all calls go through OpenRouter; check per-model prices before a full run.
"""

import argparse
import json
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Iterable

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn

sys.path.insert(0, str(Path(__file__).parent))

from config import LLM_MODEL_TAG
from llm import embed_one, generate
from db import get_db, init_db, load_vec
from ingestion.base import Document, Source
from ingestion.ncert_text import CODE_TO_BOOK, parse_cache_filename  # noqa: F401 (re-exported)
from ingestion.registry import get_source

console = Console()


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(text: str, max_tokens: int = 512, overlap: int = 64) -> list[str]:
    """Split text into overlapping chunks, respecting paragraph boundaries."""
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    chunks: list[str] = []
    current: list[int] = []

    for para in paragraphs:
        para_tokens = enc.encode(para)
        if current and len(current) + len(para_tokens) > max_tokens:
            chunks.append(enc.decode(current))
            current = current[-overlap:]
        current.extend(para_tokens)
        while len(current) > max_tokens:
            chunks.append(enc.decode(current[:max_tokens]))
            current = current[max_tokens - overlap:]

    if current:
        chunks.append(enc.decode(current))

    return [c for c in chunks if len(c.strip()) > 50]


# ── Tagging ───────────────────────────────────────────────────────────────────

_DEFAULT_TAG = {"bloom_level": "understand", "topic": "General content", "difficulty": "medium"}


def _call_with_retry(fn, max_retries: int = 4):
    """Call fn(), retrying on rate-limit / server errors with exponential backoff."""
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            is_retryable = any(code in msg for code in ("429", "500", "503", "RESOURCE_EXHAUSTED"))
            if is_retryable and attempt < max_retries - 1:
                wait = 2 ** (attempt + 2)  # 4s, 8s, 16s, 32s
                console.print(f"[yellow]  Rate limit / server error, retrying in {wait}s...[/yellow]")
                time.sleep(wait)
            else:
                raise


def tag_chunks(chunks: list[str], level: str, subject: str) -> list[dict]:
    """Tag a batch of chunks using the LLM (JSON output).

    level is free text: a grade ("8"), an exam ("JEE Main"), or any audience label.
    """
    numbered = "\n\n".join(f"[{i+1}] {c[:600]}" for i, c in enumerate(chunks))
    prompt = (
        f"Level: {level}, Subject: {subject}\n\n"
        f"For each numbered chunk of study material, return a JSON array with one object per chunk.\n"
        f"Each object must have:\n"
        f"  bloom_level: one of remember|understand|apply|analyse|evaluate|create\n"
        f"  topic: the concept covered (5-10 words)\n"
        f"  difficulty: one of easy|medium|hard\n\n"
        f"Chunks:\n{numbered}\n\n"
        f"Return ONLY a JSON array, no explanation."
    )
    try:
        resp_text = _call_with_retry(lambda: generate(
            prompt, model=LLM_MODEL_TAG, temperature=0.2, json_mode=True,
        ))
        tags = json.loads(resp_text)
        if isinstance(tags, dict):
            tags = next(iter(tags.values())) if tags else []
        if not isinstance(tags, list):
            raise ValueError("Expected JSON array")
        while len(tags) < len(chunks):
            tags.append(_DEFAULT_TAG.copy())
        return tags[: len(chunks)]
    except Exception as e:
        console.print(f"[yellow]  Tagging failed: {e} — using defaults[/yellow]")
        return [_DEFAULT_TAG.copy() for _ in chunks]


# ── Embedding ─────────────────────────────────────────────────────────────────

def _serialize(vec: list[float]) -> bytes:
    import struct
    return struct.pack(f"{len(vec)}f", *vec)


def embed_text(text: str) -> list[float]:
    return _call_with_retry(lambda: embed_one(text))


# ── Per-document processing ───────────────────────────────────────────────────

def stored_source_id(doc: Document) -> str:
    """Globally unique id stored in content_chunks.source_file.

    NCERT keeps its plain filename so existing rows still match. Other courses
    are prefixed with their course name, so ids from different sources cannot
    collide under the UNIQUE(source_file, chunk_index) constraint.
    """
    return doc.source_file if doc.course == "ncert" else f"{doc.course}:{doc.source_file}"


def already_processed(source_id: str) -> bool:
    with get_db() as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM content_chunks WHERE source_file = ?",
            (source_id,),
        ).fetchone()
        return row[0] > 0


def process_document(doc: Document) -> int:
    """Chunk, tag (if requested), embed and store one document. Returns chunk count."""
    source_id = stored_source_id(doc)
    if already_processed(source_id):
        return 0

    chunks = chunk_text(doc.text)
    if not chunks and doc.text.strip():
        # chunk_text drops fragments under 50 chars; short items (question-bank rows)
        # must still be stored, as one chunk.
        chunks = [doc.text.strip()]
    if not chunks:
        return 0

    if doc.tag:
        tags: list[dict] = []
        for i in range(0, len(chunks), 5):  # batches of 5 to reduce API calls
            tags.extend(tag_chunks(chunks[i : i + 5], doc.level or str(doc.grade), doc.subject))
            time.sleep(1.5)  # stay inside 60 RPM free-tier limit
    else:
        fallback = {"bloom_level": "understand", "topic": doc.topic or "General content", "difficulty": "medium"}
        tags = [dict(fallback) for _ in chunks]

    stored = 0
    with get_db() as conn:
        for idx, (chunk_str, tag) in enumerate(zip(chunks, tags)):
            try:
                embedding = embed_text(chunk_str)
                time.sleep(0.7)  # ~85 RPM, inside 100 RPM limit
            except Exception as e:
                console.print(f"[yellow]  Embed failed chunk {idx}: {e}[/yellow]")
                continue

            bloom = tag.get("bloom_level", "understand")
            topic = tag.get("topic", "")
            difficulty = tag.get("difficulty", "medium")
            cur = conn.execute(
                """INSERT OR IGNORE INTO content_chunks
                   (source_file, course, level, grade, subject, chapter, chunk_index,
                    text, bloom_level, topic, difficulty)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (source_id, doc.course, doc.level, doc.grade, doc.subject, doc.chapter, idx,
                 chunk_str, bloom, topic, difficulty),
            )
            if cur.rowcount == 0:
                continue  # already stored
            rowid = cur.lastrowid
            conn.execute(
                "INSERT INTO content_vec(rowid, embedding, course, subject, grade, bloom_level) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (rowid, _serialize(embedding), doc.course, doc.subject, doc.grade, bloom),
            )
            conn.execute("INSERT INTO content_fts(rowid, text, topic) VALUES (?, ?, ?)",
                         (rowid, chunk_str, topic))
            stored += 1
    return stored


# ── Main ──────────────────────────────────────────────────────────────────────

def run_pipeline(sources: "Iterable[Source | str]", limit: "int | None" = None, **filters) -> None:
    """Run every source through the pipeline.

    sources: Source instances, or registry names for sources needing no settings.
    filters: passed to each source's iter_documents (e.g. grades=, subjects=).
    """
    init_db()

    resolved = [get_source(s) if isinstance(s, str) else s for s in sources]

    total_chunks = 0
    skipped = 0
    seen = 0

    # Streamed, not loaded up front: question banks can be large.
    with Progress(
        SpinnerColumn(), TextColumn("{task.description}"),
        BarColumn(), TaskProgressColumn(), console=console
    ) as progress:
        task = progress.add_task("Processing...", total=None)
        for src in resolved:
            for doc in src.iter_documents(limit=limit, **filters):
                seen += 1
                progress.update(task, description=f"[cyan]{doc.course} {doc.level} {doc.subject}[/cyan]")
                if already_processed(stored_source_id(doc)):
                    skipped += 1
                else:
                    total_chunks += process_document(doc)
                if limit and seen >= limit:
                    break
                progress.advance(task)
            if limit and seen >= limit:
                break

    if seen == 0:
        console.print("[red]No documents found for the given sources and filters.[/red]")
    console.print(
        f"\n[green]Done.[/green] "
        f"{total_chunks} chunks stored, {skipped} documents skipped (already processed)."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Content pipeline: source → chunk → tag → embed → store")
    parser.add_argument("--sources", nargs="+", default=["ncert_text"],
                        help="Registry source names (default: ncert_text)")
    parser.add_argument("--grades", nargs="+", type=int, help="Limit to these grade numbers")
    parser.add_argument("--subject", nargs="+", help="Limit to these subjects")
    parser.add_argument("--limit", type=int, help="Max documents to process (useful for testing)")
    args = parser.parse_args()
    filters = {}
    if args.grades:
        filters["grades"] = args.grades
    if args.subject:
        filters["subjects"] = args.subject
    run_pipeline(args.sources, limit=args.limit, **filters)
