"""
Phase 2 MCP tools — hybrid search over SQLite (sqlite-vec vectors + FTS5 keywords).

Requires pipeline.py to have been run first to populate the database.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm import embed_one
from db import get_db, load_vec

RRF_K = 60
CANDIDATES = 50


def _embed_query(text: str) -> list[float]:
    return embed_one(text)


def _serialize(vec: list[float]) -> bytes:
    import struct
    return struct.pack(f"{len(vec)}f", *vec)


def _fts_query(text: str) -> "str | None":
    """Turn free text into a safe FTS5 query: quoted terms joined with OR."""
    terms = re.findall(r"\w+", text)[:20]
    return " OR ".join(f'"{t}"' for t in terms) if terms else None


def _rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, rowid in enumerate(ranking):
            scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (k + rank + 1)
    return [rowid for rowid, _ in sorted(scores.items(), key=lambda x: -x[1])]


def search_content(
    query: str,
    grade: "int | None" = None,
    subject: "str | None" = None,
    bloom_level: "str | None" = None,
    top_k: int = 8,
    course: "str | None" = None,
) -> list[dict]:
    """Hybrid search: vector (sqlite-vec) and keyword (FTS5) rankings fused with RRF.

    course: restrict to one course ("ncert", "ncert_hf", "neet", ...). None = all courses.
    """
    embedding = _embed_query(query)

    # Metadata filters, applied to both the vector table and the chunk table
    vec_where, vec_params = [], []
    chunk_where, chunk_params = [], []
    for col, val, is_meta in [("course", course, True), ("grade", grade, True),
                              ("subject", subject, True), ("bloom_level", bloom_level, True)]:
        if val is None or val == "":
            continue
        vec_where.append(f"AND {col} = ?")
        vec_params.append(val)
        chunk_where.append(f"AND c.{col} = ?")
        chunk_params.append(val)

    with get_db() as conn:
        vec_rows = conn.execute(
            "SELECT rowid FROM content_vec WHERE embedding MATCH ? AND k = ? "
            + " ".join(vec_where) + " ORDER BY distance",
            [_serialize(embedding), CANDIDATES, *vec_params],
        ).fetchall()
        vector_ranking = [r[0] for r in vec_rows]

        keyword_ranking: list[int] = []
        fts = _fts_query(query)
        if fts:
            kw_rows = conn.execute(
                "SELECT f.rowid FROM content_fts f JOIN content_chunks c ON c.id = f.rowid "
                "WHERE content_fts MATCH ? " + " ".join(chunk_where)
                + " ORDER BY bm25(content_fts) LIMIT ?",
                [fts, *chunk_params, CANDIDATES],
            ).fetchall()
            keyword_ranking = [r[0] for r in kw_rows]

        fused = _rrf([vector_ranking, keyword_ranking])[:top_k]
        if not fused:
            return []
        placeholders = ",".join("?" * len(fused))
        rows = {
            r["id"]: r for r in conn.execute(
                f"SELECT id, text, grade, subject, chapter, chunk_index, bloom_level, topic, "
                f"difficulty, source_file FROM content_chunks WHERE id IN ({placeholders})",
                fused,
            ).fetchall()
        }

    scores = {rid: 1.0 / (RRF_K + i + 1) for i, rid in enumerate(fused)}
    results = []
    for rid in fused:
        row = rows.get(rid)
        if row is None:
            continue
        grade_v = row["grade"]
        subject_v = row["subject"]
        topic = row["topic"] or query
        bloom = row["bloom_level"] or "understand"
        diff = row["difficulty"] or "medium"
        chapter = row["chapter"]

        highlight = (
            f"Grade {grade_v} {subject_v} · Chapter {chapter} · "
            f"Topic: {topic} · {bloom.capitalize()} · {diff}"
        )
        actions = {
            "explain":       {"grade": grade_v, "subject": subject_v, "topic": topic},
            "question":      {"grade": grade_v, "subject": subject_v, "topic": topic,
                              "bloom_level": bloom, "difficulty": diff},
            "learning_path": {"grade": grade_v, "subject": subject_v, "topic": topic},
        }
        results.append({
            "score":       round(scores[rid], 4),
            "grade":       grade_v,
            "subject":     subject_v,
            "chapter":     chapter,
            "chunk_index": row["chunk_index"],
            "bloom_level": bloom,
            "topic":       topic,
            "difficulty":  diff,
            "highlight":   highlight,
            "actions":     actions,
            "text":        row["text"],
            "source_file": row["source_file"],
        })
    return results


def get_curriculum_map(grade: int, subject: str) -> dict:
    """Return topics and Bloom's distribution across chapters from the DB."""
    with get_db() as conn:
        rows = conn.execute(
            """SELECT chapter, topic, bloom_level, COUNT(*) as chunk_count
               FROM content_chunks
               WHERE grade=? AND subject=?
               GROUP BY chapter, topic, bloom_level
               ORDER BY chapter, topic""",
            (grade, subject),
        ).fetchall()

    if not rows:
        return {
            "grade": grade,
            "subject": subject,
            "chapters": [],
            "note": "No data found. Run pipeline.py first to populate the database.",
        }

    chapters: dict[int, dict] = {}
    for row in rows:
        ch = row["chapter"]
        if ch not in chapters:
            chapters[ch] = {"chapter": ch, "topics": {}}
        topic = row["topic"] or "General"
        if topic not in chapters[ch]["topics"]:
            chapters[ch]["topics"][topic] = {"bloom_levels": {}}
        chapters[ch]["topics"][topic]["bloom_levels"][row["bloom_level"]] = row["chunk_count"]

    chapter_list = [
        {
            "chapter": ch_num,
            "topics": [
                {"name": t, "bloom_distribution": data["bloom_levels"]}
                for t, data in chapters[ch_num]["topics"].items()
            ],
        }
        for ch_num in sorted(chapters)
    ]

    return {"grade": grade, "subject": subject, "chapters": chapter_list}
