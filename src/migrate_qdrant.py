"""
One-off migration: copy vectors from the old Qdrant store into sqlite-vec, and
build the FTS5 keyword index from content_chunks.text.

Vectors are copied, not re-embedded, so no model quota is used. The Qdrant
folder is only read, never changed.

Usage (from src/):
  python migrate_qdrant.py                 # uses data/qdrant
  python migrate_qdrant.py --qdrant /path  # custom Qdrant folder
  python migrate_qdrant.py --dry-run       # count only

Safe to rerun: rows already present in content_vec / content_fts are skipped.
"""

import argparse
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import DATA
from db import DB_PATH, get_db, init_db

QDRANT_COLLECTION = "content_chunks"  # collection name used by the old Qdrant store

DEFAULT_QDRANT = DATA / "qdrant"


def _serialize(vec) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def migrate(qdrant_path: Path, dry_run: bool = False) -> dict:
    from qdrant_client import QdrantClient

    init_db()
    qc = QdrantClient(path=str(qdrant_path))
    stats = {"points_seen": 0, "vectors_copied": 0, "no_match": 0, "already_present": 0}
    try:
        offset = None
        while True:
            points, offset = qc.scroll(
                collection_name=QDRANT_COLLECTION, limit=500, offset=offset,
                with_payload=True, with_vectors=True,
            )
            with get_db() as conn:
                for pt in points:
                    stats["points_seen"] += 1
                    p = pt.payload or {}
                    row = conn.execute(
                        "SELECT id, course, grade, subject, bloom_level FROM content_chunks "
                        "WHERE source_file = ? AND chunk_index = ?",
                        (p.get("source_file"), p.get("chunk_index")),
                    ).fetchone()
                    if row is None:
                        stats["no_match"] += 1
                        continue
                    exists = conn.execute("SELECT 1 FROM content_vec WHERE rowid = ?", (row["id"],)).fetchone()
                    if exists:
                        stats["already_present"] += 1
                        continue
                    if dry_run:
                        stats["vectors_copied"] += 1
                        continue
                    conn.execute(
                        "INSERT INTO content_vec(rowid, embedding, course, subject, grade, bloom_level) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (row["id"], _serialize(pt.vector), row["course"], row["subject"],
                         row["grade"], row["bloom_level"]),
                    )
                    stats["vectors_copied"] += 1
            if offset is None:
                break
    finally:
        qc.close()

    if not dry_run:
        with get_db() as conn:
            missing = conn.execute(
                "SELECT id, text, topic FROM content_chunks "
                "WHERE id NOT IN (SELECT rowid FROM content_fts)"
            ).fetchall()
            conn.executemany("INSERT INTO content_fts(rowid, text, topic) VALUES (?, ?, ?)",
                             [(r["id"], r["text"], r["topic"] or "") for r in missing])
            stats["fts_rows_added"] = len(missing)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Copy Qdrant vectors into sqlite-vec")
    ap.add_argument("--qdrant", type=Path, default=DEFAULT_QDRANT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    print(f"Database: {DB_PATH}")
    print(migrate(args.qdrant, dry_run=args.dry_run))
