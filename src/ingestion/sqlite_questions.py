"""
SQLite question-bank source, mapped by configuration.

The schema of the question database is not fixed yet, so the table and column
names are supplied in config rather than hard-coded. Each row becomes one
Document: question text plus its answer (and passage, if present).

Config example (fill in once the database schema is known):

    SqliteQuestionSource(
        db_path="/path/to/questions.db",
        table="questions",
        course="iit_jee",
        columns={
            "id": "id",              # unique row key
            "question": "question",  # required
            "answer": "answer",      # optional
            "subject": "subject",    # required
            "level": "exam",         # optional, e.g. "JEE Main", "NEET"
            "topic": "topic",        # optional
            "passage": None,         # optional, None to skip
        },
        tag=False,
    )
"""

import sqlite3
from pathlib import Path
from typing import Iterator

from ingestion.base import Document, Source


class SqliteQuestionSource(Source):
    name = "sqlite_questions"

    def __init__(self, db_path: "str | Path", table: str, course: str,
                 columns: dict, tag: bool = False):
        if "question" not in columns or "subject" not in columns or "id" not in columns:
            raise ValueError("columns must map 'id', 'question' and 'subject'")
        self.db_path = Path(db_path)
        self.table = table
        self.course = course
        self.columns = columns
        self.tag = tag

    def _col(self, key: str) -> "str | None":
        return self.columns.get(key)

    def iter_documents(self, limit: "int | None" = None, **_) -> Iterator[Document]:
        selected = [c for c in self.columns.values() if c]
        sql = f"SELECT {', '.join(selected)} FROM {self.table}"
        if limit:
            sql += f" LIMIT {int(limit)}"
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            for row in conn.execute(sql):
                def get(key: str) -> str:
                    col = self._col(key)
                    value = row[col] if col else None
                    return "" if value is None else str(value).strip()

                question = get("question")
                if not question:
                    continue
                answer = get("answer")
                passage = get("passage")
                parts = [p for p in (passage, question, f"Answer: {answer}" if answer else "") if p]
                yield Document(
                    course=self.course,
                    source_file=f"{self.table}:{get('id')}",
                    text="\n\n".join(parts),
                    subject=get("subject"),
                    level=get("level"),
                    topic=get("topic"),
                    tag=self.tag,
                    meta={"table": self.table},
                )
        finally:
            conn.close()
