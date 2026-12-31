"""
NCERT source: chapter text cached by text_cache.py (data/processed/text_cache/*.txt).

Filenames encode the book and chapter: 'gesc101' = book code 'gesc1', chapter 1.
"""

import sys
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import PROCESSED
from ingestion.base import Document, Source

TEXT_CACHE_DIR = PROCESSED / "text_cache"
COURSE = "ncert"

# Reverse map: book_code → (grade, subject)
CODE_TO_BOOK: dict[str, tuple[int, str]] = {
    "gemh1": (7,  "Mathematics"),   "gesc1": (7,  "Science"),
    "gess1": (7,  "Geography"),     "gess2": (7,  "History"),
    "gess3": (7,  "Civics"),
    "hemh1": (8,  "Mathematics"),   "hesc1": (8,  "Science"),
    "hess2": (8,  "Geography"),     "hess3": (8,  "History"),
    "hess4": (8,  "Civics"),
    "iemh1": (9,  "Mathematics"),   "iesc1": (9,  "Science"),
    "iess1": (9,  "Geography"),     "iess2": (9,  "History"),
    "iess3": (9,  "Civics"),        "iess4": (9,  "Economics"),
    "jemh1": (10, "Mathematics"),   "jesc1": (10, "Science"),
    "jess1": (10, "Geography"),     "jess2": (10, "History"),
    "jess3": (10, "Civics"),        "jess4": (10, "Economics"),
    "kemh1": (11, "Mathematics"),   "keph1": (11, "Physics_1"),
    "keph2": (11, "Physics_2"),     "kech1": (11, "Chemistry_1"),
    "kech2": (11, "Chemistry_2"),   "kebo1": (11, "Biology"),
    "kehs1": (11, "History"),       "kehp1": (11, "Geography_1"),
    "kecs1": (11, "Civics"),
    "lemh1": (12, "Mathematics_1"), "lemh2": (12, "Mathematics_2"),
    "leph1": (12, "Physics_1"),     "leph2": (12, "Physics_2"),
    "lech1": (12, "Chemistry_1"),   "lech2": (12, "Chemistry_2"),
    "lebo1": (12, "Biology"),       "lehs1": (12, "History"),
    "lecs1": (12, "Civics"),
}


def parse_cache_filename(stem: str) -> "tuple[str, int] | None":
    """'gesc101' → ('gesc1', 1). Returns None if unrecognised."""
    if len(stem) < 7:
        return None
    code = stem[:5]
    try:
        chapter = int(stem[5:])
    except ValueError:
        return None
    return (code, chapter) if code in CODE_TO_BOOK else None


class NcertTextSource(Source):
    name = "ncert_text"

    def __init__(self, cache_dir: Path = TEXT_CACHE_DIR):
        self.cache_dir = cache_dir

    def iter_documents(self, grades: "list[int] | None" = None,
                       subjects: "list[str] | None" = None,
                       limit: "int | None" = None, **_) -> Iterator[Document]:
        wanted = [s.lower() for s in subjects] if subjects else None
        count = 0
        for path in sorted(self.cache_dir.glob("*.txt")):
            parsed = parse_cache_filename(path.stem)
            if not parsed:
                continue
            code, chapter = parsed
            grade, subject = CODE_TO_BOOK[code]
            if grades and grade not in grades:
                continue
            if wanted and subject.lower() not in wanted:
                continue
            yield Document(
                course=COURSE,
                source_file=path.name,
                text=path.read_text(encoding="utf-8"),
                subject=subject,
                level=str(grade),
                grade=grade,
                chapter=chapter,
                tag=True,  # the LLM tags bloom level, topic, difficulty
            )
            count += 1
            if limit and count >= limit:
                return
