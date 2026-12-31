"""
Core types for the ingestion pipeline.

A Source yields Documents. The pipeline does not care where a Document came
from: it chunks (if long), optionally tags, embeds and stores it, keyed by
course. To add a new course or input format, write a Source subclass and
register it in ingestion/registry.py.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class Document:
    """One unit of content to store.

    course       namespace: "ncert", "ncert_hf", "iit_jee", "neet", "govt_job", ...
    source_file  unique id within the course; used to skip already-processed items
    level        free-form audience level: "8", "11", "JEE Main", "SSC CGL", ...
    grade        integer grade for school courses, 0 when not applicable
    subject      subject name as the course uses it
    chapter      chapter number, 0 when not applicable
    topic        topic label if the source already provides one, else ""
    text         content to chunk and embed
    tag          True if the pipeline should run LLM tagging (bloom/topic/difficulty)
    meta         extra fields the source wants kept (stored as JSON in SQLite)
    """

    course: str
    source_file: str
    text: str
    subject: str
    level: str = ""
    grade: int = 0
    chapter: int = 0
    topic: str = ""
    tag: bool = True
    meta: dict = field(default_factory=dict)


class Source(ABC):
    """An input format. Subclasses yield Documents for their content."""

    #: unique registry name, e.g. "ncert_text", "hf_dataset", "sqlite_questions"
    name: str = ""

    @abstractmethod
    def iter_documents(self, **filters) -> Iterator[Document]:
        """Yield Documents. `filters` are source-specific (e.g. grades, subjects, limit)."""
