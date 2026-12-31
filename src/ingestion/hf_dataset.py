"""
Hugging Face source: KadamParth/NCERT_* datasets, one passage per topic.

Generated text, not NCERT. Stored under the course "ncert_hf" so it can be
filtered out or kept apart from real NCERT content. Topics are already labelled
in the dataset, so LLM tagging is skipped.
"""

from typing import Iterator

from ingestion.base import Document, Source
from tools import hf_source

COURSE = "ncert_hf"


class HfDatasetSource(Source):
    name = "hf_dataset"

    def iter_documents(self, grades: "list[int] | None" = None,
                       subjects: "list[str] | None" = None,
                       limit: "int | None" = None, **_) -> Iterator[Document]:
        wanted = {s.lower().replace(" ", "_") for s in subjects} if subjects else None
        count = 0
        for (grade, subject_key), (repo, _csv) in sorted(hf_source.REGISTRY.items()):
            if grades and grade not in grades:
                continue
            if wanted and subject_key not in wanted:
                continue
            passages, _ = hf_source._index(grade, subject_key)
            for p in passages:
                yield Document(
                    course=COURSE,
                    source_file=f"{repo}#{p['chunk_index']}",
                    text=p["text"],
                    subject=p["subject"] or subject_key,
                    level=str(grade),
                    grade=grade,
                    topic=p["topic"],
                    tag=False,
                    meta={"repo": repo},
                )
                count += 1
                if limit and count >= limit:
                    return
