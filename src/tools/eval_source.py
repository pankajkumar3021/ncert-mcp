"""
Evaluation grounding source: KadamParth/NCERT_Social_Studies_8th (Hugging Face).

NOT NCERT text — the rows are generated Q&A and explanations, covering Grade 8
Social Studies only, with no chapter references. Use it to exercise the explain
path, never as production content.

Passages are built one per topic (explanation + its Q&A pairs) and ranked with
BM25 over topic + explanation text. Results use the same keys as
tools.database.search_content, so the generation code can use either source.
"""

import csv
import re
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
from rank_bm25 import BM25Okapi

from config import DATA

SOURCE_ID = "hf_ncert_social_studies_8th"
HF_CSV_URL = (
    "https://huggingface.co/datasets/KadamParth/NCERT_Social_Studies_8th"
    "/resolve/main/Social_Studies_8th_Cleaned.csv"
)
CSV_PATH = DATA / "eval" / "Social_Studies_8th_Cleaned.csv"
SOURCE_FILE = "hf:KadamParth/NCERT_Social_Studies_8th"
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Topics never returned: out of the 2026-27 Class 8 Social Science syllabus
# (Nepal, Bhopal, USA/Africa examples, etc.), non-Indian-context topics, and two
# judiciary topics that may come from the removed NCERT revision.
# Source: data/eval/class8_social_science_topics_by_chapter.yml review lists.
EXCLUDED_TOPICS = frozenset({
    "Adivasi Story and Personal Growth",
    "Agricultural Practices in the USA",
    "Basic Arithmetic Operations",
    "Bhopal Gas Tragedy",
    "Classroom Bulletin Board",
    "Classroom Discipline and Consequences",
    "Constitutional Changes in Nepal",
    "Constitutional Powers in Nepal",
    "Constitutional Protection Against Harmful Decisions",
    "Constitutive Rules in Games and Societies",
    "Crowded Spaces",
    "Cultural Perceptions and Stereotypes",
    "Daily Life and Challenges in a Rural African Village",
    "Decision Making and Majority Rule",
    "Decision-Making by Groups of Directors",
    "Delay in Justice Delivery System",
    "Democracy After Abolishing the Monarchy",
    "Democracy and Decision-Making",
    "Democracy in Nepal",
    "Employment After School",
    "Environmental Pollution and Corporate Responsibility",
    "Environmental Pollution and Its Sources",
    "Environmental Science Concepts",
    "Ethical Behavior and Abuse of Power",
    "Expressing Social Issues Through Poetry and Art",
    "Football Rules and Gameplay",
    "Gender Distribution in Classrooms",
    "Hindu Deity Vishnu",
    "Indigo vs. Woad: The Dye Industry in Europe",
    "Industrial Activities and the Great Lakes",
    "Integration of Arts in Education",
    "Judicial Delays and Fundamental Rights",
    "Legal Cases and Articles",
    "Legal Terminology",
    "Misuse of Authority in Democracy",
    "Nepal's Transition to Democracy",
    "Organizations",
    "Peer Pressure and Social Acceptance",
    "Public Health and Water Access in Porto Alegre",
    "Reasons for the Death of Dinosaurs",
    "Secularism in India and the USA",
    "Social and Political Life",
    "Steel Industry and Pittsburgh",
    "Steel Industry and Transportation in Pittsburgh",
    "Sustainable Development Goals (SDGs)",
    "Technology",
    "The Bhopal Gas Tragedy",
    "The Bhopal Gas Tragedy and Corporate Responsibility",
    "The Bhopal Gas Tragedy and Its Aftermath",
    "The Bhopal Gas Tragedy and Its Impact",
    "The Civil Rights Act of 1964",
    "The French Law on Religious Symbols in Schools",
    "The Haitian Revolution and Its Impact on Slavery",
    "The Need for a New Constitution in Nepal",
    "The Pledge of Allegiance and Religious Freedom in the USA",
    "The Pledge of Allegiance and the First Amendment",
    "The Role of the Constitution in Personal Decision-Making",
    "Time Management and Self-Control",
    "Understanding Social and Health-Related Terms",
    "United Nations Development Programme (UNDP)",
    "Unity and Progress",
    "Vehicle Emissions and Air Pollution",
    "Websites and Online Resources",
})


def _ensure_csv() -> Path:
    if not CSV_PATH.exists():
        CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", HF_CSV_URL, follow_redirects=True, timeout=120.0) as r:
            r.raise_for_status()
            with open(CSV_PATH, "wb") as f:
                for part in r.iter_bytes():
                    f.write(part)
    return CSV_PATH


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@lru_cache(maxsize=1)
def _index() -> tuple[list[dict], BM25Okapi]:
    csv.field_size_limit(10**9)
    topics: dict[str, dict] = {}
    with open(_ensure_csv(), encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["Topic"].strip()
            if key in EXCLUDED_TOPICS:
                continue
            entry = topics.setdefault(key, {
                "topic": key,
                "grade": int(row["grade"]),
                "subject": row["subject"].strip(),
                "explanation": row["Explanation"].strip(),
                "qa": [],
            })
            entry["qa"].append((row["Question"].strip(), row["Answer"].strip()))

    passages = []
    for i, entry in enumerate(topics.values()):
        qa_text = "\n".join(f"Q: {q}\nA: {a}" for q, a in entry["qa"])
        passages.append({
            "source_file": SOURCE_FILE,
            "chunk_index": i,
            "grade": entry["grade"],
            "subject": entry["subject"],
            "chapter": 0,  # the dataset has no chapter references
            "topic": entry["topic"],
            "text": f"{entry['explanation']}\n\n{qa_text}",
        })
    bm25 = BM25Okapi([_tokens(p["topic"] + " " + p["text"]) for p in passages])
    return passages, bm25


def search(query: str, grade: int | None = None, subject: str | None = None, top_k: int = 4) -> list[dict]:
    """BM25 search over topics. Returns dicts shaped like search_content results."""
    passages, bm25 = _index()
    scores = bm25.get_scores(_tokens(query))
    ranked = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)

    results = []
    for i in ranked:
        p = passages[i]
        if grade is not None and p["grade"] != grade:
            continue
        if subject and p["subject"].lower() != subject.lower():
            continue
        if scores[i] <= 0:
            break
        results.append({**p, "score": round(float(scores[i]), 4)})
        if len(results) == top_k:
            break
    return results
