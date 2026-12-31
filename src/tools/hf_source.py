"""
Hugging Face dataset source (KadamParth/NCERT_*), used alongside the RAG index.

NOT NCERT text. Every dataset here holds generated explanations and Q&A pairs,
with no chapter references and no stated licence on the dataset cards. Results
must be labelled as dataset-grounded, never as NCERT text.

Each dataset is loaded lazily, one passage per topic (explanation + its Q&A
pairs), and ranked with BM25 over topic + explanation text. Results use the
same keys as tools.database.search_content.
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

SOURCE_ID = "hf"
HF_BASE = "https://huggingface.co/datasets/{repo}/resolve/main/{csv}"
CACHE_DIR = DATA / "eval" / "hf"
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# (grade, subject) -> (repo, csv file). Subject keys are lowercase, no spaces.
REGISTRY: dict[tuple[int, str], tuple[str, str]] = {
    (6, "science"): ("KadamParth/NCERT_Science_6th", "Science_6th_Cleaned.csv"),
    (7, "science"): ("KadamParth/NCERT_Science_7th", "Science_7th_Cleaned.csv"),
    (8, "science"): ("KadamParth/NCERT_Science_8th", "Science_8th_Cleaned.csv"),
    (9, "science"): ("KadamParth/NCERT_Science_9th", "Science_9th_Cleaned.csv"),
    (10, "science"): ("KadamParth/NCERT_Science_10th", "Science_10th_Cleaned.csv"),
    (6, "social_studies"): ("KadamParth/NCERT_Social_Studies_6th", "Social_Studies_6th_Cleaned.csv"),
    (7, "social_studies"): ("KadamParth/NCERT_Social_Studies_7th", "Social_Studies_7th_Cleaned.csv"),
    (8, "social_studies"): ("KadamParth/NCERT_Social_Studies_8th", "Social_Studies_8th_Cleaned.csv"),
    (9, "social_studies"): ("KadamParth/NCERT_Social_Studies_9th", "Social_Studies_9th_Cleaned.csv"),
    (10, "social_studies"): ("KadamParth/NCERT_Social_Studies_10th", "Social_Studies_10th_Cleaned.csv"),
    (11, "physics"): ("KadamParth/NCERT_Physics_11th", "Physics_11th_Cleaned.csv"),
    (12, "physics"): ("KadamParth/NCERT_Physics_12th", "Physics_12th_Cleaned.csv"),
    (11, "chemistry"): ("KadamParth/NCERT_Chemistry_11th", "Chemsitry_11th_Cleaned.csv"),
    (12, "chemistry"): ("KadamParth/NCERT_Chemistry_12th", "Chemsitry_12th_Cleaned.csv"),
    (11, "biology"): ("KadamParth/NCERT_Biology_11th", "Biology_11th_Cleaned.csv"),
    (12, "biology"): ("KadamParth/NCERT_Biology_12th", "Biology_12th_Cleaned.csv"),
    (11, "accountancy"): ("KadamParth/NCERT_Accounting_11th", "Accountancy_11th_Cleaned.csv"),
    (12, "accountancy"): ("KadamParth/NCERT_Accounting_12th", "Accountancy_12th_Cleaned.csv"),
    (11, "business_studies"): ("KadamParth/NCERT_Business_Studies_11th", "Business_Studies_11th_Cleaned.csv"),
    (12, "business_studies"): ("KadamParth/NCERT_Business_Studies_12th", "Business_Studies_12th_Cleaned.csv"),
    (11, "economics"): ("KadamParth/NCERT_Economics_11th", "Economics_11th_Cleaned.csv"),
    (12, "economics"): ("KadamParth/NCERT_Economics_12th", "Economics_12th_Cleaned.csv"),
    (11, "history"): ("KadamParth/NCERT_History_11th", "History_11th_Cleaned.csv"),
    (12, "history"): ("KadamParth/NCERT_History_12th", "History_12th_Cleaned.csv"),
    (11, "geography"): ("KadamParth/NCERT_Geography_11th", "Geography_11th_Cleaned.csv"),
    (12, "geography"): ("KadamParth/NCERT_Geography_12th", "Geography_12th_Cleaned.csv"),
    (11, "political_science"): ("KadamParth/NCERT_Political_Science_11th", "Political_Science_11th_Cleaned.csv"),
    (12, "political_science"): ("KadamParth/NCERT_Political_Science_12th", "Political_Science_12th_Cleaned.csv"),
    (11, "sociology"): ("KadamParth/NCERT_Socialogy_11th", "Socialogy_11th_Cleaned.csv"),
    (12, "sociology"): ("KadamParth/NCERT_Socialogy_12th", "Socialogy_12th_Cleaned.csv"),
    (11, "psychology"): ("KadamParth/NCERT_Psychology_11th", "Psychology_11th_Cleaned.csv"),
    (12, "psychology"): ("KadamParth/NCERT_Psychology_12th", "Psychology_12th_Cleaned.csv"),
}

# Topics never returned, per dataset. Class 8 Social Studies: out of the 2026-27
# syllabus, non-Indian context, or possibly from the removed judiciary revision.
# Source: data/eval/class8_social_science_topics_by_chapter.yml review lists.
EXCLUDED_TOPICS: dict[str, frozenset[str]] = {
    "KadamParth/NCERT_Social_Studies_8th": frozenset({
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
    }),
}


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def supported(grade: int, subject: str) -> bool:
    return (grade, subject.lower().replace(" ", "_")) in REGISTRY


def _ensure_csv(repo: str, csv_name: str) -> Path:
    path = CACHE_DIR / repo.split("/")[1] / csv_name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = HF_BASE.format(repo=repo, csv=csv_name)
        tmp = path.with_suffix(".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=300.0) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for part in r.iter_bytes():
                    f.write(part)
        tmp.rename(path)
    return path


@lru_cache(maxsize=None)
def _index(grade: int, subject_key: str) -> tuple[list[dict], BM25Okapi]:
    repo, csv_name = REGISTRY[(grade, subject_key)]
    excluded = EXCLUDED_TOPICS.get(repo, frozenset())
    csv.field_size_limit(10**9)
    topics: dict[str, dict] = {}
    with open(_ensure_csv(repo, csv_name), encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row.get("Topic") or "").strip()
            if not key or key in excluded:
                continue
            entry = topics.setdefault(key, {
                "topic": key,
                "subject": (row.get("subject") or "").strip(),
                "explanation": (row.get("Explanation") or "").strip(),
                "qa": [],
            })
            q = (row.get("Question") or "").strip()
            a = (row.get("Answer") or "").strip()
            if q:
                entry["qa"].append((q, a))

    passages = []
    for i, entry in enumerate(topics.values()):
        qa_text = "\n".join(f"Q: {q}\nA: {a}" for q, a in entry["qa"])
        passages.append({
            "source_file": f"hf:{repo}",
            "chunk_index": i,
            "grade": grade,
            "subject": entry["subject"],
            "chapter": 0,  # the datasets have no chapter references
            "topic": entry["topic"],
            "text": f"{entry['explanation']}\n\n{qa_text}",
        })
    bm25 = BM25Okapi([_tokens(p["topic"] + " " + p["text"]) for p in passages])
    return passages, bm25


def search(query: str, grade: int, subject: str, top_k: int = 4) -> list[dict]:
    """BM25 search over one dataset chosen by (grade, subject). Empty if unsupported."""
    key = subject.lower().replace(" ", "_")
    if (grade, key) not in REGISTRY:
        return []
    passages, bm25 = _index(grade, key)
    scores = bm25.get_scores(_tokens(query))
    ranked = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)
    results = []
    for i in ranked:
        if scores[i] <= 0:
            break
        results.append({**passages[i], "score": round(float(scores[i]), 4)})
        if len(results) == top_k:
            break
    return results
