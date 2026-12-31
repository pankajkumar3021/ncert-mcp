"""
Course profiles for the tutor.

Each course has:
  requires_grade  CBSE courses are graded (Grade 6-12); exam courses use a stage instead.
  retrieval_course  value stored in content_chunks.course that retrieval is filtered to.
                    Exam courses have no corpus yet, so they fall back to general knowledge
                    until a source is loaded under that course key.
  source_name     what the passages are called in prompts and labels.
  persona         who the tutor is talking to and what the exam expects.
  level           answer depth used when no grade-stage config applies.
  general_label   the note a general-knowledge answer must start with.
"""

COURSES: dict[str, dict] = {
    "cbse": {
        "name": "CBSE school (Grades 6-12)",
        "requires_grade": True,
        "retrieval_course": "ncert",
        "source_name": "NCERT",
        "persona": "You are a CBSE tutor.",
        "level": None,
        "general_label": "Note: this answer is from general knowledge, not from NCERT textbook text.",
    },
    "jee": {
        "name": "JEE (Main and Advanced)",
        "requires_grade": False,
        "retrieval_course": "jee",
        "source_name": "JEE question bank",
        "persona": (
            "You are a JEE tutor for students preparing for JEE Main and Advanced "
            "(Physics, Chemistry, Mathematics)."
        ),
        "level": "Answer at JEE problem-solving depth: multi-step, with the key formula or principle named first.",
        "general_label": "Note: this answer is from general knowledge, not checked against JEE papers.",
    },
    "neet": {
        "name": "NEET (UG)",
        "requires_grade": False,
        "retrieval_course": "neet",
        "source_name": "NEET question bank",
        "persona": (
            "You are a NEET tutor for students preparing for NEET UG "
            "(Physics, Chemistry, Biology)."
        ),
        "level": "Answer at NEET depth: precise NCERT-style terminology, and note common confusions.",
        "general_label": "Note: this answer is from general knowledge, not checked against NEET papers.",
    },
    "ssc": {
        "name": "SSC general tracks (CGL, CHSL, MTS)",
        "requires_grade": False,
        "retrieval_course": "ssc",
        "source_name": "SSC question bank",
        "persona": (
            "You are an SSC tutor for CGL, CHSL and MTS candidates. Tier I questions are "
            "fast MCQs on Quantitative Aptitude, Reasoning, English and General Awareness."
        ),
        "level": "Answer in the shortest correct method, favouring quick shortcuts for timed MCQs.",
        "general_label": "Note: this answer is from general knowledge, not checked against SSC papers.",
    },
    "banking": {
        "name": "Banking and RBI (IBPS PO/Clerk, SBI PO, RBI Grade B)",
        "requires_grade": False,
        "retrieval_course": "banking",
        "source_name": "banking question bank",
        "persona": (
            "You are a banking exam tutor for IBPS PO/Clerk, SBI PO and RBI Grade B. "
            "Prelims cover data interpretation, puzzles and reading comprehension; mains "
            "cover caselets, banking and economic awareness, and descriptive English."
        ),
        "level": "Answer with the time-efficient method first, then the policy or banking context where relevant.",
        "general_label": "Note: this answer is from general knowledge, not checked against banking exam papers.",
    },
    "rrb": {
        "name": "Indian Railways non-technical (RRB NTPC and allied)",
        "requires_grade": False,
        "retrieval_course": "rrb",
        "source_name": "RRB question bank",
        "persona": (
            "You are a tutor for RRB NTPC non-technical candidates: arithmetic speed, "
            "basic reasoning and general knowledge with current affairs."
        ),
        "level": "Answer briefly with the arithmetic shortcut, then the one-line general-knowledge fact.",
        "general_label": "Note: this answer is from general knowledge, not checked against RRB papers. Current affairs may be out of date.",
    },
    "defence": {
        "name": "Defence and central services entry (CDS, CAPF, IB ACIO)",
        "requires_grade": False,
        "retrieval_course": "defence",
        "source_name": "defence question bank",
        "persona": (
            "You are a tutor for defence and central-service entry exams (CDS, CAPF, IB ACIO). "
            "Cover the general-ability and general-knowledge sections at the exam's level."
        ),
        "level": "Answer concisely, with the exam-relevant point first.",
        "general_label": "Note: this answer is from general knowledge, not checked against exam papers.",
    },
}


def get_profile(course: str) -> dict:
    if course not in COURSES:
        raise ValueError(f"course must be one of {tuple(COURSES)}")
    return COURSES[course]
