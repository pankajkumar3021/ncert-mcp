# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

There is no test suite, linter, formatter, or build step in this repo. Verify changes by running the affected entry point.

Setup (Python 3.11+):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set GOOGLE_API_KEY; config.py raises at import if it is missing
```

Run the MCP server (stdio, FastMCP):

```bash
python src/mcp_server.py
```

Run the REST API (from the repo root; `src/api.py` inserts `src/` on `sys.path`):

```bash
uvicorn src.api:app --reload --port 8000    # docs at /docs
```

Data pipeline, in order (each step is idempotent and skips finished work):

```bash
python src/ingest.py              # download NCERT PDFs -> data/raw/ncert_pdfs/
python src/pipeline.py            # text cache -> chunk -> Gemini tagging -> embed -> SQLite + Qdrant
python src/curriculum_graph.py    # Gemini builds prerequisite edges per subject -> curriculum_edges
```

Quick checks of the tool layer without MCP or HTTP: import the function from `src/tools/*.py` (the modules expect `src/` on `sys.path` and a populated `data/` directory for anything that touches SQLite or Qdrant).

## Architecture

**Shared data layer.** `src/config.py` holds all paths, model names, and secrets (loaded from `.env`). Everything lives under `data/` (gitignored): raw PDFs, a plain-text cache, `content.db` (SQLite), and `qdrant/` (embedded vector store). `src/db.py` owns the schema (`content_chunks`, `content_items`, `curriculum_edges`, `question_bank`, `user_usage`) and `get_db()` / `get_qdrant()`. SQLite is used as a stand-in for a future PostgreSQL schema, so keep SQL portable.

**Offline ingestion.** `ingest.py` → `text_cache.py` (PDF to text) → `pipeline.py` (chunk at 512 tokens with 64 overlap, tag each chunk with Bloom's level, topic, and difficulty using `GEMINI_MODEL` (2.5 Pro), embed with `gemini-embedding-001` at 3072 dimensions, write to SQLite and Qdrant). `curriculum_graph.py` then runs one Gemini call per subject over the stored topics to write prerequisite edges. These scripts are one-time or batch jobs, not request-path code.

**Two front ends over one tool layer.** `src/tools/` holds the actual logic, and `src/mcp_server.py` and `src/api.py` are thin wrappers that register each function as a tool (MCP, `@mcp.tool()`) or as a route (FastAPI). Both import the same functions, so a new capability is added in `tools/`, then wired into both wrappers. The MCP side returns JSON strings. The API side streams SSE for `/explain` and `/question` using the `stream_*` generators in `tools/generation.py`.

- `tools/filesystem.py`: textbook access and BM25 search over chapter text, with no database needed. Chapter catalogue constants (`NCERT_TEXTBOOK_CHAPTERS`, `CHAPTER_TITLES`) live here.
- `tools/database.py`: semantic search over Qdrant. Each hit is annotated with `highlight` and pre-filled `actions` payloads that the client passes straight into other endpoints.
- `tools/generation.py`: explanations and single questions, grounded in RAG chunks. Output depends on grade stage (`_stage_config`: Middle for 6–8, Secondary for 9–10, Higher Secondary for 11–12). Visuals are chosen per topic (`_classify_visuals`), then a concept map or process flow is generated.
- `tools/question_paper.py`: builds CBSE-pattern papers from `EXAM_TEMPLATES`. It first tries to reuse questions from `question_bank` (`_pull_from_bank`) and only generates the rest (`_generate_one`), saving new ones back to the bank. Bloom's distribution is enforced per template.
- `tools/graph.py`: prerequisite lookup and ordered learning paths over `curriculum_edges`.

**Request path in the API.** Protected endpoints go through `auth.py` (Supabase JWT validation with a 5-minute in-memory token cache), then `usage.py` (per-user daily quotas in `user_usage`: explain 20, question 30, question_paper 5, search 100). The MCP server has no auth or quota layer. Live generation uses `GEMINI_MODEL_FAST` (2.0 Flash), not the pipeline model.

**Deployment.** `.github/workflows/deploy.yml` runs on push to the `production` branch. It copies `src/`, `requirements.txt`, and `examples/` to a VM, rebuilds the venv, writes `.env` from GitHub secrets, and restarts the `ncert-mcp` systemd service. `data/` is not deployed by CI; it is already on the VM. `src/watchdog.sh` is a separate zsh script that restarts `pipeline.py` if the chunk count stops growing.

## Gotchas

- Importing anything under `src/` requires `GOOGLE_API_KEY`. Import errors about the key are expected without `.env`.
- Chapter and topic data is keyed by grade/subject strings and chapter numbers. A new subject needs entries in the `filesystem.py` constants first, then a re-run of the three pipeline scripts (idempotent).
- `CLAUDE.md` is listed in `.gitignore`, so this file is not committed.
