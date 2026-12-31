import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT           = Path(__file__).parent.parent
DATA           = ROOT / "data"
NCERT_PDF_DIR  = DATA / "raw" / "ncert_pdfs"
PROCESSED      = DATA / "processed"
TEXT_CACHE_DIR = PROCESSED / "text_cache"

# ── Models (all via OpenRouter; see tools/llm.py) ─────────────────────────────
LLM_MODEL_FAST = "qwen/qwen3.8-flash"        # live explain / question / paper generation
LLM_MODEL_TAG  = "qwen/qwen3.8-flash"        # pipeline tagging and curriculum graph (one-time batch)
EMBED_MODEL    = "openai/text-embedding-3-large"  # embeddings for ingestion and query
EMBED_DIM      = 3072                        # must match db.VECTOR_DIM

# ── Tutor answers via OpenRouter (free-form Q&A, explain, image questions) ────
# Reads OPENROUTER_API_KEY from env (.env). Model and effort are set here, not per request.
OPENROUTER_API_KEY      = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL     = "https://openrouter.ai/api/v1"
TUTOR_MODEL             = "qwen/qwen3.8-flash"
TUTOR_EFFORT_TEXT       = "low"     # general chat / text questions
TUTOR_EFFORT_IMAGE      = "medium"  # student uploaded an image (worksheet, diagram, working)
TUTOR_MAX_TOKENS        = 4000

# ── Pipeline ──────────────────────────────────────────────────────────────────
CHUNK_SIZE_TOKENS    = 512
CHUNK_OVERLAP_TOKENS = 64

# ── Supabase (Auth) ───────────────────────────────────────────────────────────
SUPABASE_URL              = os.environ.get("SUPABASE_URL", "")
SUPABASE_ANON_KEY         = os.environ.get("SUPABASE_ANON_KEY", "")
SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")

# ── Resource URLs (student images and PDFs fetched by the server) ─────────────
RESOURCE_HOST_ALLOWLIST   = {h.strip().lower() for h in os.environ.get("RESOURCE_HOST_ALLOWLIST", "").split(",") if h.strip()}
RESOURCE_MAX_BYTES        = 10 * 1024 * 1024
RESOURCE_TIMEOUT_SECONDS  = 10

# ── API security ──────────────────────────────────────────────────────────────
# Interactive docs are off unless explicitly enabled; they are not public routes.
API_DOCS_ENABLED = os.environ.get("API_DOCS_ENABLED", "").lower() in ("1", "true", "yes")
