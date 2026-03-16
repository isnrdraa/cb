"""
Centralized path definitions untuk seluruh project Chatbot FTI
"""
import os
from pathlib import Path

# Project root = folder div/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ── Data directory ──────────────────────────────────────────
_data_dir_env = os.getenv("DATA_DIR", "").strip()
DATA_DIR = Path(_data_dir_env) if _data_dir_env else PROJECT_ROOT / "preprocessing" / "data"
if not DATA_DIR.is_absolute():
    DATA_DIR = PROJECT_ROOT / DATA_DIR
DATA_DIR = DATA_DIR.resolve()

# ── Scraper outputs ─────────────────────────────────────────
FTI_SCRAPED     = DATA_DIR / "fti_scraped.json"
INSTAGRAM_POSTS = PROJECT_ROOT / "scrapers" / "data" / "instagram_posts.json"

# ── Preprocessed chunks ─────────────────────────────────────
FTI_CHUNKS          = DATA_DIR / "fti_chunks.json"
INSTAGRAM_CHUNKS    = DATA_DIR / "instagram_chunks.json"
FTI_SECTIONS_CHUNKS = DATA_DIR / "fti_sections_chunks.json"
FTI_PROGRAMS_CHUNKS = DATA_DIR / "fti_programs_chunks.json"
FTI_STAF_CHUNKS     = DATA_DIR / "fti_staf_chunks.json"
FTI_UNDUHAN_CHUNKS  = DATA_DIR / "fti_unduhan_chunks.json"
FTI_BERITA_CHUNKS   = DATA_DIR / "fti_berita_chunks.json"

# ── Documents ────────────────────────────────────────────────
DOCUMENTS_DIR   = PROJECT_ROOT / "preprocessing" / "documents"
DOCUMENT_CHUNKS = DATA_DIR / "document_chunks.json"
GLOSSARY_CHUNKS = DATA_DIR / "glossary_chunk.json"


def resolve_embed_model(project_root: Path | None = None, env_model: str = "") -> str:
    """Resolve local embedding model path or return provider/model ID as-is."""
    root = project_root or PROJECT_ROOT
    local_path = root / "models" / "paraphrase-multilingual-MiniLM-L12-v2"
    if local_path.exists():
        return str(local_path)

    env_model = (env_model or "").strip()
    if env_model:
        env_path = Path(env_model)
        if env_path.exists():
            return str(env_path)
        return env_model

    return "intfloat/multilingual-e5-small"
