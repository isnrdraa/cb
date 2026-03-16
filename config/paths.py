"""
Centralized path definitions untuk seluruh project Chatbot FTI
"""
from pathlib import Path

# Project root = folder div/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ── Data directory ──────────────────────────────────────────
DATA_DIR = PROJECT_ROOT / "preprocessing" / "data"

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
