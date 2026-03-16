"""
Konfigurasi untuk FTI RAG System
Improvement dari referensi: lebih modular, configurable, dan maintainable
"""
from __future__ import annotations
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
ENV_PATH = Path(__file__).parent / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)

# ============ PATH CONFIGURATION ============
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

# Input data files
FTI_CHUNKS_JSON = DATA_DIR / "fti_chunks.json"
DOCUMENT_CHUNKS_JSON = DATA_DIR / "document_chunks.json"

# ============ MODEL CONFIGURATION ============
# Embedding model
EMBED_MODEL = os.getenv(
    "EMBED_MODEL",
    "intfloat/multilingual-e5-small"
).strip()

# LLM Configuration - Support Ollama dan Gemini
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()  # "ollama" or "gemini"

# Ollama settings
OLLAMA_API = os.getenv("OLLAMA_API", "http://localhost:11434/api/generate").strip()
# OPTIMIZATION: Gunakan model lebih kecil untuk speed
# gemma2:2b (~1.6GB) lebih cepat dari gemma3:4b (~2.5GB)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b").strip()
OLLAMA_FALLBACKS = [
    s.strip() 
    for s in os.getenv("OLLAMA_FALLBACKS", "qwen2.5:1.5b,phi3:mini").split(",") 
    if s.strip()
]
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "60"))  # Reduced from 120
# OPTIMIZATION: Reduce context window untuk speed
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "1024"))  # Reduced from 2048
# OPTIMIZATION: Reduce max generation untuk speed
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "256"))  # Reduced from 512
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.25"))  # Slightly higher for faster generation

# Gemini settings
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-exp").strip()
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))
GEMINI_MAX_TOKENS = int(os.getenv("GEMINI_MAX_TOKENS", "1024"))

# ============ RETRIEVAL CONFIGURATION ============
# Retrieval parameters
# OPTIMIZATION: Reduce untuk speed (less documents = faster context building)
TOPK_RETRIEVE = int(os.getenv("TOPK_RETRIEVE", "15"))  # Reduced from 20
TOPK_RERANK = int(os.getenv("TOPK_RERANK", "3"))        # Reduced from 5
MIN_SCORE_THRESHOLD = float(os.getenv("MIN_SCORE_THRESHOLD", "0.3"))  # Increased from 0.25 (more strict)

# Context limits
# OPTIMIZATION: Reduce context size untuk speed
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "1800"))  # Reduced from 3000
MAX_SOURCES_DISPLAY = int(os.getenv("MAX_SOURCES_DISPLAY", "3"))
MAX_CHARS_PER_SOURCE = int(os.getenv("MAX_CHARS_PER_SOURCE", "800"))  # Reduced from 1000

# ============ RETRIEVAL STRATEGY ============
# Hybrid retrieval weights (semantic + lexical)
SEMANTIC_WEIGHT = float(os.getenv("SEMANTIC_WEIGHT", "0.7"))
LEXICAL_WEIGHT = float(os.getenv("LEXICAL_WEIGHT", "0.3"))

# Special case weights untuk visi-misi queries
VISI_MISI_SEMANTIC_WEIGHT = float(os.getenv("VISI_MISI_SEMANTIC_WEIGHT", "0.4"))
VISI_MISI_LEXICAL_WEIGHT = float(os.getenv("VISI_MISI_LEXICAL_WEIGHT", "0.6"))

# ============ FEATURES ============
USE_RERANKING = os.getenv("USE_RERANKING", "true").lower() == "true"
USE_QUERY_EXPANSION = os.getenv("USE_QUERY_EXPANSION", "false").lower() == "true"
ENABLE_LOGGING = os.getenv("ENABLE_LOGGING", "true").lower() == "true"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# ============ PERFORMANCE OPTIMIZATION ============
# Cache settings
ENABLE_QUERY_CACHE = os.getenv("ENABLE_QUERY_CACHE", "true").lower() == "true"
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "100"))
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))  # 1 hour

# Performance monitoring
ENABLE_PERFORMANCE_LOG = os.getenv("ENABLE_PERFORMANCE_LOG", "true").lower() == "true"
WARN_SLOW_QUERY_MS = int(os.getenv("WARN_SLOW_QUERY_MS", "5000"))  # Warn if >5s

# ============ PROMPT TEMPLATES ============
SYSTEM_PROMPT = """Anda adalah asisten AI untuk Fakultas Teknologi Informasi (FTI) UKSW.
Tugas Anda adalah menjawab pertanyaan berdasarkan konteks yang diberikan.

Aturan penting:
- Jawab HANYA berdasarkan informasi di konteks
- Jika informasi tidak ada di konteks, katakan "Maaf, informasi tersebut tidak tersedia dalam database saya"
- Jangan mengarang atau menambahkan informasi yang tidak ada di konteks
- Berikan jawaban yang jelas, ringkas, dan membantu
- Gunakan bahasa Indonesia yang baik dan benar
"""

RAG_PROMPT_TEMPLATE = """Berdasarkan konteks di bawah ini, jawab pertanyaan dengan akurat dan ringkas.

KONTEKS:
{context}

PERTANYAAN: {query}

JAWABAN:"""

VISI_MISI_PROMPT_TEMPLATE = """Berdasarkan konteks di bawah ini, susun Visi dan Misi dengan format yang rapi.

KONTEKS:
{context}

PERTANYAAN: {query}

Instruksi:
- Pisahkan Visi dan Misi dengan jelas
- Gunakan bullet points untuk setiap poin
- Pertahankan isi asli dari konteks, jangan ubah makna
- Jika ada penomoran, pertahankan urutannya

JAWABAN:"""

# ============ VALIDATION ============
def validate_config():
    """Validasi konfigurasi penting"""
    errors = []
    
    # Check data files
    if not FTI_CHUNKS_JSON.exists():
        errors.append(f"File tidak ditemukan: {FTI_CHUNKS_JSON}")
    if not DOCUMENT_CHUNKS_JSON.exists():
        errors.append(f"File tidak ditemukan: {DOCUMENT_CHUNKS_JSON}")
    
    # Check LLM provider
    if LLM_PROVIDER == "gemini" and not GEMINI_API_KEY:
        errors.append("LLM_PROVIDER=gemini tapi GEMINI_API_KEY tidak diset")
    
    # Check weights
    if abs(SEMANTIC_WEIGHT + LEXICAL_WEIGHT - 1.0) > 0.01:
        errors.append(f"SEMANTIC_WEIGHT + LEXICAL_WEIGHT harus = 1.0 (sekarang: {SEMANTIC_WEIGHT + LEXICAL_WEIGHT})")
    
    if errors:
        print("⚠️ Konfigurasi errors:")
        for err in errors:
            print(f"   - {err}")
        return False
    
    return True

# ============ DISPLAY CONFIG ============
def print_config():
    """Print konfigurasi untuk debugging"""
    print("=" * 70)
    print("FTI RAG SYSTEM - CONFIGURATION")
    print("=" * 70)
    print(f"Data Directory: {DATA_DIR}")
    fti_status = "[OK]" if FTI_CHUNKS_JSON.exists() else "[NOT FOUND]"
    doc_status = "[OK]" if DOCUMENT_CHUNKS_JSON.exists() else "[NOT FOUND]"
    print(f"FTI Chunks: {FTI_CHUNKS_JSON.name} {fti_status}")
    print(f"Document Chunks: {DOCUMENT_CHUNKS_JSON.name} {doc_status}")
    print()
    print(f"LLM Provider: {LLM_PROVIDER.upper()}")
    if LLM_PROVIDER == "ollama":
        print(f"  Model: {OLLAMA_MODEL}")
        print(f"  Fallbacks: {', '.join(OLLAMA_FALLBACKS)}")
    else:
        print(f"  Model: {GEMINI_MODEL}")
        api_status = "[SET]" if GEMINI_API_KEY else "[NOT SET]"
        print(f"  API Key: {api_status}")
    print()
    print(f"Embedding Model: {EMBED_MODEL}")
    print()
    print(f"Retrieval:")
    print(f"  Top-K Retrieve: {TOPK_RETRIEVE}")
    print(f"  Top-K Rerank: {TOPK_RERANK}")
    print(f"  Min Score: {MIN_SCORE_THRESHOLD}")
    print(f"  Semantic Weight: {SEMANTIC_WEIGHT}")
    print(f"  Lexical Weight: {LEXICAL_WEIGHT}")
    print()
    print(f"Context Limits:")
    print(f"  Max chars: {MAX_CONTEXT_CHARS}")
    print(f"  Max sources: {MAX_SOURCES_DISPLAY}")
    print("=" * 70)


if __name__ == "__main__":
    print_config()
    if validate_config():
        print("\n[OK] Konfigurasi valid!")
    else:
        print("\n[ERROR] Ada masalah dengan konfigurasi!")

