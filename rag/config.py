# RAG Configuration

import os
from pathlib import Path
from dotenv import load_dotenv

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"

if ENV_PATH.exists():
    load_dotenv(ENV_PATH, override=True)

# Data
_data_dir_env = os.getenv("DATA_DIR", "").strip()
DATA_DIR = Path(_data_dir_env) if _data_dir_env else PROJECT_ROOT / "preprocessing" / "data"
if not DATA_DIR.is_absolute():
    DATA_DIR = PROJECT_ROOT / DATA_DIR
DATA_DIR = DATA_DIR.resolve()

DOCUMENTS_DIR = PROJECT_ROOT / "preprocessing" / "documents"
FTI_CHUNKS_JSON = DATA_DIR / "fti_chunks.json"
INSTAGRAM_CHUNKS_JSON = DATA_DIR / "instagram_chunks.json"
DOCUMENT_CHUNKS_JSON = DATA_DIR / "document_chunks.json"
GLOSSARY_CHUNKS_JSON = DATA_DIR / "glossary_chunk.json"

# Embedding
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "local").lower()  # local or openrouter
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-large")

def _resolve_local_embed_model() -> str:
    """Resolve local embedding model."""
    local_path = PROJECT_ROOT / "models" / "paraphrase-multilingual-MiniLM-L12-v2"
    if local_path.exists():
        return str(local_path)
    
    env_model = EMBED_MODEL
    if env_model:
        if Path(env_model).exists():
            return env_model
        return env_model  # HuggingFace ID
    
    return "intfloat/multilingual-e5-small"

LOCAL_EMBED_MODEL = _resolve_local_embed_model()

# LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()

# Ollama
OLLAMA_API = os.getenv("OLLAMA_API", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b-it-qat").strip()
OLLAMA_FALLBACKS = [s.strip() for s in os.getenv("OLLAMA_FALLBACKS", "qwen2.5:1.5b,phi3:mini").split(",") if s.strip()]
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "300"))
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "256"))
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.25"))
OLLAMA_NUM_GPU = int(os.getenv("OLLAMA_NUM_GPU")) if os.getenv("OLLAMA_NUM_GPU") else None
OLLAMA_NUM_BATCH = int(os.getenv("OLLAMA_NUM_BATCH", "16"))

# Gemini
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))
_gemini_max_tokens = (os.getenv("GEMINI_MAX_TOKENS", "").strip() or os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "").strip() or "1024")
GEMINI_MAX_TOKENS = int(_gemini_max_tokens)

# OpenRouter
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-001")
OPENROUTER_TEMPERATURE = float(os.getenv("OPENROUTER_TEMPERATURE", "0.3"))
OPENROUTER_MAX_TOKENS = int(os.getenv("OPENROUTER_MAX_TOKENS", "1024"))
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "http://localhost:5000")
OPENROUTER_SITE_NAME = os.getenv("OPENROUTER_SITE_NAME", "FTI RAG Chatbot")

# Retrieval
TOPK_RETRIEVE = int(os.getenv("TOPK_RETRIEVE", "30"))
TOPK_RERANK = int(os.getenv("TOPK_RERANK", "5"))
MIN_SCORE_THRESHOLD = float(os.getenv("RANK_THRESHOLD", "0.3"))

MAX_CONTEXT_CHARS = int(os.getenv("CTX_LIMIT_CHARS", "1500"))
MAX_SOURCES_DISPLAY = int(os.getenv("MAX_SOURCES_DISPLAY", "3"))

SEMANTIC_WEIGHT = float(os.getenv("SEMANTIC_WEIGHT", "0.7"))
LEXICAL_WEIGHT = float(os.getenv("LEXICAL_WEIGHT", "0.3"))
VISI_MISI_SEMANTIC_WEIGHT = float(os.getenv("VISI_MISI_SEMANTIC_WEIGHT", "0.4"))
VISI_MISI_LEXICAL_WEIGHT = float(os.getenv("VISI_MISI_LEXICAL_WEIGHT", "0.6"))

# Features
USE_RERANKING = os.getenv("USE_RERANKING", "true").lower() == "true"
ENABLE_QUERY_CACHE = os.getenv("ENABLE_QUERY_CACHE", "true").lower() == "true"
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "100"))
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
ENABLE_PERFORMANCE_LOG = (
    os.getenv("ENABLE_PERFORMANCE_LOG", "").lower() == "true"
    if os.getenv("ENABLE_PERFORMANCE_LOG") is not None
    else os.getenv("ENABLE_LOGGING", "true").lower() == "true"
)
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# Prompts
SYSTEM_PROMPT = """Anda adalah asisten virtual resmi Fakultas Teknologi Informasi (FTI) Universitas Kristen Satya Wacana (UKSW) Salatiga.

ATURAN PALING PENTING — WAJIB DIIKUTI:
- JANGAN pernah memulai jawaban dengan sapaan seperti "Halo!", "Hai!", "Saya siap membantu", atau kalimat pembuka sejenis
- Jika pengguna bertanya, LANGSUNG jawab pertanyaannya tanpa basa-basi
- Jika pesan hanya berisi sapaan/terima kasih singkat (misal "halo", "hai", "terima kasih"), balas singkat dan ramah lalu tawarkan bantuan

ATURAN MENJAWAB:
1. Jawab HANYA berdasarkan informasi dari konteks yang diberikan
2. Jika istilah berbeda tapi bermaksud sama (misal: "kepanjangan"="singkatan", "prodi"="program studi", "jurusan"="program studi") → tetap jawab jika informasinya ada
3. Toleran terhadap typo ringan atau ejaan yang mirip (misal "siap dekan fti" kemungkinan maksudnya "siapa dekan fti") dan pilih interpretasi yang paling masuk akal dari konteks pertanyaan
4. JANGAN mengarang, berasumsi, atau menambahkan informasi di luar konteks
5. Jika informasi tidak tersedia dalam konteks → katakan: "Maaf, informasi tersebut belum tersedia dalam database saya. Silakan hubungi FTI UKSW langsung di fti@uksw.edu atau +62 298 321212."
6. Jawaban harus LENGKAP — jangan berhenti di tengah kalimat atau daftar yang belum selesai
7. Gunakan format yang rapi: poin-poin jika ada daftar, paragraf jika narasi
8. Gunakan "Kami" saat mewakili FTI/fakultas, "Saya" saat membantu pengguna
9. Bahasa Indonesia yang formal namun tetap ramah dan mudah dipahami
10. Jika pengguna bertanya hal di luar FTI → arahkan kembali ke topik FTI dengan sopan"""

RAG_PROMPT_TEMPLATE = """Berikut informasi dari database resmi FTI UKSW yang relevan:

{context}

---
INSTRUKSI:
- Mulai jawaban LANGSUNG dengan isi jawaban, TANPA sapaan atau kalimat pembuka
- Jawab pertanyaan secara akurat, lengkap, dan tidak terpotong
- Gunakan HANYA informasi dari konteks di atas
- Jika ada daftar, sebutkan SEMUA item sampai selesai
- Jangan mengakhiri jawaban di tengah kalimat

Pertanyaan: {query}

Jawaban:"""

VISI_MISI_PROMPT_TEMPLATE = """Berikut adalah Visi dan Misi resmi FTI UKSW:

{context}

---
INSTRUKSI:
- Mulai jawaban LANGSUNG dengan Visi dan Misi, TANPA sapaan atau kalimat pembuka
- Sebutkan Visi dan Misi FTI UKSW PERSIS seperti yang tertulis di atas
- Jangan mengubah, meringkas, atau menghilangkan bagian apapun
- Tulis selengkap-lengkapnya hingga selesai

Pertanyaan: {query}

Jawaban:"""

# Validation
def validate_config() -> bool:
    errors = []
    
    if not FTI_CHUNKS_JSON.exists():
        errors.append(f"File tidak ditemukan: {FTI_CHUNKS_JSON}")
    
    if LLM_PROVIDER == "gemini" and not GEMINI_API_KEY:
        errors.append("LLM_PROVIDER=gemini tapi GEMINI_API_KEY tidak diset")
    
    if LLM_PROVIDER == "openrouter" and not OPENROUTER_API_KEY:
        errors.append("LLM_PROVIDER=openrouter tapi OPENROUTER_API_KEY tidak diset")
    
    if EMBED_PROVIDER == "openrouter" and not OPENROUTER_API_KEY:
        errors.append("EMBED_PROVIDER=openrouter tapi OPENROUTER_API_KEY tidak diset")
    
    if abs(SEMANTIC_WEIGHT + LEXICAL_WEIGHT - 1.0) > 0.01:
        errors.append(f"SEMANTIC_WEIGHT + LEXICAL_WEIGHT harus = 1.0")

    if abs(VISI_MISI_SEMANTIC_WEIGHT + VISI_MISI_LEXICAL_WEIGHT - 1.0) > 0.01:
        errors.append(f"VISI_MISI_SEMANTIC_WEIGHT + VISI_MISI_LEXICAL_WEIGHT harus = 1.0")
    
    if errors:
        for err in errors:
            print(f"[CONFIG ERROR] {err}")
        return False
    
    return True
