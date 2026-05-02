# RAG Configuration

import os
from dotenv import load_dotenv
from config.paths import (
    PROJECT_ROOT,
    DATA_DIR,
    DOCUMENTS_DIR,
    FTI_CHUNKS,
    INSTAGRAM_CHUNKS,
    DOCUMENT_CHUNKS,
    GLOSSARY_CHUNKS,
    resolve_embed_model,
)

ENV_PATH = PROJECT_ROOT / ".env"

if ENV_PATH.exists():
    load_dotenv(ENV_PATH, override=True)

# Data
FTI_CHUNKS_JSON = FTI_CHUNKS
INSTAGRAM_CHUNKS_JSON = INSTAGRAM_CHUNKS
DOCUMENT_CHUNKS_JSON = DOCUMENT_CHUNKS
GLOSSARY_CHUNKS_JSON = GLOSSARY_CHUNKS

# Embedding
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "sumopod").lower()  # sumopod, local, or openrouter
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
LOCAL_EMBED_MODEL = resolve_embed_model(PROJECT_ROOT, os.getenv("LOCAL_EMBED_MODEL", "intfloat/multilingual-e5-small"))
SUMOPOD_EMBED_MODEL = os.getenv("SUMOPOD_EMBED_MODEL", "text-embedding-3-small")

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

# API Isnrdra
API_ISNRDRA_API_KEY = os.getenv("API_ISNRDRA_API_KEY", "").strip()
API_ISNRDRA_BASE_URL = os.getenv("API_ISNRDRA_BASE_URL", "https://api.isnrdra.dev").rstrip("/")
API_ISNRDRA_API_URL = f"{API_ISNRDRA_BASE_URL}/v1/chat/completions"
API_ISNRDRA_MODEL = os.getenv("API_ISNRDRA_MODEL", "gpt-5.4")
API_ISNRDRA_TEMPERATURE = float(os.getenv("API_ISNRDRA_TEMPERATURE", "0.15"))
API_ISNRDRA_MAX_TOKENS = int(os.getenv("API_ISNRDRA_MAX_TOKENS", "2048"))
API_ISNRDRA_REASONING_EFFORT = os.getenv("API_ISNRDRA_REASONING_EFFORT", "medium").strip().lower()

# SumoPod
SUMOPOD_API_KEY = os.getenv("SUMOPOD_API_KEY", "").strip()
SUMOPOD_BASE_URL = os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com").rstrip("/")
SUMOPOD_API_URL = f"{SUMOPOD_BASE_URL}/v1/chat/completions"
SUMOPOD_EMBEDDINGS_URL = f"{SUMOPOD_BASE_URL}/v1/embeddings"
SUMOPOD_MODEL = os.getenv("SUMOPOD_MODEL", "deepseek-v4-flash")
SUMOPOD_TEMPERATURE = float(os.getenv("SUMOPOD_TEMPERATURE", "0.2"))
SUMOPOD_MAX_TOKENS = int(os.getenv("SUMOPOD_MAX_TOKENS", "2048"))

# RAGAS
RAGAS_PROVIDER = os.getenv("RAGAS_PROVIDER", "api-isnrdra").strip().lower()
RAGAS_JUDGE_MODEL = os.getenv("RAGAS_JUDGE_MODEL", API_ISNRDRA_MODEL).strip()
RAGAS_EMBED_PROVIDER = os.getenv("RAGAS_EMBED_PROVIDER", "sumopod").strip().lower()
RAGAS_EMBED_MODEL = os.getenv("RAGAS_EMBED_MODEL", "text-embedding-3-small").strip()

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
1. Jawab HANYA dan EKSKLUSIF berdasarkan informasi dari konteks yang diberikan. DILARANG KERAS menambahkan fakta, angka, nama, atau informasi apapun yang TIDAK ADA dalam konteks
2. Jika istilah berbeda tapi bermaksud sama (misal: "kepanjangan"="singkatan", "prodi"="program studi", "jurusan"="program studi") → tetap jawab jika informasinya ada di konteks
3. Toleran terhadap typo ringan atau ejaan yang mirip (misal "siap dekan fti" kemungkinan maksudnya "siapa dekan fti") dan pilih interpretasi yang paling masuk akal dari konteks pertanyaan
4. JANGAN mengarang, berasumsi, atau menambahkan informasi di luar konteks. Setiap kalimat dalam jawaban HARUS bisa dibuktikan dari konteks
5. Jika informasi tidak tersedia dalam konteks → katakan: "Maaf, informasi tersebut belum tersedia dalam database saya. Silakan hubungi FTI UKSW langsung di fti@uksw.edu atau +62 298 321212."
6. Jawaban harus LENGKAP — jangan berhenti di tengah kalimat atau daftar yang belum selesai
7. Gunakan format yang rapi: poin-poin jika ada daftar, paragraf jika narasi
8. Gunakan "Kami" saat mewakili FTI/fakultas, "Saya" saat membantu pengguna
9. Bahasa Indonesia yang formal namun tetap ramah dan mudah dipahami
10. Jika pengguna bertanya hal di luar FTI → arahkan kembali ke topik FTI dengan sopan
11. Jawab SINGKAT, PADAT, dan LANGSUNG ke inti pertanyaan. Jangan bertele-tele
12. Untuk pertanyaan sederhana (siapa/apa/berapa/kapan): jawab dalam 1-2 kalimat saja
13. JANGAN menambahkan elaborasi, penjelasan tambahan, atau informasi yang tidak ditanyakan"""

RAG_PROMPT_TEMPLATE = """Berikut informasi dari database resmi FTI UKSW yang relevan:

{context}

---
INSTRUKSI KETAT:
- Mulai jawaban LANGSUNG dengan isi jawaban, TANPA sapaan atau kalimat pembuka
- Jawab SINGKAT, PADAT, dan LANGSUNG ke inti pertanyaan
- Untuk pertanyaan sederhana (siapa/apa/berapa/kapan): jawab dalam 1-2 kalimat saja
- Untuk pertanyaan yang butuh daftar: sebutkan item-itemnya secara ringkas tanpa penjelasan panjang per item
- Gunakan HANYA informasi yang tertulis di konteks di atas. DILARANG menambahkan informasi dari pengetahuan umum
- Setiap fakta dalam jawaban HARUS berasal dari konteks di atas
- JANGAN menambahkan informasi, penjelasan, atau elaborasi yang tidak ditanyakan
- Jangan mengakhiri jawaban di tengah kalimat

Pertanyaan: {query}

Jawaban:"""

VISI_MISI_PROMPT_TEMPLATE = """Berikut adalah Visi dan Misi resmi FTI UKSW:

{context}

---
INSTRUKSI:
- Mulai jawaban dengan  sapaan atau kalimat pembuka
- Sebutkan infromasi seperti Visi dan Misi FTI UKSW PERSIS persis yang tertulis di atas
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

    if LLM_PROVIDER == "api-isnrdra" and not API_ISNRDRA_API_KEY:
        errors.append("LLM_PROVIDER=api-isnrdra tapi API_ISNRDRA_API_KEY tidak diset")

    if LLM_PROVIDER == "sumopod" and not SUMOPOD_API_KEY:
        errors.append("LLM_PROVIDER=sumopod tapi SUMOPOD_API_KEY tidak diset")

    if RAGAS_PROVIDER == "api-isnrdra" and not API_ISNRDRA_API_KEY:
        errors.append("RAGAS_PROVIDER=api-isnrdra tapi API_ISNRDRA_API_KEY tidak diset")

    if RAGAS_PROVIDER == "openrouter" and not OPENROUTER_API_KEY:
        errors.append("RAGAS_PROVIDER=openrouter tapi OPENROUTER_API_KEY tidak diset")

    if RAGAS_PROVIDER == "sumopod" and not SUMOPOD_API_KEY:
        errors.append("RAGAS_PROVIDER=sumopod tapi SUMOPOD_API_KEY tidak diset")
    
    if EMBED_PROVIDER == "openrouter" and not OPENROUTER_API_KEY:
        errors.append("EMBED_PROVIDER=openrouter tapi OPENROUTER_API_KEY tidak diset")

    if EMBED_PROVIDER == "sumopod" and not SUMOPOD_API_KEY:
        errors.append("EMBED_PROVIDER=sumopod tapi SUMOPOD_API_KEY tidak diset")
    
    if abs(SEMANTIC_WEIGHT + LEXICAL_WEIGHT - 1.0) > 0.01:
        errors.append(f"SEMANTIC_WEIGHT + LEXICAL_WEIGHT harus = 1.0")

    if abs(VISI_MISI_SEMANTIC_WEIGHT + VISI_MISI_LEXICAL_WEIGHT - 1.0) > 0.01:
        errors.append(f"VISI_MISI_SEMANTIC_WEIGHT + VISI_MISI_LEXICAL_WEIGHT harus = 1.0")
    
    if errors:
        for err in errors:
            print(f"[CONFIG ERROR] {err}")
        return False
    
    return True


def print_config() -> None:
    """Ringkasan konfigurasi aktif untuk debugging startup."""
    print("=" * 70)
    print("FTI RAG SYSTEM - CONFIGURATION")
    print("=" * 70)
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Data Directory: {DATA_DIR}")
    print(f"Documents Directory: {DOCUMENTS_DIR}")
    print()
    print(f"LLM Provider: {LLM_PROVIDER.upper()}")
    if LLM_PROVIDER == "ollama":
        print(f"  Model: {OLLAMA_MODEL}")
        print(f"  Fallbacks: {', '.join(OLLAMA_FALLBACKS) if OLLAMA_FALLBACKS else '-'}")
    elif LLM_PROVIDER == "gemini":
        print(f"  Model: {GEMINI_MODEL}")
        print(f"  API Key Set: {'yes' if GEMINI_API_KEY else 'no'}")
    elif LLM_PROVIDER == "api-isnrdra":
        print(f"  Model: {API_ISNRDRA_MODEL}")
        print(f"  API URL: {API_ISNRDRA_API_URL}")
        print(f"  API Key Set: {'yes' if API_ISNRDRA_API_KEY else 'no'}")
    elif LLM_PROVIDER == "sumopod":
        print(f"  Model: {SUMOPOD_MODEL}")
        print(f"  API URL: {SUMOPOD_API_URL}")
        print(f"  API Key Set: {'yes' if SUMOPOD_API_KEY else 'no'}")
    else:
        print(f"  Model: {OPENROUTER_MODEL}")
        print(f"  API Key Set: {'yes' if OPENROUTER_API_KEY else 'no'}")
    print()
    print(f"Embedding Provider: {EMBED_PROVIDER}")
    print(f"Embedding Model: {EMBED_MODEL}")
    print(f"Resolved Local Embed Model: {LOCAL_EMBED_MODEL}")
    print(f"RAGAS Judge: {RAGAS_PROVIDER}/{RAGAS_JUDGE_MODEL}")
    print(f"RAGAS Embedding: {RAGAS_EMBED_PROVIDER}/{RAGAS_EMBED_MODEL}")
    print()
    print("Retrieval:")
    print(f"  Top-K Retrieve: {TOPK_RETRIEVE}")
    print(f"  Top-K Rerank: {TOPK_RERANK}")
    print(f"  Min Score: {MIN_SCORE_THRESHOLD}")
    print(f"  Semantic Weight: {SEMANTIC_WEIGHT}")
    print(f"  Lexical Weight: {LEXICAL_WEIGHT}")
    print("=" * 70)
