# RAG Core Engine

import json
import re
import time
import hashlib
import logging
import threading
from pathlib import Path
from typing import List, Dict, Optional
from collections import OrderedDict
from io import StringIO
from contextlib import redirect_stdout, redirect_stderr

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from rag import config as cfg

# Logger
logger = logging.getLogger(__name__)

# Global State
CORPUS: List[Dict] = []
EMBEDDER: Optional[SentenceTransformer] = None
INDEX: Optional[faiss.Index] = None

# RLock melindungi CORPUS + INDEX dari race condition saat background rebuild
_INDEX_LOCK = threading.RLock()


# Query Cache
class QueryCache:
    """Thread-safe LRU cache dengan TTL."""
    def __init__(self, max_size: int = 100, ttl_seconds: int = 3600):
        self.cache = OrderedDict()
        self.max_size = max_size
        self.ttl = ttl_seconds
        self._lock = threading.Lock()

    def _key(self, query: str) -> str:
        return hashlib.md5(query.lower().strip().encode()).hexdigest()

    def get(self, query: str) -> Optional[Dict]:
        key = self._key(query)
        with self._lock:
            if key in self.cache:
                result, timestamp = self.cache[key]
                if time.time() - timestamp < self.ttl:
                    self.cache.move_to_end(key)
                    return result
                del self.cache[key]
        return None

    def set(self, query: str, result: Dict):
        key = self._key(query)
        with self._lock:
            self.cache[key] = (result, time.time())
            if len(self.cache) > self.max_size:
                self.cache.popitem(last=False)

    def clear(self):
        with self._lock:
            self.cache.clear()

QUERY_CACHE = QueryCache(cfg.CACHE_MAX_SIZE, cfg.CACHE_TTL_SECONDS) if cfg.ENABLE_QUERY_CACHE else None


# Data Loading
def load_chunks(json_path: Path) -> List[Dict]:
    if not json_path.exists():
        return []
    
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            return []
        
        chunks = []
        for item in data:
            if not isinstance(item, dict):
                continue
            
            text = re.sub(r"\s+", " ", item.get("text", "")).strip()
            if len(text) < 15:
                continue
            
            metadata = item.get("metadata", {})
            chunks.append({
                "text": text,
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "source": metadata.get("type", "unknown"),
                "section": metadata.get("section", ""),
                "metadata": metadata,
            })
        
        logger.info(f"Loaded {len(chunks)} chunks from {json_path.name}")
        return chunks
    except Exception as e:
        logger.error(f"Error loading {json_path.name}: {e}")
        return []


def load_all_data() -> List[Dict]:
    fti = load_chunks(cfg.FTI_CHUNKS_JSON)
    ig = load_chunks(cfg.INSTAGRAM_CHUNKS_JSON)
    doc = load_chunks(cfg.DOCUMENT_CHUNKS_JSON)
    glossary = load_chunks(cfg.GLOSSARY_CHUNKS_JSON)
    
    all_chunks = fti + ig + doc + glossary
    logger.info(f"Total: {len(all_chunks)} chunks (FTI:{len(fti)}, IG:{len(ig)}, Doc:{len(doc)}, Glossary:{len(glossary)})")
    return all_chunks


# Embedding & Indexing

# Cache dimension
EMBED_DIM: Optional[int] = None


def get_openrouter_embeddings(texts: List[str], batch_size: int = 50) -> np.ndarray:
    """Get OpenRouter embeddings."""
    import requests
    global EMBED_DIM
    
    if not cfg.OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not set for embeddings")
    
    headers = {
        "Authorization": f"Bearer {cfg.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": cfg.OPENROUTER_SITE_URL,
        "X-Title": cfg.OPENROUTER_SITE_NAME,
    }
    
    all_embeddings = []
    
    # Process in batches
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        
        payload = {
            "model": cfg.EMBED_MODEL,
            "input": batch,
            "encoding_format": "float"
        }
        
        try:
            response = requests.post(
                cfg.OPENROUTER_EMBEDDINGS_URL,
                headers=headers,
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            
            data = response.json()
            
            # Extract embeddings from response
            if "data" in data:
                # Sort by index to ensure correct order
                sorted_data = sorted(data["data"], key=lambda x: x["index"])
                batch_embeddings = [item["embedding"] for item in sorted_data]
                all_embeddings.extend(batch_embeddings)
                
                # Cache embedding dimension
                if EMBED_DIM is None and batch_embeddings:
                    EMBED_DIM = len(batch_embeddings[0])
            else:
                raise RuntimeError(f"Unexpected OpenRouter embeddings response: {data}")
                
        except requests.exceptions.RequestException as e:
            logger.error(f"OpenRouter embeddings API error: {e}")
            raise RuntimeError(f"OpenRouter embeddings failed: {e}")
        
        # Log progress for large batches
        if len(texts) > batch_size:
            logger.info(f"Embedded {min(i + batch_size, len(texts))}/{len(texts)} texts...")
    
    return np.asarray(all_embeddings, dtype="float32")


def get_single_embedding(text: str) -> np.ndarray:
    """Get single text embedding."""
    import requests
    
    if cfg.EMBED_PROVIDER == "openrouter":
        if not cfg.OPENROUTER_API_KEY:
            raise RuntimeError("OPENROUTER_API_KEY not set for embeddings")
        
        headers = {
            "Authorization": f"Bearer {cfg.OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": cfg.OPENROUTER_SITE_URL,
            "X-Title": cfg.OPENROUTER_SITE_NAME,
        }
        
        payload = {
            "model": cfg.EMBED_MODEL,
            "input": text,
            "encoding_format": "float"
        }
        
        response = requests.post(
            cfg.OPENROUTER_EMBEDDINGS_URL,
            headers=headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        
        data = response.json()
        if "data" in data and len(data["data"]) > 0:
            return np.asarray([data["data"][0]["embedding"]], dtype="float32")
        else:
            raise RuntimeError(f"Unexpected response: {data}")
    else:
        # Use local SentenceTransformer
        if EMBEDDER is None:
            raise RuntimeError("Local embedder not initialized")
        return EMBEDDER.encode([text], normalize_embeddings=True)


# Cache
EMBEDDINGS_CACHE_DIR = cfg.DATA_DIR
EMBEDDINGS_CACHE_FILE = EMBEDDINGS_CACHE_DIR / "embeddings_cache.npz"


def _compute_data_hash(texts: List[str], model_name: str) -> str:
    """Hash texts + model."""
    h = hashlib.sha256()
    h.update(model_name.encode('utf-8'))
    h.update(str(len(texts)).encode('utf-8'))
    for t in texts:
        h.update(t.encode('utf-8'))
    return h.hexdigest()


def _load_cached_embeddings(expected_hash: str) -> Optional[np.ndarray]:
    """Load cache."""
    if not EMBEDDINGS_CACHE_FILE.exists():
        return None
    try:
        data = np.load(EMBEDDINGS_CACHE_FILE, allow_pickle=True)
        cached_hash = str(data['data_hash'])
        if cached_hash == expected_hash:
            embeddings = data['embeddings']
            logger.info(f"Loaded cached embeddings: {embeddings.shape} (hash OK)")
            return embeddings
        else:
            logger.info("Embedding cache hash mismatch — will regenerate")
            return None
    except Exception as e:
        logger.warning(f"Failed to load embedding cache: {e}")
        return None


def _save_embeddings_cache(embeddings: np.ndarray, data_hash: str):
    """Save cache."""
    try:
        EMBEDDINGS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(EMBEDDINGS_CACHE_FILE, embeddings=embeddings, data_hash=np.array(data_hash))
        size_mb = EMBEDDINGS_CACHE_FILE.stat().st_size / (1024 * 1024)
        logger.info(f"Embeddings cached to {EMBEDDINGS_CACHE_FILE.name} ({size_mb:.1f} MB)")
    except Exception as e:
        logger.warning(f"Failed to save embedding cache: {e}")


def build_index(force_rebuild: bool = False):
    global CORPUS, EMBEDDER, INDEX, EMBED_DIM

    with _INDEX_LOCK:
        if not force_rebuild and INDEX is not None:
            return

        new_corpus = load_all_data()
        if not new_corpus:
            raise RuntimeError("Corpus kosong!")

        texts = [d["text"] for d in new_corpus]

        if cfg.EMBED_PROVIDER == "openrouter":
            model_name = cfg.EMBED_MODEL
            data_hash = _compute_data_hash(texts, model_name)

            # Try loading from cache first
            if not force_rebuild:
                cached = _load_cached_embeddings(data_hash)
                if cached is not None:
                    embeddings = cached
                    if embeddings.ndim == 1:
                        embeddings = embeddings.reshape(1, -1)
                    faiss.normalize_L2(embeddings)
                    new_index = faiss.IndexFlatIP(embeddings.shape[1])
                    new_index.add(embeddings)
                    # Atomic swap — hindari window dimana CORPUS baru tapi INDEX lama
                    CORPUS = new_corpus
                    INDEX = new_index
                    logger.info(f"Index built from cache: {len(CORPUS)} docs (0 API calls)")
                    return

            # Cache miss or force rebuild — call API
            logger.info(f"Using OpenRouter embeddings: {model_name}")
            logger.info("Creating embeddings via OpenRouter API...")
            start = time.time()

            embeddings = get_openrouter_embeddings(texts, batch_size=50)

            if embeddings.ndim == 1:
                embeddings = embeddings.reshape(1, -1)
            faiss.normalize_L2(embeddings)
            logger.info(f"Embeddings created in {time.time() - start:.2f}s (dim={embeddings.shape[1]})")

            # Save to cache
            _save_embeddings_cache(embeddings, data_hash)
        else:
            # Use local SentenceTransformer
            if EMBEDDER is None:
                logger.info(f"Loading local model: {cfg.LOCAL_EMBED_MODEL}")
                start = time.time()
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    EMBEDDER = SentenceTransformer(cfg.LOCAL_EMBED_MODEL)
                logger.info(f"Model loaded in {time.time() - start:.2f}s")

            logger.info("Creating embeddings...")
            start = time.time()
            embeddings = EMBEDDER.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
            embeddings = np.asarray(embeddings, dtype="float32")
            if embeddings.ndim == 1:
                embeddings = embeddings.reshape(1, -1)
            faiss.normalize_L2(embeddings)
            logger.info(f"Embeddings created in {time.time() - start:.2f}s")

        new_index = faiss.IndexFlatIP(embeddings.shape[1])
        new_index.add(embeddings)
        # Atomic swap di bawah lock
        CORPUS = new_corpus
        INDEX = new_index
        logger.info(f"Index built: {len(CORPUS)} docs")


# Retrieval
STOPWORDS = {
    'yang', 'adalah', 'untuk', 'dari', 'di', 'ke', 'dan', 'atau',
    'dengan', 'apa', 'siapa', 'nya', 'itu', 'ini'
}

QUERY_EXPANSIONS = {
    'kepanjangan': ['singkatan', 'akronim', 'artinya', 'definisi'],
    'prodi': ['program studi', 'jurusan'],
    'kaprodi': ['ketua program studi', 'ketua prodi', 'kepala program studi'],
    'jurusan': ['program studi', 'prodi'],
    'biaya': ['spp', 'uang kuliah', 'harga'],
    'lokasi': ['alamat', 'tempat', 'gedung'],
    'kontak': ['telepon', 'email', 'hubungi'],
    'dosen': ['pengajar', 'staf akademik'],
    'dekan': ['pimpinan fakultas'],
    's1 ti': ['s1 teknik informatika', 'teknik informatika'],
    'd3 ti': ['d3 teknik informatika', 'teknik informatika diploma'],
    'ti': ['teknik informatika'],
}

ROLE_QUERY_TERMS = [
    'dekan',
    'wakil dekan',
    'kaprodi',
    'ketua program studi',
    'ketua prodi',
    'kepala program studi',
]

ROLE_DOC_TERMS = [
    'dekan',
    'wakil dekan',
    'kaprodi',
    'ketua program studi',
    'ketua prodi',
    'kepala program studi',
    'pimpinan',
    'staf pengajar',
]

def expand_query(query: str) -> str:
    """Expand query with synonyms."""
    q_lower = query.lower()
    query_tokens = set(re.findall(r'\w+', q_lower))
    expanded_terms = []

    for term, synonyms in QUERY_EXPANSIONS.items():
        if " " in term:
            matched = term in q_lower
        else:
            matched = term in query_tokens

        if matched:
            expanded_terms.extend(synonyms)
            
    if expanded_terms:
        # Add expansions to end of query
        return f"{query} {' '.join(expanded_terms)}"
    return query


def extract_keywords(query: str) -> set:
    # Expand query first
    expanded = expand_query(query)
    tokens = re.findall(r'\w+', expanded.lower())
    return {t for t in tokens if len(t) >= 3 and t not in STOPWORDS}


def is_role_query(query: str) -> bool:
    q = query.lower()
    return any(term in q for term in ROLE_QUERY_TERMS)


def role_relevance_boost(query: str, doc: Dict) -> float:
    q = query.lower()
    query_tokens = set(re.findall(r'\w+', q))
    text_blob = " ".join([
        str(doc.get("title") or ""),
        str(doc.get("section") or ""),
        str(doc.get("text") or ""),
    ]).lower()

    boost = 0.0

    if ("dekan" in q or "wakil dekan" in q) and ("dekan" in text_blob or "wakil dekan" in text_blob):
        boost += 0.25

    if any(term in q for term in ["kaprodi", "ketua program studi", "ketua prodi", "kepala program studi"]):
        if any(term in text_blob for term in ["kaprodi", "ketua program studi", "ketua prodi", "kepala program studi"]):
            boost += 0.25

    if any(term in text_blob for term in ROLE_DOC_TERMS):
        boost += 0.05

    if "s1" in query_tokens or "sarjana" in query_tokens:
        if "s1" in text_blob or "sarjana" in text_blob:
            boost += 0.15

    if "d3" in query_tokens or "diploma" in query_tokens:
        if "d3" in text_blob or "diploma" in text_blob:
            boost += 0.15

    if "informatika" in query_tokens:
        if "teknik informatika" in text_blob or "informatika" in text_blob:
            boost += 0.10

    return min(boost, 0.35)


def lexical_score(doc: Dict, keywords: set) -> float:
    if not keywords:
        return 0.0
    
    metadata = doc.get("metadata", {})
    fields = {
        "program": (metadata.get("program") or "").lower(),
        "keywords": " ".join(metadata.get("keywords", [])).lower() if isinstance(metadata.get("keywords"), list) else "",
        "id": (doc.get("id") or "").lower(),
        "section": (doc.get("section") or "").lower(),
        "title": (doc.get("title") or "").lower(),
        "text": (doc.get("text") or "").lower(),
        "url": (doc.get("url") or "").lower(),
    }
    
    score = 0.0
    for kw in keywords:
        if kw in fields["program"]: score += 1.0
        if kw in fields["keywords"]: score += 1.0
        if kw in fields["id"]: score += 1.0
        if kw in fields["section"]: score += 1.0
        if kw in fields["title"]: score += 1.0
        score += min(fields["text"].count(kw) * 0.3, 1.0)
        score += min(fields["url"].count(kw) * 0.5, 1.0)
    
    if fields["section"] == "visi_misi" and any(k in " ".join(keywords) for k in ["visi", "misi"]):
        score += 2.0
    
    return score


def semantic_search(query: str, top_k: int) -> Dict[int, float]:
    """Wrapper yang menggunakan global state — gunakan _semantic_search_with_snapshot untuk thread-safety."""
    with _INDEX_LOCK:
        if INDEX is None:
            return {}
        return _semantic_search_with_snapshot(query, top_k, CORPUS, INDEX)


def _semantic_search_with_snapshot(
    query: str,
    top_k: int,
    corpus_snapshot: List[Dict],
    index_snapshot: "faiss.Index",
) -> Dict[int, float]:
    """Semantic search menggunakan snapshot CORPUS + INDEX."""
    if index_snapshot is None or not corpus_snapshot:
        return {}

    # For OpenRouter, we don't need EMBEDDER; for local, we do
    if cfg.EMBED_PROVIDER != "openrouter" and EMBEDDER is None:
        return {}

    # Get query embedding using appropriate provider
    query_vec = get_single_embedding(query)
    query_vec = np.asarray(query_vec, dtype="float32")
    if query_vec.ndim == 1:
        query_vec = query_vec.reshape(1, -1)
    faiss.normalize_L2(query_vec)

    k = min(top_k, len(corpus_snapshot))
    scores, indices = index_snapshot.search(query_vec, k)

    return {int(idx): float(score) for idx, score in zip(indices[0], scores[0]) if idx >= 0}


_VISI_MISI_KEYWORDS = [
    "visi", "misi",
    "tujuan fti", "tujuan fakultas", "tujuan uksw",
    "cita-cita fti", "cita cita fti",
    "orientasi fti", "arah fti",
    "fokus fti", "goals fti",
    "mau kemana fti", "ke mana fti",
]

def is_visi_misi_query(query: str) -> bool:
    q = query.lower()
    return any(kw in q for kw in _VISI_MISI_KEYWORDS)


def hybrid_retrieve(query: str, top_k: Optional[int] = None) -> List[Dict]:
    if top_k is None:
        top_k_val = int(cfg.TOPK_RERANK or 5)
    else:
        top_k_val = int(top_k)

    # Snapshot di bawah lock — hindari CORPUS berubah di tengah iterasi
    with _INDEX_LOCK:
        if not CORPUS or INDEX is None:
            return []
        corpus_snapshot = CORPUS
        index_snapshot = INDEX

    query = query.strip()
    if not query:
        return []

    is_vm = is_visi_misi_query(query)
    is_role = is_role_query(query)

    if is_vm:
        sem_w, lex_w = cfg.VISI_MISI_SEMANTIC_WEIGHT, cfg.VISI_MISI_LEXICAL_WEIGHT
        top_k_val = max(top_k_val, 12)
    else:
        sem_w, lex_w = cfg.SEMANTIC_WEIGHT, cfg.LEXICAL_WEIGHT
        if is_role:
            top_k_val = max(top_k_val, 8)

    # Semantic search (gunakan snapshot)
    sem_results = _semantic_search_with_snapshot(query, cfg.TOPK_RETRIEVE, corpus_snapshot, index_snapshot)
    if not sem_results:
        return []

    if not cfg.USE_RERANKING:
        semantic_only = []
        for idx, sem_score in sem_results.items():
            if idx >= len(corpus_snapshot):
                continue
            sem_norm = (sem_score + 1.0) / 2.0 if sem_score > 0 else 0.0
            final = sem_norm
            if is_role:
                final += role_relevance_boost(query, corpus_snapshot[idx])
            if final < cfg.MIN_SCORE_THRESHOLD:
                continue
            doc = corpus_snapshot[idx].copy()
            doc["_score"] = final
            semantic_only.append(doc)

        semantic_only.sort(key=lambda x: x["_score"], reverse=True)
        return semantic_only[:top_k_val]

    # Lexical search
    keywords = extract_keywords(query)
    lex_results = {}
    for idx, doc in enumerate(corpus_snapshot):
        score = lexical_score(doc, keywords)
        if score > 0:
            lex_results[idx] = score

    # Combine
    all_idx = set(sem_results.keys()) | set(lex_results.keys())
    if not all_idx:
        return []

    max_lex = max(lex_results.values()) if lex_results else 1.0

    combined = []
    for idx in all_idx:
        if idx >= len(corpus_snapshot):
            continue  # guard: indeks di luar jangkauan snapshot
        sem_score = sem_results.get(idx, 0.0)
        lex_score_val = lex_results.get(idx, 0.0)

        sem_norm = (sem_score + 1.0) / 2.0 if sem_score > 0 else 0.0
        lex_norm = lex_score_val / max_lex if max_lex > 0 else 0.0

        final = sem_w * sem_norm + lex_w * lex_norm

        if is_role:
            final += role_relevance_boost(query, corpus_snapshot[idx])

        if final < cfg.MIN_SCORE_THRESHOLD:
            continue

        doc = corpus_snapshot[idx].copy()
        doc["_score"] = final
        combined.append(doc)

    combined.sort(key=lambda x: x["_score"], reverse=True)
    results = combined[:top_k_val]

    # Boost visi_misi chunks
    if is_vm:
        boosted = [r for r in results if r.get("metadata", {}).get("section") == "visi_misi"]
        others = [r for r in results if r.get("metadata", {}).get("section") != "visi_misi"]
        results = boosted + others

    return results


# Context Building
def build_context(docs: List[Dict], max_chars: Optional[int] = None) -> str:
    if max_chars is None:
        max_chars_val = int(cfg.MAX_CONTEXT_CHARS or 1500)
    else:
        max_chars_val = int(max_chars)
    
    blocks = []
    total = 0
    
    for i, doc in enumerate(docs, 1):
        text = doc.get("text", "").strip()
        if not text:
            continue
        
        remaining = max_chars_val - total
        if remaining <= 0:
            break
        
        if len(text) > remaining:
            text = text[:remaining] + "..."
        
        title = doc.get("title", "Dokumen")
        header = f"[{i}] {title}"
        
        meta = []
        if doc.get("source"): meta.append(doc["source"])
        if doc.get("section"): meta.append(doc["section"])
        if doc.get("url"): meta.append(doc["url"])
        if meta:
            header += f" ({' • '.join(meta)})"
        
        block = f"{header}\n{text}"
        blocks.append(block)
        total += len(block)
    
    return "\n\n---\n\n".join(blocks) if blocks else "(Tidak ada konteks)"


def build_sources_list(docs: List[Dict], max_sources: Optional[int] = None) -> str:
    if max_sources is None:
        max_sources_val = int(cfg.MAX_SOURCES_DISPLAY or 5)
    else:
        max_sources_val = int(max_sources)
    
    lines = ["Sumber:"]
    seen = set()
    
    for i, doc in enumerate(docs[:max_sources_val], 1):
        title = doc.get("title", "Dokumen")
        url = doc.get("url", "")
        
        if (title, url) in seen:
            continue
        seen.add((title, url))
        
        line = f"{i}. {title}"
        if url:
            line += f"\n   {url}"
        lines.append(line)
    
    return "\n".join(lines)


# LLM
def call_ollama(prompt: str) -> str:
    import requests
    
    models = [cfg.OLLAMA_MODEL] + [m for m in cfg.OLLAMA_FALLBACKS if m != cfg.OLLAMA_MODEL]
    
    for model in models:
        try:
            payload = {
                "model": model,
                "prompt": prompt,
                "system": cfg.SYSTEM_PROMPT,
                "stream": False,
                "keep_alive": "10m",  # Keep model in memory for 10 minutes
                "options": {
                    "num_ctx": cfg.OLLAMA_NUM_CTX,
                    "num_predict": cfg.OLLAMA_NUM_PREDICT,
                    "temperature": cfg.OLLAMA_TEMPERATURE,
                    "num_batch": cfg.OLLAMA_NUM_BATCH,  # Use config value (should be 8-16)
                    "num_gpu": cfg.OLLAMA_NUM_GPU,
                }
            }
            
            response = requests.post(cfg.OLLAMA_API, json=payload, timeout=(5, cfg.OLLAMA_TIMEOUT))
            response.raise_for_status()
            
            answer = response.json().get("response", "").strip()
            if answer:
                return answer
                
        except Exception as e:
            logger.warning(f"Ollama {model} failed: {e}")
            continue
    
    raise RuntimeError("All Ollama models failed")


def call_gemini(prompt: str) -> str:
    if not cfg.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set")

    import google.generativeai as genai

    genai.configure(api_key=cfg.GEMINI_API_KEY)
    model = genai.GenerativeModel(
        cfg.GEMINI_MODEL,
        generation_config={"max_output_tokens": cfg.GEMINI_MAX_TOKENS, "temperature": cfg.GEMINI_TEMPERATURE}
    )

    response = model.generate_content(prompt)

    # Guard: candidates bisa kosong jika blocked oleh safety filter atau quota habis
    if not response.candidates:
        finish = getattr(response, 'prompt_feedback', None)
        raise RuntimeError(f"Gemini tidak mengembalikan kandidat. Feedback: {finish}")

    parts = response.candidates[0].content.parts or []
    return "\n".join(p.text for p in parts if hasattr(p, "text")).strip()


def call_openrouter(prompt: str, conversation_history: Optional[List[Dict]] = None) -> str:
    """Call OpenRouter API."""
    import requests
    
    if not cfg.OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    
    headers = {
        "Authorization": f"Bearer {cfg.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": cfg.OPENROUTER_SITE_URL,
        "X-Title": cfg.OPENROUTER_SITE_NAME,
    }
    
    # Build messages array
    messages = [{"role": "system", "content": cfg.SYSTEM_PROMPT}]
    
    # Add conversation history if provided
    if conversation_history:
        for msg in conversation_history:
            messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })
    
    # Add current prompt as user message
    messages.append({"role": "user", "content": prompt})
    
    payload = {
        "model": cfg.OPENROUTER_MODEL,
        "messages": messages,
        "temperature": cfg.OPENROUTER_TEMPERATURE,
        "max_tokens": cfg.OPENROUTER_MAX_TOKENS,
    }
    
    try:
        response = requests.post(
            cfg.OPENROUTER_API_URL,
            headers=headers,
            json=payload,
            timeout=60
        )
        response.raise_for_status()
        
        data = response.json()
        if "choices" in data and len(data["choices"]) > 0:
            return data["choices"][0]["message"]["content"].strip()
        else:
            raise RuntimeError(f"Unexpected OpenRouter response: {data}")
            
    except requests.exceptions.RequestException as e:
        logger.error(f"OpenRouter API error: {e}")
        raise RuntimeError(f"OpenRouter API failed: {e}")


def call_llm(prompt: str, conversation_history: Optional[List[Dict]] = None) -> str:
    """Call LLM."""
    start = time.time()
    try:
        if cfg.LLM_PROVIDER == "gemini":
            result = call_gemini(prompt)
        elif cfg.LLM_PROVIDER == "openrouter":
            result = call_openrouter(prompt, conversation_history)
        else:
            result = call_ollama(prompt)
        
        if cfg.ENABLE_PERFORMANCE_LOG:
            logger.info(f"LLM ({cfg.LLM_PROVIDER}): {time.time() - start:.2f}s")
        return result
    except Exception as e:
        logger.error(f"LLM failed: {e}")
        raise


# Pipelines
def answer_query(query: str, return_sources: bool = True, use_cache: bool = True) -> Dict:
    start = time.time()
    query = query.strip()
    
    if not query:
        return {"answer": "Pertanyaan kosong", "sources": "", "retrieved_docs": [], "time_ms": 0, "cache_hit": False}
    
    # Cache check
    if use_cache and QUERY_CACHE:
        cached = QUERY_CACHE.get(query)
        if cached:
            cached["cache_hit"] = True
            cached["time_ms"] = int((time.time() - start) * 1000)
            return cached
    
    # Retrieval
    ret_start = time.time()
    docs = hybrid_retrieve(query, cfg.TOPK_RERANK)
    retrieval_ms = int((time.time() - ret_start) * 1000)
    
    if not docs:
        result = {
            "answer": "Maaf, saya tidak menemukan informasi yang relevan.",
            "sources": "", "retrieved_docs": [], "time_ms": int((time.time() - start) * 1000),
            "cache_hit": False, "retrieval_ms": retrieval_ms, "llm_ms": 0
        }
        if use_cache and QUERY_CACHE:
            QUERY_CACHE.set(query, result)
        return result
    
    # Context
    context = build_context(docs, cfg.MAX_CONTEXT_CHARS)
    
    # Prompt
    template = cfg.VISI_MISI_PROMPT_TEMPLATE if is_visi_misi_query(query) else cfg.RAG_PROMPT_TEMPLATE
    prompt = template.format(context=context, query=query)
    
    # LLM
    llm_start = time.time()
    try:
        answer = call_llm(prompt)
    except Exception as llm_err:
        logger.error(f"LLM error in answer_query: {llm_err}")
        answer = "Maaf, terjadi kesalahan saat menghasilkan jawaban."
    llm_ms = int((time.time() - llm_start) * 1000)
    
    # Sources
    sources = build_sources_list(docs) if return_sources and docs else ""
    
    result = {
        "answer": answer,
        "sources": sources,
        "retrieved_docs": docs,
        "time_ms": int((time.time() - start) * 1000),
        "cache_hit": False,
        "retrieval_ms": retrieval_ms,
        "llm_ms": llm_ms
    }
    
    if use_cache and QUERY_CACHE:
        cache_result = {k: v for k, v in result.items() if k != "retrieved_docs"}
        cache_result["retrieved_docs"] = []
        QUERY_CACHE.set(query, cache_result)
    
    return result


def answer_query_with_history(
    query: str, 
    conversation_history: Optional[List[Dict]] = None,
    return_sources: bool = True
) -> Dict:
    """Answer with history."""
    start = time.time()
    query = query.strip()
    
    if not query:
        return {"answer": "Pertanyaan kosong", "sources": "", "retrieved_docs": [], "time_ms": 0}
    
    # Retrieval
    ret_start = time.time()
    docs = hybrid_retrieve(query, cfg.TOPK_RERANK)
    retrieval_ms = int((time.time() - ret_start) * 1000)
    
    if not docs:
        return {
            "answer": "Maaf, saya tidak menemukan informasi yang relevan.",
            "sources": "", "retrieved_docs": [], "time_ms": int((time.time() - start) * 1000),
            "retrieval_ms": retrieval_ms, "llm_ms": 0
        }
    
    # Build context from documents
    context = build_context(docs, cfg.MAX_CONTEXT_CHARS)
    
    # Build prompt with RAG context
    template = cfg.VISI_MISI_PROMPT_TEMPLATE if is_visi_misi_query(query) else cfg.RAG_PROMPT_TEMPLATE
    prompt = template.format(context=context, query=query)
    
    # Call LLM with conversation history
    llm_start = time.time()
    try:
        history_for_llm = None if is_role_query(query) else conversation_history
        answer = call_llm(prompt, history_for_llm)
    except Exception as llm_err:
        logger.error(f"LLM error in answer_query_with_history: {llm_err}")
        answer = "Maaf, terjadi kesalahan saat menghasilkan jawaban."
    llm_ms = int((time.time() - llm_start) * 1000)
    
    # Sources
    sources = build_sources_list(docs) if return_sources and docs else ""
    
    return {
        "answer": answer,
        "sources": sources,
        "retrieved_docs": docs,
        "time_ms": int((time.time() - start) * 1000),
        "retrieval_ms": retrieval_ms,
        "llm_ms": llm_ms
    }


# Initialization
def initialize(force_rebuild: bool = False, init_conversation_db: bool = True):
    """Init RAG system."""
    if not cfg.validate_config():
        raise RuntimeError("Invalid configuration!")
    build_index(force_rebuild)
    
    # Init DB
    if init_conversation_db:
        try:
            from rag.conversation import init_database
            init_database()
            logger.info("Conversation database initialized")
        except Exception as e:
            logger.warning(f"Could not init conversation DB: {e}")
    
    logger.info("RAG System ready!")


if __name__ == "__main__":
    initialize()
    
    queries = ["Apa visi misi FTI?", "Berapa program studi di FTI?"]
    for q in queries:
        print(f"\nQ: {q}")
        r = answer_query(q)
        print(f"A: {r['answer'][:200]}...")
        print(f"Time: {r['time_ms']}ms")
