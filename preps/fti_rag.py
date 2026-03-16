"""
FTI RAG System - Improved version
Based on referensi but with better structure and improvements:
- Cleaner code organization
- Better error handling
- Improved logging
- More configurable
- Uses existing chunks from preps
- Query caching for speed
- Performance monitoring
"""
from __future__ import annotations

import json
import re
import time
import hashlib
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from collections import OrderedDict
import logging

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Local imports
import rag_config as cfg

# ============ LOGGING SETUP ============
logging.basicConfig(
    level=getattr(logging, cfg.LOG_LEVEL),
    format='[%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

# ============ GLOBAL STATE ============
CORPUS: List[Dict] = []
EMBEDDER: Optional[SentenceTransformer] = None
INDEX: Optional[faiss.Index] = None

# ============ QUERY CACHE ============
class QueryCache:
    """Simple LRU cache for query results"""
    def __init__(self, max_size: int = 100, ttl_seconds: int = 3600):
        self.cache = OrderedDict()
        self.max_size = max_size
        self.ttl = ttl_seconds
    
    def _make_key(self, query: str) -> str:
        """Create cache key from query"""
        return hashlib.md5(query.lower().strip().encode()).hexdigest()
    
    def get(self, query: str) -> Optional[Dict]:
        """Get cached result if exists and not expired"""
        key = self._make_key(query)
        if key in self.cache:
            result, timestamp = self.cache[key]
            if time.time() - timestamp < self.ttl:
                # Move to end (LRU)
                self.cache.move_to_end(key)
                logger.debug(f"Cache HIT for query: {query[:50]}")
                return result
            else:
                # Expired
                del self.cache[key]
        return None
    
    def set(self, query: str, result: Dict):
        """Cache query result"""
        key = self._make_key(query)
        self.cache[key] = (result, time.time())
        
        # Remove oldest if cache is full
        if len(self.cache) > self.max_size:
            self.cache.popitem(last=False)
    
    def clear(self):
        """Clear all cache"""
        self.cache.clear()
        logger.info("Cache cleared")

# Initialize cache
QUERY_CACHE = QueryCache(
    max_size=cfg.CACHE_MAX_SIZE,
    ttl_seconds=cfg.CACHE_TTL_SECONDS
) if cfg.ENABLE_QUERY_CACHE else None

# ============ UTILITY FUNCTIONS ============

def clean_text(text: str) -> str:
    """Normalize whitespace in text"""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()

def ensure_2d_float32(x: np.ndarray) -> np.ndarray:
    """Ensure array is 2D float32"""
    a = np.asarray(x, dtype="float32")
    if a.ndim == 1:
        a = a.reshape(1, -1)
    return a

# ============ DATA LOADING ============

def load_chunks_from_json(json_path: Path) -> List[Dict]:
    """Load chunks from JSON file"""
    if not json_path.exists():
        logger.warning(f"File tidak ditemukan: {json_path}")
        return []
    
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            logger.error(f"{json_path.name} bukan array")
            return []
        
        chunks = []
        for item in data:
            if not isinstance(item, dict):
                continue
            
            text = clean_text(item.get("text", ""))
            if not text or len(text) < 50:  # Skip very short chunks
                continue
            
            # Normalize structure
            metadata = item.get("metadata", {})
            chunk = {
                "text": text,
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "source": metadata.get("type", "unknown"),
                "section": metadata.get("section", ""),
                "metadata": metadata,
            }
            chunks.append(chunk)
        
        logger.info(f"Loaded {len(chunks)} chunks from {json_path.name}")
        return chunks
    
    except Exception as e:
        logger.error(f"Error loading {json_path.name}: {e}")
        return []

def load_all_data() -> List[Dict]:
    """Load all data from JSON files"""
    logger.info("Loading data...")
    
    fti_chunks = load_chunks_from_json(cfg.FTI_CHUNKS_JSON)
    doc_chunks = load_chunks_from_json(cfg.DOCUMENT_CHUNKS_JSON)
    
    all_chunks = fti_chunks + doc_chunks
    
    logger.info(f"Total chunks loaded: {len(all_chunks)}")
    logger.info(f"  - FTI chunks: {len(fti_chunks)}")
    logger.info(f"  - Document chunks: {len(doc_chunks)}")
    
    return all_chunks

# ============ EMBEDDING & INDEXING ============

def build_index(force_rebuild: bool = False):
    """Build FAISS index from corpus"""
    global CORPUS, EMBEDDER, INDEX
    
    if not force_rebuild and INDEX is not None:
        logger.info("Index already built. Use force_rebuild=True to rebuild.")
        return
    
    # Load data
    CORPUS = load_all_data()
    if not CORPUS:
        raise RuntimeError("Corpus kosong! Pastikan ada data di folder data/")
    
    # Load embedder
    if EMBEDDER is None:
        logger.info(f"Loading embedding model: {cfg.EMBED_MODEL}")
        start = time.time()
        EMBEDDER = SentenceTransformer(cfg.EMBED_MODEL)
        logger.info(f"Model loaded in {time.time() - start:.2f}s")
    
    # Create embeddings
    logger.info("Creating embeddings...")
    start = time.time()
    texts = [d["text"] for d in CORPUS]
    embeddings = EMBEDDER.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    embeddings = ensure_2d_float32(embeddings)
    faiss.normalize_L2(embeddings)
    logger.info(f"Embeddings created in {time.time() - start:.2f}s")
    
    # Build FAISS index
    dim = embeddings.shape[1]
    INDEX = faiss.IndexFlatIP(dim)  # Inner product (cosine similarity for normalized vectors)
    INDEX.add(embeddings)
    
    logger.info(f"FAISS index built: {len(CORPUS)} docs, dimension={dim}")

# ============ RETRIEVAL ============

def extract_keywords(query: str) -> set:
    """Extract keywords from query"""
    # Tokenize and clean
    tokens = re.findall(r'\w+', query.lower())
    # Remove stopwords and short tokens
    stopwords = {'yang', 'adalah', 'untuk', 'dari', 'di', 'ke', 'dan', 'atau', 'dengan', 'apa', 'siapa'}
    keywords = {t for t in tokens if len(t) >= 3 and t not in stopwords}
    return keywords

def lexical_score(doc: Dict, query_keywords: set) -> float:
    """Compute lexical match score"""
    if not query_keywords:
        return 0.0
    
    section = (doc.get("section") or "").lower()
    title = (doc.get("title") or "").lower()
    text = (doc.get("text") or "").lower()
    source = (doc.get("source") or "").lower()
    
    score = 0.0
    for kw in query_keywords:
        if kw in section:
            score += 1.5  # Section match is important
        if kw in title:
            score += 1.0  # Title match
        if kw in source:
            score += 0.5  # Source type match
        # Count occurrences in text (diminishing returns)
        text_count = text.count(kw)
        score += min(text_count * 0.2, 1.0)
    
    return score

def semantic_search(query: str, top_k: int) -> Dict[int, float]:
    """Perform semantic search using FAISS"""
    if INDEX is None or EMBEDDER is None:
        return {}
    
    # Encode query
    query_vec = EMBEDDER.encode([query], normalize_embeddings=True)
    query_vec = ensure_2d_float32(query_vec)
    faiss.normalize_L2(query_vec)
    
    # Search
    k = min(top_k, len(CORPUS))
    scores, indices = INDEX.search(query_vec, k)
    
    # Return as dict
    results = {}
    for idx, score in zip(indices[0], scores[0]):
        if idx >= 0:
            results[int(idx)] = float(score)
    
    return results

def is_visi_misi_query(query: str) -> bool:
    """Detect if query is about visi misi"""
    q = query.lower()
    return "visi" in q and "misi" in q

def hybrid_retrieve(query: str, top_k: int = None) -> List[Dict]:
    """
    Hybrid retrieval: combine semantic and lexical search
    
    Improvements over reference:
    - More configurable weights
    - Better normalization
    - Adaptive weighting for special queries
    """
    if top_k is None:
        top_k = cfg.TOPK_RERANK
    
    if not CORPUS or INDEX is None:
        logger.warning("Corpus or index not initialized")
        return []
    
    query = query.strip()
    if not query:
        return []
    
    # Detect special query types
    is_vm = is_visi_misi_query(query)
    
    # Determine weights
    if is_vm:
        sem_weight = cfg.VISI_MISI_SEMANTIC_WEIGHT
        lex_weight = cfg.VISI_MISI_LEXICAL_WEIGHT
        logger.debug("Using visi-misi weights")
    else:
        sem_weight = cfg.SEMANTIC_WEIGHT
        lex_weight = cfg.LEXICAL_WEIGHT
    
    # 1. Semantic search
    semantic_results = semantic_search(query, cfg.TOPK_RETRIEVE)
    
    # 2. Lexical search
    query_keywords = extract_keywords(query)
    lexical_scores = {}
    for idx, doc in enumerate(CORPUS):
        lex_score = lexical_score(doc, query_keywords)
        if lex_score > 0:
            lexical_scores[idx] = lex_score
    
    # 3. Combine scores
    all_candidates = set(semantic_results.keys()) | set(lexical_scores.keys())
    
    if not all_candidates:
        logger.warning("No candidates found")
        return []
    
    # Normalize scores
    max_sem = max(semantic_results.values()) if semantic_results else 1.0
    max_lex = max(lexical_scores.values()) if lexical_scores else 1.0
    
    combined = []
    for idx in all_candidates:
        sem_score = semantic_results.get(idx, 0.0)
        lex_score = lexical_scores.get(idx, 0.0)
        
        # Normalize
        sem_norm = (sem_score + 1.0) / 2.0 if sem_score > 0 else 0.0  # FAISS IP score is [-1, 1]
        lex_norm = lex_score / max_lex if max_lex > 0 else 0.0
        
        # Combine
        final_score = sem_weight * sem_norm + lex_weight * lex_norm
        
        if final_score < cfg.MIN_SCORE_THRESHOLD:
            continue
        
        doc = CORPUS[idx].copy()
        doc["_idx"] = idx
        doc["_score"] = final_score
        doc["_sem_score"] = sem_score
        doc["_lex_score"] = lex_score
        combined.append(doc)
    
    # Sort by score
    combined.sort(key=lambda x: x["_score"], reverse=True)
    
    # Take top-k
    results = combined[:top_k]
    
    logger.info(f"Retrieved {len(results)} documents (from {len(combined)} candidates)")
    if results and cfg.ENABLE_LOGGING:
        for i, doc in enumerate(results[:3], 1):
            logger.debug(f"  {i}. [{doc['_score']:.3f}] {doc['title'][:60]}")
    
    return results

# ============ CONTEXT BUILDING ============

def build_context(docs: List[Dict], max_chars: int = None) -> str:
    """Build context string from retrieved documents"""
    if max_chars is None:
        max_chars = cfg.MAX_CONTEXT_CHARS
    
    blocks = []
    total_chars = 0
    
    for i, doc in enumerate(docs, 1):
        text = doc.get("text", "").strip()
        if not text:
            continue
        
        # Truncate if needed
        remaining = max_chars - total_chars
        if remaining <= 0:
            break
        
        if len(text) > remaining:
            text = text[:remaining] + "..."
        
        # Build header
        title = doc.get("title", "Dokumen")
        url = doc.get("url", "")
        source = doc.get("source", "")
        section = doc.get("section", "")
        
        meta_parts = []
        if source:
            meta_parts.append(source)
        if section:
            meta_parts.append(section)
        if url:
            meta_parts.append(url)
        
        header = f"[{i}] {title}"
        if meta_parts:
            header += f" ({' • '.join(meta_parts)})"
        
        block = f"{header}\n{text}"
        blocks.append(block)
        total_chars += len(block)
    
    if not blocks:
        return "(Tidak ada konteks yang relevan)"
    
    return "\n\n---\n\n".join(blocks)

def build_sources_list(docs: List[Dict], max_sources: int = None) -> str:
    """Build formatted sources list"""
    if max_sources is None:
        max_sources = cfg.MAX_SOURCES_DISPLAY
    
    lines = ["Sumber:"]
    seen = set()
    
    for i, doc in enumerate(docs[:max_sources], 1):
        title = doc.get("title", "Dokumen")
        url = doc.get("url", "")
        
        key = (title, url)
        if key in seen:
            continue
        seen.add(key)
        
        line = f"{i}. {title}"
        if url:
            line += f"\n   {url}"
        
        lines.append(line)
    
    return "\n".join(lines)

# ============ LLM INTEGRATION ============

def call_llm(prompt: str, use_provider: str = None) -> str:
    """
    Call LLM (Ollama or Gemini)
    
    Improvements over reference:
    - Cleaner provider selection
    - Better error handling
    - Fallback mechanism
    - Performance monitoring
    """
    if use_provider is None:
        use_provider = cfg.LLM_PROVIDER
    
    start_time = time.time()
    
    try:
        if use_provider == "gemini":
            result = call_gemini(prompt)
        else:
            result = call_ollama(prompt)
        
        elapsed = time.time() - start_time
        if cfg.ENABLE_PERFORMANCE_LOG:
            logger.info(f"LLM call took {elapsed:.2f}s")
        
        return result
    
    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"LLM failed after {elapsed:.2f}s: {e}")
        raise

def call_ollama(prompt: str) -> str:
    """Call Ollama API with optimizations"""
    import requests
    
    system = cfg.SYSTEM_PROMPT
    models = [cfg.OLLAMA_MODEL] + [m for m in cfg.OLLAMA_FALLBACKS if m != cfg.OLLAMA_MODEL]
    
    for model in models:
        try:
            payload = {
                "model": model,
                "prompt": prompt,
                "system": system,
                "stream": False,
                "options": {
                    "num_ctx": cfg.OLLAMA_NUM_CTX,
                    "num_predict": cfg.OLLAMA_NUM_PREDICT,
                    "temperature": cfg.OLLAMA_TEMPERATURE,
                    # OPTIMIZATION: Add performance options
                    "num_batch": 1,
                    "num_gpu": 0,  # Force CPU untuk consistency (bisa dihapus jika ada GPU)
                }
            }
            
            logger.debug(f"Calling Ollama: {model}")
            start = time.time()
            
            response = requests.post(
                cfg.OLLAMA_API,
                json=payload,
                timeout=(5, 330)  # (connect timeout, read timeout)
            )
            response.raise_for_status()
            
            data = response.json()
            answer = data.get("response", "").strip()
            
            elapsed = time.time() - start
            
            if answer:
                if model != cfg.OLLAMA_MODEL:
                    logger.info(f"Fallback to {model} (took {elapsed:.2f}s)")
                else:
                    logger.debug(f"Ollama {model} took {elapsed:.2f}s")
                return answer
            
        except requests.Timeout:
            logger.warning(f"Ollama {model} timeout after 330s")
            continue
        except Exception as e:
            logger.warning(f"Ollama {model} failed: {e}")
            continue
    
    raise RuntimeError("Semua model Ollama gagal")

def call_gemini(prompt: str) -> str:
    """Call Gemini API"""
    if not cfg.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY tidak diset")
    
    try:
        import google.generativeai as genai
        
        genai.configure(api_key=cfg.GEMINI_API_KEY)
        
        model = genai.GenerativeModel(
            cfg.GEMINI_MODEL,
            generation_config={
                "max_output_tokens": cfg.GEMINI_MAX_TOKENS,
                "temperature": cfg.GEMINI_TEMPERATURE,
            }
        )
        
        logger.debug(f"Calling Gemini: {cfg.GEMINI_MODEL}")
        response = model.generate_content(prompt)
        
        if not response or not hasattr(response, "candidates"):
            return ""
        
        parts = response.candidates[0].content.parts or []
        texts = [p.text for p in parts if hasattr(p, "text")]
        answer = "\n".join(texts).strip()
        
        return answer
    
    except Exception as e:
        logger.error(f"Gemini error: {e}")
        raise

# ============ RAG PIPELINE ============

def answer_query(query: str, return_sources: bool = True, use_cache: bool = True) -> Dict:
    """
    Main RAG pipeline with caching and performance monitoring
    
    Returns:
        dict with keys: answer, sources, context, retrieved_docs, time_ms, cache_hit
    """
    start_time = time.time()
    
    query = query.strip()
    if not query:
        return {
            "answer": "Pertanyaan kosong",
            "sources": "",
            "context": "",
            "retrieved_docs": [],
            "time_ms": 0,
            "cache_hit": False
        }
    
    # Check cache first
    if use_cache and QUERY_CACHE:
        cached = QUERY_CACHE.get(query)
        if cached:
            cached["cache_hit"] = True
            cached["time_ms"] = int((time.time() - start_time) * 1000)
            return cached
    
    logger.info(f"Query: {query}")
    
    # Performance tracking
    retrieval_start = time.time()
    
    # 1. Retrieve relevant documents
    docs = hybrid_retrieve(query, top_k=cfg.TOPK_RERANK)
    
    retrieval_time = time.time() - retrieval_start
    
    if not docs:
        result = {
            "answer": "Maaf, saya tidak menemukan informasi yang relevan dalam database.",
            "sources": "",
            "context": "",
            "retrieved_docs": [],
            "time_ms": int((time.time() - start_time) * 1000),
            "cache_hit": False,
            "retrieval_ms": int(retrieval_time * 1000)
        }
        if use_cache and QUERY_CACHE:
            QUERY_CACHE.set(query, result.copy())
        return result
    
    # 2. Build context
    context_start = time.time()
    context = build_context(docs, max_chars=cfg.MAX_CONTEXT_CHARS)
    context_time = time.time() - context_start
    
    # 3. Choose prompt template
    is_vm = is_visi_misi_query(query)
    if is_vm:
        prompt_template = cfg.VISI_MISI_PROMPT_TEMPLATE
        logger.debug("Using visi-misi prompt")
    else:
        prompt_template = cfg.RAG_PROMPT_TEMPLATE
    
    prompt = prompt_template.format(context=context, query=query)
    
    # 4. Call LLM
    llm_start = time.time()
    try:
        answer = call_llm(prompt)
    except Exception as e:
        logger.error(f"LLM error: {e}")
        answer = "Maaf, terjadi kesalahan saat menghasilkan jawaban."
    llm_time = time.time() - llm_start
    
    # 5. Build sources
    sources = ""
    if return_sources and docs:
        sources = build_sources_list(docs)
    
    elapsed_ms = int((time.time() - start_time) * 1000)
    
    # Performance logging
    if cfg.ENABLE_PERFORMANCE_LOG:
        logger.info(f"Query processed in {elapsed_ms}ms")
        logger.info(f"  - Retrieval: {int(retrieval_time * 1000)}ms")
        logger.info(f"  - Context build: {int(context_time * 1000)}ms")
        logger.info(f"  - LLM generation: {int(llm_time * 1000)}ms")
    
    result = {
        "answer": answer,
        "sources": sources,
        "context": context,
        "retrieved_docs": docs,
        "time_ms": elapsed_ms,
        "cache_hit": False,
        "retrieval_ms": int(retrieval_time * 1000),
        "llm_ms": int(llm_time * 1000)
    }
    
    # Cache result
    if use_cache and QUERY_CACHE:
        # Don't cache the full docs (too large)
        cache_result = {k: v for k, v in result.items() if k != "retrieved_docs"}
        cache_result["retrieved_docs"] = []  # Empty for cache
        QUERY_CACHE.set(query, cache_result)
    
    return result

# ============ INITIALIZATION ============

def initialize(force_rebuild: bool = False):
    """Initialize RAG system"""
    logger.info("Initializing FTI RAG System...")
    
    # Validate config
    if not cfg.validate_config():
        raise RuntimeError("Konfigurasi tidak valid!")
    
    # Build index
    build_index(force_rebuild=force_rebuild)
    
    logger.info("✅ RAG System ready!")

# ============ MAIN ============

if __name__ == "__main__":
    # Test basic functionality
    initialize()
    
    # Test queries
    test_queries = [
        "Apa visi misi FTI UKSW?",
        "Berapa program studi di FTI?",
        "Apa itu algoritma dan struktur data?",
    ]
    
    print("\n" + "="*70)
    print("TESTING FTI RAG SYSTEM")
    print("="*70)
    
    for q in test_queries:
        print(f"\nQ: {q}")
        result = answer_query(q)
        print(f"A: {result['answer']}")
        print(f"Time: {result['time_ms']}ms")
        if result['sources']:
            print(f"\n{result['sources']}")
        print("-" * 70)

