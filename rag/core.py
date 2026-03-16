# RAG Core Engine

import time
import logging
import threading
from typing import List, Dict, Optional

import faiss

from rag import config as cfg
from rag.cache import QueryCache
from rag.context import build_context, build_sources_list
from rag.data_loader import load_all_data
from rag import embeddings as emb
from rag.llm import call_llm
from rag.retrieval import (
    expand_query,
    extract_keywords,
    hybrid_retrieve as _hybrid_retrieve,
    is_role_query,
    is_visi_misi_query,
    lexical_score,
    role_relevance_boost,
    semantic_search as _semantic_search,
)

# Logger
logger = logging.getLogger(__name__)

# Global State
CORPUS: List[Dict] = []
INDEX: Optional[faiss.Index] = None

# RLock melindungi CORPUS + INDEX dari race condition saat background rebuild
_INDEX_LOCK = threading.RLock()

QUERY_CACHE = QueryCache(cfg.CACHE_MAX_SIZE, cfg.CACHE_TTL_SECONDS) if cfg.ENABLE_QUERY_CACHE else None

def build_index(force_rebuild: bool = False):
    global CORPUS, INDEX

    with _INDEX_LOCK:
        if not force_rebuild and INDEX is not None:
            return

        new_corpus = load_all_data()
        if not new_corpus:
            raise RuntimeError("Corpus kosong!")

        texts = [d["text"] for d in new_corpus]

        if cfg.EMBED_PROVIDER == "openrouter":
            model_name = cfg.EMBED_MODEL
            data_hash = emb._compute_data_hash(texts, model_name)

            # Try loading from cache first
            if not force_rebuild:
                cached = emb.load_cached_embeddings(data_hash)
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

            embeddings = emb.get_openrouter_embeddings(texts, batch_size=50)

            if embeddings.ndim == 1:
                embeddings = embeddings.reshape(1, -1)
            faiss.normalize_L2(embeddings)
            logger.info(f"Embeddings created in {time.time() - start:.2f}s (dim={embeddings.shape[1]})")

            # Save to cache
            emb.save_embeddings_cache(embeddings, data_hash)
        else:
            # Use local SentenceTransformer
            if emb.EMBEDDER is None:
                logger.info(f"Loading local model: {cfg.LOCAL_EMBED_MODEL}")
                start = time.time()
                emb.initialize_local_embedder()
                logger.info(f"Model loaded in {time.time() - start:.2f}s")

            logger.info("Creating embeddings...")
            start = time.time()
            embeddings = emb.EMBEDDER.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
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


def semantic_search(query: str, top_k: int) -> Dict[int, float]:
    with _INDEX_LOCK:
        if INDEX is None:
            return {}
        return _semantic_search(query, top_k, CORPUS, INDEX)


def hybrid_retrieve(query: str, top_k: Optional[int] = None) -> List[Dict]:
    with _INDEX_LOCK:
        if not CORPUS or INDEX is None:
            return []
        corpus_snapshot = CORPUS
        index_snapshot = INDEX

    return _hybrid_retrieve(query, corpus_snapshot, index_snapshot, top_k)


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
