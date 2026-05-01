import json
import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from rag.cache import QueryCache
from rag import config as cfg
from rag import embeddings as emb

STOPWORDS = {
    "yang", "adalah", "untuk", "dari", "di", "ke", "dan", "atau",
    "dengan", "apa", "siapa", "nya", "itu", "ini", "tidak", "pada", "oleh", "sudah", "bagi"
}

RETRIEVAL_CACHE = QueryCache(cfg.CACHE_MAX_SIZE, cfg.CACHE_TTL_SECONDS) if cfg.ENABLE_QUERY_CACHE else None


def clear_retrieval_cache():
    if RETRIEVAL_CACHE is not None:
        RETRIEVAL_CACHE.clear()


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", (text or "").lower())


def _flatten_metadata_values(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (int, float, bool)):
        return [str(value)]
    if isinstance(value, list):
        flattened: List[str] = []
        for item in value:
            flattened.extend(_flatten_metadata_values(item))
        return flattened
    if isinstance(value, dict):
        flattened = []
        for item in value.values():
            flattened.extend(_flatten_metadata_values(item))
        return flattened
    return []


@lru_cache(maxsize=1)
def _load_glossary_entries() -> List[Dict[str, Any]]:
    glossary_path = Path(cfg.GLOSSARY_CHUNKS_JSON)
    if not glossary_path.exists():
        return []

    try:
        with glossary_path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
    except Exception:
        return []

    if not isinstance(loaded, list):
        return []

    entries: List[Dict[str, Any]] = []
    for item in loaded:
        if not isinstance(item, dict):
            continue
        metadata = item.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {}

        raw_keywords = metadata.get("keywords")
        keywords = [str(keyword).strip() for keyword in raw_keywords if str(keyword).strip()] if isinstance(raw_keywords, list) else []

        phrase_pool = [
            str(item.get("title") or "").strip(),
            str(item.get("text") or "").strip(),
            str(metadata.get("section") or "").strip(),
            str(metadata.get("intent") or "").strip(),
            str(metadata.get("sub_intent") or "").strip(),
            *keywords,
        ]
        phrases = []
        seen = set()
        for phrase in phrase_pool:
            normalized = phrase.lower().strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            phrases.append(normalized)

        entries.append({
            "phrases": phrases,
            "keywords": [keyword.lower() for keyword in keywords],
        })
    return entries


def _glossary_expansion_terms(query: str) -> List[str]:
    q_lower = (query or "").strip().lower()
    query_tokens = set(_tokenize(q_lower))
    if not q_lower:
        return []

    expansions: List[str] = []
    seen = set()
    for entry in _load_glossary_entries():
        phrases = entry.get("phrases") or []
        if not phrases:
            continue

        matched = False
        for phrase in phrases:
            if " " in phrase:
                if phrase in q_lower:
                    matched = True
                    break
            elif phrase in query_tokens:
                matched = True
                break

        if not matched:
            continue

        for keyword in entry.get("keywords") or []:
            if keyword in seen:
                continue
            seen.add(keyword)
            expansions.append(keyword)

    return expansions


def prepare_corpus(corpus: List[Dict]) -> List[Dict]:
    prepared = []
    for doc in corpus:
        metadata = doc.get("metadata", {}) or {}
        metadata_blob = " ".join(_flatten_metadata_values(metadata))
        lexical_blob = " ".join([
            metadata_blob,
            (doc.get("id") or ""),
            (doc.get("section") or ""),
            (doc.get("title") or ""),
            (doc.get("text") or ""),
            (doc.get("url") or ""),
        ]).lower()
        new_doc = doc.copy()
        new_doc["_lexical_blob"] = lexical_blob
        new_doc["_keyword_tokens"] = set(_tokenize(lexical_blob))
        prepared.append(new_doc)
    return prepared


def expand_query(query: str) -> str:
    expanded_terms = _glossary_expansion_terms(query)
    if expanded_terms:
        return f"{query} {' '.join(expanded_terms)}"
    return query


def extract_keywords(query: str) -> set:
    expanded = expand_query(query)
    tokens = _tokenize(expanded)
    return {t for t in tokens if len(t) >= 3 and t not in STOPWORDS}


def lexical_score(doc: Dict, keywords: set) -> float:
    if not keywords:
        return 0.0

    metadata = doc.get("metadata", {})
    lexical_blob = doc.get("_lexical_blob", "")
    keyword_tokens = doc.get("_keyword_tokens")

    if lexical_blob and keyword_tokens is not None:
        score = 0.0
        title = (doc.get("title") or "").lower()
        section = (doc.get("section") or "").lower()
        text = (doc.get("text") or "").lower()
        url = (doc.get("url") or "").lower()
        program = (metadata.get("program") or "").lower()
        metadata_blob = " ".join(_flatten_metadata_values(metadata)).lower()
        doc_id = (doc.get("id") or "").lower()

        for kw in keywords:
            if kw in program:
                score += 1.0
            if kw in metadata_blob:
                score += 1.0
            if kw in doc_id:
                score += 1.0
            if kw in section:
                score += 1.0
            if kw in title:
                score += 1.0
            if kw in keyword_tokens:
                score += min(text.count(kw) * 0.3, 1.0)
                score += min(url.count(kw) * 0.5, 1.0)

        return score

    return 0.0


def semantic_search(query: str, top_k: int, corpus_snapshot: List[Dict], index_snapshot: "faiss.Index") -> Dict[int, float]:
    if index_snapshot is None or not corpus_snapshot:
        return {}
    if cfg.EMBED_PROVIDER not in ("openrouter", "sumopod") and emb.EMBEDDER is None:
        return {}

    query_vec = emb.get_single_embedding(query)
    query_vec = np.asarray(query_vec, dtype="float32")
    if query_vec.ndim == 1:
        query_vec = query_vec.reshape(1, -1)
    faiss.normalize_L2(query_vec)

    k = min(top_k, len(corpus_snapshot))
    scores, indices = index_snapshot.search(query_vec, k)
    return {int(idx): float(score) for idx, score in zip(indices[0], scores[0]) if idx >= 0}


def hybrid_retrieve(query: str, corpus_snapshot: List[Dict], index_snapshot: "faiss.Index", top_k: Optional[int] = None) -> List[Dict]:
    if top_k is None:
        top_k_val = int(cfg.TOPK_RERANK or 5)
    else:
        top_k_val = int(top_k)

    if not corpus_snapshot or index_snapshot is None:
        return []

    query = query.strip()
    if not query:
        return []

    cache_key = f"topk={top_k_val}|query={query.lower().strip()}"
    if RETRIEVAL_CACHE is not None:
        cached = RETRIEVAL_CACHE.get(cache_key)
        if cached is not None:
            return [deepcopy(doc) for doc in cached]

    sem_results = semantic_search(query, cfg.TOPK_RETRIEVE, corpus_snapshot, index_snapshot)
    keywords = extract_keywords(query)

    lex_results = {}
    for idx, doc in enumerate(corpus_snapshot):
        score = lexical_score(doc, keywords)
        if score > 0:
            lex_results[idx] = score

    all_idx = set(sem_results.keys()) | set(lex_results.keys())
    if not all_idx:
        return []

    sem_w, lex_w = cfg.SEMANTIC_WEIGHT, cfg.LEXICAL_WEIGHT
    max_lex = max(lex_results.values()) if lex_results else 1.0

    combined = []
    for idx in all_idx:
        if idx >= len(corpus_snapshot):
            continue

        sem_score = sem_results.get(idx, 0.0)
        lex_score_val = lex_results.get(idx, 0.0)

        sem_norm = sem_score if sem_score > 0 else 0.0
        lex_norm = lex_score_val / max_lex if max_lex > 0 else 0.0
        final = sem_w * sem_norm + lex_w * lex_norm

        if final < cfg.MIN_SCORE_THRESHOLD:
            continue

        doc = corpus_snapshot[idx].copy()
        doc["_score"] = final
        combined.append(doc)

    combined.sort(key=lambda x: x["_score"], reverse=True)
    results = combined[:top_k_val]

    if RETRIEVAL_CACHE is not None:
        RETRIEVAL_CACHE.set(cache_key, [doc.copy() for doc in results])

    return results
