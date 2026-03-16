import re
from copy import deepcopy
from typing import Dict, List, Optional

import faiss
import numpy as np

from rag.cache import QueryCache
from rag import config as cfg
from rag import embeddings as emb

STOPWORDS = {
    "yang", "adalah", "untuk", "dari", "di", "ke", "dan", "atau",
    "dengan", "apa", "siapa", "nya", "itu", "ini"
}

QUERY_EXPANSIONS = {
    "kepanjangan": ["singkatan", "akronim", "artinya", "definisi"],
    "prodi": ["program studi", "jurusan"],
    "kaprodi": ["ketua program studi", "ketua prodi", "kepala program studi"],
    "jurusan": ["program studi", "prodi"],
    "biaya": ["spp", "uang kuliah", "harga"],
    "lokasi": ["alamat", "tempat", "gedung"],
    "kontak": ["telepon", "email", "hubungi"],
    "dosen": ["pengajar", "staf akademik"],
    "dekan": ["pimpinan fakultas"],
    "s1 ti": ["s1 teknik informatika", "teknik informatika"],
    "d3 ti": ["d3 teknik informatika", "teknik informatika diploma"],
    "ti": ["teknik informatika"],
}

ROLE_QUERY_TERMS = [
    "dekan",
    "wakil dekan",
    "kaprodi",
    "ketua program studi",
    "ketua prodi",
    "kepala program studi",
]

ROLE_DOC_TERMS = [
    "dekan",
    "wakil dekan",
    "kaprodi",
    "ketua program studi",
    "ketua prodi",
    "kepala program studi",
    "pimpinan",
    "staf pengajar",
]

_VISI_MISI_KEYWORDS = [
    "visi", "misi",
    "tujuan fti", "tujuan fakultas", "tujuan uksw",
    "cita-cita fti", "cita cita fti",
    "orientasi fti", "arah fti",
    "fokus fti", "goals fti",
    "mau kemana fti", "ke mana fti",
]

RETRIEVAL_CACHE = QueryCache(cfg.CACHE_MAX_SIZE, cfg.CACHE_TTL_SECONDS) if cfg.ENABLE_QUERY_CACHE else None


def clear_retrieval_cache():
    if RETRIEVAL_CACHE is not None:
        RETRIEVAL_CACHE.clear()


def prepare_corpus(corpus: List[Dict]) -> List[Dict]:
    prepared = []
    for doc in corpus:
        metadata = doc.get("metadata", {}) or {}
        lexical_blob = " ".join([
            (metadata.get("program") or ""),
            " ".join(metadata.get("keywords", [])) if isinstance(metadata.get("keywords"), list) else "",
            (doc.get("id") or ""),
            (doc.get("section") or ""),
            (doc.get("title") or ""),
            (doc.get("text") or ""),
            (doc.get("url") or ""),
        ]).lower()
        new_doc = doc.copy()
        new_doc["_lexical_blob"] = lexical_blob
        new_doc["_keyword_tokens"] = set(re.findall(r"\w+", lexical_blob))
        prepared.append(new_doc)
    return prepared


def expand_query(query: str) -> str:
    q_lower = query.lower()
    query_tokens = set(re.findall(r"\w+", q_lower))
    expanded_terms = []

    for term, synonyms in QUERY_EXPANSIONS.items():
        matched = term in q_lower if " " in term else term in query_tokens
        if matched:
            expanded_terms.extend(synonyms)

    if expanded_terms:
        return f"{query} {' '.join(expanded_terms)}"
    return query


def extract_keywords(query: str) -> set:
    expanded = expand_query(query)
    tokens = re.findall(r"\w+", expanded.lower())
    return {t for t in tokens if len(t) >= 3 and t not in STOPWORDS}


def is_role_query(query: str) -> bool:
    q = query.lower()
    return any(term in q for term in ROLE_QUERY_TERMS)


def role_relevance_boost(query: str, doc: Dict) -> float:
    q = query.lower()
    query_tokens = set(re.findall(r"\w+", q))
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
    lexical_blob = doc.get("_lexical_blob", "")
    keyword_tokens = doc.get("_keyword_tokens")
    if lexical_blob and keyword_tokens is not None:
        score = 0.0
        title = (doc.get("title") or "").lower()
        section = (doc.get("section") or "").lower()
        text = (doc.get("text") or "").lower()
        url = (doc.get("url") or "").lower()
        program = (metadata.get("program") or "").lower()
        metadata_keywords = " ".join(metadata.get("keywords", [])).lower() if isinstance(metadata.get("keywords"), list) else ""
        doc_id = (doc.get("id") or "").lower()
        for kw in keywords:
            if kw in program:
                score += 1.0
            if kw in metadata_keywords:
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
        if section == "visi_misi" and any(k in " ".join(keywords) for k in ["visi", "misi"]):
            score += 2.0
        return score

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
        if kw in fields["program"]:
            score += 1.0
        if kw in fields["keywords"]:
            score += 1.0
        if kw in fields["id"]:
            score += 1.0
        if kw in fields["section"]:
            score += 1.0
        if kw in fields["title"]:
            score += 1.0
        score += min(fields["text"].count(kw) * 0.3, 1.0)
        score += min(fields["url"].count(kw) * 0.5, 1.0)

    if fields["section"] == "visi_misi" and any(k in " ".join(keywords) for k in ["visi", "misi"]):
        score += 2.0

    return score


def semantic_search(query: str, top_k: int, corpus_snapshot: List[Dict], index_snapshot: "faiss.Index") -> Dict[int, float]:
    if index_snapshot is None or not corpus_snapshot:
        return {}
    if cfg.EMBED_PROVIDER != "openrouter" and emb.EMBEDDER is None:
        return {}

    query_vec = emb.get_single_embedding(query)
    query_vec = np.asarray(query_vec, dtype="float32")
    if query_vec.ndim == 1:
        query_vec = query_vec.reshape(1, -1)
    faiss.normalize_L2(query_vec)

    k = min(top_k, len(corpus_snapshot))
    scores, indices = index_snapshot.search(query_vec, k)
    return {int(idx): float(score) for idx, score in zip(indices[0], scores[0]) if idx >= 0}


def is_visi_misi_query(query: str) -> bool:
    q = query.lower()
    return any(kw in q for kw in _VISI_MISI_KEYWORDS)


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

    is_vm = is_visi_misi_query(query)
    is_role = is_role_query(query)

    if is_vm:
        sem_w, lex_w = cfg.VISI_MISI_SEMANTIC_WEIGHT, cfg.VISI_MISI_LEXICAL_WEIGHT
        top_k_val = max(top_k_val, 12)
    else:
        sem_w, lex_w = cfg.SEMANTIC_WEIGHT, cfg.LEXICAL_WEIGHT
        if is_role:
            top_k_val = max(top_k_val, 8)

    sem_results = semantic_search(query, cfg.TOPK_RETRIEVE, corpus_snapshot, index_snapshot)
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

    keywords = extract_keywords(query)
    lex_results = {}
    for idx, doc in enumerate(corpus_snapshot):
        score = lexical_score(doc, keywords)
        if score > 0:
            lex_results[idx] = score

    all_idx = set(sem_results.keys()) | set(lex_results.keys())
    if not all_idx:
        return []

    max_lex = max(lex_results.values()) if lex_results else 1.0

    combined = []
    for idx in all_idx:
        if idx >= len(corpus_snapshot):
            continue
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

    if is_vm:
        boosted = [r for r in results if r.get("metadata", {}).get("section") == "visi_misi"]
        others = [r for r in results if r.get("metadata", {}).get("section") != "visi_misi"]
        results = boosted + others

    if RETRIEVAL_CACHE is not None:
        RETRIEVAL_CACHE.set(cache_key, [doc.copy() for doc in results])

    return results
