from rag import runtime


def _get_corpus_size() -> int:
    corpus, _ = runtime.get_snapshot()
    return len(corpus)


def build_settings_payload(cfg, get_current_model, get_current_temperature, get_current_max_tokens) -> dict:
    return {
        "provider": cfg.LLM_PROVIDER,
        "model": get_current_model(),
        "temperature": get_current_temperature(),
        "num_predict": get_current_max_tokens(),
        "num_ctx": cfg.OLLAMA_NUM_CTX,
        "topk_retrieve": cfg.TOPK_RETRIEVE,
        "topk_rerank": cfg.TOPK_RERANK,
        "min_score": cfg.MIN_SCORE_THRESHOLD,
        "max_context": cfg.MAX_CONTEXT_CHARS,
        "semantic_weight": cfg.SEMANTIC_WEIGHT,
    }


def build_stats_payload(rag) -> dict:
    cache = getattr(rag, "QUERY_CACHE", None)
    return {
        "total_docs": _get_corpus_size(),
        "cache_size": len(cache.cache) if cache else 0,
        "cache_max": cache.max_size if cache else 0,
    }


def build_startup_summary(cfg, rag, get_current_model) -> list[str]:
    return [
        f"  LLM Provider : {cfg.LLM_PROVIDER}",
        f"  LLM Model    : {get_current_model()}",
        f"  Embed Provider: {cfg.EMBED_PROVIDER}",
        f"  Embed Model  : {cfg.EMBED_MODEL}",
        f"  Documents    : {_get_corpus_size()}",
    ]


def build_runtime_checks(cfg, rag, db_ok: bool, db_error: str = "") -> list[str]:
    checks = [
        f"  Provider Active : {cfg.LLM_PROVIDER}",
        f"  Embedding Active: {cfg.EMBED_PROVIDER}/{cfg.EMBED_MODEL}",
        f"  Corpus Loaded   : {_get_corpus_size()}",
        f"  Query Cache     : {'enabled' if getattr(rag, 'QUERY_CACHE', None) is not None else 'disabled'}",
        f"  Database        : {'ok' if db_ok else f'error ({db_error})'}",
    ]
    return checks
