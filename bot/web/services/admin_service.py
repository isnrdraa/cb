import os
from urllib.parse import urlparse

import requests

from rag import runtime


def _get_corpus_size() -> int:
    corpus, _ = runtime.get_snapshot()
    return len(corpus)


def _get_ragas_model(cfg) -> str:
    if cfg.RAGAS_JUDGE_MODEL:
        return cfg.RAGAS_JUDGE_MODEL
    if cfg.RAGAS_PROVIDER == "openrouter":
        return cfg.OPENROUTER_MODEL or "google/gemma-3-27b-it"
    return cfg.API_ISNRDRA_MODEL or "claude-opus-4.6"


def _normalize_openai_base_url(base_url: str) -> str:
    normalized = (base_url or "").strip().rstrip("/")
    if not normalized:
        raise RuntimeError("Base URL provider kosong")
    if normalized.endswith("/v1"):
        return normalized
    return f"{normalized}/v1"


def _format_model_label(item: dict, model_id: str) -> str:
    parts = [model_id]
    for key in ("tier", "provider", "owned_by"):
        value = item.get(key)
        if value:
            parts.append(str(value))
            break
    return " - ".join(parts)


def fetch_provider_models(cfg, provider: str) -> dict:
    provider = (provider or "").strip().lower()
    if provider not in ("api-isnrdra", "sumopod"):
        raise RuntimeError(f"Provider model list belum didukung: {provider}")

    if provider == "sumopod":
        api_key = (getattr(cfg, "SUMOPOD_API_KEY", "") or "").strip() or (os.getenv("SUMOPOD_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("SUMOPOD_API_KEY belum diset")
        base_url = _normalize_openai_base_url(
            (getattr(cfg, "SUMOPOD_BASE_URL", "") or os.getenv("SUMOPOD_BASE_URL") or "https://ai.sumopod.com").strip()
        )
    else:
        api_key = (getattr(cfg, "API_ISNRDRA_API_KEY", "") or "").strip() or (os.getenv("API_ISNRDRA_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("API_ISNRDRA_API_KEY belum diset")
        base_url = _normalize_openai_base_url(
            (getattr(cfg, "API_ISNRDRA_BASE_URL", "") or os.getenv("API_ISNRDRA_BASE_URL") or "").strip()
        )

    models_url = f"{base_url}/models"
    response = requests.get(
        models_url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=20,
    )
    response.raise_for_status()

    payload = response.json()
    items = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        raise RuntimeError("Format respons model provider tidak dikenali")

    models = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id") or item.get("name") or item.get("model") or "").strip()
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        models.append(
            {
                "value": model_id,
                "label": _format_model_label(item, model_id),
            }
        )

    models.sort(key=lambda item: item["value"])
    parsed = urlparse(models_url)
    source = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    return {
        "provider": provider,
        "models": models,
        "source": source,
    }


def build_settings_payload(cfg, get_current_model, get_current_temperature, get_current_max_tokens) -> dict:
    # Determine current embed model based on provider
    if cfg.EMBED_PROVIDER == "sumopod":
        current_embed_model = cfg.SUMOPOD_EMBED_MODEL
    else:
        current_embed_model = cfg.EMBED_MODEL if cfg.EMBED_PROVIDER == "openrouter" else cfg.LOCAL_EMBED_MODEL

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
        "embed_provider": cfg.EMBED_PROVIDER,
        "embed_model": current_embed_model,
        "ragas_provider": cfg.RAGAS_PROVIDER,
        "ragas_model": _get_ragas_model(cfg),
        "ragas_embed_provider": cfg.RAGAS_EMBED_PROVIDER,
        "ragas_embed_model": cfg.RAGAS_EMBED_MODEL,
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
