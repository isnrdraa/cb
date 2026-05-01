import json
import logging
import os
from pathlib import Path

from rag import core as rag

logger = logging.getLogger(__name__)

SETTINGS_FILE = Path(__file__).resolve().parents[1] / "settings.json"


def get_current_model(cfg):
    if cfg.LLM_PROVIDER == "api-isnrdra":
        return cfg.API_ISNRDRA_MODEL
    if cfg.LLM_PROVIDER == "sumopod":
        return cfg.SUMOPOD_MODEL
    if cfg.LLM_PROVIDER == "openrouter":
        return cfg.OPENROUTER_MODEL
    if cfg.LLM_PROVIDER == "gemini":
        return cfg.GEMINI_MODEL
    return cfg.OLLAMA_MODEL


def get_current_model_safe(cfg):
    if cfg.LLM_PROVIDER == "api-isnrdra":
        return cfg.API_ISNRDRA_MODEL or "gpt-5.4"
    if cfg.LLM_PROVIDER == "sumopod":
        return cfg.SUMOPOD_MODEL or "deepseek-v4-flash"
    if cfg.LLM_PROVIDER == "openrouter":
        return cfg.OPENROUTER_MODEL or "google/gemini-2.5-flash-lite"
    if cfg.LLM_PROVIDER == "gemini":
        return cfg.GEMINI_MODEL or "gemini-2.0-flash"
    return cfg.OLLAMA_MODEL or "gemma3:4b"


def get_current_temperature(cfg):
    if cfg.LLM_PROVIDER == "api-isnrdra":
        return cfg.API_ISNRDRA_TEMPERATURE
    if cfg.LLM_PROVIDER == "sumopod":
        return cfg.SUMOPOD_TEMPERATURE
    if cfg.LLM_PROVIDER == "openrouter":
        return cfg.OPENROUTER_TEMPERATURE
    if cfg.LLM_PROVIDER == "gemini":
        return cfg.GEMINI_TEMPERATURE
    return cfg.OLLAMA_TEMPERATURE


def get_current_max_tokens(cfg):
    if cfg.LLM_PROVIDER == "api-isnrdra":
        return cfg.API_ISNRDRA_MAX_TOKENS
    if cfg.LLM_PROVIDER == "sumopod":
        return cfg.SUMOPOD_MAX_TOKENS
    if cfg.LLM_PROVIDER == "openrouter":
        return cfg.OPENROUTER_MAX_TOKENS
    if cfg.LLM_PROVIDER == "gemini":
        return cfg.GEMINI_MAX_TOKENS
    return cfg.OLLAMA_NUM_PREDICT


def apply_settings(cfg, settings: dict) -> None:
    if "provider" in settings:
        cfg.LLM_PROVIDER = settings["provider"]

    provider = cfg.LLM_PROVIDER

    if "model" in settings:
        if provider == "api-isnrdra":
            cfg.API_ISNRDRA_MODEL = settings["model"]
        elif provider == "sumopod":
            cfg.SUMOPOD_MODEL = settings["model"]
        elif provider == "openrouter":
            cfg.OPENROUTER_MODEL = settings["model"]
        elif provider == "gemini":
            cfg.GEMINI_MODEL = settings["model"]
        else:
            cfg.OLLAMA_MODEL = settings["model"]

    if "temperature" in settings:
        temperature = float(settings["temperature"])
        if provider == "api-isnrdra":
            cfg.API_ISNRDRA_TEMPERATURE = temperature
        elif provider == "sumopod":
            cfg.SUMOPOD_TEMPERATURE = temperature
        elif provider == "openrouter":
            cfg.OPENROUTER_TEMPERATURE = temperature
        elif provider == "gemini":
            cfg.GEMINI_TEMPERATURE = temperature
        else:
            cfg.OLLAMA_TEMPERATURE = temperature

    if "num_predict" in settings:
        max_tokens = int(settings["num_predict"])
        if provider == "api-isnrdra":
            cfg.API_ISNRDRA_MAX_TOKENS = max_tokens
        elif provider == "sumopod":
            cfg.SUMOPOD_MAX_TOKENS = max_tokens
        elif provider == "openrouter":
            cfg.OPENROUTER_MAX_TOKENS = max_tokens
        elif provider == "gemini":
            cfg.GEMINI_MAX_TOKENS = max_tokens
        else:
            cfg.OLLAMA_NUM_PREDICT = max_tokens

    if "num_ctx" in settings:
        cfg.OLLAMA_NUM_CTX = int(settings["num_ctx"])
    if "topk_retrieve" in settings:
        cfg.TOPK_RETRIEVE = int(settings["topk_retrieve"])
    if "topk_rerank" in settings:
        cfg.TOPK_RERANK = int(settings["topk_rerank"])
    if "min_score" in settings:
        cfg.MIN_SCORE_THRESHOLD = float(settings["min_score"])
    if "max_context" in settings:
        cfg.MAX_CONTEXT_CHARS = int(settings["max_context"])
    if "semantic_weight" in settings:
        semantic_weight = float(settings["semantic_weight"])
        cfg.SEMANTIC_WEIGHT = semantic_weight
        cfg.LEXICAL_WEIGHT = 1.0 - semantic_weight

    if "ragas_provider" in settings:
        cfg.RAGAS_PROVIDER = settings["ragas_provider"]
        os.environ["RAGAS_PROVIDER"] = cfg.RAGAS_PROVIDER

    if "ragas_model" in settings:
        cfg.RAGAS_JUDGE_MODEL = settings["ragas_model"]
        os.environ["RAGAS_JUDGE_MODEL"] = cfg.RAGAS_JUDGE_MODEL

    # Embedding provider untuk chatbot
    if "embed_provider" in settings:
        cfg.EMBED_PROVIDER = settings["embed_provider"].strip().lower()
        os.environ["EMBED_PROVIDER"] = cfg.EMBED_PROVIDER

    if "embed_model" in settings:
        embed_model = settings["embed_model"].strip()
        if cfg.EMBED_PROVIDER == "sumopod":
            cfg.SUMOPOD_EMBED_MODEL = embed_model
            os.environ["SUMOPOD_EMBED_MODEL"] = embed_model
        else:
            cfg.EMBED_MODEL = embed_model
            os.environ["EMBED_MODEL"] = embed_model

    # RAGAS embedding provider (bisa sumopod atau local)
    if "ragas_embed_provider" in settings:
        cfg.RAGAS_EMBED_PROVIDER = settings["ragas_embed_provider"].strip().lower()
        os.environ["RAGAS_EMBED_PROVIDER"] = cfg.RAGAS_EMBED_PROVIDER

    if "ragas_embed_model" in settings:
        cfg.RAGAS_EMBED_MODEL = settings["ragas_embed_model"].strip()
        os.environ["RAGAS_EMBED_MODEL"] = cfg.RAGAS_EMBED_MODEL

    if rag.QUERY_CACHE is not None:
        rag.QUERY_CACHE.clear()
        logger.info("Query cache cleared after settings update")


def load_persistent_settings(cfg):
    if not SETTINGS_FILE.exists():
        return None
    try:
        with SETTINGS_FILE.open("r", encoding="utf-8") as file_obj:
            saved = json.load(file_obj)
        apply_settings(cfg, saved)
        logger.info("Settings loaded from %s", SETTINGS_FILE)
        return saved
    except Exception as exc:
        logger.warning("Failed to load settings from %s: %s", SETTINGS_FILE, exc)
        return None


def save_persistent_settings(settings: dict) -> None:
    try:
        with SETTINGS_FILE.open("w", encoding="utf-8") as file_obj:
            json.dump(settings, file_obj, indent=2)
        logger.info("Settings saved to %s", SETTINGS_FILE)
    except Exception as exc:
        logger.warning("Failed to save settings to %s: %s", SETTINGS_FILE, exc)
