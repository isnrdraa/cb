import logging
import time
from typing import Dict, List, Optional

from rag import config as cfg

logger = logging.getLogger(__name__)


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
                "keep_alive": "10m",
                "options": {
                    "num_ctx": cfg.OLLAMA_NUM_CTX,
                    "num_predict": cfg.OLLAMA_NUM_PREDICT,
                    "temperature": cfg.OLLAMA_TEMPERATURE,
                    "num_batch": cfg.OLLAMA_NUM_BATCH,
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
    if not response.candidates:
        finish = getattr(response, "prompt_feedback", None)
        raise RuntimeError(f"Gemini tidak mengembalikan kandidat. Feedback: {finish}")

    parts = response.candidates[0].content.parts or []
    return "\n".join(p.text for p in parts if hasattr(p, "text")).strip()


def call_openrouter(prompt: str, conversation_history: Optional[List[Dict]] = None) -> str:
    import requests

    if not cfg.OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not set")

    headers = {
        "Authorization": f"Bearer {cfg.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": cfg.OPENROUTER_SITE_URL,
        "X-Title": cfg.OPENROUTER_SITE_NAME,
    }

    messages = [{"role": "system", "content": cfg.SYSTEM_PROMPT}]
    if conversation_history:
        for msg in conversation_history:
            messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })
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
        raise RuntimeError(f"Unexpected OpenRouter response: {data}")
    except requests.exceptions.RequestException as e:
        logger.error(f"OpenRouter API error: {e}")
        raise RuntimeError(f"OpenRouter API failed: {e}")


def call_api_isnrdra(prompt: str, conversation_history: Optional[List[Dict]] = None) -> str:
    import requests

    if not cfg.API_ISNRDRA_API_KEY:
        raise RuntimeError("API_ISNRDRA_API_KEY not set")

    headers = {
        "Authorization": f"Bearer {cfg.API_ISNRDRA_API_KEY}",
        "Content-Type": "application/json",
    }

    messages = [{"role": "system", "content": cfg.SYSTEM_PROMPT}]
    if conversation_history:
        for msg in conversation_history:
            messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": cfg.API_ISNRDRA_MODEL,
        "messages": messages,
        "temperature": cfg.API_ISNRDRA_TEMPERATURE,
        "max_tokens": cfg.API_ISNRDRA_MAX_TOKENS,
    }
    if cfg.API_ISNRDRA_REASONING_EFFORT:
        payload["reasoning_effort"] = cfg.API_ISNRDRA_REASONING_EFFORT

    try:
        response = requests.post(
            cfg.API_ISNRDRA_API_URL,
            headers=headers,
            json=payload,
            timeout=60
        )
        response.raise_for_status()

        data = response.json()
        if "choices" in data and len(data["choices"]) > 0:
            return data["choices"][0]["message"]["content"].strip()
        raise RuntimeError(f"Unexpected api-isnrdra response: {data}")
    except requests.exceptions.RequestException as e:
        logger.error(f"api-isnrdra API error: {e}")
        raise RuntimeError(f"api-isnrdra API failed: {e}")


def call_sumopod(prompt: str, conversation_history: Optional[List[Dict]] = None) -> str:
    import requests

    if not cfg.SUMOPOD_API_KEY:
        raise RuntimeError("SUMOPOD_API_KEY not set")

    headers = {
        "Authorization": f"Bearer {cfg.SUMOPOD_API_KEY}",
        "Content-Type": "application/json",
    }

    messages = [{"role": "system", "content": cfg.SYSTEM_PROMPT}]
    if conversation_history:
        for msg in conversation_history:
            messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": cfg.SUMOPOD_MODEL,
        "messages": messages,
        "temperature": cfg.SUMOPOD_TEMPERATURE,
        "max_tokens": cfg.SUMOPOD_MAX_TOKENS,
    }

    try:
        response = requests.post(
            cfg.SUMOPOD_API_URL,
            headers=headers,
            json=payload,
            timeout=60
        )
        response.raise_for_status()

        data = response.json()
        if "choices" in data and len(data["choices"]) > 0:
            return data["choices"][0]["message"]["content"].strip()
        raise RuntimeError(f"Unexpected SumoPod response: {data}")
    except requests.exceptions.RequestException as e:
        logger.error(f"SumoPod API error: {e}")
        raise RuntimeError(f"SumoPod API failed: {e}")


def call_llm(prompt: str, conversation_history: Optional[List[Dict]] = None) -> str:
    start = time.time()
    try:
        if cfg.LLM_PROVIDER == "gemini":
            result = call_gemini(prompt)
        elif cfg.LLM_PROVIDER == "api-isnrdra":
            result = call_api_isnrdra(prompt, conversation_history)
        elif cfg.LLM_PROVIDER == "sumopod":
            result = call_sumopod(prompt, conversation_history)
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
