import hashlib
import logging
from io import StringIO
from contextlib import redirect_stderr, redirect_stdout
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from rag import config as cfg

logger = logging.getLogger(__name__)

EMBEDDER: Optional[SentenceTransformer] = None
EMBED_DIM: Optional[int] = None

EMBEDDINGS_CACHE_DIR = cfg.DATA_DIR
EMBEDDINGS_CACHE_FILE = EMBEDDINGS_CACHE_DIR / "embeddings_cache.npz"


def get_openrouter_embeddings(texts: List[str], batch_size: int = 50) -> np.ndarray:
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
            if "data" not in data:
                raise RuntimeError(f"Unexpected OpenRouter embeddings response: {data}")

            sorted_data = sorted(data["data"], key=lambda x: x["index"])
            batch_embeddings = [item["embedding"] for item in sorted_data]
            all_embeddings.extend(batch_embeddings)

            if EMBED_DIM is None and batch_embeddings:
                EMBED_DIM = len(batch_embeddings[0])
        except requests.exceptions.RequestException as e:
            logger.error(f"OpenRouter embeddings API error: {e}")
            raise RuntimeError(f"OpenRouter embeddings failed: {e}")

        if len(texts) > batch_size:
            logger.info(f"Embedded {min(i + batch_size, len(texts))}/{len(texts)} texts...")

    return np.asarray(all_embeddings, dtype="float32")


def get_single_embedding(text: str) -> np.ndarray:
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
        raise RuntimeError(f"Unexpected response: {data}")

    if EMBEDDER is None:
        raise RuntimeError("Local embedder not initialized")
    return EMBEDDER.encode([text], normalize_embeddings=True)


def _compute_data_hash(texts: List[str], model_name: str) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(str(len(texts)).encode("utf-8"))
    for text in texts:
        h.update(text.encode("utf-8"))
    return h.hexdigest()


def load_cached_embeddings(expected_hash: str) -> Optional[np.ndarray]:
    if not EMBEDDINGS_CACHE_FILE.exists():
        return None
    try:
        data = np.load(EMBEDDINGS_CACHE_FILE, allow_pickle=True)
        cached_hash = str(data["data_hash"])
        if cached_hash == expected_hash:
            embeddings = data["embeddings"]
            logger.info(f"Loaded cached embeddings: {embeddings.shape} (hash OK)")
            return embeddings
        logger.info("Embedding cache hash mismatch — will regenerate")
        return None
    except Exception as e:
        logger.warning(f"Failed to load embedding cache: {e}")
        return None


def save_embeddings_cache(embeddings: np.ndarray, data_hash: str):
    try:
        EMBEDDINGS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(EMBEDDINGS_CACHE_FILE, embeddings=embeddings, data_hash=np.array(data_hash))
        size_mb = EMBEDDINGS_CACHE_FILE.stat().st_size / (1024 * 1024)
        logger.info(f"Embeddings cached to {EMBEDDINGS_CACHE_FILE.name} ({size_mb:.1f} MB)")
    except Exception as e:
        logger.warning(f"Failed to save embedding cache: {e}")


def initialize_local_embedder():
    global EMBEDDER

    if EMBEDDER is None:
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            EMBEDDER = SentenceTransformer(cfg.LOCAL_EMBED_MODEL)
    return EMBEDDER
