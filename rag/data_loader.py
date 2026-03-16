import json
import logging
import re
from pathlib import Path
from typing import Dict, List

from rag import config as cfg

logger = logging.getLogger(__name__)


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
    logger.info(
        f"Total: {len(all_chunks)} chunks (FTI:{len(fti)}, IG:{len(ig)}, "
        f"Doc:{len(doc)}, Glossary:{len(glossary)})"
    )
    return all_chunks
