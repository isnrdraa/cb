from __future__ import annotations

import json
import hashlib
from typing import Dict, Any, List
from pathlib import Path

from config import (
    SCRAPER_OUTPUT_JSON,
    FTI_CHUNKS_JSON,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MAX_CHUNKS_PER_DOC,
)
from preprocess import normalize_text
from chunking import chunk_text_safe

def make_id(prefix: str, text: str) -> str:
    h = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return f"{prefix}_{h}"


def ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


# ========================
# CORE
# ========================
def add_doc(
    chunks: List[Dict[str, Any]],
    doc_id_prefix: str,
    url: str,
    title: str,
    raw_text: str,
    meta: Dict[str, Any],
) -> None:
    if not raw_text or not raw_text.strip():
        return

    clean = normalize_text(raw_text)

    parts = chunk_text_safe(
        clean,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        max_chunks=MAX_CHUNKS_PER_DOC,
    )

    for i, p in enumerate(parts):
        chunks.append(
            {
                "id": make_id(f"{doc_id_prefix}_{i}", p),
                "url": url,
                "title": title,
                "chunk_index": i,
                "text": p,
                "metadata": meta,
            }
        )


def main():
    # cek scraper output
    if not SCRAPER_OUTPUT_JSON.exists():
        raise FileNotFoundError(
            f"Scraper output not found: {SCRAPER_OUTPUT_JSON}\n"
            "Run: python scrapers/main.py first"
        )

    ensure_dir(FTI_CHUNKS_JSON)

    with open(SCRAPER_OUTPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks: List[Dict[str, Any]] = []

    # === SECTIONS ===
    for sec in ["profil", "visi_misi", "fasilitas", "kemahasiswaan"]:
        d = data.get(sec) or {}
        add_doc(
            chunks,
            doc_id_prefix=f"section_{sec}",
            url=d.get("url", ""),
            title=d.get("title", ""),
            raw_text=d.get("text", ""),
            meta={"type": "section", "section": sec},
        )

    # === PROGRAMS ===
    programs = data.get("programs") or {}
    for label, p in programs.items():
        url = p.get("url", "")
        title = p.get("title") or label

        # article
        add_doc(
            chunks,
            doc_id_prefix=f"program_{label}_article",
            url=url,
            title=title,
            raw_text=p.get("article", ""),
            meta={"type": "program", "program": label, "part": "article"},
        )

        # tabs
        for tab_key, tab in (p.get("tabs") or {}).items():
            add_doc(
                chunks,
                doc_id_prefix=f"program_{label}_tab_{tab_key}",
                url=url,
                title=f"{title} - {tab.get('title', '')}",
                raw_text=tab.get("text", ""),
                meta={
                    "type": "program",
                    "program": label,
                    "part": "tab",
                    "tab": tab_key,
                    "tab_title": tab.get("title", ""),
                },
            )

    with open(FTI_CHUNKS_JSON, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"[✓] Saved chunks: {FTI_CHUNKS_JSON} (n={len(chunks)})")


if __name__ == "__main__":
    main()
