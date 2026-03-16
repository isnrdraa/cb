from typing import Dict, List, Optional

from rag import config as cfg


def build_context(docs: List[Dict], max_chars: Optional[int] = None) -> str:
    if max_chars is None:
        max_chars_val = int(cfg.MAX_CONTEXT_CHARS or 1500)
    else:
        max_chars_val = int(max_chars)

    blocks = []
    total = 0

    for i, doc in enumerate(docs, 1):
        text = doc.get("text", "").strip()
        if not text:
            continue

        remaining = max_chars_val - total
        if remaining <= 0:
            break

        if len(text) > remaining:
            text = text[:remaining] + "..."

        title = doc.get("title", "Dokumen")
        header = f"[{i}] {title}"

        meta = []
        if doc.get("source"):
            meta.append(doc["source"])
        if doc.get("section"):
            meta.append(doc["section"])
        if doc.get("url"):
            meta.append(doc["url"])
        if meta:
            header += f" ({' • '.join(meta)})"

        block = f"{header}\n{text}"
        blocks.append(block)
        total += len(block)

    return "\n\n---\n\n".join(blocks) if blocks else "(Tidak ada konteks)"


def build_sources_list(docs: List[Dict], max_sources: Optional[int] = None) -> str:
    if max_sources is None:
        max_sources_val = int(cfg.MAX_SOURCES_DISPLAY or 5)
    else:
        max_sources_val = int(max_sources)

    lines = ["Sumber:"]
    seen = set()

    for i, doc in enumerate(docs[:max_sources_val], 1):
        title = doc.get("title", "Dokumen")
        url = doc.get("url", "")

        if (title, url) in seen:
            continue
        seen.add((title, url))

        line = f"{i}. {title}"
        if url:
            line += f"\n   {url}"
        lines.append(line)

    return "\n".join(lines)
