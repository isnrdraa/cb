from __future__ import annotations

import re
from typing import List

def normalize_text(text: str) -> str:
    """
    Preprocess ringan untuk RAG:
    - normalisasi whitespace
    - rapihin bullet
    - hapus duplikasi paragraf (exact duplicate) secara sederhana
    """
    t = (text or "").replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    # normalize bullets to "- "
    t = re.sub(r"\n\s*[•*]\s+", "\n- ", t)
    t = re.sub(r"\n\s*-\s*", "\n- ", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()

    # dedupe paragraph exact
    paras = [p.strip() for p in t.split("\n\n") if p.strip()]
    seen = set()
    out: List[str] = []
    for p in paras:
        key = p
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return "\n\n".join(out).strip()
