from __future__ import annotations

import re
from typing import List, Optional

def split_into_sentences_preserve_lists(text: str) -> List[str]:
    lines = [ln.rstrip() for ln in (text or "").splitlines()]
    blocks: List[str] = []
    buf: List[str] = []

    bullet_re = re.compile(r'^\s*([\-*•]|\d+[\).\]])\s+')

    def flush():
        nonlocal buf
        if buf:
            blocks.append(" ".join(buf).strip())
            buf = []

    for ln in lines:
        if not ln.strip():
            flush()
            continue
        if bullet_re.match(ln):
            flush()
            blocks.append(ln.strip())
        else:
            buf.append(ln.strip())
    flush()

    sentences: List[str] = []
    for b in blocks:
        if bullet_re.match(b):
            sentences.append(b)
            continue
        s = b
        start = 0
        for m in re.finditer(r'([.!?])\s+', s):
            end = m.end()
            piece = s[start:end].strip()
            if piece:
                sentences.append(piece)
            start = end
        tail = s[start:].strip()
        if tail:
            sentences.append(tail)
    return [x for x in sentences if x.strip()]

def chunk_text_safe(
    text: str,
    chunk_size: int = 1400,
    chunk_overlap: int = 180,
    max_chunks: int = 18
) -> List[str]:
    if not text or not text.strip():
        return []
    sents = split_into_sentences_preserve_lists(text)

    def pack(cs: int, ov: int) -> List[str]:
        chunks: List[str] = []
        buf = ""
        for sent in sents:
            if not buf:
                buf = sent
                continue
            if len(buf) + 1 + len(sent) <= cs:
                buf = f"{buf} {sent}".strip()
            else:
                chunks.append(buf.strip())
                if ov > 0:
                    buf = (buf[-ov:] + " " + sent).strip()
                else:
                    buf = sent
        if buf.strip():
            chunks.append(buf.strip())
        return chunks

    cs = chunk_size
    ov = max(0, min(chunk_overlap, cs // 2))
    for _ in range(10):
        chunks = pack(cs, ov)
        if len(chunks) <= max_chunks:
            return chunks
        cs = int(cs * 1.3)
        ov = max(0, min(ov, cs // 2))

    # fallback merge
    chunks = pack(cs, ov)
    if len(chunks) <= max_chunks:
        return chunks
    merged: List[str] = []
    buf = ""
    for ch in chunks:
        buf = (buf + "\n\n" + ch).strip() if buf else ch
        if len(merged) < max_chunks - 1 and len(buf) > cs:
            merged.append(buf)
            buf = ""
    if buf:
        merged.append(buf)
    if len(merged) > max_chunks:
        merged = merged[:max_chunks-1] + ["\n\n".join(merged[max_chunks-1:])]
    return merged
