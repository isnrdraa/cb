from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Dict, Any, List

from pypdf import PdfReader
from docx import Document
from pptx import Presentation
from openpyxl import load_workbook

from config import (
    DOCUMENT_INPUT_DIR,
    DOCUMENT_CHUNKS_JSON,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MAX_CHUNKS_PER_DOC,
)
from preprocess import normalize_text
from chunking import chunk_text_safe


# ========================
# UTIL
# ========================
def make_id(prefix: str, text: str) -> str:
    h = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return f"{prefix}_{h}"


def ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


# ========================
# EXTRACTORS
# ========================
def extract_pdf(path: Path) -> str:
    reader = PdfReader(path)
    parts = []
    for i, page in enumerate(reader.pages):
        try:
            t = page.extract_text() or ""
        except Exception:
            t = ""
        if t.strip():
            parts.append(f"[Page {i+1}]\n{t.strip()}")
    return "\n\n".join(parts)


def extract_docx(path: Path) -> str:
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def extract_pptx(path: Path) -> str:
    prs = Presentation(path)
    texts = []
    for i, slide in enumerate(prs.slides):
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                texts.append(f"[Slide {i+1}] {shape.text.strip()}")
    return "\n".join(texts)


def extract_xlsx(path: Path) -> str:
    wb = load_workbook(path, read_only=True, data_only=True)
    texts = []
    for sheet in wb:
        for row in sheet.iter_rows(values_only=True):
            line = " ".join(str(c) for c in row if c is not None)
            if line.strip():
                texts.append(line)
    return "\n".join(texts)


# ========================
# MAIN
# ========================
def main():
    DOCUMENT_INPUT_DIR.mkdir(exist_ok=True)
    ensure_dir(DOCUMENT_CHUNKS_JSON)

    out: List[Dict[str, Any]] = []

    for path in DOCUMENT_INPUT_DIR.iterdir():
        if not path.is_file():
            continue

        suffix = path.suffix.lower()
        if suffix == ".pdf":
            raw = extract_pdf(path)
        elif suffix == ".docx":
            raw = extract_docx(path)
        elif suffix == ".pptx":
            raw = extract_pptx(path)
        elif suffix == ".xlsx":
            raw = extract_xlsx(path)
        else:
            continue  # skip unsupported

        clean = normalize_text(raw)
        chunks = chunk_text_safe(
            clean,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            max_chunks=MAX_CHUNKS_PER_DOC,
        )

        for i, c in enumerate(chunks):
            out.append({
                "id": make_id(f"{path.stem}_{i}", c),
                "url": f"file://{path.resolve()}",
                "title": path.name,
                "chunk_index": i,
                "text": c,
                "metadata": {
                    "type": "document",
                    "file": path.name,
                    "ext": suffix,
                },
            })

    with open(DOCUMENT_CHUNKS_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[✓] Saved document chunks: {DOCUMENT_CHUNKS_JSON} (n={len(out)})")


if __name__ == "__main__":
    main()
