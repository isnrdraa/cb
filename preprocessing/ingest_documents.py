from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Any, List

from pypdf import PdfReader
from docx import Document
from pptx import Presentation
import openpyxl

# Tambah PROJECT_ROOT (satu level di atas: preprocessing/ -> project root)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Lokasi path disatukan di config.paths (di project root, bukan di openrouter/)
from config.paths import (
    DOCUMENTS_DIR as DOCUMENT_INPUT_DIR,
    DOCUMENT_CHUNKS as DOCUMENT_CHUNKS_JSON,
)

from preprocess import normalize_text
from chunking import chunk_text_safe

# Constants (dulu dari config.py)
CHUNK_SIZE = 1400
CHUNK_OVERLAP = 180
MAX_CHUNKS_PER_DOC = 18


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
    """
    Ekstrak teks dari PDF dengan format yang lebih rapi:
    - Hilangkan banyak spasi / baris kosong ganda
    - Gabungkan baris menjadi paragraf
    - Buang baris yang kemungkinan hanya nomor halaman
    Tidak menambahkan tag [Page X] supaya chunk lebih bersih.
    """
    reader = PdfReader(path)
    pages: List[str] = []

    for page in reader.pages:
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""

        raw = raw.replace("\u00a0", " ")
        if not raw.strip():
            continue

        lines = [ln.strip() for ln in raw.splitlines()]

        cleaned: List[str] = []
        for ln in lines:
            if not ln:
                cleaned.append("")
                continue
            # buang baris yang hanya angka (sering nomor halaman)
            if ln.isdigit():
                continue
            cleaned.append(ln)

        # gabungkan ke paragraf
        paras: List[str] = []
        buf: List[str] = []
        for ln in cleaned:
            if not ln:
                if buf:
                    paras.append(" ".join(buf).strip())
                    buf = []
            else:
                buf.append(ln)
        if buf:
            paras.append(" ".join(buf).strip())

        page_text = "\n".join(p for p in paras if p)
        if page_text:
            pages.append(page_text)

    return "\n\n".join(pages).strip()


def extract_docx(path: Path) -> str:
    doc = Document(path)
    return "\n".join(
        p.text.strip()
        for p in doc.paragraphs
        if p.text and p.text.strip()
    ).strip()


def extract_pptx(path: Path) -> str:
    prs = Presentation(path)
    slides: List[str] = []
    for i, slide in enumerate(prs.slides, start=1):
        texts: List[str] = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                t = shape.text.strip()
                if t:
                    texts.append(t)
        if texts:
            # Tidak pakai tag [Slide X], cukup judul: "Slide X:" di awal
            slide_text = f"Slide {i}: " + " ".join(texts)
            slides.append(slide_text)
    return "\n\n".join(slides).strip()


def extract_xlsx(path: Path) -> str:
    wb = openpyxl.load_workbook(path, data_only=True)
    sheets_text: List[str] = []
    for ws in wb.worksheets:
        rows_text: List[str] = []
        for row in ws.iter_rows(values_only=True):
            cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
            if cells:
                rows_text.append(" | ".join(cells))
        if rows_text:
            sheets_text.append(f"Sheet {ws.title}:\n" + "\n".join(rows_text))
    return "\n\n".join(sheets_text).strip()


# ========================
# MAIN
# ========================
def main() -> None:
    src_dir = Path(DOCUMENT_INPUT_DIR)
    ensure_dir(Path(DOCUMENT_CHUNKS_JSON))

    all_chunks: List[Dict[str, Any]] = []

    if not src_dir.exists():
        print(f"[!] Document folder tidak ada: {src_dir}")
        return

    files = sorted(
        f for f in src_dir.iterdir()
        if f.is_file() and f.suffix.lower() in {".pdf", ".docx", ".pptx", ".xlsx"}
    )

    if not files:
        print(f"[!] Tidak ada dokumen di {src_dir}")
        return

    for path in files:
        ext = path.suffix.lower()
        if ext == ".pdf":
            raw = extract_pdf(path)
        elif ext == ".docx":
            raw = extract_docx(path)
        elif ext == ".pptx":
            raw = extract_pptx(path)
        elif ext == ".xlsx":
            raw = extract_xlsx(path)
        else:
            continue

        if not raw.strip():
            continue

        clean = normalize_text(raw)
        chunks = chunk_text_safe(
            clean,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            max_chunks=MAX_CHUNKS_PER_DOC,
        )

        for idx, text in enumerate(chunks):
            all_chunks.append(
                {
                    "id": make_id(f"doc_{path.name}_{idx}", text),
                    "source": str(path),
                    "title": path.stem,
                    "chunk_index": idx,
                    "text": text,
                    "metadata": {
                        "type": "document",
                        "ext": ext,
                        "file": path.name,
                    },
                }
            )

    ensure_dir(Path(DOCUMENT_CHUNKS_JSON))
    with open(DOCUMENT_CHUNKS_JSON, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"[✓] Saved document chunks: {DOCUMENT_CHUNKS_JSON} (n={len(all_chunks)})")


if __name__ == "__main__":
    main()
