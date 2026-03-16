import os
import re
import json
import time
import html
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import faiss
import requests
import pymysql
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv
try:
    from google import genai as genai_client
    from google.genai import types as genai_types
except ImportError:
    genai_client = None
    genai_types = None

try:
    import config
except ImportError:
    config = None

# di atas uksw_rag.py
from infiter_site import (
    parse_hints,
    is_uksw_query,
    is_visi_misi_query,
    detect_visi_misi_scope,
)


# ============ ENV & Path ============
ROOT = Path(__file__).resolve().parent
ENV_PATH = ROOT / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)

OLLAMA_API    = os.getenv("OLLAMA_API", "http://localhost:11434/api/generate").strip()
PRIMARY_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b").strip()
FALLBACKS     = [s.strip() for s in os.getenv("OLLAMA_FALLBACKS", "qwen2.5:3b-instruct,phi3:mini").split(",") if s.strip()]
EMBED_MODEL   = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small").strip()
DATA_DIR      = os.getenv("DATA_DIR", "data").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

TOPK_RETRIEVE    = int(os.getenv("TOPK_RETRIEVE", "24"))
TOPK_RERANK      = int(os.getenv("TOPK_RERANK", "6"))
CTX_LIMIT_CHARS  = int(os.getenv("CTX_LIMIT_CHARS", "2200"))
RANK_THRESHOLD   = float(os.getenv("RANK_THRESHOLD", "0.25"))
USE_WEB_FALLBACK = os.getenv("USE_WEB_FALLBACK", "true").lower() == "true"
MAX_SOURCES      = int(os.getenv("MAX_SOURCES", "3"))
USE_LLM_EXPLANATION  = os.getenv("USE_LLM_EXPLANATION", "true").lower() == "true"

DB_CFG = dict(
    host=os.getenv("DB_HOST", "127.0.0.1"),
    port=int(os.getenv("DB_PORT", "3306")),
    user=os.getenv("DB_USER", "root"),
    password=os.getenv("DB_PASS", ""),
    database=os.getenv("DB_NAME", "chatbot"),
    charset="utf8mb4",
    cursorclass=pymysql.cursors.DictCursor,
)

# ============ Utils dasar ============

def clean_text(s: str) -> str:
    s = (s or "")
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def normalize_snippet(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()

def answer_looks_like_error(ans: str) -> bool:
    if not ans:
        return True
    s = ans.strip()
    low = s.lower()
    if s.startswith("Error:"):
        return True
    if "traceback" in low:
        return True
    return False

def is_no_info_answer(ans: str) -> bool:
    if not ans:
        return True
    s = ans.strip()
    low = s.lower()
    marker = "tidak ditemukan di konteks."
    if s == "Tidak ditemukan di konteks." or low == marker:
        return True
    if answer_looks_like_error(ans):
        return True
    return False

# ============ DB & File loaders ============

def get_conn():
    return pymysql.connect(**DB_CFG)

def load_from_mysql() -> List[Dict]:
    docs: List[Dict] = []
    try:
        conn = get_conn()
        cur = conn.cursor()

        # UKSW pages
        try:
            cur.execute("SELECT site, section, title, text, url FROM uksw_pages")
            for r in cur.fetchall():
                txt = (r.get("text") or "").strip()
                if not txt:
                    continue
                docs.append({
                    "text": clean_text(txt),
                    "source": r.get("url") or (r.get("title") or "UKSW"),
                    "title":  r.get("title") or "UKSW",
                    "section": (r.get("section") or "").lower(),
                    "site":   r.get("site") or "UKSW",
                    "url":    r.get("url") or "",
                })
        except Exception as e:
            print(f"[db] uksw_pages error: {e}")

        # FTI pages
        try:
            cur.execute("SELECT site, section, title, text, url FROM fti_pages")
            for r in cur.fetchall():
                txt = (r.get("text") or "").strip()
                if not txt:
                    continue
                docs.append({
                    "text": clean_text(txt),
                    "source": r.get("url") or (r.get("title") or "FTI"),
                    "title":  r.get("title") or "FTI",
                    "section": (r.get("section") or "").lower(),
                    "site":   r.get("site") or "FTI UKSW",
                    "url":    r.get("url") or "",
                })
        except Exception as e:
            print(f"[db] fti_pages error: {e}")

        # FTI news
        try:
            cur.execute("SELECT title, text, url, published_at FROM fti_news ORDER BY published_at DESC")
            for r in cur.fetchall():
                txt = (r.get("text") or "").strip()
                if not txt:
                    continue
                docs.append({
                    "text": clean_text(txt),
                    "source": r.get("url") or (r.get("title") or "Berita FTI"),
                    "title":  r.get("title") or "Berita FTI",
                    "section": "berita",
                    "site":   "FTI UKSW",
                    "url":    r.get("url") or "",
                })
        except Exception as e:
            print(f"[db] fti_news error: {e}")
                # PDF chunks
        try:
            cur.execute("SELECT title, text, url, site, section FROM pdf_chunks")
            for r in cur.fetchall():
                txt = (r.get("text") or "").strip()
                if not txt:
                    continue
                docs.append({
                    "text": clean_text(txt),
                    "source": r.get("url") or (r.get("title") or "PDF"),
                    "title": r.get("title") or "PDF",
                    "section": (r.get("section") or "pdf").lower(),
                    "site": r.get("site") or "PDF",
                    "url": r.get("url") or "",
                })
        except Exception as e:
            print(f"[db] pdf_chunks error: {e}")
        conn.close()
    except Exception as e:
        print(f"[db] gagal load: {e}")

    print(f"[db] dokumen DB: {len(docs)}")
    return docs

def _load_one_json(fp: Path, out: List[Dict]):
    try:
        with open(fp, "r", encoding="utf-8") as f:
            obj = json.load(f)
        arr = obj if isinstance(obj, list) else [obj]
        for it in arr:
            if not isinstance(it, dict):
                continue
            text = clean_text(it.get("text") or it.get("content") or "")
            if not text:
                continue
            md = it.get("metadata", {}) or {}
            out.append({
                "text": text,
                "source": md.get("url") or md.get("title") or fp.name,
                "title":  md.get("title") or fp.stem,
                "section": (md.get("section") or "").lower(),
                "site":   md.get("site") or "",
                "url":    md.get("url") or "",
            })
    except Exception as e:
        print(f"[file] gagal {fp.name}: {e}")

def load_from_files() -> List[Dict]:
    data_dir = Path(DATA_DIR)
    docs: List[Dict] = []
    if data_dir.exists():
        for fp in data_dir.glob("*.json"):
            _load_one_json(Path(fp), docs)
    print(f"[file] dokumen file: {len(docs)}")
    return docs

def load_corpus() -> List[Dict]:
    docs = load_from_mysql()
    if not docs:
        print("[build_index] DB kosong/errored, fallback ke file.")
        docs = load_from_files()
    return docs

# ============ Embedding + FAISS ============

CORPUS: List[Dict] = []
EMBEDDER: Optional[SentenceTransformer] = None
INDEX = None

def _ensure_2d_float32(x):
    a = np.asarray(x, dtype="float32")
    if a.ndim == 1:
        a = a.reshape(1, -1)
    return a

def build_index():
    global CORPUS, EMBEDDER, INDEX
    docs = load_corpus()
    if not docs:
        raise RuntimeError("Korpus kosong. Isi DB atau DATA_DIR/*.json dulu.")

    CORPUS = docs

    if EMBEDDER is None:
        print(f"[embed] load {EMBED_MODEL}")
        EMBEDDER = SentenceTransformer(EMBED_MODEL)

    texts = [d["text"] for d in CORPUS]
    vecs = EMBEDDER.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    vecs = _ensure_2d_float32(vecs)
    faiss.normalize_L2(vecs)
    dim = int(vecs.shape[1])
    INDEX = faiss.IndexFlatIP(dim)
    INDEX.add(vecs)
    print(f"[faiss] n={len(CORPUS)} dim={dim}")

def deep_retrieve(q: str, topn: int = TOPK_RERANK) -> List[Dict]:
    if not CORPUS or INDEX is None or EMBEDDER is None:
        return []

    q = (q or "").strip()
    if not q:
        return []

    ql = q.lower()
    toks = [t for t in re.split(r"\W+", ql) if t]
    tok_set = set(toks)

    site_hint, section_hint = parse_hints(q)

    # 1) lexical scoring manual
    lex_scores: Dict[int, float] = {}
    for i, d in enumerate(CORPUS):
        section = (d.get("section") or "").lower()
        title   = (d.get("title") or "").lower()
        text    = (d.get("text") or "").lower()
        site    = (d.get("site") or "").lower()

        lex = 0.0
        for t in tok_set:
            if len(t) < 3:
                continue
            if t in section:
                lex += 1.0
            if t in title:
                lex += 0.8
            if t in text:
                lex += 0.2

        if "uksw" in tok_set and "uksw" in site:
            lex += 0.4
        if "fti" in tok_set and "fti" in site:
            lex += 0.4

        if site_hint and site_hint in site:
            lex += 0.6

        if section_hint and section_hint in section:
            lex += 1.2

        if "profil" in tok_set and "fti" in tok_set:
            if ("visi" in title and "misi" in title) or ("visi" in text and "misi" in text):
                lex += 1.0

        if "visi" in tok_set and "misi" in tok_set:
            has_vm_section = ("visi" in section and "misi" in section)
            has_vm_title   = ("visi" in title and "misi" in title)
            if has_vm_section or has_vm_title:
                lex += 1.5
            if "kepemimpinan" in tok_set and "kepemimpinan" in (section + " " + title):
                lex += 1.0

        if lex > 0:
            lex_scores[i] = lex

    # 2) semantic via FAISS
    qv = EMBEDDER.encode([q], normalize_embeddings=True)
    qv = np.asarray(qv, dtype="float32")
    faiss.normalize_L2(qv)

    n_doc = len(CORPUS)
    k = min(max(TOPK_RETRIEVE, topn), n_doc)
    scores, idxs = INDEX.search(qv, k)
    sem_scores: Dict[int, float] = {int(i): float(s) for i, s in zip(idxs[0], scores[0]) if int(i) >= 0}

    candidates = set(sem_scores.keys()) | set(lex_scores.keys())
    if not candidates:
        return []

    max_lex = max(lex_scores.values()) if lex_scores else 1.0

    ranked: List[Dict] = []
    for i in candidates:
        d = CORPUS[i]
        s_sem = sem_scores.get(i, 0.0)
        s_sem_norm = (s_sem + 1.0) / 2.0 if s_sem > 0 else 0.0
        s_lex = lex_scores.get(i, 0.0)
        s_lex_norm = s_lex / max_lex if max_lex > 0 else 0.0

        alpha_sem, alpha_lex = 0.65, 0.35

        if "visi" in tok_set and "misi" in tok_set:
            alpha_sem, alpha_lex = 0.4, 0.6

        score = alpha_sem * s_sem_norm + alpha_lex * s_lex_norm

        d2 = d.copy()
        d2["_idx"] = i
        d2["_score"] = float(score)
        ranked.append(d2)

    ranked.sort(key=lambda x: x["_score"], reverse=True)
    if not ranked:
        return []

    top_pool = ranked[: max(topn * 3, topn)]
    max_score = top_pool[0]["_score"]
    abs_thr = RANK_THRESHOLD
    rel_thr = max_score * 0.25
    thr = max(abs_thr, rel_thr)

    filtered = [d for d in top_pool if d["_score"] >= thr]
    if not filtered:
        filtered = top_pool[:topn]

    if "visi" in tok_set and "misi" in tok_set:
        def is_visi_misi(doc: Dict) -> bool:
            sec = (doc.get("section") or "").lower()
            tit = (doc.get("title") or "").lower()
            blob = sec + " " + tit
            return ("visi" in blob and "misi" in blob)
        vm_docs = [d for d in filtered if is_visi_misi(d)]
        if vm_docs:
            others = [d for d in filtered if not is_visi_misi(d)]
            filtered = vm_docs + others

    return filtered[:topn]

# ============ Bangun jawaban DB ============

def format_db_body(text: str, mode: str = "auto") -> str:
    """
    Format ulang teks DB supaya lebih enak dibaca.

    mode:
      - "paragraph" → paragraf tanpa penomoran baru
      - "list"      → bullet list sederhana
      - "auto"      → heuristik dari isi teks
    """
    if not text:
        return ""

    # Normalisasi spasi
    raw = re.sub(r"\s+", " ", text).strip()

    # Deteksi kalau teks sudah punya penomoran (1., 2., dst)
    has_numbering = bool(re.search(r"\b\d+\.\s", raw))

    # Tentukan mode efektif
    if mode == "auto":
        mode_effective = "paragraph"
    else:
        mode_effective = mode

    if mode_effective == "paragraph" and has_numbering:
        pretty = re.sub(r"\s*(\d+\.\s+)", r"\n\1", raw).strip()
        return pretty

    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", raw)
    parts = [p.strip() for p in parts if p.strip()]

    if not parts:
        return raw

    if mode_effective == "list":
        return "\n".join(f"- {p}" for p in parts)

    # default: paragraf biasa tanpa penomoran baru
    return "\n".join(parts)
def build_db_answer(
    qtext: str,
    ctxs: List[Dict],
    max_sources: int = MAX_SOURCES,
    max_chars_per_source: int = 1500,
) -> str:
    """
    Rapikan jawaban dari DB lokal jadi format yang enak dibaca.
    - Untuk query 'visi misi' → pakai paragraf bullet
    - Untuk 'profil / tentang / sejarah / omb' → paragraf naratif
    - Lainnya → auto (heuristik simple di format_db_body)
    """
    lines = []
    lines.append("Menurut sumber berikut dalam database lokal:\n")

    ql = (qtext or "").lower()
    is_profile_query = any(
        kw in ql for kw in ["profil", "tentang", "sejarah", "omb"]
    )

    if "visi" in ql and "misi" in ql:
        body_mode = "paragraph"
    elif is_profile_query:
        body_mode = "paragraph"
    else:
        body_mode = "auto"

    seen = set()
    count = 0

    for c in ctxs:
        if count >= max_sources:
            break

        title = c.get("title") or "Sumber"
        url   = c.get("url") or ""
        site  = c.get("site") or ""
        sec   = c.get("section") or ""

        key = (title, url)
        if key in seen:
            continue
        seen.add(key)

        meta = []
        if site:
            meta.append(site)
        if sec:
            meta.append(sec)
        if url:
            meta.append(url)

        head = f"[{count+1}] {title}"
        if meta:
            head += f" ({' • '.join(meta)})"

        raw_text = (c.get("text") or "").strip()
        if max_chars_per_source is not None and len(raw_text) > max_chars_per_source:
            raw_text = raw_text[:max_chars_per_source].rstrip() + "…"

        if is_profile_query:
            # Profil / sejarah → satu blok paragraf rapi
            import re
            formatted = re.sub(r"\s+", " ", raw_text).strip()
        else:
            formatted = format_db_body(raw_text, mode=body_mode)

        lines.append(head)
        lines.append(formatted)
        lines.append("")

        count += 1

    return "\n".join(lines).strip()


def build_source_lines(ctxs: List[Dict], max_sources: int = MAX_SOURCES) -> List[str]:
    """
    Bikin daftar sumber singkat, tanpa mengulang-ulang URL yang sama.
    Format:
    1 Judul (URL)
    2 Judul lain (URL)
    """
    lines = []
    seen = set()
    idx = 1
    for c in ctxs:
        if len(lines) >= max_sources:
            break
        title = c.get("title") or "Sumber"
        url   = c.get("url") or ""
        key   = (title, url)
        if key in seen:
            continue
        seen.add(key)

        line = f"{idx} {title}"
        if url:
            line += f" ({url})"
        lines.append(line)
        idx += 1
    return lines

def split_into_chunks(text: str, max_len: int = 3500) -> List[str]:
    """
    Bagi teks panjang ke beberapa chunk, berusaha memotong di newline
    supaya tidak nyeleneh.
    """
    text = text or ""
    n = len(text)
    chunks = []
    start = 0

    while start < n:
        end = min(n, start + max_len)
        if end < n:
            cut = text.rfind("\n", start, end)
            if cut != -1 and cut > start + max_len * 0.4:
                end = cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end

    return chunks

# ============ Prompt & Ollama ============

def build_prompt_strict(query: str, ctxs: list, ctx_limit=CTX_LIMIT_CHARS) -> str:
    blocks: List[str] = []
    total = 0
    for i, c in enumerate(ctxs, 1):
        t = (c.get("text") or "").strip()
        if not t:
            continue
        if total + len(t) > ctx_limit:
            t = t[: max(2000, ctx_limit - total)]

        meta = []
        if c.get("site"):
            meta.append(c["site"])
        if c.get("section"):
            meta.append(c["section"])
        if c.get("url"):
            meta.append(c["url"])

        head = f"[{i}] {c.get('title') or 'Sumber'}"
        if meta:
            head += f" ({' • '.join(meta)})"

        blocks.append(head + "\n" + t)
        total += len(t)
        if total >= ctx_limit:
            break

    ctx = "\n\n---\n\n".join(blocks) if blocks else "(konteks kosong)"

    # =======================
    # 1) KLASIFIKASI PERTANYAAN
    # =======================
    ql = (query or "").lower()

    is_vm = is_visi_misi_query(query)
    scope = detect_visi_misi_scope(query) if is_vm else None

    is_profile_like = any(
        kw in ql for kw in ["profil", "tentang", "sejarah", "omb"]
    )

    is_academic_like = any(
        kw in ql
        for kw in [
            "kurikulum",
            "sistem pembelajaran",
            "sistem pendidikan",
            "beban studi",
            "sks",
            "mata kuliah",
            "perkuliahan",
        ]
    )

    is_prodi_like = any(
        kw in ql
        for kw in [
            "program studi",
            "prodi",
            "daftar prodi",
            "program sarjana",
            "program magister",
            "program doktor",
        ]
    )

    is_research_like = any(
        kw in ql
        for kw in [
            "penelitian",
            "riset",
            "pengabdian",
            "p2m",
            "pkm",
            "jurnal",
        ]
    )

    # =======================
    # 2) MODE KHUSUS
    # =======================
    if is_vm:
        if scope == "yptksw":
            scope_text = """
Pertanyaan ini tentang VISI & MISI YPTKSW (yayasan), bukan universitas dan bukan fakultas atau program studi.
Gunakan konteks yang di judul/section-nya jelas terkait YPTKSW.
Abaikan konteks yang jelas tentang UKSW sebagai universitas, Fakultas Teknologi Informasi (FTI UKSW), atau program studi tertentu.
"""
            header_label = "Visi & Misi YPTKSW"

        elif scope == "uksw":
            scope_text = """
Pertanyaan ini tentang VISI & MISI UKSW sebagai universitas.
Gunakan konteks dengan site atau judul yang jelas menunjukkan UKSW sebagai universitas (misalnya 'Visi Misi UKSW', 'Visi Universitas').
Abaikan bagian yang jelas-jelas milik YPTKSW, Fakultas Teknologi Informasi (FTI UKSW), dan program studi (contoh: 'Program Studi Sistem Informasi', 'Program Studi Teknik Informatika').
"""
            header_label = "Visi & Misi UKSW"

        elif scope == "kepemimpinan":
            scope_text = """
Pertanyaan ini tentang VISI & MISI KEPEMIMPINAN (misalnya visi misi rektorat).
Gunakan konteks yang judul/section-nya terkait kepemimpinan (misalnya 'Visi Misi Kepemimpinan').
Abaikan visi misi level universitas, fakultas, dan program studi jika tidak relevan dengan kepemimpinan.
"""
            header_label = "Visi & Misi Kepemimpinan UKSW"

        elif scope == "fti":
            scope_text = """
Pertanyaan ini tentang VISI & MISI FAKULTAS TEKNOLOGI INFORMASI (FTI UKSW).
Fokus pada konteks dengan site 'FTI UKSW' dan judul/section seperti 'Visi & Misi' untuk fakultas.
Abaikan visi misi universitas (UKSW), yayasan (YPTKSW), dan program studi (contoh: 'Program Studi Sistem Informasi', 'Program Studi Teknik Informatika', dst.).
"""
            header_label = "Visi & Misi Fakultas Teknologi Informasi UKSW"

        elif scope == "prodi":
            scope_text = """
Pertanyaan ini tentang PROGRAM STUDI tertentu.
Gunakan konteks dengan judul yang memuat nama program studi yang relevan (contoh: 'Program Studi Sistem Informasi', 'Program Studi Teknik Informatika', 'Program Studi Bisnis Digital', dst.).
Di dalam konteks tersebut, fokus pada bagian yang diawali dengan heading 'Visi' dan 'Misi' untuk program studi itu.
Abaikan visi misi level universitas, yayasan, dan fakultas.
"""
            header_label = "Visi & Misi Program Studi"

        else:
            scope_text = """
Pertanyaan ini berkaitan dengan VISI & MISI, tetapi levelnya (yayasan / universitas / fakultas / program studi) tidak disebutkan dengan jelas.
Jika di konteks ada beberapa kelompok (misalnya YPTKSW, UKSW, FTI, dan beberapa program studi), jelaskan secara terpisah dan beri label yang jelas untuk masing-masing.
"""
            header_label = "Visi & Misi"

        extra_instr = f"""
MODE VISI-MISI

Gunakan informasi di header konteks seperti:
[1] Judul (site • section • url)
untuk membedakan mana yang level universitas (UKSW), yayasan (YPTKSW), fakultas (FTI UKSW), dan program studi.

Tugas Anda:
- Rapikan teks VISI dan MISI berdasarkan konteks yang relevan dengan fokus berikut:

{scope_text}

- Pertahankan isi kalimat sedekat mungkin dengan teks di konteks (boleh merapikan spasi/tanda baca, tetapi JANGAN mengubah makna).
- Jika ada daftar gabungan seperti: "Visi 1. ... 2. ... Misi 3. ... 4. ...", pecah menjadi format yang rapi:

{header_label}:
  Visi:
    1. ...
    2. ...
  Misi:
    1. ...
    2. ...
    (dst, sesuai yang tertulis di konteks)

- Gunakan HANYA butir yang secara eksplisit tertulis di konteks. Jangan menambah butir baru.
- Jika konteks tampak tidak lengkap (misalnya penomoran melompat atau isi terpotong), tulis butir yang ada dan tambahkan catatan singkat bahwa informasi di konteks tidak lengkap.
- Abaikan bagian lain yang tidak diminta (misalnya profil lulusan, kurikulum, beban studi) jika pertanyaannya hanya tentang visi dan misi.
- JIKA TEKS SANGAT PANJANG: Ambil inti sarinya saja tetapi JANGAN mengubah kata-kata kunci atau makna. JANGAN mengarang.
- FORMAT: Gunakan bullet points jika ada lebih dari satu poin.
"""

    elif is_profile_like:
        extra_instr = """
MODE PROFIL & SEJARAH

- Jawab dalam bentuk PARAGRAF NARATIF yang utuh dan mengalir.
- ABAIKAN konteks yang jelas berupa BERITA/NEWS/ARTIKEL KEGIATAN (rapat kerja, seminar, kunjungan, dsb.) kecuali memang relevan langsung dengan profil yang diminta.
- Fokus pada:
  - Sejarah singkat berdirinya institusi (universitas atau fakultas).
  - Deskripsi umum (peran, karakter, kekhasan).
  - Lokasi kampus / gedung utama jika ada di konteks.
  - Gambaran umum sistem pembelajaran atau tata kelola jika muncul di konteks.
- Jika teks sumber sangat panjang, buat ringkasan naratif yang padat tanpa mengubah makna.
- Hindari bullet points, kecuali untuk menyebut daftar Program Studi secara jelas.
"""

    elif is_prodi_like or is_academic_like:
        extra_instr = """
MODE AKADEMIK & PROGRAM STUDI

- Fokus pada informasi akademik, seperti:
  - Daftar program studi dan jenjang (D3, S1, S2, S3) jika ada.
  - Gambaran kurikulum atau sistem pembelajaran (SKS, pendekatan pembelajaran, profil lulusan).
  - Sistem pendidikan di fakultas/universitas (misalnya student centred learning, KKNI, outcome-based education) jika tertulis di konteks.
- Jelaskan dalam 1–3 paragraf yang rapi. Boleh gunakan bullet points untuk daftar prodi atau poin kurikulum.
- Jangan mengarang prodi atau sistem pembelajaran yang tidak tertulis di konteks.
- Abaikan berita/kegiatan yang tidak relevan langsung dengan struktur akademik.
"""

    elif is_research_like:
        extra_instr = """
MODE PENELITIAN & PENGABDIAN

- Fokus pada informasi riset dan pengabdian masyarakat yang tertulis di konteks, misalnya:
  - Pusat studi, laboratorium riset, atau kelompok penelitian.
  - Skema pengabdian masyarakat atau kerja sama dengan pihak luar.
  - Informasi jurnal, publikasi, atau unit pengelola penelitian.
- Rangkum menjadi 1–3 paragraf atau beberapa bullet points yang jelas.
- Jangan mengarang jenis riset atau program pengabdian yang tidak tertulis di konteks.
"""

    else:
        extra_instr = """
MODE UMUM

Jawab HANYA berdasarkan konteks [1..N].
Jawab secara ringkas dalam 4–9 kalimat atau bullet pendek.
Fokus pada inti pertanyaan, jangan menempelkan isi konteks secara mentah tanpa diringkas.
Jika perlu merujuk ke konteks, boleh gunakan tanda [1], [2] sesuai nomor konteks.
"""

    return f"""
Anda asisten RAG. Jawab HANYA berdasarkan konteks [1..N] di bawah.
Jika jawaban benar-benar tidak ada di konteks, tulis tepat: "Tidak ditemukan di konteks."
Silakan tulis kalimat tersebut selama konteksnya masih memuat informasi yang relevan, meskipun informasinya belum lengkap: "Tidak ditemukan di konteks.

Aturan umum:
- Jangan mengarang fakta baru di luar teks yang muncul di konteks.
- Jika konteks tidak memuat informasi yang diminta, jelaskan bahwa informasi tersebut tidak ada di konteks.
- FORMAT JAWABAN:
  1) Berikan JAWABAN UTAMA yang menjawab pertanyaan sejelas mungkin. Pada bagian ini Anda boleh mengutip kalimat asli dari konteks jika memang diperlukan untuk ketepatan, atau merapikannya sedikit.
  2) Setelah itu, tambahkan satu paragraf TERPISAH yang diawali dengan kalimat persis:
     "Ini adalah ringkasanku:"
     lalu lanjutkan dengan ringkasan jawaban dalam 2–4 kalimat memakai bahasa yang lebih padat dan natural.
- Di bagian ringkasan ("Ini adalah ringkasanku:"), tetap dilarang menambah fakta baru di luar konteks; hanya boleh merangkum dan menata ulang makna yang sudah ada.
- Jika teks sumber sangat panjang, prioritaskan ringkasan yang padat dan jelas tanpa mengubah makna.

{extra_instr}

KONTEKS:
{ctx}

PERTANYAAN:
{query}
""".strip()


def _base_opts():
    return {
        "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "1024")),
        "num_predict": int(os.getenv("OLLAMA_NUM_PREDICT", "150")),
        "temperature": float(os.getenv("OLLAMA_TEMPERATURE", "0.15")),
        "top_p": float(os.getenv("OLLAMA_TOP_P", "0.9")),
        "top_k": int(os.getenv("OLLAMA_TOP_K", "40")),
        "repeat_penalty": float(os.getenv("OLLAMA_REPEAT_PENALTY", "1.15")),
        "seed": int(os.getenv("OLLAMA_SEED", "42")),
        "num_batch": int(os.getenv("OLLAMA_NUM_BATCH", "1")),
        "low_vram": os.getenv("OLLAMA_LOW_VRAM", "true").lower() == "true",
        "mirostat": int(os.getenv("OLLAMA_MIROSTAT", "0")),
    }
def call_gemini(prompt: str, image_data: bytes = None) -> str:
    if not GEMINI_API_KEY:
        print("[gemini] API Key belum diset.")
        return ""
    
    try:
        genai.configure(api_key=GEMINI_API_KEY)

        max_tokens  = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "1024"))
        temperature = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))

        # <-- DI SINI KUNCI GANTINYA
        model_name = os.getenv("GEMINI_MODEL", "gemini-flash-latest")

        model = genai.GenerativeModel(
            model_name,
            generation_config={
                "max_output_tokens": max_tokens,
                "temperature": temperature,
            },
        )
        
        if image_data:
            import PIL.Image, io
            image = PIL.Image.open(io.BytesIO(image_data))
            response = model.generate_content([prompt, image])
        else:
            response = model.generate_content(prompt)

        if not response or not getattr(response, "candidates", None):
            return ""

        parts = response.candidates[0].content.parts or []
        texts = [p.text for p in parts if getattr(p, "text", None)]
        return "\n".join(texts).strip()
    except Exception as e:
        print(f"[gemini] Error: {e}")
        return ""

def analyze_image(image_bytes: bytes, caption: str = "") -> str:
    prompt = caption if caption else "Jelaskan gambar ini."
    return call_gemini(prompt, image_data=image_bytes)

def call_ollama_strict(prompt: str, timeout_s: int = None) -> str:
    system = (
        "Anda adalah asisten RAG. Jawab hanya dari konteks yang diberikan. "
        "Jika benar-benar tidak ada di konteks, tulis: 'Tidak ditemukan di konteks.'"
    )

    if timeout_s is None:
        timeout_s = int(os.getenv("OLLAMA_TIMEOUT", "1200"))

    order = [PRIMARY_MODEL] + [m for m in FALLBACKS if m != PRIMARY_MODEL]
    last_err = None
    for model in order:
        try:
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "system": system,
                "options": _base_opts(),
            }
            
            if "gemini" in model.lower():
                ans = call_gemini(prompt)
                if ans:
                    if model != PRIMARY_MODEL:
                        print(f"[gemini] fallback → {model}")
                    return ans
                last_err = RuntimeError("Gemini gagal/kosong")
                continue

            r = requests.post(OLLAMA_API, json=payload, timeout=(10, timeout_s))
            r.raise_for_status()
            data = r.json()
            if not isinstance(data, dict):
                last_err = RuntimeError("Respon Ollama tidak terduga")
                continue
            ans = (data.get("response") or "").strip()
            if ans:
                if model != PRIMARY_MODEL:
                    print(f"[ollama] fallback → {model}")
                return ans
            last_err = RuntimeError("Jawaban kosong")
        except requests.HTTPError as e:
            text = ""
            try:
                text = e.response.text
            except Exception:
                pass
            if "requires more system memory" in (text or "").lower() or e.response.status_code == 500:
                print(f"[ollama] {model} OOM/500 → fallback")
                last_err = e
                continue
            last_err = e
        except Exception as e:
            print(f"[ollama] error pada model {model}: {e}")
            last_err = e
            continue
    raise RuntimeError(f"Ollama gagal: {last_err}")

_GENAI_SEARCH_CLIENT = None
_GENAI_SEARCH_CONFIG = None

def init_genai_search():
    """
    Inisialisasi client Google GenAI + Google Search tool.
    Dipanggil otomatis oleh answer_from_google_search().
    """
    global _GENAI_SEARCH_CLIENT, _GENAI_SEARCH_CONFIG

    if not GEMINI_API_KEY:
        return None, None
    if genai_client is None or genai_types is None:
        return None, None

    if _GENAI_SEARCH_CLIENT is None:
        _GENAI_SEARCH_CLIENT = genai_client.Client(api_key=GEMINI_API_KEY)

        grounding_tool = genai_types.Tool(
            google_search=genai_types.GoogleSearch()
        )
        _GENAI_SEARCH_CONFIG = genai_types.GenerateContentConfig(
            tools=[grounding_tool]
        )

    return _GENAI_SEARCH_CLIENT, _GENAI_SEARCH_CONFIG


def answer_from_google_search(qtext: str) -> Optional[str]:
    """
    Jawab pertanyaan pakai Gemini + Google Search grounding.
    Dipakai sebagai fallback web kalau DuckDuckGo diblok Internet Positif.
    """
    client, config = init_genai_search()
    if client is None or config is None:
        return None

    try:
        resp = client.models.generate_content(
            model=os.getenv("GEMINI_WEB_MODEL", "gemini-flash-latest"),
            contents=qtext,
            config=config,
        )
        # Format respons SDK baru mirip dengan test_google_genai.py
        text = getattr(resp, "text", "") or ""
        text = str(text).strip()
        return text or None
    except Exception as e:
        print(f"[web] Gemini search error: {e}")
        return None

def get_trusted_domains() -> List[str]:
    domains = set()
    if config:
        all_urls: List[str] = []
        all_urls += getattr(config, "BASE_URLS", [])
        all_urls += getattr(config, "BASE_FTI_URLS", [])
        for item in getattr(config, "ACADEMIC_PAGES", []):
            if isinstance(item, dict) and "url" in item:
                all_urls.append(item["url"])

        for url in all_urls:
            u = (url or "").lower()
            if "uksw.edu" in u:
                domains.add("uksw.edu")

    if not domains:
        domains.add("uksw.edu")

    return list(domains)

def answer_from_web(qtext: str, max_results: int = 4) -> Optional[str]:
    """
    Web fallback pakai Gemini + Google Search grounding.

    - Jika pertanyaan jelas tentang UKSW → tambahkan hint site:uksw.edu
    - Kalau Gemini gagal → return None (bot boleh jawab 'tidak tahu')
    """
    if not GEMINI_API_KEY or genai_client is None or genai_types is None:
        return None

    # Sedikit hint supaya hasil lebih fokus
    q_for_web = qtext
    if is_uksw_query(qtext):
        q_for_web = f"{qtext} site:uksw.edu"

    g_ans = answer_from_google_search(q_for_web)
    if not g_ans:
        return None

    return f"(Sumber: Gemini + Google Search)\n\n{g_ans.strip()}"


# ============ Global cache untuk bot ============

DOCS_CACHE: List[Dict] = []

def init_index_and_docs() -> List[Dict]:
    """
    Utility untuk dipanggil dari file bot:
    - build_index()
    - isi DOCS_CACHE
    """
    build_index()
    global DOCS_CACHE
    DOCS_CACHE = list(CORPUS)
    return DOCS_CACHE
