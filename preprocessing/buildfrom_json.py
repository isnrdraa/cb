from __future__ import annotations

import json
import hashlib
import sys
from typing import Dict, Any, List
from pathlib import Path

# Tambah PROJECT_ROOT (satu level di atas: preprocessing/ -> project root)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config.paths import (
    FTI_SCRAPED,
    INSTAGRAM_POSTS,
    FTI_CHUNKS,
    INSTAGRAM_CHUNKS,
    FTI_SECTIONS_CHUNKS,
    FTI_PROGRAMS_CHUNKS,
    FTI_STAF_CHUNKS,
    FTI_UNDUHAN_CHUNKS,
    FTI_BERITA_CHUNKS,
)

# Local imports (dalam folder preprocessing)
from preprocess import normalize_text
from chunking import chunk_text_safe

# Constants (dulu dari config.py)
CHUNK_SIZE = 1400
CHUNK_OVERLAP = 180
MAX_CHUNKS_PER_DOC = 18

# Aliases untuk backward compatibility
SCRAPER_OUTPUT_JSON = FTI_SCRAPED
FTI_CHUNKS_JSON = FTI_CHUNKS

def make_id(prefix: str, text: str) -> str:
    h = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return f"{prefix}_{h}"


def deduplicate_chunks(chunks: List[Dict[str, Any]], similarity_threshold: float = 0.98) -> List[Dict[str, Any]]:
    """
    Hapus chunk yang terlalu mirip atau duplikat.
    
    Args:
        chunks: List of chunk dictionaries
        similarity_threshold: Threshold similarity (0-1) untuk menganggap chunk sebagai duplicate
    
    Returns:
        List of unique chunks
    """
    if not chunks:
        return []
    
    # Normalisasi teks untuk perbandingan
    def normalize_for_comparison(text: str) -> str:
        import re
        # Lowercase, hapus whitespace berlebihan, hapus karakter khusus
        text = text.lower().strip()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s]", "", text)  # Hapus punctuation
        return text
    
    unique_chunks: List[Dict[str, Any]] = []
    seen_texts: set = set()
    
    for chunk in chunks:
        text = chunk.get("text", "").strip()
        if not text:
            continue
        
        # Normalisasi untuk perbandingan
        text_norm = normalize_for_comparison(text)
        
        # Skip jika terlalu pendek (kemungkinan noise)
        if len(text_norm) < 30:
            continue
        
        # Cek apakah sudah ada chunk yang sangat mirip
        is_duplicate = False
        for seen_text in seen_texts:
            # Simple similarity: bandingkan panjang dan prefix
            if len(text_norm) > 0 and len(seen_text) > 0:
                shorter = min(len(text_norm), len(seen_text))
                longer = max(len(text_norm), len(seen_text))
                
                # Jika panjang sangat berbeda, bukan duplicate
                if shorter / longer < 0.8:
                    continue
                
                # Bandingkan prefix (100 karakter pertama)
                prefix_len = min(100, shorter)
                if text_norm[:prefix_len] == seen_text[:prefix_len]:
                    # Hitung similarity sederhana dengan membandingkan karakter
                    matches = sum(1 for a, b in zip(text_norm[:shorter], seen_text[:shorter]) if a == b)
                    similarity = matches / longer if longer > 0 else 0
                    
                    if similarity >= similarity_threshold:
                        is_duplicate = True
                        break
        
        if not is_duplicate:
            seen_texts.add(text_norm)
            unique_chunks.append(chunk)
    
    return unique_chunks


def ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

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

    # Tentukan content_type berdasarkan metadata
    content_type = None
    if meta.get("type") == "instagram":
        content_type = "instagram"
    elif meta.get("type") in ("section", "program", "staf", "unduhan", "berita"):
        content_type = "website"

    parts = chunk_text_safe(
        clean,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        max_chunks=MAX_CHUNKS_PER_DOC,
        content_type=content_type,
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

def create_program_summary_chunk(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Buat chunk khusus yang merangkum SEMUA program studi di FTI
    untuk memudahkan retrieval saat user query tentang jumlah/daftar program
    """
    summary_text = """DAFTAR LENGKAP PROGRAM STUDI FAKULTAS TEKNOLOGI INFORMASI (FTI) UKSW:

JENJANG SARJANA (S1) - Total 7 Program:
1. Program Studi Teknik Informatika (S1)
2. Program Studi Sistem Informasi (S1)
3. Program Studi Desain Komunikasi Visual (S1)
4. Program Studi Pendidikan Teknik Informatika dan Komputer (S1)
5. Program Studi Hubungan Masyarakat (S1)
6. Program Studi Ilmu Perpustakaan dan Sains Informasi (S1)
7. Program Studi Bisnis Digital (S1)

JENJANG DIPLOMA (D3) - Total 1 Program:
1. Program Studi Diploma 3 Teknik Informatika (D3)

JENJANG PASCASARJANA - Total 2 Program:
1. Program Magister Sistem Informasi (S2)
2. Program Doktoral Ilmu Komputer (S3)

TOTAL KESELURUHAN: 10 Program Studi
- 7 Program S1
- 1 Program D3
- 1 Program S2 (Magister)
- 1 Program S3 (Doktoral)

Informasi ini berdasarkan data resmi dari website FTI UKSW."""
    
    return {
        "id": "summary_all_programs_fti_uksw",
        "url": "https://fti.uksw.edu/tentang-fti-uksw/profil-fti-uksw.html",
        "title": "Daftar Lengkap Program Studi FTI UKSW",
        "chunk_index": 0,
        "text": summary_text,
        "metadata": {
            "type": "program_summary",
            "priority": "high",  # Flag ini untuk boost retrieval
            "keywords": ["program studi", "jumlah program", "berapa program", "daftar program", "S1", "D3", "diploma", "pascasarjana", "magister", "doktoral"]
        }
    }

def process_instagram_posts() -> List[Dict[str, Any]]:
    """
    Process Instagram posts dan return sebagai chunks terpisah
    Returns: List of Instagram chunks
    """
    if not INSTAGRAM_POSTS.exists():
        print(f"[!] Instagram posts not found: {INSTAGRAM_POSTS}")
        print("    Run: python scrapers/instagram_scraper.py")
        return []
    
    with open(INSTAGRAM_POSTS, "r", encoding="utf-8") as f:
        ig_data = json.load(f)
    
    ig_chunks: List[Dict[str, Any]] = []
    
    for account, posts in ig_data.items():
        if not posts:  # Skip empty accounts
            continue
        
        for post in posts:
            caption = post.get("caption", "").strip()
            if not caption:
                continue
            
            url = post.get("url", "")
            taken_at = post.get("taken_at", "")
            like_count = post.get("like_count", 0)
            
            # Buat title dari preview caption
            title_preview = caption[:100].replace("\n", " ")
            if len(caption) > 100:
                title_preview += "..."
            
            title = f"Instagram @{account}: {title_preview}"
            
            # Process caption sebagai dokumen
            add_doc(
                ig_chunks,
                doc_id_prefix=f"instagram_{account}_{post.get('id', 'unknown')}",
                url=url,
                title=title,
                raw_text=caption,
                meta={
                    "type": "instagram",
                    "account": account,
                    "post_id": str(post.get("id", "")),
                    "taken_at": taken_at,
                    "like_count": like_count,
                    "comment_count": post.get("comment_count", 0),
                },
            )
    
    return ig_chunks

def process_simple_category(
    data: Dict[str, Any],
    category_key: str = None,
    category_type: str = "",
    prefix: str = "",
    section_keys: List[str] = None,
) -> List[Dict[str, Any]]:
    """Process kategori sederhana (sections, staf, unduhan, berita)"""
    chunks: List[Dict[str, Any]] = []
    
    if section_keys:
        # Untuk sections: loop melalui keys yang ada di root
        for key in section_keys:
            d = data.get(key) or {}
            raw_text = d.get("text") or d.get("article", "")
            add_doc(
                chunks,
                doc_id_prefix=f"{prefix}_{key}",
                url=d.get("url", ""),
                title=d.get("title", ""),
                raw_text=raw_text,
                meta={"type": category_type, f"{category_type}_type": key},
            )
    elif category_key:
        # Untuk kategori lain: loop melalui data di category_key
        category_data = data.get(category_key) or {}
        for key, d in category_data.items():
            raw_text = d.get("text") or d.get("article", "")
            add_doc(
                chunks,
                doc_id_prefix=f"{prefix}_{key}",
                url=d.get("url", ""),
                title=d.get("title", ""),
                raw_text=raw_text,
                meta={"type": category_type, f"{category_type}_type": key},
            )
    
    return chunks

def process_programs(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Process programs dan return chunks"""
    chunks: List[Dict[str, Any]] = []
    
    # Summary chunk untuk daftar program
    chunks.append(create_program_summary_chunk(data))
    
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
    
    return chunks

def save_chunks(chunks: List[Dict[str, Any]], output_path: Path, category_name: str) -> None:
    """Helper untuk save chunks ke file dengan deduplication"""
    if not chunks:
        print(f"[!] No {category_name} chunks to save")
        return
    
    # Deduplicate chunks sebelum save
    original_count = len(chunks)
    chunks = deduplicate_chunks(chunks, similarity_threshold=0.95)
    removed_count = original_count - len(chunks)
    
    if removed_count > 0:
        print(f"[!] Removed {removed_count} duplicate chunks from {category_name}")
    
    ensure_dir(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    
    print(f"[OK] Saved {category_name} chunks: {output_path}")
    print(f"     {category_name} chunks: {len(chunks)} (removed {removed_count} duplicates)")

def main():
    # cek scraper output
    if not SCRAPER_OUTPUT_JSON.exists():
        raise FileNotFoundError(
            f"Scraper output not found: {SCRAPER_OUTPUT_JSON}\n"
            "Run: python scrapers/main.py first"
        )

    with open(SCRAPER_OUTPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Mapping kategori ke konfigurasi processing
    # Catatan: Semua chunks akan digabung dan disimpan ke satu file fti_chunks.json
    category_configs = [
        {
            "name": "Sections",
            "processor": lambda d: process_simple_category(
                d, category_type="section", prefix="section",
                section_keys=["profil", "visi_misi", "fasilitas", "kemahasiswaan", "alumni"]
            ),
        },
        {
            "name": "Programs",
            "processor": process_programs,
        },
        {
            "name": "Staf",
            "processor": lambda d: process_simple_category(d, "staf", "staf", "staf"),
        },
        {
            "name": "Unduhan",
            "processor": lambda d: process_simple_category(d, "unduhan", "unduhan", "unduhan"),
        },
        {
            "name": "Berita",
            "processor": lambda d: process_simple_category(d, "berita", "berita", "berita"),
        },
    ]
    
    # Process semua kategori dan kumpulkan ke satu list
    all_fti_chunks = []
    category_stats = {}
    
    for config in category_configs:
        chunks = config["processor"](data)
        category_stats[config["name"]] = len(chunks)
        all_fti_chunks.extend(chunks)
    
    # Process Instagram dan tambahkan ke list utama
    ig_chunks = process_instagram_posts()
    category_stats["Instagram"] = len(ig_chunks)
    all_fti_chunks.extend(ig_chunks)
    
    # Deduplicate semua chunks sebelum save
    original_count = len(all_fti_chunks)
    all_fti_chunks = deduplicate_chunks(all_fti_chunks, similarity_threshold=0.98)
    removed_count = original_count - len(all_fti_chunks)
    
    # Simpan ke satu file akhir: fti_chunks.json
    save_chunks(all_fti_chunks, FTI_CHUNKS_JSON, "FTI (all chunks)")
    
    # Summary
    print(f"\n[SUMMARY]")
    print(f"  Total chunks: {len(all_fti_chunks)}")
    print(f"  Removed duplicates: {removed_count}")
    for name, count in category_stats.items():
        print(f"  - {name}: {count}")
    print(f"\n[OK] Semua chunks disimpan ke: {FTI_CHUNKS_JSON.name}")


if __name__ == "__main__":
    main()
