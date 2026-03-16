# site_section.py
import re
from urllib.parse import urlparse
from typing import List, Dict, Tuple, Optional


# Label situs yang rapi
SITE_LABELS = {
    "fti.uksw.edu": "FTI UKSW",
    "fbs.uksw.edu": "FBS UKSW",
    "feb.uksw.edu": "FEB UKSW",
    "fh.uksw.edu": "FH UKSW",
    "fkip.uksw.edu": "FKIP UKSW",
    "fk.uksw.edu": "Fakultas Kedokteran UKSW",
    "admisi.uksw.edu": "Admisi UKSW",
    "pps.uksw.edu": "Pascasarjana UKSW",
    "pmb.uksw.edu": "PMB UKSW",
    "alumni.uksw.edu": "Alumni UKSW",
    "www.uksw.edu": "UKSW",
    "uksw.edu": "UKSW",
}

# Segmen yang sampah sebagai section
JUNK_SEGMENTS = {
    "", "wp-json", "feed", "page", "tag", "tags", "category",
    "author", "amp", "search", "attachment", "json",
}

# Pemetaan slug penting
SECTION_MAP = {
    "fakultas": "Fakultas",
    "pengumuman": "Pengumuman",
    "berita": ["Berita", "news"],
    "event": "Kegiatan",
    "events": "Kegiatan",
    "kegiatan": "Kegiatan",
    "profil": ["profil uksw", "profil"],
    "about": "about uksw",
    "program-studi": "program studi ",
    "prodi": "program studi ",
    "akademik": "akademik",
    "pendidikan": "Akademik",
    "penelitian": "Penelitian",
    "riset": "Penelitian",
    "pengabdian": "Pengabdian",
    "admisi": "Admisi",
    "omb": ["Orientasi Mahasiswa Baru", "omb uksw", "omb-uksw", "mahasiswa baru"],
    "dosen": "Dosen",
    "staff": "Staf",
    "staf": "Staf",
    "mahasiswa": "Mahasiswa",
    "kurikulum": "Kurikulum",
    "lab": "Laboratorium",
    "laboratorium": "Laboratorium",
    "download": "Unduhan",
    "unduhan": "Unduhan",
    "dokumen": "Dokumen",
    "agenda": "Agenda",
    "visi": "Visi Misi",
    "misi": "Visi Misi",
    "visi-misi": "Visi Misi",
    "visi-misi-uksw": ["Visi Misi UKSW", "visi misi uksw", "visi dan misi uksw", "visi &misi-uksw"],
    "tentang-uksw": "tentang uksw",
    "sejarah-uksw": "sejarah uksw",
    "fti days": "fti days",
}

# ============ Query hints ============

SECTION_SYNONYMS = {
    "visi misi uksw": [
        "visi misi uksw", "visi & misi uksw", "visi-misi uksw", "visi dan misi uksw", "visi & misi-uksw",
    ],
    "visi misi kepemimpinan": [
        "visi misi kepemimpinan", "visi misi pimpinan",
        "visi misi rektorat", "visi kepemimpinan", "misi kepemimpinan",
    ],
    "visi misi yptksw": [
        "visi misi yptksw", "visi yptksw", "misi yptksw",
    ],
    "profil": [
        "profil uksw", "tentang uksw", "about uksw", "alamat uksw", "lokasi uksw",
        "profil fti", "profil fakultas teknologi informasi",
        "tentang fti", "tentang fakultas teknologi informasi",
    ],
    "berita": ["berita", "news", "artikel"],
    "program studi": ["prodi", "program studi"],
    "akademik": ["akademik", "kurikulum"],
    "laboratorium": ["lab", "laboratorium"],
}
CAMPUS_KEYWORDS = {
    "uksw",
    "universitas kristen satya wacana",
    "kampus indonesia mini",
    "fti",
    "fakultas teknologi informasi",
    "fbs",
    "feb",
    "fkip",
    "fakultas kedokteran",
    "fakultas teknik",
    "omb",
    "orientasi mahasiswa baru",
    "visi misi uksw",
    "visi misi yptksw",
    "visi misi kepemimpinan",
    "visi-misi fti",
    "pimpinan",
    "rektor",
    "wakil rektor",
    "dekan",
    "wakil dekan",
    "prodi",
    "program studi",
    "mahasiswa baru",
    "pendaftaran uksw",
    "pmb uksw",
    "admisi uksw",
    "salatiga",  
}
MEDIA_KEYS = {"media sosial", "instagram", "ig", "tiktok", "youtube", "facebook", "twitter", "x"}

def _beautify_slug(slug: str) -> str:
    s = re.sub(r"[-_/]+", " ", str(slug).strip())
    s = re.sub(r"\s+", " ", s)
    return s.title().strip()

def _first_meaningful_segment(path: str) -> str:
    segs = [s for s in path.split("/") if s not in JUNK_SEGMENTS]
    for seg in segs:
        if re.fullmatch(r"\d{1,4}(-\d{1,2}(-\d{1,2})?)?", seg):  # angka/tanggal
            continue
        if re.search(r"\.\w{2,5}$", seg):  # file.ext
            continue
        return seg
    return ""

def infer_site(url: str, title: str = "") -> str:
    try:
        netloc = urlparse(url).netloc.lower()
    except Exception:
        netloc = ""
    if not netloc:
        return ""
    if netloc in SITE_LABELS:
        return SITE_LABELS[netloc]
    parts = netloc.split(".")
    if len(parts) >= 2:
        d2 = ".".join(parts[-2:])
        if d2 in SITE_LABELS:
            return SITE_LABELS[d2]
    if netloc.endswith("uksw.edu"):
        sub = netloc.replace(".uksw.edu", "")
        if sub and sub != "www":
            return f"{sub.upper()} UKSW"
        return "UKSW"
    base = parts[0] if parts else netloc
    return _beautify_slug(base)

def _title_to_section(title: str) -> str:
    t = (title or "").strip()
    if not t:
        return ""
    # ambil potongan awal judul sampai pemisah
    cut = re.split(r"[\|\-–:•»]+", t)[0]
    cut = cut.strip()
    # normalisasi kata kunci
    low = cut.lower()
    for key, label in SECTION_MAP.items():
        if re.search(rf"\b{re.escape(key)}\b", low):
            return label
    return _beautify_slug(cut) if cut else ""

def infer_section(url: str, title: str = "") -> str:
    try:
        path = urlparse(url).path
    except Exception:
        path = ""
    seg = _first_meaningful_segment(path)
    if seg:
        return SECTION_MAP.get(seg.lower(), _beautify_slug(seg))
    # fallback dari title
    guess = _title_to_section(title)
    return guess

def fill_site_section(rows):
    """
    rows: list of dict dengan kunci "metadata".
    Mutasi di tempat: isi metadata.site & metadata.section kalau kosong.
    """
    for row in rows or []:
        md = row.get("metadata", {})
        url = md.get("url", "") or ""
        title = md.get("title", "") or md.get("h1", "") or md.get("page_title", "")
        if not str(md.get("site", "")).strip():
            md["site"] = infer_site(url, title)
        if not str(md.get("section", "")).strip():
            md["section"] = infer_section(url, title)
        row["metadata"] = md
    return rows


def is_campus_query(q: str) -> bool:
    """
    Deteksi apakah sebuah pertanyaan kemungkinan besar terkait konteks kampus
    (UKSW/FTI/fakultas) atau bukan.

    Dipakai di layer atas (bot / RAG) untuk memutuskan:
    - pakai DB lokal UKSW/FTI, atau
    - langsung jawab sebagai pengetahuan umum dunia.
    """
    if not q:
        return False

    ql = q.lower()

    # Shortcut paling jelas dulu
    if ("uksw" in ql) or ("universitas kristen satya wacana" in ql):
        return True

    return any(kw in ql for kw in CAMPUS_KEYWORDS)
def parse_hints(q: str) -> Tuple[Optional[str], Optional[str]]:
    ql = (q or "").lower().strip()
    site = None
    if "fti" in ql:
        site = "fti"
    elif "uksw" in ql or "universitas kristen satya wacana" in ql:
        site = "uksw"

    section = None
    for canonical, syns in SECTION_SYNONYMS.items():
        for s in syns:
            if re.search(rf"\b{re.escape(s)}\b", ql):
                section = canonical
                break
        if section:
            break

    return site, section

def is_uksw_query(q: str) -> bool:
    ql = (q or "").lower()
    return ("uksw" in ql) or ("universitas kristen satya wacana" in ql)

def is_visi_misi_query(query: str) -> bool:
    q = (query or "").lower()
    return ("visi" in q and "misi" in q)
def detect_visi_misi_scope(query: str) -> Optional[str]:
    """
    Balikin salah satu:
    - 'uksw'          → visi misi universitas
    - 'yptksw'        → visi misi yayasan
    - 'kepemimpinan'  → visi misi kepemimpinan / rektorat
    - 'fti'           → visi misi fakultas teknologi informasi
    - 'prodi'         → visi misi program studi
    - None            → nggak jelas / generic
    """
    q = (query or "").lower()

    has_uksw = ("uksw" in q) or ("universitas kristen satya wacana" in q)
    has_fti  = ("fti" in q) or ("fakultas teknologi informasi" in q)
    has_ypt  = ("yptksw" in q) or ("yayasan perguruan tinggi pendidikan guru kristen indonesia" in q)
    has_kep  = ("kepemimpinan" in q) or ("rektor" in q) or ("pimpinan" in q)

    has_prodi_kw = ("program studi" in q) or ("prodi" in q)

    prodi_names = [
        "teknik informatika",
        "sistem informasi",
        "desain komunikasi visual",
        "bisnis digital",
        "hubungan masyarakat",
        "perpustakaan",
        "ilmu perpustakaan",
        "pendidikan teknik informatika",
        "pendidikan teknik informatika dan komputer",
        "ilmu komputer",
    ]
    has_prodi_name = any(name in q for name in prodi_names)

    if has_prodi_kw or has_prodi_name:
        return "prodi"
    if has_fti:
        return "fti"
    if has_ypt:
        return "yptksw"
    if has_kep:
        return "kepemimpinan"
    if has_uksw:
        return "uksw"
    return None
def is_yesno_query(q: str) -> bool:
    ql = (q or "").lower().strip()
    if not ql:
        return False
    return ql.startswith(("apakah ", "benarkah ", "bener nggak ", "bener ga ", "apa ")) or ql.endswith("?")

def is_social_media_query(q: str) -> bool:
    ql = (q or "").lower()
    return any(k in ql for k in MEDIA_KEYS)

def is_location_query(q: str) -> bool:
    ql = (q or "").lower()
    loc_keys = ["lokasi", "alamat", "berada di mana", "berada dimana", "kampus berapa"]
    return any(k in ql for k in loc_keys)
