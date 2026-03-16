from __future__ import annotations
from pathlib import Path

# === PATH ROOT PROJECT ===
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# === SCRAPER OUTPUT (INPUT UNTUK PREPS) ===
SCRAPER_OUTPUT_JSON = PROJECT_ROOT / "scrapers" / "data" / "fti_scraped.json"

# === PREPS OUTPUT ===
PREPS_DATA_DIR = PROJECT_ROOT / "preps" / "data"
PREPS_DATA_DIR.mkdir(exist_ok=True)

FTI_CHUNKS_JSON = PREPS_DATA_DIR / "fti_chunks.json"

# === DOCUMENT INPUT (PDF, DOCX, PPTX, XLSX) ===
DOCUMENT_INPUT_DIR = PROJECT_ROOT / "preps" / "documents"
DOCUMENT_INPUT_DIR.mkdir(exist_ok=True)

DOCUMENT_CHUNKS_JSON = PREPS_DATA_DIR / "document_chunks.json"


# === CHUNKING PARAM ===
CHUNK_SIZE = 1400
CHUNK_OVERLAP = 180
MAX_CHUNKS_PER_DOC = 18


# Pages (fixed, seperti contoh fti_scraped.json)
FTI_SECTIONS = {
    "profil": "https://fti.uksw.edu/tentang-fti-uksw/profil-fti-uksw.html",
    "visi_misi": "https://fti.uksw.edu/tentang-fti-uksw/visi-dan-misi.html",
    "fasilitas": "https://fti.uksw.edu/tentang-fti-uksw/fasilitas.html",
    "kemahasiswaan": "https://fti.uksw.edu/kemahasiswaan.html",
}

FTI_PROGRAMS = {
    "S1 Teknik Informatika": "https://fti.uksw.edu/akademik/program-sarjana/teknik-informatika.html",
    "S1 Sistem Informasi": "https://fti.uksw.edu/akademik/program-sarjana/sistem-informasi.html",
    "S1 Desain Komunikasi Visual": "https://fti.uksw.edu/akademik/program-sarjana/desain-komunikasi-visual.html",
    "S1 Pendidikan Teknik Informatika dan Komputer": "https://fti.uksw.edu/akademik/program-sarjana/pendidikan-teknik-informatika-dan-komputer.html",
    "S1 Hubungan Masyarakat": "https://fti.uksw.edu/akademik/program-sarjana/hubungan-masyarakat.html",
    "S1 Ilmu Perpustakaan": "https://fti.uksw.edu/akademik/program-sarjana/ilmu-perpustakaan.html",
    "S1 Bisnis Digital": "https://fti.uksw.edu/akademik/program-sarjana/bisnis-digital.html",
    "D3 Teknik Informatika": "https://fti.uksw.edu/akademik/program-diploma/teknik-informatika.html",
    "Magister Sistem Informasi": "https://fti.uksw.edu/akademik/program-pascasarjana/magister-sistem-informasi.html",
    "Doktoral Ilmu Komputer": "https://fti.uksw.edu/akademik/program-doktoral/doktoral-ilmu-komputer.html",
    "Admisi": "https://fti.uksw.edu/akademik/admisi.html",
}
