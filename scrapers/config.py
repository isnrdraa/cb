from __future__ import annotations
from pathlib import Path

# Output: simpan langsung ke preprocessing/data agar cocok dengan buildfrom_json.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = str(PROJECT_ROOT / "preprocessing" / "data" / "fti_scraped.json")

# Request behavior
USER_AGENT = "Mozilla/5.0 (compatible; FTI-Scraper/1.0)"
TIMEOUT_SEC = 25
DELAY_SEC = 0.3
RETRIES = 3

# Pages (fixed, seperti contoh fti_scraped.json)
FTI_SECTIONS = {
    "profil": "https://fti.uksw.edu/tentang-fti-uksw/profil-fti-uksw.html",
    "visi_misi": "https://fti.uksw.edu/tentang-fti-uksw/visi-dan-misi.html",
    "fasilitas": "https://fti.uksw.edu/tentang-fti-uksw/fasilitas.html",
    "kemahasiswaan": "https://fti.uksw.edu/kemahasiswaan.html",
    "alumni": "https://fti.uksw.edu/alumni.html",
    "berita": "https://fti.uksw.edu/berita.html",
    "pimpinan": "https://fti.uksw.edu/tentang-fti-uksw/staf/pimpinan.html",
    "staff pengajar": "https://fti.uksw.edu/tentang-fti-uksw/staf/staf-pengajar.html",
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

FTI_STAF = {
    "pimpinan": "https://fti.uksw.edu/tentang-fti-uksw/staf/pimpinan.html",
    "staff pengajar": "https://fti.uksw.edu/tentang-fti-uksw/staf/staf-pengajar.html",
}

FTI_UNDUHAN = {
    "unduhan": "https://fti.uksw.edu/tentang-fti-uksw/unduhan.html",
}

FTI_BERITA = {
    "berita": "https://fti.uksw.edu/berita.html",
}
FTI_ADMISI = {
    "tautan admisi": "https://admisi.uksw.edu/tautan.aspx",
    "menu admisi": "https://admisi.uksw.edu/menudaftar.aspx",
    "admisi": "https://admisi.uksw.edu/",
    "admisi fti": "https://fti.uksw.edu/akademik/admisi.html",   
}