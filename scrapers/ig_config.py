from pathlib import Path
import os
from dotenv import load_dotenv

# Load .env dari root project saja (sejajar dengan pipeline.py)
# File .env hanya ada satu di root project, ditulis oleh login_cookies.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT_ENV = PROJECT_ROOT / ".env"

# Pastikan .env ter-load
if ROOT_ENV.exists():
    load_dotenv(ROOT_ENV, override=True)
    # Verifikasi: pastikan file ter-load
    if not os.getenv("IG_SESSIONID") and not os.getenv("IG_DS_USER_ID"):
        # Hanya warning jika file ada tapi variabel tidak ada (bisa jadi memang belum di-set)
        pass
else:
    load_dotenv()  # Fallback: cari .env di current directory

# ============ INSTAGRAM ACCOUNTS ============
IG_ACCOUNTS = [
    "ftiuksw",
    "career.uksw",
    "lkf.ftiuksw",
    "hmptiuksw",
    "lkf.ftiuksw",
]

POSTS_PER_ACCOUNT = 3

# ============ INSTAGRAM CREDENTIALS ============
# Untuk login (jika scraping dengan login)
IG_USERNAME = os.getenv("IG_USERNAME", "").strip()
IG_PASSWORD = os.getenv("IG_PASSWORD", "").strip()

# Session ID (untuk scraping tanpa login via cookies)
IG_SESSIONID = os.getenv("IG_SESSIONID", "").strip()
IG_DS_USER_ID = os.getenv("IG_DS_USER_ID", "").strip()

# Proxy (optional, untuk avoid rate limit)
IG_PROXY = os.getenv("IG_PROXY", "").strip()

# ============ FILES ============
SESSION_FILE = os.getenv("IG_SESSION_FILE", "session.json")
OUTPUT_JSON = PROJECT_ROOT / "scrapers" / "data" / "instagram_posts.json"