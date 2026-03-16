from __future__ import annotations
import json
import os
from pathlib import Path
from dotenv import load_dotenv

# Pastikan .env ter-load sebelum import modul lain
# (ig_config dan ig_utils sudah memuat .env, tapi kita pastikan lagi di sini)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT_ENV = PROJECT_ROOT / ".env"
if ROOT_ENV.exists():
    load_dotenv(ROOT_ENV, override=True)

from ig_config import IG_ACCOUNTS, POSTS_PER_ACCOUNT, OUTPUT_JSON, SESSION_FILE
from ig_utils import load_client, fetch_latest_posts

def main():
    cl = load_client(SESSION_FILE)
    result = {}

    for acc in IG_ACCOUNTS:
        print(f"[IG] Fetching @{acc}")
        try:
            result[acc] = fetch_latest_posts(cl, acc, POSTS_PER_ACCOUNT)
        except Exception as e:
            print(f"[IG] Failed @{acc}: {e}")
            result[acc] = []

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"[✓] Saved Instagram posts → {OUTPUT_JSON}")

if __name__ == "__main__":
    main()