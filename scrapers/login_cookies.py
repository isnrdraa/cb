# login_cookies_to_env.py
import os, sys, time, random
from pathlib import Path
from dotenv import dotenv_values
import undetected_chromedriver as uc
from selenium.webdriver.chrome.options import Options

# Tentukan path .env di root project (sejajar dengan pipeline.py)
# Struktur: E:\chatbot fti\scrapers\login_cookies.py
#          E:\chatbot fti\pipeline.py
#          E:\chatbot fti\.env  ← INI YANG DITULIS (hanya satu file)
SCRIPT_DIR = Path(__file__).resolve().parent  # E:\chatbot fti\scrapers
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # E:\chatbot fti (root project)
ENV_PATH = PROJECT_ROOT / ".env"  # E:\chatbot fti\.env (sejajar dengan pipeline.py)

def write_env(update: dict):
    existing = {}
    if ENV_PATH.exists():
        # muat .env lama
        for k, v in dotenv_values(ENV_PATH).items():
            if v is not None:
                existing[k] = v
    existing.update(update)
    # tulis ulang dengan format yang benar
    lines = []
    for k, v in existing.items():
        v_str = str(v) if v is not None else ""
        # Untuk nilai cookie (IG_SESSIONID, IG_CSRFTOKEN), selalu quote karena mengandung karakter khusus
        # Untuk nilai lain, quote jika mengandung karakter yang perlu di-escape
        needs_quote = (
            not v_str or 
            " " in v_str or 
            "=" in v_str or 
            "#" in v_str or 
            "\n" in v_str or 
            "\r" in v_str or
            "%" in v_str or  # Cookie biasanya mengandung %
            ":" in v_str or  # Cookie bisa mengandung :
            k.startswith("IG_")  # Semua IG_* selalu quote untuk aman
        )
        if needs_quote:
            # Escape quote dan backslash, lalu wrap dengan double quote
            v_escaped = v_str.replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'{k}="{v_escaped}"')
        else:
            lines.append(f'{k}={v_str}')
    
    # Tulis dengan flush untuk memastikan data tersimpan
    with ENV_PATH.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.flush()
        os.fsync(f.fileno())  # Force write to disk
    
    print(f"[OK] .env diperbarui → {ENV_PATH.resolve()}")
    print(f"     File .env berada di root project (sejajar dengan pipeline.py)")
    
    # Verifikasi: pastikan tidak ada .env di scrapers yang ditulis
    scrapers_env = SCRIPT_DIR / ".env"
    if scrapers_env.exists():
        print(f"[INFO] Catatan: Ada file {scrapers_env.name} di folder scrapers, tapi script ini MENULIS ke root .env saja")
    
    # Debug: tampilkan beberapa baris pertama untuk verifikasi
    try:
        with ENV_PATH.open("r", encoding="utf-8") as f:
            preview = f.read(200)
            print(f"     Preview: {preview[:100]}...")
    except Exception:
        pass

def main():
    # Buat folder cache di scrapers/.cache
    cache_dir = SCRIPT_DIR / ".cache" / "chrome_tmp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    opts = Options()
    # profil sementara bersih
    opts.add_argument("--user-data-dir=" + str(cache_dir.resolve()))
    opts.add_argument("--profile-directory=Default")
    opts.add_argument("--no-first-run")
    opts.add_argument("--no-default-browser-check")
    opts.add_argument("--disable-background-networking")
    opts.add_argument("--disable-extensions")
    opts.add_argument("--disable-sync")
    opts.add_argument("--lang=id-ID")

    driver = uc.Chrome(options=opts)
    driver.set_page_load_timeout(90)

    print("▶ Membuka instagram.com. Silakan LOGIN manual (username/password, OTP, challenge, dll.).")
    driver.get("https://www.instagram.com/")
    # tunggu kamu login
    # tips: setelah login dan feed tampil, tekan ENTER di terminal
    try:
        input("Tekan ENTER di terminal ini setelah kamu selesai login dan feed sudah tampil...")
    except KeyboardInterrupt:
        driver.quit(); sys.exit(1)

    # ambil cookies penting
    cookies = {}
    for name in ["sessionid", "ds_user_id", "csrftoken"]:
        try:
            c = driver.get_cookie(name)
            if c and c.get("value"):
                cookies[name] = c["value"]
            else:
                cookies[name] = ""
        except Exception:
            cookies[name] = ""

    print("[cek] sessionid:", (cookies.get("sessionid") or "")[:18] + "…" if cookies.get("sessionid") else "(kosong)")
    print("[cek] ds_user_id:", cookies.get("ds_user_id") or "(kosong)")
    print("[cek] csrftoken :", (cookies.get("csrftoken") or "")[:18] + "…" if cookies.get("csrftoken") else "(kosong)")

    driver.quit()

    if not cookies.get("sessionid"):
        print("sessionid kosong. Login gagal atau kamu belum tekan ENTER setelah feed tampil.")
        sys.exit(2)

    # tulis ke .env
    write_env({
        "IG_SESSIONID": cookies["sessionid"],
        "IG_DS_USER_ID": cookies.get("ds_user_id", ""),
        "IG_CSRFTOKEN": cookies.get("csrftoken", ""),
        # opsional: UA default Chrome
        "UA": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome Safari/537.36"
    })
    
    # Verifikasi: baca kembali untuk memastikan tertulis
    print("\n[VERIFIKASI] Membaca kembali .env untuk memastikan data tersimpan...")
    try:
        saved = dotenv_values(ENV_PATH)
        saved_sessionid = (saved.get("IG_SESSIONID") or "").strip()
        saved_ds_user_id = (saved.get("IG_DS_USER_ID") or "").strip()
        if saved_sessionid:
            print(f"[OK] IG_SESSIONID tersimpan: {saved_sessionid[:20]}...")
        else:
            print("[WARN] IG_SESSIONID tidak ditemukan di .env!")
        if saved_ds_user_id:
            print(f"[OK] IG_DS_USER_ID tersimpan: {saved_ds_user_id}")
        else:
            print("[WARN] IG_DS_USER_ID tidak ditemukan di .env!")
    except Exception as e:
        print(f"[ERROR] Gagal verifikasi: {e}")

if __name__ == "__main__":
    main()
