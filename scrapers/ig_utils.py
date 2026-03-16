import os
from pathlib import Path

from dotenv import load_dotenv
from instagrapi import Client


def _load_env():
    """
    Memuat .env dari root project saja (sejajar dengan pipeline.py).
    File .env hanya ada satu di root project, ditulis oleh login_cookies.py.
    """
    PROJECT_ROOT = Path(__file__).resolve().parents[1] 
    root_env = PROJECT_ROOT / ".env"

    if root_env.exists():
        load_dotenv(root_env, override=True)
        # Verifikasi: pastikan file ter-load
        # (tidak perlu print warning karena bisa jadi memang belum di-set)
    else:
        load_dotenv()  # Fallback: cari .env di current directory


# Pastikan .env ter-load saat module di-import
_load_env()

IG_SESSIONID = os.getenv("IG_SESSIONID", "").strip()
IG_DS_USER_ID = os.getenv("IG_DS_USER_ID", "").strip()
IG_CSRFTOKEN = os.getenv("IG_CSRFTOKEN", "").strip()
IG_PROXY = os.getenv("IG_PROXY", "").strip()
IG_UA = os.getenv("IG_UA", "").strip() or os.getenv("UA", "").strip()


def _patch_instagrapi_extractors():
    """
    Patch kecil untuk menghindari KeyError 'pinned_channels_info'
    pada beberapa versi instagrapi ketika memproses user info.
    """
    import instagrapi.extractors as _ex

    def _safe_broadcast_channel(data: dict):
        info = (data or {}).get("pinned_channels_info") or {}
        lst = info.get("pinned_channels_list") or []
        # Harus selalu list, bukan None
        return lst

    _ex.extract_broadcast_channel = _safe_broadcast_channel


def _client_from_env():
    """
    Mencoba membuat Client langsung dari variabel lingkungan (.env):
    - IG_SESSIONID
    - IG_DS_USER_ID
    - IG_CSRFTOKEN
    """
    if not (IG_SESSIONID and IG_DS_USER_ID):
        return None

    _patch_instagrapi_extractors()

    # Buat settings dict untuk Client
    settings = {
        "authorization_data": {
            "ds_user_id": IG_DS_USER_ID,
            "sessionid": IG_SESSIONID,
        },
    }
    
    # Tambahkan cookies jika ada
    cookies = {}
    if IG_CSRFTOKEN:
        cookies["csrftoken"] = IG_CSRFTOKEN
    if cookies:
        settings["cookies"] = cookies
    
    # Tambahkan user agent jika ada
    if IG_UA:
        settings["user_agent"] = IG_UA
    
    # Buat Client dengan settings
    try:
        cl = Client(settings=settings)
        
        # Set locale dan timezone
        cl.set_locale("id_ID")
        cl.set_country("ID")
        cl.set_timezone_offset(7 * 3600)
        
        if IG_PROXY:
            cl.set_proxy(IG_PROXY)
        
        return cl
    except Exception as e:
        print(f"[IG] Warning: Gagal membuat client dari .env: {e}")
        return None


def load_client(session_file: str) -> Client:
    """
    Load Instagram client untuk scraping.

    Prioritas:
    1. Jika IG_SESSIONID & IG_DS_USER_ID tersedia di .env → gunakan session dari .env
    2. Jika tidak, fallback ke session file (session.json) seperti implementasi awal.
    """
    # Debug: tampilkan nilai yang ter-load dari .env
    print(f"[IG] Debug - IG_SESSIONID: {'SET' if IG_SESSIONID else 'NOT SET'} ({len(IG_SESSIONID) if IG_SESSIONID else 0} chars)")
    print(f"[IG] Debug - IG_DS_USER_ID: {'SET' if IG_DS_USER_ID else 'NOT SET'} ({IG_DS_USER_ID if IG_DS_USER_ID else 'N/A'})")
    print(f"[IG] Debug - IG_CSRFTOKEN: {'SET' if IG_CSRFTOKEN else 'NOT SET'} ({len(IG_CSRFTOKEN) if IG_CSRFTOKEN else 0} chars)")
    
    # 1) Coba pakai session dari .env
    cl = _client_from_env()
    if cl is not None:
        print("[IG] Using session from .env (IG_SESSIONID / IG_DS_USER_ID)")
        # Verifikasi session dengan mencoba akses info user sendiri
        try:
            # Coba ambil info user sendiri untuk verifikasi session
            user_info = cl.account_info()
            print(f"[IG] Session verified successfully (logged in as: {user_info.username})")
            return cl
        except Exception as e:
            error_msg = str(e)
            print(f"[IG] Warning: Session dari .env tidak valid atau expired")
            print(f"[IG] Error detail: {error_msg}")
            # Kasus khusus: instagrapi kadang pakai endpoint /accounts/current_user/?edit=true
            # yang sekarang mengembalikan 404, meskipun session sebenernya valid.
            if "404" in error_msg and "current_user" in error_msg:
                print("[IG] Detected 404 pada endpoint current_user - kemungkinan perubahan API Instagram.")
                print("[IG] Mengabaikan error verifikasi dan TETAP memakai session dari .env.")
                return cl
            if "'data'" in error_msg or "KeyError" in error_msg:
                print("[IG] Kemungkinan session expired atau format tidak valid.")
                print("[IG] Silakan jalankan login_cookies.py lagi untuk mendapatkan session baru.")
            print("[IG] Mencoba fallback ke session file...")
            # Fallback ke session file jika session dari .env tidak valid
            cl = None
    
    # Jika session dari .env tidak valid atau tidak ada, gunakan session file

    # 2) Fallback: pakai session file
    print("[IG] Using legacy session file:", session_file)

    if not session_file or not os.path.exists(session_file):
        # Jika session dari .env gagal dan session file juga tidak ada
        print("\n" + "=" * 60)
        print("ERROR: Session tidak tersedia!")
        print("=" * 60)
        print("Session dari .env tidak valid atau expired.")
        print("Session file juga tidak ditemukan.")
        print("\nSolusi:")
        print("1. Jalankan: python scrapers/login_cookies.py")
        print("2. Login di browser yang terbuka")
        print("3. Tekan ENTER setelah login selesai")
        print("4. Session akan otomatis tersimpan ke .env")
        print("=" * 60)
        raise FileNotFoundError(
            f"Session file not found: {session_file}\n"
            "Session dari .env juga tidak valid. Jalankan login_cookies.py untuk mendapatkan session baru."
        )

    cl = Client()
    cl.set_locale("id_ID")
    cl.set_country("ID")
    cl.set_timezone_offset(7 * 3600)

    _patch_instagrapi_extractors()

    cl.load_settings(session_file)

    # Coba verifikasi session; kalau gagal karena perubahan API, lanjut saja
    try:
        if getattr(cl, "sessionid", None):
            cl.login_by_sessionid(cl.sessionid)
    except Exception as e:
        print(f"[IG] Warning: login_by_sessionid gagal, lanjut pakai session apa adanya: {e}")

    return cl


def fetch_latest_posts(cl: Client, username: str, limit: int):
    user_id = cl.user_id_from_username(username)
    medias = cl.user_medias(user_id, amount=limit)

    posts = []
    for m in medias:
        posts.append(
            {
            "id": m.pk,
            "url": f"https://www.instagram.com/p/{m.code}/",
            "caption": m.caption_text or "",
            "taken_at": m.taken_at.isoformat() if m.taken_at else None,
            "like_count": m.like_count,
            "comment_count": m.comment_count,
            }
        )
    return posts