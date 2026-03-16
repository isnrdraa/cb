# model.py
import os
from huggingface_hub import snapshot_download
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
model_dir = PROJECT_ROOT / "models" / "multilingual-e5-small"

print(f"Menyimpan model ke: {model_dir}")

try:
    # Mengunduh model tanpa parameter deprecated
    local_dir = snapshot_download(
        repo_id="intfloat/multilingual-e5-small",
        local_dir=str(model_dir)
    )
    print(f"\n[BERHASIL] Model disimpan di: {local_dir}")
    print("Sekarang Anda bisa menjalankan telegram_bot.py tanpa download ulang.")
except Exception as e:
    print(f"\n[ERROR] Terjadi kesalahan saat mengunduh: {e}")