from __future__ import annotations

"""
Script helper untuk menjalankan pipeline evaluasi berbasis Ragas:

  1) Hitung metrik kualitas RAG (faithfulness, answer_relevancy, dll)
     dari raw log (eval_logs.json) dengan eval_with_ragas.py
  2) Tampilkan usage analytics dari log berlabel dengan usage_stats.py

Output utama:
- logs/ragas_metrics.json  -> ringkasan skor Ragas (faithfulness, answer_relevancy, context_precision, context_recall)
"""

import subprocess
import sys
from pathlib import Path


TOOLS_DIR = Path(__file__).resolve().parent


def run_step(args: list[str], description: str) -> bool:
    """
    Jalankan satu perintah Python di folder tools.
    args: list argumen setelah 'python'
    """
    print("\n" + "=" * 70)
    print(f"[STEP] {description}")
    print("=" * 70)
    print("Command:")
    print("  python " + " ".join(args))
    print("-" * 70)

    proc = subprocess.run(
        [sys.executable, *args],
        cwd=str(TOOLS_DIR),
    )

    if proc.returncode != 0:
        print(f"\n[ERROR] Step gagal: {description} (exit code {proc.returncode})")
        return False

    print(f"\n[OK] Step selesai: {description}")
    return True


def main() -> None:
    # 1) Hitung metrik RAG dari raw log dengan eval_with_ragas.py
    #    - source log: logs/eval_logs.json
    #    - eval_labeled.json tetap dibentuk sebagai output antara
    #    - output: logs/ragas_metrics.json
    if not run_step(
        [
            str(TOOLS_DIR / "eval_with_ragas.py"),
            "--input",
            "logs/eval_logs.json",
        ],
        "Hitung metrik RAG dengan Ragas dari eval_logs.json (eval_with_ragas.py --input logs/eval_logs.json)",
    ):
        sys.exit(1)

    # 2) Tampilkan usage analytics dari log berlabel
    #    (opsional, tapi berguna untuk melihat distribusi intent, status, dsb.)
    run_step(
        [
            str(TOOLS_DIR / "usage_stats.py"),
            "--labeled",
            "--export",
        ],
        "Usage analytics dari eval_labeled.json (usage_stats.py --labeled --export)",
    )

    print("\n" + "=" * 70)
    print("[SELESAI] Seluruh pipeline evaluasi sudah dijalankan.")
    print("- File metrik Ragas   : logs/ragas_metrics.json")
    print("- File usage stats    : logs/usage_stats.json")
    print("=" * 70)


if __name__ == "__main__":
    main()
