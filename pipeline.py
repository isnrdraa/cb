"""
CHATBOT FTI - Pipeline Orchestrator
Menjalankan full pipeline dari scraping sampai preprocessing

Struktur Baru:
- scrapers/     : Web scraping & Instagram scraping
- preprocessing/: Chunking & document processing  
- rag/          : RAG system
- bot/          : Telegram bot
"""
import subprocess
import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(script_name: str, cwd: Path, continue_on_error: bool = False):
    """
    Execute Python script di directory tertentu.
    Jika continue_on_error=True, pipeline tidak akan berhenti saat script gagal.
    """
    print(f"\n>> Running {script_name} in {cwd}")
    try:
        subprocess.check_call(
            [sys.executable, script_name],
            cwd=str(cwd),
        )
    except subprocess.CalledProcessError as e:
        if continue_on_error:
            print(f"[WARN] {script_name} gagal (exit code {e.returncode}), tapi pipeline akan continue...")
            return False
        else:
            raise
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline Chatbot FTI (Scraper → Preprocessing → RAG Ready)"
    )

    parser.add_argument("--scrape", action="store_true", help="Run web scraping FTI saja")
    parser.add_argument("--ig", action="store_true", help="Run Instagram scraper saja")
    parser.add_argument("--preps", action="store_true", help="Run preprocessing & chunking saja")
    parser.add_argument("--docs", action="store_true", help="Run ingest documents saja")
    parser.add_argument("--all", action="store_true", help="Run FULL pipeline")

    args = parser.parse_args()

    # Jika tidak ada argumen sama sekali → default full pipeline
    if not any(vars(args).values()):
        args.all = True

    try:
        print("=" * 60)
        print("  CHATBOT FTI - PIPELINE")
        print("=" * 60)

        # 1️ Web scraping FTI
        if args.scrape or args.all:
            print("\n[1/4]  Web Scraping FTI...")
            run("main.py", ROOT / "scrapers")

        # 2️ Instagram scraping (continue on error - tidak crash pipeline)
        if args.ig or args.all:
            print("\n[2/4]  Instagram Scraping...")
            run("instagram_scraper.py", ROOT / "scrapers", continue_on_error=True)

        # 3️ Preprocess + chunking (HTML + IG)
        if args.preps or args.all:
            print("\n[3/4]   Preprocessing & Chunking...")
            run("buildfrom_json.py", ROOT / "preprocessing")

        # 4️ Ingest documents (PDF / DOCX)
        if args.docs or args.all:
            print("\n[4/4]  Document Ingestion...")
            run("ingest_documents.py", ROOT / "preprocessing")

        print("\n" + "=" * 60)
        print("   PIPELINE SELESAI TANPA ERROR")
        print("=" * 60)
        print("\n Untuk menjalankan bot: cd bot && python telegram_bot.py")

    except subprocess.CalledProcessError as e:
        print("\n" + "=" * 60)
        print(" PIPELINE GAGAL")
        print("=" * 60)
        print(f"\nError: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
