"""
Script untuk menambahkan atau mengupdate ground_truth ke log evaluasi.

Usage:
    # MODE INTERAKTIF (RECOMMENDED - Paling mudah!)
    python add_ground_truth.py
    python add_ground_truth.py --interactive
    
    # QUICK-FILL: Auto-generate dari retrieved_docs (starting point, perlu review!)
    python add_ground_truth.py --quick-fill
    python add_ground_truth.py --quick-fill --min-score 0.90 --top-n 3
    
    # Update berdasarkan query
    python add_ground_truth.py --query "Apa visi misi FTI?" --ground-truth "doc1,doc2,doc3"
    
    # Update berdasarkan timestamp
    python add_ground_truth.py --timestamp "2026-02-14T04:07:36.665218" --ground-truth "doc1,doc2"
    
    # Update dari file CSV/JSON
    python add_ground_truth.py --file ground_truth.csv
    
    # List semua queries tanpa ground_truth
    python add_ground_truth.py --list-empty
"""

import json
import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any


def _stdout_supports(text: str) -> bool:
    """Cek apakah stdout encoding mendukung karakter tertentu (hindari UnicodeEncodeError di Windows)."""
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        text.encode(enc)
        return True
    except Exception:
        return False


_CHECK = "✓" if _stdout_supports("✓") else "[OK]"
_CROSS = "✗" if _stdout_supports("✗") else "[FAIL]"
_WARN = "⚠️" if _stdout_supports("⚠️") else "[WARN]"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def _normalize_doc_id(doc_id: Any) -> str | None:
    """Normalisasi doc id: buang None / string kosong / 'None'."""
    if doc_id is None:
        return None
    s = str(doc_id).strip()
    if not s:
        return None
    if s.lower() == "none":
        return None
    return s


def normalize_retrieval_fields(log_entry: Dict[str, Any]) -> None:
    """
    Bersihkan retrieved_docs & similarity_scores:
    - buang doc id invalid ("None"/kosong)
    - jaga alignment scores sesuai doc yang tersisa
    """
    retrieved_docs = log_entry.get("retrieved_docs") or []
    similarity_scores = log_entry.get("similarity_scores") or []

    if not isinstance(retrieved_docs, list):
        retrieved_docs = []
    if not isinstance(similarity_scores, list):
        similarity_scores = []

    cleaned_docs: List[str] = []
    cleaned_scores: List[float] = []

    for i, raw in enumerate(retrieved_docs):
        norm = _normalize_doc_id(raw)
        if norm is None:
            continue
        cleaned_docs.append(norm)
        if i < len(similarity_scores):
            try:
                cleaned_scores.append(float(similarity_scores[i]))
            except Exception:
                pass

    log_entry["retrieved_docs"] = cleaned_docs
    if cleaned_scores:
        log_entry["similarity_scores"] = cleaned_scores


def is_missing_retriever_data(log_entry: Dict[str, Any]) -> bool:
    """True jika tidak ada retrieved_docs valid."""
    docs = log_entry.get("retrieved_docs") or []
    return not isinstance(docs, list) or len(docs) == 0


def export_labeled_logs(original_log_path: Path, logs: List[Dict[str, Any]]) -> Path:
    """
    Buat file labeled berisi entry yang sudah dilabel.
    Kriteria 'sudah dilabel':
    - ada field label_status (manual/quickfill/file), ATAU
    - ground_truth non-empty (kompatibel dengan log lama).
    """
    labeled: List[Dict[str, Any]] = []
    for e in logs:
        if not isinstance(e, dict):
            continue
        gt = e.get("ground_truth") or []
        has_label_flag = bool(e.get("label_status"))
        has_gt = isinstance(gt, list) and len([_normalize_doc_id(x) for x in gt if _normalize_doc_id(x)]) > 0
        if has_label_flag or has_gt:
            labeled.append(e)

    # Path output: openrouter/logs/eval_labeled.json + eval_logs_labeled.json
    logs_dir = original_log_path.parent
    out1 = logs_dir / "eval_labeled.json"
    out2 = logs_dir / "eval_logs_labeled.json"

    for out_path in [out1, out2]:
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(labeled, f, ensure_ascii=False, indent=2)
            f.flush()

    return out1


def load_logs(log_path: Path) -> List[Dict[str, Any]]:
    """Load logs dari JSON file."""
    if not log_path.exists():
        print(f"[ERROR] Log file tidak ditemukan: {log_path}")
        return []
    
    try:
        with log_path.open("r", encoding="utf-8") as f:
            logs = json.load(f)
        if not isinstance(logs, list):
            return []
        return logs
    except Exception as e:
        print(f"[ERROR] Gagal membaca log: {e}")
        return []


def save_logs(log_path: Path, logs: List[Dict[str, Any]]) -> bool:
    """Simpan logs ke JSON file."""
    try:
        with log_path.open("w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)
            f.flush()
        return True
    except Exception as e:
        print(f"[ERROR] Gagal menyimpan log: {e}")
        return False


def update_by_query(logs: List[Dict], query: str, ground_truth: List[str]) -> bool:
    """Update ground_truth berdasarkan query."""
    updated = False
    for log_entry in logs:
        if log_entry.get("query", "").strip() == query.strip():
            log_entry["ground_truth"] = ground_truth
            log_entry["label_status"] = "manual"
            log_entry["labeled_at"] = _now_iso()
            updated = True
            print(f"{_CHECK} Updated: '{query[:50]}...' -> {len(ground_truth)} docs")
    return updated


def update_by_timestamp(logs: List[Dict], timestamp: str, ground_truth: List[str]) -> bool:
    """Update ground_truth berdasarkan timestamp."""
    for log_entry in logs:
        if log_entry.get("timestamp") == timestamp:
            log_entry["ground_truth"] = ground_truth
            log_entry["label_status"] = "manual"
            log_entry["labeled_at"] = _now_iso()
            print(f"{_CHECK} Updated: {timestamp} -> {len(ground_truth)} docs")
            return True
    return False


def list_empty_queries(logs: List[Dict], show_all: bool = False) -> List[Dict]:
    """List semua queries yang belum punya ground_truth."""
    empty = []
    for i, log_entry in enumerate(logs):
        if isinstance(log_entry, dict):
            normalize_retrieval_fields(log_entry)
        query = log_entry.get("query", "")
        ground_truth = log_entry.get("ground_truth", [])
        if not ground_truth or show_all:
            empty.append({
                "index": i,
                "timestamp": log_entry.get("timestamp", ""),
                "query": query,
                "retrieved_docs": log_entry.get("retrieved_docs", []),
                "ground_truth": ground_truth,
            })
    
    if not empty:
        print(f"\n{_CHECK} Semua queries sudah punya ground_truth!")
        return []
    
    print(f"\n[!] Ditemukan {len(empty)} queries tanpa ground_truth:\n")
    print("=" * 80)
    for item in empty:
        print(f"\n  [{item['index']}] {item['timestamp']}")
        print(f"      Query: {item['query'][:70]}...")
        retrieved_preview = item['retrieved_docs'][:5]
        if item["retrieved_docs"]:
            print(f"      Retrieved ({len(item['retrieved_docs'])} docs): {', '.join(retrieved_preview)}...")
        else:
            print("      Retrieved (0 docs): (tidak ada data retriever / doc id invalid)")
        if item.get('ground_truth'):
            print(f"      Ground Truth: {', '.join(item['ground_truth'])}")
    print("\n" + "=" * 80)
    
    return empty


def quick_fill_from_retrieved(logs: List[Dict], log_path: Path, min_score: float = 0.85, top_n: int = 5) -> int:
    updated_count = 0
    
    for log_entry in logs:
        if isinstance(log_entry, dict):
            normalize_retrieval_fields(log_entry)
        # Skip jika sudah punya ground_truth
        if log_entry.get("ground_truth"):
            continue
        
        retrieved_docs = log_entry.get("retrieved_docs", [])
        similarity_scores = log_entry.get("similarity_scores", [])
        
        if not retrieved_docs or not similarity_scores:
            continue
        
        # Ambil docs dengan score >= min_score, maksimal top_n
        ground_truth = []
        for i, (doc_id, score) in enumerate(zip(retrieved_docs, similarity_scores)):
            if score >= min_score and len(ground_truth) < top_n:
                ground_truth.append(doc_id)
        
        if ground_truth:
            log_entry["ground_truth"] = ground_truth
            log_entry["label_status"] = "quickfill"
            log_entry["labeled_at"] = _now_iso()
            updated_count += 1
            print(f"{_CHECK} Auto-filled: '{log_entry.get('query', '')[:50]}...' -> {len(ground_truth)} docs (min_score={min_score})")
    
    if updated_count > 0:
        if save_logs(log_path, logs):
            export_labeled_logs(log_path, logs)
            print(f"\n{_CHECK} Berhasil auto-fill {updated_count} entries!")
            print(f"    {_WARN} PERHATIAN: Review manual diperlukan untuk memastikan ground_truth akurat!")
        else:
            print(f"\n{_CROSS} Gagal menyimpan log file")
    
    return updated_count


def interactive_mode(logs: List[Dict], log_path: Path) -> None:
    """Mode interaktif untuk update ground_truth."""
    print("\n" + "=" * 80)
    print("  INTERACTIVE MODE - Update Ground Truth")
    print("=" * 80)
    
    # List queries tanpa ground_truth
    empty = list_empty_queries(logs, show_all=False)
    
    if not empty:
        print(f"\n{_CHECK} Semua queries sudah punya ground_truth!")
        return
    
    print(f"\nPilih query yang ingin di-update (0-{len(empty)-1}), atau 'q' untuk quit:")
    
    while True:
        try:
            choice = input("\n> ").strip()
            
            if choice.lower() == 'q':
                print(f"\n{_CHECK} Keluar dari interactive mode")
                break
            
            try:
                idx = int(choice)
                if idx < 0 or idx >= len(empty):
                    print(f"[!] Pilih angka 0-{len(empty)-1}")
                    continue
            except ValueError:
                print("[!] Masukkan angka atau 'q' untuk quit")
                continue
            
            # Ambil entry yang dipilih
            selected = empty[idx]
            entry_idx = selected["index"]
            log_entry = logs[entry_idx]
            
            print("\n" + "-" * 80)
            print(f"Query: {log_entry['query']}")
            print(f"Timestamp: {log_entry.get('timestamp', 'N/A')}")
            print(f"\nRetrieved Docs ({len(log_entry.get('retrieved_docs', []))}):")
            for i, doc_id in enumerate(log_entry.get('retrieved_docs', []), 1):
                print(f"  {i}. {doc_id}")
            if is_missing_retriever_data(log_entry):
                print("\n[!] Catatan: entry ini tidak punya data retriever (retrieved_docs kosong/invalid).")
            
            current_gt = log_entry.get('ground_truth', [])
            if current_gt:
                print(f"\nCurrent Ground Truth: {', '.join(current_gt)}")
            else:
                print("\nCurrent Ground Truth: (kosong)")
            
            print("\nMasukkan ground_truth (comma-separated doc IDs):")
            print("  Contoh: https://fti.uksw.edu/...,KUKM 2011")
            print("  Atau tekan Enter untuk skip")
            
            gt_input = input("\n> ").strip()
            
            if not gt_input:
                print("[!] Dibatalkan")
                continue
            
            ground_truth = [d.strip() for d in gt_input.split(",") if d.strip()]
            if not ground_truth:
                print("[!] Ground truth tidak boleh kosong")
                continue
            
            # Update
            log_entry["ground_truth"] = ground_truth
            log_entry["label_status"] = "manual"
            log_entry["labeled_at"] = _now_iso()
            
            # Simpan
            if save_logs(log_path, logs):
                export_labeled_logs(log_path, logs)
                print(f"\n{_CHECK} Ground truth berhasil di-update!")
                print(f"    Query: {log_entry['query'][:50]}...")
                print(f"    Ground Truth: {', '.join(ground_truth)}")
                
                # Update list empty
                empty = list_empty_queries(logs, show_all=False)
                if not empty:
                    print(f"\n{_CHECK} Semua queries sudah punya ground_truth!")
                    break
            else:
                print(f"\n{_CROSS} Gagal menyimpan log file")
                # Revert
                log_entry["ground_truth"] = current_gt
            
        except KeyboardInterrupt:
            print("\n\n[!] Dibatalkan oleh user")
            break
        except Exception as e:
            print(f"\n[ERROR] {e}")


def update_from_file(logs: List[Dict], file_path: Path) -> int:
    """Update ground_truth dari file CSV atau JSON."""
    updated_count = 0
    
    if file_path.suffix == ".csv":
        # Format CSV: query,ground_truth (comma-separated doc IDs)
        with file_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                query = row.get("query", "").strip()
                gt_str = row.get("ground_truth", "").strip()
                ground_truth = [d.strip() for d in gt_str.split(",") if d.strip()]
                
                if query and ground_truth:
                    if update_by_query(logs, query, ground_truth):
                        updated_count += 1
    
    elif file_path.suffix == ".json":
        # Format JSON: [{"query": "...", "ground_truth": [...]}, ...]
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    query = item.get("query", "").strip()
                    ground_truth = item.get("ground_truth", [])
                    if query and ground_truth:
                        if update_by_query(logs, query, ground_truth):
                            updated_count += 1
    
    return updated_count


def main():
    parser = argparse.ArgumentParser(
        description="Update ground_truth untuk log evaluasi RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh penggunaan:
  # Update berdasarkan query
  python add_ground_truth.py --query "Apa visi misi FTI?" --ground-truth "doc1,doc2,doc3"
  
  # Update berdasarkan timestamp
  python add_ground_truth.py --timestamp "2026-02-14T04:07:36" --ground-truth "doc1,doc2"
  
  # Update dari file CSV
  python add_ground_truth.py --file ground_truth.csv
  
  # List queries tanpa ground_truth
  python add_ground_truth.py --list-empty
        """
    )
    
    parser.add_argument("--log", type=str, help="Path ke log file (default: logs/eval_logs.json)")
    parser.add_argument("--query", type=str, help="Query text untuk dicari")
    parser.add_argument("--timestamp", type=str, help="Timestamp untuk dicari")
    parser.add_argument("--ground-truth", type=str, help="Ground truth (comma-separated doc IDs)")
    parser.add_argument("--file", type=str, help="File CSV/JSON untuk batch update")
    parser.add_argument("--list-empty", action="store_true", help="List queries tanpa ground_truth")
    parser.add_argument("--interactive", "-i", action="store_true", help="Mode interaktif (recommended)")
    parser.add_argument("--quick-fill", action="store_true", help="Auto-fill ground_truth dari retrieved_docs (min_score=0.85, top_n=5)")
    parser.add_argument("--min-score", type=float, default=0.85, help="Minimum similarity score untuk quick-fill (default: 0.85)")
    parser.add_argument("--top-n", type=int, default=5, help="Maximum docs untuk quick-fill (default: 5)")
    parser.add_argument("--export-labeled", action="store_true", help="Buat file eval_labeled.json (dan eval_logs_labeled.json) lalu exit")
    
    args = parser.parse_args()
    
    # Tentukan log path
    if args.log:
        log_path = Path(args.log)
    else:
        script_dir = Path(__file__).resolve().parent
        log_path = script_dir.parent / "logs" / "eval_logs.json"
    
    # Load logs
    logs = load_logs(log_path)
    if not logs:
        return
    
    print(f"[*] Loaded {len(logs)} log entries from {log_path.name}")

    # Normalisasi retrieval fields (buang doc id invalid seperti 'None')
    for e in logs:
        if isinstance(e, dict):
            normalize_retrieval_fields(e)

    if args.export_labeled:
        out = export_labeled_logs(log_path, logs)
        print(f"{_CHECK} Export labeled selesai: {out.name}")
        return
    
    # Quick-fill mode
    if args.quick_fill:
        updated = quick_fill_from_retrieved(logs, log_path, args.min_score, args.top_n)
        if updated == 0:
            print("\n[!] Tidak ada entry yang di-update (semua sudah punya ground_truth atau tidak memenuhi threshold)")
        return
    
    # Interactive mode (prioritas tertinggi jika tidak ada argumen lain)
    if args.interactive or (not args.query and not args.timestamp and not args.file and not args.list_empty and not args.quick_fill):
        interactive_mode(logs, log_path)
        return
    
    # List empty queries
    if args.list_empty:
        list_empty_queries(logs)
        return
    
    # Update dari file
    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"[ERROR] File tidak ditemukan: {file_path}")
            return
        
        updated = update_from_file(logs, file_path)
        if updated > 0:
            if save_logs(log_path, logs):
                export_labeled_logs(log_path, logs)
                print(f"\n{_CHECK} Berhasil update {updated} entries!")
            else:
                print(f"\n{_CROSS} Gagal menyimpan log file")
        else:
            print(f"\n[!] Tidak ada entry yang di-update")
        return
    
    # Update berdasarkan query atau timestamp
    if not args.ground_truth:
        print("[ERROR] --ground-truth diperlukan untuk update")
        return
    
    ground_truth = [d.strip() for d in args.ground_truth.split(",") if d.strip()]
    if not ground_truth:
        print("[ERROR] Ground truth tidak boleh kosong")
        return
    
    updated = False
    if args.query:
        updated = update_by_query(logs, args.query, ground_truth)
    elif args.timestamp:
        updated = update_by_timestamp(logs, args.timestamp, ground_truth)
    else:
        print("[ERROR] --query atau --timestamp diperlukan")
        return
    
    if updated:
        if save_logs(log_path, logs):
            export_labeled_logs(log_path, logs)
            print(f"\n{_CHECK} Ground truth berhasil di-update!")
        else:
            print(f"\n{_CROSS} Gagal menyimpan log file")
    else:
        print(f"\n[!] Entry tidak ditemukan")


if __name__ == "__main__":
    main()
