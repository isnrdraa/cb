from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any, Iterable, Tuple, Optional

try:
    from dotenv import load_dotenv  # type: ignore
except Exception:  # pragma: no cover
    load_dotenv = None  # type: ignore


def precision(tp: int, fp: int) -> float:
    """Calculate precision: TP / (TP + FP)"""
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall(tp: int, fn: int) -> float:
    """Calculate recall: TP / (TP + FN)"""
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def accuracy(tp: int, fp: int, fn: int, tn: int = 0) -> float:
    """
    Calculate accuracy: (TP + TN) / (TP + FP + FN + TN)
    
    Note: Untuk retrieval task, TN biasanya tidak diketahui karena kita tidak tahu
    total dokumen yang tidak relevan. Default TN=0 (hanya menghitung dari dokumen
    yang di-retrieve atau ada di ground_truth).
    """
    total = tp + fp + fn + tn
    return (tp + tn) / total if total > 0 else 0.0


def f1(p: float, r: float) -> float:
    """Calculate F1 score: 2 * (Precision * Recall) / (Precision + Recall)"""
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def _normalize_doc_ids(ids: Iterable[Any] | None) -> List[str]:
    """
    Normalisasi doc_id dari log:
    - buang None, string "None", "", whitespace
    - cast ke string
    """
    if not ids:
        return []
    out: List[str] = []
    for x in ids:
        if x is None:
            continue
        s = str(x).strip()
        if not s or s.lower() == "none":
            continue
        out.append(s)
    return out


def _apply_min_score(
    retrieved_docs: List[str],
    similarity_scores: List[float] | None,
    min_score: float | None,
) -> Tuple[List[str], List[float] | None]:
    if min_score is None:
        return retrieved_docs, similarity_scores
    if not similarity_scores:
        # tidak bisa filter kalau skor tidak ada
        return retrieved_docs, similarity_scores
    filtered_docs: List[str] = []
    filtered_scores: List[float] = []
    for d, s in zip(retrieved_docs, similarity_scores):
        try:
            sf = float(s)
        except Exception:
            continue
        if sf >= min_score:
            filtered_docs.append(d)
            filtered_scores.append(sf)
    return filtered_docs, filtered_scores


def _apply_top_k(
    retrieved_docs: List[str],
    similarity_scores: List[float] | None,
    k: int | None,
) -> Tuple[List[str], List[float] | None]:
    if not k or k <= 0:
        return retrieved_docs, similarity_scores
    if similarity_scores:
        return retrieved_docs[:k], similarity_scores[:k]
    return retrieved_docs[:k], similarity_scores


def evaluate_single_query(retrieved_docs: List[str], ground_truth: List[str], total_docs: int | None = None) -> Dict[str, Any]:
    """
    Evaluate single query: calculate TP, FP, FN, TN, Accuracy, Precision, Recall, F1
    
    Args:
        retrieved_docs: List of document IDs retrieved by RAG
        ground_truth: List of document IDs that should be retrieved (ground truth)
        total_docs: Total number of documents in corpus (optional, untuk menghitung TN)
    
    Returns:
        Dict with metrics: tp, fp, fn, tn, accuracy, precision, recall, f1
    """
    retrieved_set = set(retrieved_docs or [])
    ground_set = set(ground_truth or [])
    
    # True Positives: docs yang ada di retrieved DAN di ground_truth
    tp = len(retrieved_set & ground_set)
    
    # False Positives: docs yang ada di retrieved TAPI tidak di ground_truth
    fp = len(retrieved_set - ground_set)
    
    # False Negatives: docs yang ada di ground_truth TAPI tidak di retrieved
    fn = len(ground_set - retrieved_set)
    
    if total_docs is not None:
        tn = max(0, total_docs - (tp + fp + fn))
    else:
        # Approximation: hanya hitung dari dokumen yang diketahui
        tn = 0
    
    # Calculate metrics
    p = precision(tp, fp)
    r = recall(tp, fn)
    a = accuracy(tp, fp, fn, tn)
    f = f1(p, r)
    
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": a,
        "precision": p,
        "recall": r,
        "f1": f,
        "retrieved_count": len(retrieved_set),
        "ground_truth_count": len(ground_set),
        "total_docs": total_docs,
    }


def load_logs_from_file(log_path: Path) -> List[Dict[str, Any]]:
    """
    Load logs dari file (support JSONL dan JSON array format).
    
    Returns:
        List of log entries (dict)
    """
    logs = []
    
    # Cek apakah file JSON array atau JSONL
    if log_path.suffix == ".json":
        # Format JSON array
        try:
            with log_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    logs = data
                else:
                    logs = [data]
        except (json.JSONDecodeError, IOError) as e:
            print(f"[WARN] Error membaca JSON: {e}")
            return []
    else:
        # Format JSONL (satu JSON per baris)
        try:
            with log_path.open("r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        logs.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except IOError as e:
            print(f"[WARN] Error membaca JSONL: {e}")
            return []
    
    return logs


def _default_log_path() -> Path | None:
    """
    Default log path:
      1) eval_labeled.json (kalau ada) -> hanya log yang sudah dilabel (ground_truth)
      2) eval_logs_labeled.json (legacy / kompatibilitas)
      3) eval_logs.json
      4) eval_logs.jsonl
    """
    log_dir = Path(__file__).resolve().parents[1] / "logs"
    labeled_new = log_dir / "eval_labeled.json"
    labeled_legacy = log_dir / "eval_logs_labeled.json"
    main = log_dir / "eval_logs.json"
    jsonl = log_dir / "eval_logs.jsonl"
    if labeled_new.exists():
        return labeled_new
    if labeled_legacy.exists():
        return labeled_legacy
    if main.exists():
        return main
    if jsonl.exists():
        return jsonl
    return None


def _load_env_defaults() -> None:
    """
    Load .env dari root project (jika ada) agar TOPK_RERANK bisa dipakai sebagai default --k.
    Aman dipanggil berkali-kali.
    """
    if load_dotenv is None:
        return
    project_root = Path(__file__).resolve().parents[2]
    env_path = project_root / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def _default_k_from_env() -> int | None:
    """
    Ambil TOPK_RERANK dari environment (setelah .env diload).
    """
    import os

    raw = (os.getenv("TOPK_RERANK") or "").strip()
    if not raw:
        return None
    try:
        k = int(raw)
        return k if k > 0 else None
    except Exception:
        return None


def evaluate_from_logs(
    log_path: Path | str | None = None,
    verbose: bool = False,
    export_json: str | None = None,
    k: int | None = None,
    min_score: float | None = None,
    assume_tn_from_total_docs: bool = True,
) -> dict | None:
    """
    Baca eval_logs.jsonl atau eval_logs.json dan hitung precision/recall/F1 agregat.
    
    Args:
        log_path: Path ke log file (default: coba eval_logs.json, lalu eval_logs.jsonl)
        verbose: Jika True, tampilkan detail per query
    """
    if log_path is None:
        log_path = _default_log_path()
        if log_path is None:
            print("[ERROR] File log tidak ditemukan di openrouter/logs/")
            print("        Dicari: eval_labeled.json, eval_logs_labeled.json, eval_logs.json, eval_logs.jsonl")
            return None
    log_path = Path(log_path)

    if not log_path.exists():
        print(f"[ERROR] Log file tidak ditemukan: {log_path}")
        print(f"        Pastikan app.py sudah menulis log ke file ini.")
        print(f"        Log akan otomatis dibuat saat user bertanya via /api/chat")
        return None

    print(f"[*] Membaca log dari: {log_path.name}")
    if k:
        print(f"[*] Evaluasi menggunakan top-k = {k}")
    if min_score is not None:
        print(f"[*] Filter similarity_scores >= {min_score}")
    
    # Load logs
    logs = load_logs_from_file(log_path)
    
    if not logs:
        print(f"[!] Tidak ada log yang ditemukan di {log_path.name}")
        return None

    total_tp = total_fp = total_fn = total_tn = 0
    total_queries = 0
    query_results = []
    
    # Collect all unique documents untuk menghitung total_docs (jika tidak disediakan)
    all_docs = set()
    for rec in logs:
        retrieved = _normalize_doc_ids(rec.get("retrieved_docs") or [])
        ground = _normalize_doc_ids(rec.get("ground_truth") or [])
        all_docs.update(retrieved)
        all_docs.update(ground)
    
    # Jika ada field "total_docs" di log, gunakan itu; jika tidak, gunakan approximation
    total_docs_approx = len(all_docs) if all_docs else None

    for rec in logs:
        retrieved = _normalize_doc_ids(rec.get("retrieved_docs") or [])
        ground = _normalize_doc_ids(rec.get("ground_truth") or [])
        scores = rec.get("similarity_scores") or []

        # Apply min_score + top-k (Precision@k / Recall@k / F1@k)
        retrieved, scores = _apply_min_score(retrieved, scores, min_score)
        retrieved, scores = _apply_top_k(retrieved, scores, k)

        # Gunakan total_docs dari log jika ada, atau approximation
        # Jika assume_tn_from_total_docs=False, paksa TN=0
        query_total_docs = (rec.get("total_docs") or total_docs_approx) if assume_tn_from_total_docs else None

        if not ground:
            # Skip query yang tidak punya ground_truth
            continue

        total_queries += 1
        
        # Evaluate single query
        metrics = evaluate_single_query(retrieved, ground, query_total_docs)
        
        # Aggregate
        total_tp += metrics["tp"]
        total_fp += metrics["fp"]
        total_fn += metrics["fn"]
        total_tn += metrics["tn"]
        
        # Store for detailed output
        query_results.append(
            {
                "query": rec.get("query", "")[:200],
                "metrics": metrics,
                "timestamp": rec.get("timestamp", ""),
                "k": k,
                "min_score": min_score,
            }
        )

    if total_queries == 0:
        print("\n[!] Tidak ada query dengan ground_truth di log.")
        print("    Untuk evaluasi F1, kirim request dengan field 'ground_truth' di JSON body.")
        print("\n    Contoh request:")
        print('    {')
        print('      "message": "Apa visi misi FTI?",')
        print('      "ground_truth": ["doc_id_1", "doc_id_2"]')
        print('    }')
        return None

    # Calculate aggregate metrics
    p = precision(total_tp, total_fp)
    r = recall(total_tp, total_fn)
    a = accuracy(total_tp, total_fp, total_fn, total_tn)
    f = f1(p, r)

    # Print results
    print("\n" + "=" * 70)
    print("  RAG RETRIEVAL EVALUATION - METRICS")
    print("=" * 70)
    print(f"\n[AGGREGATE METRICS]")
    print(f"  Log file          : {log_path.name}")
    print(f"  Total queries     : {total_queries}")
    if k:
        print(f"  Evaluated @k      : {k}")
    if min_score is not None:
        print(f"  Min score         : {min_score}")
    print(f"\n  Confusion Matrix:")
    print(f"    True Positive (TP)  : {total_tp}")
    print(f"    False Positive (FP) : {total_fp}")
    print(f"    False Negative (FN) : {total_fn}")
    print(f"    True Negative (TN)  : {total_tn}")
    print(f"\n  Performance Metrics:")
    print(f"    Accuracy            : {a:.4f} ({a*100:.2f}%)")
    print(f"    Precision           : {p:.4f} ({p*100:.2f}%)")
    print(f"    Recall              : {r:.4f} ({r*100:.2f}%)")
    print(f"    F1-Score            : {f:.4f} ({f*100:.2f}%)")
    
    if verbose and query_results:
        print(f"\n[DETAIL PER QUERY]")
        print("-" * 70)
        for i, qr in enumerate(query_results, 1):
            m = qr["metrics"]
            print(f"\n  Query {i}: {qr['query']}")
            print(f"    Retrieved: {m['retrieved_count']} docs | Ground truth: {m['ground_truth_count']} docs")
            if m.get('total_docs'):
                print(f"    Total docs in corpus: {m['total_docs']}")
            print(f"    TP={m['tp']} | FP={m['fp']} | FN={m['fn']} | TN={m['tn']}")
            print(f"    Accuracy: {m['accuracy']:.4f} ({m['accuracy']*100:.2f}%)")
            print(f"    Precision: {m['precision']:.4f} ({m['precision']*100:.2f}%)")
            print(f"    Recall: {m['recall']:.4f} ({m['recall']*100:.2f}%)")
            print(f"    F1: {m['f1']:.4f} ({m['f1']*100:.2f}%)")
    
    print("\n" + "=" * 70)
    print(f"\nEvaluasi selesai!")
    print(f"  Accuracy  : {a:.4f} ({a*100:.2f}%)")
    print(f"  Precision : {p:.4f} ({p*100:.2f}%)")
    print(f"  Recall    : {r:.4f} ({r*100:.2f}%)")
    print(f"  F1-Score  : {f:.4f} ({f*100:.2f}%)")
    print("\nCatatan:")
    if assume_tn_from_total_docs:
        print("   - Accuracy bergantung pada TN (dari total_docs / approximate). Untuk retrieval, ini bisa menipu.")
        print("   - Jika ingin TN=0 selalu, jalankan dengan --no-tn")
    else:
        print("   - Accuracy dihitung dengan TN=0 (lebih aman untuk retrieval task).")
    
    # Prepare result
    result = {
        "total_queries": total_queries,
        "params": {
            "k": k,
            "min_score": min_score,
            "assume_tn_from_total_docs": assume_tn_from_total_docs,
            "log_file": log_path.name,
        },
        "confusion_matrix": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "tn": total_tn,
        },
        "metrics": {
            "accuracy": round(a, 4),
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1_score": round(f, 4),
        },
        "metrics_percent": {
            "accuracy": round(a * 100, 2),
            "precision": round(p * 100, 2),
            "recall": round(r * 100, 2),
            "f1_score": round(f * 100, 2),
        },
        "per_query": query_results if verbose else None,
    }
    
    # Export ke JSON jika diminta
    if export_json:
        export_path = Path(export_json)
        try:
            with export_path.open("w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"\nMetrics exported to: {export_path.name}")
        except Exception as e:
            print(f"\n[!] Failed to export: {e}")
    
    return result


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Evaluasi F1 score dari log RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        """
    )
    
    parser.add_argument("--log", type=str, help="Path ke log file (default: auto pilih labeled -> json -> jsonl)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Tampilkan detail per query")
    parser.add_argument("--export", type=str, help="Export metrics ke file JSON")
    parser.add_argument("--k", type=int, default=None, help="Hitung metrik @k (default: TOPK_RERANK dari .env jika ada)")
    parser.add_argument("--min-score", type=float, default=None, help="Filter retrieved_docs dengan similarity_scores >= nilai ini")
    parser.add_argument("--no-tn", action="store_true", help="Paksa TN=0 (lebih aman untuk retrieval task)")
    
    args = parser.parse_args()
    
    # Pastikan hanya dipanggil sekali
    # Load .env agar default k bisa mengikuti TOPK_RERANK
    _load_env_defaults()
    auto_k = _default_k_from_env()
    chosen_k = args.k if args.k is not None else auto_k

    result = evaluate_from_logs(
        log_path=args.log,
        verbose=args.verbose,
        export_json=args.export,
        k=chosen_k,
        min_score=args.min_score,
        assume_tn_from_total_docs=not args.no_tn,
    )
    
    # Exit dengan code yang sesuai
    import sys
    if result is None:
        sys.exit(1)
    sys.exit(0)

