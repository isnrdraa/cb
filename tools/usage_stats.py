"""
Usage Analytics Script - Analisis penggunaan chatbot dari log
Menghitung: jumlah query, jenis pertanyaan, top topic, error rate, dll.
"""

import json
import sys
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from typing import Dict, List, Any

# Path ke log file
# File ini berada di openrouter/tools/, jadi parents[1] = openrouter/
OPENROUTER_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = OPENROUTER_ROOT / "logs"
LOG_FILE = LOG_DIR / "eval_logs.json"
LABELED_FILE = LOG_DIR / "eval_labeled.json"


def load_logs(log_path: Path | None = None) -> List[Dict[str, Any]]:
    """Load semua log (support JSON array dan JSONL)."""
    if log_path is None:
        log_path = LOG_FILE
    
    if not log_path.exists():
        print(f"[!] Log file tidak ditemukan: {log_path}")
        return []
    
    logs = []
    try:
        if log_path.suffix.lower() == ".json":
            with open(log_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                logs = data
            elif isinstance(data, dict):
                logs = [data]
            else:
                logs = []
        else:
            # JSONL
            with open(log_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            logs.append(obj)
                    except json.JSONDecodeError:
                        continue
    except Exception as e:
        print(f"[!] Error membaca log: {e}")
        return []
    
    return logs


def analyze_usage(logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analisis usage analytics dari log"""
    if not logs:
        return {}
    
    # Counter untuk berbagai metrik
    total_queries = len(logs)
    status_counter = Counter()
    intent_counter = Counter()
    query_counter = Counter()
    error_queries = []
    success_queries = []
    
    # Latency stats
    latencies = []
    retrieval_times = []
    llm_times = []
    
    # Resource stats
    cpu_values = []
    ram_values = []
    
    # Intent-based grouping
    intent_groups = defaultdict(list)
    
    for log in logs:
        # Status
        status = log.get("status", "unknown")
        status_counter[status] += 1
        
        if status == "error":
            error_queries.append(log.get("query", ""))
        elif status == "success":
            success_queries.append(log.get("query", ""))
        
        # Intent
        intent = log.get("intent", "unknown")
        if intent and intent != "unknown":
            intent_counter[intent] += 1
            intent_groups[intent].append(log.get("query", ""))
        
        # Query frequency
        query = log.get("query", "")
        if query:
            query_counter[query] += 1
        
        # Latency
        if "latency_ms" in log:
            latencies.append(log["latency_ms"])
        if "retrieval_ms" in log:
            retrieval_times.append(log["retrieval_ms"])
        if "llm_ms" in log:
            llm_times.append(log["llm_ms"])
        
        # Resource
        if "cpu" in log:
            cpu_values.append(log["cpu"])
        if "ram_used" in log:
            ram_values.append(log["ram_used"])
    
    # Calculate averages
    avg_latency = sum(latencies) / len(latencies) if latencies else 0
    avg_retrieval = sum(retrieval_times) / len(retrieval_times) if retrieval_times else 0
    avg_llm = sum(llm_times) / len(llm_times) if llm_times else 0
    avg_cpu = sum(cpu_values) / len(cpu_values) if cpu_values else 0
    avg_ram = sum(ram_values) / len(ram_values) if ram_values else 0
    
    # Error rate
    error_rate = (status_counter["error"] / total_queries * 100) if total_queries > 0 else 0
    success_rate = (status_counter["success"] / total_queries * 100) if total_queries > 0 else 0
    
    # Top topics (berdasarkan intent)
    top_intents = intent_counter.most_common(10)
    
    # Top queries (query yang paling sering ditanyakan)
    top_queries = query_counter.most_common(10)
    
    return {
        "total_queries": total_queries,
        "status_distribution": dict(status_counter),
        "error_rate": round(error_rate, 2),
        "success_rate": round(success_rate, 2),
        "top_intents": top_intents,
        "top_queries": top_queries,
        "avg_latency_ms": round(avg_latency, 2),
        "avg_retrieval_ms": round(avg_retrieval, 2),
        "avg_llm_ms": round(avg_llm, 2),
        "avg_cpu_percent": round(avg_cpu, 2),
        "avg_ram_mb": round(avg_ram / (1024 * 1024), 2) if avg_ram > 0 else 0,
        "intent_groups": {intent: len(queries) for intent, queries in intent_groups.items()},
    }


def print_stats(stats: Dict[str, Any]):
    """Print statistik dengan format yang rapi"""
    print("\n" + "=" * 70)
    print("  USAGE ANALYTICS - Chatbot FTI")
    print("=" * 70)
    
    print(f"\nOVERVIEW")
    print(f"  Total Queries     : {stats.get('total_queries', 0)}")
    print(f"  Success Rate      : {stats.get('success_rate', 0)}%")
    print(f"  Error Rate        : {stats.get('error_rate', 0)}%")
    
    print(f"\nPERFORMANCE")
    print(f"  Avg Latency       : {stats.get('avg_latency_ms', 0)} ms")
    print(f"  Avg Retrieval     : {stats.get('avg_retrieval_ms', 0)} ms")
    print(f"  Avg LLM           : {stats.get('avg_llm_ms', 0)} ms")
    
    print(f"\nRESOURCE USAGE")
    print(f"  Avg CPU           : {stats.get('avg_cpu_percent', 0)}%")
    print(f"  Avg RAM           : {stats.get('avg_ram_mb', 0)} MB")
    
    # Status distribution
    status_dist = stats.get("status_distribution", {})
    if status_dist:
        print(f"\nSTATUS DISTRIBUTION")
        for status, count in sorted(status_dist.items(), key=lambda x: -x[1]):
            print(f"  {status:15} : {count:4} ({count/stats['total_queries']*100:.1f}%)")
    
    # Top intents
    top_intents = stats.get("top_intents", [])
    if top_intents:
        print(f"\nTOP INTENTS (Jenis Pertanyaan)")
        for i, (intent, count) in enumerate(top_intents, 1):
            print(f"  {i:2}. {intent:30} : {count:4} queries")
    
    # Top queries
    top_queries = stats.get("top_queries", [])
    if top_queries:
        print(f"\nTOP QUERIES (Pertanyaan Paling Sering)")
        for i, (query, count) in enumerate(top_queries, 1):
            query_short = (query[:50] + "...") if len(query) > 50 else query
            print(f"  {i:2}. {query_short:50} : {count:2}x")
    
    # Intent groups summary
    intent_groups = stats.get("intent_groups", {})
    if intent_groups:
        print(f"\nINTENT GROUPS SUMMARY")
        for intent, count in sorted(intent_groups.items(), key=lambda x: -x[1]):
            print(f"  {intent:30} : {count:4} queries")
    
    print("\n" + "=" * 70)


def export_stats_json(stats: Dict[str, Any], output_path: Path = None):
    """Export statistik ke file JSON"""
    if output_path is None:
        output_path = LOG_DIR / "usage_stats.json"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    print(f"\n[OK] Statistik diekspor ke: {output_path}")


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Analisis usage analytics dari log chatbot")
    parser.add_argument("--log", type=str, help="Path ke log file (default: logs/eval_logs.json)")
    parser.add_argument("--labeled", action="store_true", help="Gunakan eval_labeled.json (hanya yang sudah dilabel)")
    parser.add_argument("--export", action="store_true", help="Export statistik ke JSON")
    parser.add_argument("--output", type=str, help="Path output JSON (default: logs/usage_stats.json)")
    
    args = parser.parse_args()
    
    # Load logs
    if args.log:
        log_path = Path(args.log)
    elif args.labeled and LABELED_FILE.exists():
        log_path = LABELED_FILE
    else:
        log_path = LOG_FILE
    print(f"[*] Membaca log dari: {log_path}")
    
    logs = load_logs(log_path)
    
    if not logs:
        print("[!] Tidak ada log yang ditemukan.")
        sys.exit(1)
    
    print(f"[*] Ditemukan {len(logs)} log entries")
    
    # Analyze
    stats = analyze_usage(logs)
    
    # Print
    print_stats(stats)
    
    # Export jika diminta
    if args.export:
        output_path = Path(args.output) if args.output else None
        export_stats_json(stats, output_path)


if __name__ == "__main__":
    main()
