import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional, List

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("[WARN] matplotlib tidak terinstall. Install dengan: pip install matplotlib")


def _normalize_metrics(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalisasi struktur metrics agar bisa dipakai visualisasi.

    Mendukung 2 format:
    1) Format lama eval_f1.py       -> sudah punya 'metrics_percent'
    2) Format baru Ragas (ragas_metrics.json) -> berisi scalar 0..1 (faithfulness, dll)
    """
    if not isinstance(data, dict):
        return data

    # Jika sudah dalam format lama (punya metrics_percent), langsung pakai
    if "metrics_percent" in data:
        return data

    # Deteksi format Ragas sederhana: semua nilai scalar 0..1
    scalar_metrics = {
        k: v for k, v in data.items() if isinstance(v, (int, float))
    }
    if scalar_metrics:
        metrics_percent = {k: float(v) * 100.0 for k, v in scalar_metrics.items()}
        return {
            "metrics_percent": metrics_percent,
            # optional fields agar layout tidak error (0 default)
            "total_queries": data.get("total_queries", 0),
            "confusion_matrix": data.get("confusion_matrix", {}),
        }

    return data


def load_metrics_from_json(json_path: Path) -> Dict[str, Any]:
    """
    Load metrics dari file JSON.

    Mendukung:
    - Format eval_f1 (metrics.json)
    - Format Ragas aggregate (ragas_metrics.json)
    - Format Ragas per-document (ragas_doc_metrics.json) -> list[dict]
    """
    try:
        with json_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        # Jika list (ragas_doc_metrics.json), langsung kembalikan apa adanya
        if isinstance(raw, list):
            return raw  # type: ignore[return-value]
        return _normalize_metrics(raw)
    except Exception as e:
        print(f"[ERROR] Gagal membaca {json_path}: {e}")
        return None


def load_metrics_from_logs(log_path: Path) -> Dict[str, Any]:
    """Load dan evaluasi metrics langsung dari log file."""
    try:
        # Import eval_f1 untuk evaluasi
        import sys
        eval_script = Path(__file__).parent / "eval_f1.py"
        sys.path.insert(0, str(eval_script.parent))
        
        from eval_f1 import evaluate_from_logs
        
        result = evaluate_from_logs(log_path=str(log_path), verbose=False, export_json=None)
        return result
    except Exception as e:
        print(f"[ERROR] Gagal evaluasi dari log: {e}")
        return None


def create_bar_chart(metrics: Dict[str, Any], output_path: Path) -> bool:
    """Buat bar chart untuk metrics."""
    if not HAS_MATPLOTLIB:
        return False
    
    try:
        metrics_percent = metrics.get("metrics_percent", {})
        if not metrics_percent:
            print("[ERROR] metrics_percent tidak ditemukan di data")
            return False
        
        labels = list(metrics_percent.keys())
        values = list(metrics_percent.values())
        
        # Warna untuk setiap metric
        colors = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(labels, values, color=colors[:len(labels)], alpha=0.8, edgecolor='black', linewidth=1.5)
        
        # Tambahkan nilai di atas bar
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.2f}%',
                   ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
        ax.set_title('RAG Evaluation Metrics', fontsize=14, fontweight='bold', pad=20)
        ax.set_ylim(0, 105)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        
        # Format label
        ax.set_xticklabels(labels, rotation=0, ha='center')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return True
    except Exception as e:
        print(f"[ERROR] Gagal membuat bar chart: {e}")
        return False


def create_confusion_matrix_chart(metrics: Dict[str, Any], output_path: Path) -> bool:
    """Buat confusion matrix visualization."""
    if not HAS_MATPLOTLIB:
        return False
    
    try:
        cm = metrics.get("confusion_matrix", {})
        if not cm:
            print("[ERROR] confusion_matrix tidak ditemukan di data")
            return False
        
        tp = cm.get("tp", 0)
        fp = cm.get("fp", 0)
        fn = cm.get("fn", 0)
        tn = cm.get("tn", 0)
        
        # Buat matrix 2x2
        matrix = [[tp, fp], [fn, tn]]
        labels = [['TP', 'FP'], ['FN', 'TN']]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=max(tp+fp+fn+tn, 1))
        
        # Tambahkan text di setiap cell
        for i in range(2):
            for j in range(2):
                text = ax.text(j, i, f"{labels[i][j]}\n{matrix[i][j]}",
                             ha="center", va="center", color="black", fontsize=14, fontweight='bold')
        
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Predicted Positive', 'Predicted Negative'])
        ax.set_yticklabels(['Actual Positive', 'Actual Negative'])
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold', pad=20)
        
        # Tambahkan colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Count', rotation=270, labelpad=20)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return True
    except Exception as e:
        print(f"[ERROR] Gagal membuat confusion matrix: {e}")
        return False


def create_combined_chart(metrics: Dict[str, Any], output_path: Path) -> bool:
    """Buat combined chart dengan metrics dan confusion matrix."""
    if not HAS_MATPLOTLIB:
        return False
    try:
        # Normalisasi supaya pasti punya metrics_percent & confusion_matrix
        norm = _normalize_metrics(metrics)
        metrics_percent = norm.get("metrics_percent", {})
        cm = norm.get("confusion_matrix", {})

        if not metrics_percent:
            print("[ERROR] metrics_percent tidak ditemukan atau kosong untuk combined chart")
            return False

        if not cm:
            print("[ERROR] confusion_matrix tidak ditemukan atau kosong untuk combined chart")
            return False

        fig = plt.figure(figsize=(14, 8))
        
        # 1. Bar chart untuk metrics
        ax1 = plt.subplot(2, 2, 1)
        labels = list(metrics_percent.keys())
        values = list(metrics_percent.values())
        colors = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']
        bars = ax1.bar(labels, values, color=colors[:len(labels)], alpha=0.8, edgecolor='black', linewidth=1.5)
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.2f}%',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold')
        ax1.set_title('Performance Metrics', fontsize=12, fontweight='bold')
        ax1.set_ylim(0, 105)
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        ax1.set_axisbelow(True)
        
        # 2. Confusion Matrix
        ax2 = plt.subplot(2, 2, 2)
        tp, fp, fn, tn = cm.get("tp", 0), cm.get("fp", 0), cm.get("fn", 0), cm.get("tn", 0)
        matrix = [[tp, fp], [fn, tn]]
        labels_cm = [['TP', 'FP'], ['FN', 'TN']]
        im = ax2.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=max(tp+fp+fn+tn, 1))
        for i in range(2):
            for j in range(2):
                ax2.text(j, i, f"{labels_cm[i][j]}\n{matrix[i][j]}",
                        ha="center", va="center", color="black", fontsize=12, fontweight='bold')
        ax2.set_xticks([0, 1])
        ax2.set_yticks([0, 1])
        ax2.set_xticklabels(['Predicted\nPositive', 'Predicted\nNegative'], fontsize=10)
        ax2.set_yticklabels(['Actual\nPositive', 'Actual\nNegative'], fontsize=10)
        ax2.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
        
        # 3. Pie chart untuk confusion matrix
        ax3 = plt.subplot(2, 2, 3)
        cm_values = [tp, fp, fn, tn]
        cm_labels = [f'TP: {tp}', f'FP: {fp}', f'FN: {fn}', f'TN: {tn}']
        cm_colors = ['#4CAF50', '#FFC107', '#FF9800', '#9E9E9E']
        ax3.pie(cm_values, labels=cm_labels, colors=cm_colors, autopct='%1.1f%%',
                startangle=90, textprops={'fontsize': 10, 'fontweight': 'bold'})
        ax3.set_title('Confusion Matrix Distribution', fontsize=12, fontweight='bold')
        
        # 4. Summary text
        ax4 = plt.subplot(2, 2, 4)
        ax4.axis('off')
        summary_text = f"""
EVALUATION SUMMARY

Total Queries: {norm.get("total_queries", 0)}

Performance Metrics:
  • Accuracy  : {metrics_percent.get("accuracy", 0):.2f}%
  • Precision : {metrics_percent.get("precision", 0):.2f}%
  • Recall    : {metrics_percent.get("recall", 0):.2f}%
  • F1-Score  : {metrics_percent.get("f1_score", 0):.2f}%

Confusion Matrix:
  • True Positive  (TP): {cm.get("tp", 0)}
  • False Positive (FP): {cm.get("fp", 0)}
  • False Negative (FN): {cm.get("fn", 0)}
  • True Negative  (TN): {cm.get("tn", 0)}
        """
        ax4.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
                verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle('RAG Evaluation Dashboard', fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return True
    except Exception as e:
        print(f"[ERROR] Gagal membuat combined chart: {e}")
        import traceback
        traceback.print_exc()
        return False


def create_ragas_doc_chart(doc_metrics: List[Dict[str, Any]], output_path: Path, top_n: int = 20) -> bool:
    """
    Visualisasi metrik Ragas per document_chunk (ragas_doc_metrics.json).

    - Sumbu vertikal : title / doc_id
    - Sumbu horizontal : score (0-1) untuk:
        - faithfulness
        - answer_relevancy
        - context_precision
    """
    if not HAS_MATPLOTLIB:
        return False

    try:
        if not doc_metrics:
            print("[ERROR] Data doc_metrics kosong")
            return False

        # Ambil hanya yang punya minimal salah satu metrik
        filtered = []
        for item in doc_metrics:
            if not isinstance(item, dict):
                continue
            if any(
                k in item and item.get(k) is not None
                for k in ["faithfulness", "answer_relevancy", "context_precision"]
            ):
                filtered.append(item)

        if not filtered:
            print("[ERROR] Tidak ada item dengan metrik Ragas di doc_metrics")
            return False

        # Urutkan berdasarkan answer_relevancy (paling sering dipakai)
        filtered.sort(
            key=lambda x: float(x.get("answer_relevancy") or 0.0), reverse=True
        )
        top_items = filtered[:top_n]

        titles = []
        f_scores = []
        ar_scores = []
        cp_scores = []

        for item in top_items:
            title = str(item.get("title") or item.get("doc_id") or "").strip()
            if len(title) > 60:
                title = title[:57] + "..."
            titles.append(title or "(no title)")

            f_scores.append(float(item.get("faithfulness") or 0.0))
            ar_scores.append(float(item.get("answer_relevancy") or 0.0))
            cp_scores.append(float(item.get("context_precision") or 0.0))

        n = len(titles)
        if n == 0:
            print("[ERROR] Tidak ada dokumen yang bisa divisualisasikan")
            return False

        # Horizontal grouped bar chart
        fig_height = max(6, 0.4 * n)
        fig, ax = plt.subplots(figsize=(12, fig_height))

        y_pos = list(range(n))
        bar_height = 0.2

        ax.barh(
            [y + bar_height for y in y_pos],
            f_scores,
            height=bar_height,
            label="faithfulness",
            color="#4CAF50",
            alpha=0.8,
        )
        ax.barh(
            y_pos,
            ar_scores,
            height=bar_height,
            label="answer_relevancy",
            color="#2196F3",
            alpha=0.8,
        )
        ax.barh(
            [y - bar_height for y in y_pos],
            cp_scores,
            height=bar_height,
            label="context_precision",
            color="#FF9800",
            alpha=0.8,
        )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(titles, fontsize=9)
        ax.invert_yaxis()  # Dokumen dengan skor tertinggi di atas

        ax.set_xlabel("Score (0–1)", fontsize=11, fontweight="bold")
        ax.set_title(
            "Ragas Metrics per Document Chunk\n(top berdasarkan answer_relevancy)",
            fontsize=13,
            fontweight="bold",
            pad=16,
        )
        ax.grid(axis="x", alpha=0.3, linestyle="--")
        ax.legend(loc="lower right")

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()

        return True
    except Exception as e:
        print(f"[ERROR] Gagal membuat Ragas doc chart: {e}")
        return False


def create_ragas_doc_heatmap(doc_metrics: List[Dict[str, Any]], output_path: Path, top_n: int = 20) -> bool:
    """
    Heatmap untuk metrik Ragas per document_chunk.

    - Sumbu Y : title / doc_id (top_n dokumen berdasarkan answer_relevancy)
    - Sumbu X : [faithfulness, answer_relevancy, context_precision]
    - Warna   : nilai skor (0–1)
    """
    if not HAS_MATPLOTLIB:
        return False

    try:
        if not doc_metrics:
            print("[ERROR] Data doc_metrics kosong")
            return False

        # Filter yang punya metrik
        filtered = [
            it
            for it in doc_metrics
            if isinstance(it, dict)
            and any(
                it.get(k) is not None
                for k in ["faithfulness", "answer_relevancy", "context_precision"]
            )
        ]
        if not filtered:
            print("[ERROR] Tidak ada item dengan metrik Ragas di doc_metrics")
            return False

        filtered.sort(
            key=lambda x: float(x.get("answer_relevancy") or 0.0), reverse=True
        )
        top_items = filtered[:top_n]

        metrics_names = ["faithfulness", "answer_relevancy", "context_precision"]
        data = []
        titles = []

        for item in top_items:
            row = [float(item.get(m) or 0.0) for m in metrics_names]
            data.append(row)
            title = str(item.get("title") or item.get("doc_id") or "").strip()
            if len(title) > 60:
                title = title[:57] + "..."
            titles.append(title or "(no title)")

        import numpy as np

        data_arr = np.array(data)

        fig_height = max(6, 0.4 * len(titles))
        fig, ax = plt.subplots(figsize=(8, fig_height))
        im = ax.imshow(data_arr, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")

        ax.set_xticks(range(len(metrics_names)))
        ax.set_xticklabels(metrics_names, rotation=0, fontsize=10, fontweight="bold")
        ax.set_yticks(range(len(titles)))
        ax.set_yticklabels(titles, fontsize=9)

        ax.set_title(
            "Ragas Metrics Heatmap per Document Chunk",
            fontsize=13,
            fontweight="bold",
            pad=16,
        )

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Score (0–1)", rotation=270, labelpad=20)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()

        return True
    except Exception as e:
        print(f"[ERROR] Gagal membuat Ragas doc heatmap: {e}")
        import traceback

        traceback.print_exc()
        return False


def create_ragas_eval_pie(eval_rows: List[Dict[str, Any]], output_path: Path) -> bool:
    """
    Pie chart sederhana dari ragas_eval_rows.json:
    - Membagi query ke dalam bucket berdasarkan faithfulness tinggi / sedang / rendah.
    """
    if not HAS_MATPLOTLIB:
        return False

    try:
        if not eval_rows:
            print("[ERROR] Data eval_rows kosong")
            return False

        high = 0
        medium = 0
        low = 0

        for item in eval_rows:
            if not isinstance(item, dict):
                continue
            f = item.get("faithfulness")
            if not isinstance(f, (int, float)):
                continue
            if f >= 0.75:
                high += 1
            elif f >= 0.4:
                medium += 1
            else:
                low += 1

        counts = [high, medium, low]
        labels = [
            f"Tinggi (≥0.75): {high}",
            f"Sedang (0.4–0.75): {medium}",
            f"Rendah (<0.4): {low}",
        ]

        if sum(counts) == 0:
            print("[ERROR] Tidak ada sample dengan nilai faithfulness valid")
            return False

        colors = ["#4CAF50", "#FFC107", "#F44336"]
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.pie(
            counts,
            labels=labels,
            colors=colors,
            autopct="%1.1f%%",
            startangle=90,
            textprops={"fontsize": 10, "fontweight": "bold"},
        )
        ax.set_title(
            "Distribusi Faithfulness per Query (ragas_eval_rows)",
            fontsize=13,
            fontweight="bold",
        )

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()

        return True
    except Exception as e:
        print(f"[ERROR] Gagal membuat Ragas eval pie chart: {e}")
        import traceback

        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Visualisasi metrics evaluasi RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh penggunaan:
  # Dari file metrics.json (hasil export eval_f1.py)
  python visualize_metrics.py --input metrics.json

  # Dari Ragas (logs/ragas_metrics.json -> faithfulness, answer_relevancy, context_precision, context_recall)
  python visualize_metrics.py --input ../logs/ragas_metrics.json --type bar

  # Langsung dari eval_logs.json (format lama, via eval_f1)
  python visualize_metrics.py --from-logs

  # Custom output file
  python visualize_metrics.py --input metrics.json --output chart.png

  # Tipe visualisasi
  python visualize_metrics.py --input metrics.json --type combined
        """
    )
    
    parser.add_argument("--input", "-i", type=str, help="Path ke file metrics.json")
    parser.add_argument("--from-logs", action="store_true", help="Evaluasi langsung dari eval_logs.json")
    parser.add_argument("--output", "-o", type=str, help="Output file (default: metrics_chart.png)")
    parser.add_argument(
        "--type",
        "-t",
        type=str,
        choices=["bar", "confusion", "combined", "ragas-doc", "ragas-doc-heat", "ragas-eval-pie"],
        default="combined",
        help=(
            "Tipe visualisasi (default: combined). "
            "Gunakan 'ragas-doc' untuk ragas_doc_metrics.json (per document_chunk), "
            "'ragas-doc-heat' untuk heatmap Ragas per dokumen, "
            "atau 'ragas-eval-pie' untuk distribusi faithfulness dari ragas_eval_rows.json."
        ),
    )
    
    args = parser.parse_args()
    
    if not HAS_MATPLOTLIB:
        print("\n[ERROR] matplotlib tidak terinstall!")
        print("Install dengan: pip install matplotlib")
        return 1
    
    # Tentukan input
    if args.from_logs:
        script_dir = Path(__file__).resolve().parent
        log_dir = script_dir.parent / "logs"
        labeled = log_dir / "eval_labeled.json"
        legacy_labeled = log_dir / "eval_logs_labeled.json"
        main_log = log_dir / "eval_logs.json"

        # Prefer labeled jika ada
        if labeled.exists():
            log_path = labeled
        elif legacy_labeled.exists():
            log_path = legacy_labeled
        else:
            log_path = main_log
        print(f"[*] Membaca metrics dari log: {log_path.name}")
        metrics = load_metrics_from_logs(log_path)
    elif args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"[ERROR] File tidak ditemukan: {input_path}")
            return 1
        print(f"[*] Membaca metrics dari: {input_path.name}")
        metrics = load_metrics_from_json(input_path)
    else:
        # Default: cari metrics.json di current directory
        script_dir = Path(__file__).resolve().parent
        metrics_path = script_dir / "metrics.json"
        if metrics_path.exists():
            print(f"[*] Membaca metrics dari: {metrics_path.name}")
            metrics = load_metrics_from_json(metrics_path)
        else:
            print("[ERROR] Tidak ada input file. Gunakan --input atau --from-logs")
            parser.print_help()
            return 1
    
    if metrics is None:
        print("[ERROR] Gagal memuat metrics")
        return 1
    
    # Tentukan output
    if args.output:
        output_path = Path(args.output)
    else:
        script_dir = Path(__file__).resolve().parent
        output_path = script_dir / f"metrics_{args.type}.png"
    
    print(f"[*] Membuat visualisasi: {args.type}")
    
    # Buat visualisasi
    success = False
    if args.type == "bar":
        if not isinstance(metrics, dict):
            print("[ERROR] Tipe 'bar' membutuhkan input dict (metrics.json / ragas_metrics.json)")
            return 1
        success = create_bar_chart(metrics, output_path)
    elif args.type == "confusion":
        if not isinstance(metrics, dict):
            print("[ERROR] Tipe 'confusion' membutuhkan input dict (metrics.json)")
            return 1
        success = create_confusion_matrix_chart(metrics, output_path)
    elif args.type == "combined":
        if not isinstance(metrics, dict):
            print("[ERROR] Tipe 'combined' membutuhkan input dict (metrics.json)")
            return 1
        success = create_combined_chart(metrics, output_path)
    elif args.type == "ragas-doc":
        # metrics untuk ragas_doc_metrics.json adalah list[dict]
        if isinstance(metrics, list):
            doc_items = metrics
        elif isinstance(metrics, dict) and isinstance(metrics.get("_items"), list):
            doc_items = metrics["_items"]  # type: ignore[assignment]
        else:
            print(
                "[ERROR] Tipe 'ragas-doc' membutuhkan input ragas_doc_metrics.json (list of objects)"
            )
            return 1
        success = create_ragas_doc_chart(doc_items, output_path)
    elif args.type == "ragas-doc-heat":
        if isinstance(metrics, list):
            doc_items = metrics
        elif isinstance(metrics, dict) and isinstance(metrics.get("_items"), list):
            doc_items = metrics["_items"]  # type: ignore[assignment]
        else:
            print(
                "[ERROR] Tipe 'ragas-doc-heat' membutuhkan input ragas_doc_metrics.json (list of objects)"
            )
            return 1
        success = create_ragas_doc_heatmap(doc_items, output_path)
    elif args.type == "ragas-eval-pie":
        # Untuk tipe ini, abaikan metrics yang sudah diload dan baca ragas_eval_rows.json
        script_dir = Path(__file__).resolve().parent
        eval_path = script_dir.parent / "logs" / "ragas_eval_rows.json"
        if not eval_path.exists():
            print(f"[ERROR] File tidak ditemukan: {eval_path}")
            return 1
        try:
            with eval_path.open("r", encoding="utf-8") as f:
                eval_rows = json.load(f)
        except Exception as e:
            print(f"[ERROR] Gagal membaca {eval_path}: {e}")
            return 1
        if not isinstance(eval_rows, list):
            print("[ERROR] Format ragas_eval_rows.json harus berupa list")
            return 1
        success = create_ragas_eval_pie(eval_rows, output_path)
    
    if success:
        print(f"\n[OK] Visualisasi berhasil disimpan ke: {output_path}")
        print(f"    File: {output_path.absolute()}")
    else:
        print(f"\n[FAIL] Gagal membuat visualisasi")
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
