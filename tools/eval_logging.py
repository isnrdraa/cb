"""
Helper untuk logging evaluasi RAG (eval_logs.json, eval_labeled.json, dll).

Fungsi utama yang diekspor:
- log_eval_event(query, result, extra=None)
    Dipanggil dari web app (Flask) untuk menyimpan:
    - retrieved_docs (sudah dinormalisasi doc_id-nya)
    - similarity_scores
    - ground_truth (jika ada di request)
    - latency, status, intent, dsb.

File yang dikelola:
- logs/eval_logs.json          : semua log (JSON array)
- logs/eval_labeled.json       : hanya log yang sudah dilabel
- logs/eval_logs_labeled.json  : legacy/kompat

Catatan:
- Sinkronisasi file labeled menggunakan export_labeled_logs()
  dari tools/add_ground_truth.py supaya formatnya konsisten.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, List, Dict

import psutil

try:
    # Reuse util dari add_ground_truth agar labeled log konsisten
    from .add_ground_truth import export_labeled_logs, _normalize_doc_id as _normalize_doc_id_ag
except Exception:  # pragma: no cover
    export_labeled_logs = None  # type: ignore

    def _normalize_doc_id_ag(x: Any) -> str | None:  # type: ignore
        if x is None:
            return None
        s = str(x).strip()
        return s or None


# Path: dari openrouter/tools/eval_logging.py -> parents[1] = openrouter/
OPENROUTER_DIR = Path(__file__).resolve().parents[1]
LOG_DIR = OPENROUTER_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

EVAL_LOG_JSON = LOG_DIR / "eval_logs.json"  # JSON array


def _safe_doc_id(doc: dict) -> str:
    """
    Ambil identifier dokumen yang stabil untuk evaluasi.
    Prioritas: metadata.id > doc.id > url > title > section+text_hash
    """
    if not isinstance(doc, dict):
        return str(doc)

    import hashlib

    meta = doc.get("metadata") or {}

    doc_id = (
        meta.get("id")
        or doc.get("id")
        or doc.get("url")
        or doc.get("title")
        or None
    )

    if doc_id:
        return str(doc_id)

    text = doc.get("text", "")[:100]
    section = meta.get("section") or doc.get("section") or "unknown"

    content = f"{section}:{text}".encode("utf-8")
    hash_id = hashlib.md5(content).hexdigest()[:12]  # type: ignore[attr-defined]

    return f"{section}_{hash_id}"


def _normalize_doc_id(doc_id: Any) -> str | None:
    """Wrapper ke _normalize_doc_id dari add_ground_truth (jika ada)."""
    return _normalize_doc_id_ag(doc_id)


def _load_all_logs() -> List[Dict[str, Any]]:
    """Baca semua log dari eval_logs.json (JSON array)."""
    if not EVAL_LOG_JSON.exists():
        return []

    try:
        content = EVAL_LOG_JSON.read_text(encoding="utf-8").strip()
        if not content:
            return []
        data = json.loads(content)
        if isinstance(data, list):
            return data
        return []
    except Exception as e:
        # Backup kalau corrupt
        print(f"[EvalLog] Warning: gagal membaca eval_logs.json: {e}")
        try:
            backup_path = EVAL_LOG_JSON.with_suffix(".json.backup")
            import shutil

            shutil.copy2(EVAL_LOG_JSON, backup_path)
            print(f"[EvalLog] Corrupt file backed up to: {backup_path.name}")
        except Exception:
            pass
        return []


def _save_all_logs(all_logs: List[Dict[str, Any]]) -> None:
    """Simpan semua log ke eval_logs.json."""
    with EVAL_LOG_JSON.open("w", encoding="utf-8") as f:
        json.dump(all_logs, f, ensure_ascii=False, indent=2)
        f.flush()


def sync_labeled_from_logs(all_logs: List[Dict[str, Any]]) -> None:
    """
    Sinkronkan eval_labeled.json & eval_logs_labeled.json
    menggunakan helper dari add_ground_truth.py (export_labeled_logs).
    """
    if export_labeled_logs is None:
        return
    try:
        export_labeled_logs(EVAL_LOG_JSON, all_logs)  # type: ignore[arg-type]
    except Exception as e:
        print(f"[EvalLog] Warning: gagal export labeled logs: {e}")


def log_eval_event(query: str, result: dict, extra: dict | None = None) -> None:
    """
    Tulis log evaluasi ke eval_logs.json dan sinkronkan file labeled.

    Params:
      query  : teks pertanyaan user
      result : dict hasil RAG, minimal:
                 - answer (str)
                 - retrieved_docs (list[dict] atau list[doc_id])
                 - time_ms, retrieval_ms, llm_ms (opsional)
      extra  : metadata tambahan, misal:
                 - ground_truth: list[str]
                 - intent: str
                 - status: "success" / "error"
    """
    try:
        docs = result.get("retrieved_docs") or []
        scores = [
            float(d.get("_score", 0.0)) for d in docs if isinstance(d, dict)
        ]

        log = {
            "timestamp": datetime.utcnow().isoformat(),
            "query": query,
            "response": (result.get("answer") or "").strip(),
            "retrieved_docs": [
                _safe_doc_id(d) for d in docs
            ],  # selalu list[str]
            "similarity_scores": scores,
            "ground_truth": (extra or {}).get("ground_truth", []),
            "latency_ms": result.get("time_ms", 0),
            "retrieval_ms": result.get("retrieval_ms", 0),
            "llm_ms": result.get("llm_ms", 0),
            "cpu": psutil.cpu_percent(),
            "ram_used": psutil.virtual_memory().used,
            "status": (extra or {}).get("status", "success"),
            "intent": (extra or {}).get("intent", ""),
        }

        # Baca semua log lama, append yang baru, lalu simpan
        all_logs = _load_all_logs()
        all_logs.append(log)
        _save_all_logs(all_logs)

        # Jika ada ground_truth, sinkronkan labeled logs
        gt = log.get("ground_truth") or []
        has_gt = isinstance(gt, list) and any(_normalize_doc_id(x) for x in gt)
        if has_gt:
            sync_labeled_from_logs(all_logs)

    except Exception as e:  # logging tidak boleh menjatuhkan request utama
        print(f"[EvalLog] Failed to log event: {e}")

