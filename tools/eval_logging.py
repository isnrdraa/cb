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
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Dict

import psutil


# Path: dari openrouter/tools/eval_logging.py -> parents[1] = openrouter/
OPENROUTER_DIR = Path(__file__).resolve().parents[1]
LOG_DIR = OPENROUTER_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

EVAL_LOG_JSON = LOG_DIR / "eval_logs.json"  # JSON array
EVAL_LABELED_JSON = LOG_DIR / "eval_labeled.json"
EVAL_LOGS_LABELED_JSON = LOG_DIR / "eval_logs_labeled.json"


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
    """Normalisasi doc id: buang None / string kosong / 'None'."""
    if doc_id is None:
        return None
    s = str(doc_id).strip()
    if not s or s.lower() == "none":
        return None
    return s


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def deduplicate_list(items):
    return list(dict.fromkeys(items))


def _normalize_retrieval_fields(log_entry: Dict[str, Any]) -> Dict[str, Any]:
    retrieved_docs = log_entry.get("retrieved_docs") or []
    similarity_scores = log_entry.get("similarity_scores") or []

    if not isinstance(retrieved_docs, list):
        retrieved_docs = []
    if not isinstance(similarity_scores, list):
        similarity_scores = []

    # Deduplikasi: simpan skor tertinggi untuk setiap doc_id unik
    seen: Dict[str, float] = {}
    ordered_docs: List[str] = []

    for idx, raw_doc in enumerate(retrieved_docs):
        doc_id = _normalize_doc_id(raw_doc)
        if doc_id is None:
            continue

        score = 0.0
        if idx < len(similarity_scores):
            try:
                score = float(similarity_scores[idx])
            except Exception:
                score = 0.0

        if doc_id not in seen:
            seen[doc_id] = score
            ordered_docs.append(doc_id)
        else:
            # Simpan skor tertinggi
            if score > seen[doc_id]:
                seen[doc_id] = score

    cleaned_docs = ordered_docs
    cleaned_scores = [seen[doc_id] for doc_id in cleaned_docs]

    log_entry["retrieved_docs"] = cleaned_docs
    log_entry["similarity_scores"] = cleaned_scores
    return log_entry


def _normalize_ground_truth(ground_truth: Any) -> List[str]:
    if not isinstance(ground_truth, list):
        return []
    cleaned = []
    for raw_doc in ground_truth:
        doc_id = _normalize_doc_id(raw_doc)
        if doc_id is not None:
            cleaned.append(doc_id)
    return deduplicate_list(cleaned)


def _has_ground_truth(log_entry: Dict[str, Any]) -> bool:
    ground_truth = log_entry.get("ground_truth") or []
    return isinstance(ground_truth, list) and any(_normalize_doc_id(x) for x in ground_truth)


def _bootstrap_ground_truth(
    log_entry: Dict[str, Any],
    *,
    min_score: float = 0.35,
    top_k: int = 3,
) -> bool:
    if _has_ground_truth(log_entry):
        return False

    docs = log_entry.get("retrieved_docs") or []
    scores = log_entry.get("similarity_scores") or []

    if not isinstance(docs, list) or not docs:
        return False
    if not isinstance(scores, list):
        scores = []

    ground_truth: List[str] = []
    for idx, raw_doc in enumerate(docs):
        doc_id = _normalize_doc_id(raw_doc)
        if doc_id is None:
            continue

        score = None
        if idx < len(scores):
            try:
                score = float(scores[idx])
            except Exception:
                score = None

        # Hanya masukkan dokumen dengan skor di atas threshold
        # Jika tidak ada skor, skip (jangan asal masukkan)
        if score is not None and score >= min_score:
            ground_truth.append(doc_id)
        elif score is None and not scores:
            # Fallback: jika tidak ada skor sama sekali, ambil top-k saja
            ground_truth.append(doc_id)

        if top_k and len(ground_truth) >= top_k:
            break

    ground_truth = _normalize_ground_truth(ground_truth)
    if not ground_truth:
        return False

    log_entry["ground_truth"] = ground_truth
    log_entry["label_status"] = "auto_from_retrieved_docs"
    log_entry["labeled_at"] = _now_iso()
    return True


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


def export_labeled_logs(output_source: Path, logs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Tulis log yang sudah punya ground_truth ke file labeled."""
    labeled: List[Dict[str, Any]] = []
    for raw_entry in logs:
        if not isinstance(raw_entry, dict):
            continue
        entry = _normalize_retrieval_fields(dict(raw_entry))
        entry["ground_truth"] = _normalize_ground_truth(entry.get("ground_truth") or [])
        if _has_ground_truth(entry):
            labeled.append(entry)

    logs_dir = output_source.parent
    for out_path in (logs_dir / "eval_labeled.json", logs_dir / "eval_logs_labeled.json"):
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(labeled, f, ensure_ascii=False, indent=2)
            f.flush()

    return labeled


def sync_labeled_from_logs(all_logs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sinkronkan eval_labeled.json & eval_logs_labeled.json."""
    prepared_logs: List[Dict[str, Any]] = []
    for raw_entry in all_logs:
        if not isinstance(raw_entry, dict):
            continue
        entry = _normalize_retrieval_fields(dict(raw_entry))
        entry["ground_truth"] = _normalize_ground_truth(entry.get("ground_truth") or [])
        prepared_logs.append(entry)
    try:
        return export_labeled_logs(EVAL_LOG_JSON, prepared_logs)
    except Exception as e:
        print(f"[EvalLog] Warning: gagal export labeled logs: {e}")
        return []


def prepare_eval_labeled_logs(
    *,
    log_path: Path | None = None,
    auto_ground_truth: bool = True,
    min_score: float = 0.35,
    top_k: int = 3,
    persist_source_updates: bool = True,
) -> List[Dict[str, Any]]:
    """
    Bentuk eval_labeled.json dari eval_logs.json.

    Jika ground_truth belum ada, bisa diisi otomatis dari retrieved_docs.
    """
    source_path = log_path or EVAL_LOG_JSON
    if source_path == EVAL_LOG_JSON:
        source_logs = _load_all_logs()
    else:
        try:
            with source_path.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
            source_logs = loaded if isinstance(loaded, list) else []
        except Exception as e:
            print(f"[EvalLog] Warning: gagal membaca source logs {source_path}: {e}")
            return []

    prepared_logs: List[Dict[str, Any]] = []
    changed = False
    for raw_entry in source_logs:
        if not isinstance(raw_entry, dict):
            continue
        entry = _normalize_retrieval_fields(dict(raw_entry))
        entry["ground_truth"] = _normalize_ground_truth(entry.get("ground_truth") or [])
        if auto_ground_truth and _bootstrap_ground_truth(entry, min_score=min_score, top_k=top_k):
            changed = True
        prepared_logs.append(entry)

    if persist_source_updates and changed:
        if source_path == EVAL_LOG_JSON:
            _save_all_logs(prepared_logs)
        else:
            with source_path.open("w", encoding="utf-8") as f:
                json.dump(prepared_logs, f, ensure_ascii=False, indent=2)
                f.flush()

    try:
        export_labeled_logs(source_path, prepared_logs)
    except Exception as e:
        print(f"[EvalLog] Warning: gagal menulis labeled logs dari {source_path}: {e}")

    return [entry for entry in prepared_logs if _has_ground_truth(entry)]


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
            "context": (result.get("context") or "").strip(),
            "retrieved_docs": [
                _safe_doc_id(d) for d in docs
            ],  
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

        log = _normalize_retrieval_fields(log)
        log["ground_truth"] = _normalize_ground_truth(log.get("ground_truth") or [])
        if not _has_ground_truth(log):
            _bootstrap_ground_truth(log, min_score=0.35, top_k=3)
        log["ground_truth"] = _normalize_ground_truth(log.get("ground_truth") or [])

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
