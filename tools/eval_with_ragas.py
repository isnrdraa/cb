import warnings

# Suppress FutureWarning from deprecated google-generativeai usage inside instructor's Gemini provider
# (this warning happens on import time in some environments).
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module="instructor.providers.gemini.client",
)

import argparse
import json
import math
import os
from pathlib import Path
from typing import List, Dict, Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics._faithfulness import faithfulness
from ragas.metrics._answer_relevance import answer_relevancy
from ragas.metrics._context_precision import ContextUtilization
from ragas.metrics._context_recall import NonLLMContextRecall
from langchain_openai import ChatOpenAI
from sentence_transformers import SentenceTransformer
import csv

from eval_logging import EVAL_LOG_JSON, prepare_eval_labeled_logs


def load_logs(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"File log tidak ditemukan: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Format eval_labeled.json harus berupa list objek JSON")
    return data


def ensure_ragas_input(
    input_path: Path,
    *,
    auto_ground_truth: bool,
    ground_truth_min_score: float,
    ground_truth_top_k: int,
) -> Path:
    """
    Pastikan eval_with_ragas bisa langsung memakai eval_logs.json sebagai sumber.

    Flow:
    - baca logs/eval_logs.json
    - bentuk logs/eval_labeled.json
    - isi ground_truth otomatis dari retrieved_docs bila masih kosong
    """
    # Jika input diarahkan langsung ke raw logs, tetap sinkronkan labeled logs
    # agar eval_labeled.json dan eval_logs_labeled.json selalu konsisten.
    if input_path.exists() and input_path.name == "eval_logs.json":
        logs_dir = input_path.parent
        labeled_logs = prepare_eval_labeled_logs(
            log_path=input_path,
            auto_ground_truth=auto_ground_truth,
            min_score=ground_truth_min_score,
            top_k=ground_truth_top_k,
            persist_source_updates=True,
        )
        if labeled_logs:
            return logs_dir / "eval_labeled.json"
        return input_path

    if input_path.exists() and input_path.name not in {"eval_labeled.json", "eval_logs_labeled.json"}:
        return input_path

    logs_dir = input_path.parent
    source_log = logs_dir / "eval_logs.json"
    source_log = source_log if source_log.exists() else EVAL_LOG_JSON

    labeled_logs = prepare_eval_labeled_logs(
        log_path=source_log,
        auto_ground_truth=auto_ground_truth,
        min_score=ground_truth_min_score,
        top_k=ground_truth_top_k,
        persist_source_updates=True,
    )

    if labeled_logs:
        return logs_dir / "eval_labeled.json"

    return input_path


def _load_corpus_url_to_texts(data_dir: Path) -> Dict[str, List[str]]:
    """
    Bangun mapping identifier -> list teks chunk dari preprocessing/data/*chunks.json.
    Ini membuat `retrieved_contexts` menjadi teks asli (bukan URL/id/title).

    Identifier yang di-map:
    - url (untuk fti_chunks, instagram_chunks)
    - id (untuk document_chunks yang tidak punya url)
    - title (untuk document_chunks — karena _safe_doc_id bisa return title)
    """
    url2texts: Dict[str, List[str]] = {}
    candidates = [
        data_dir / "fti_chunks.json",
        data_dir / "instagram_chunks.json",
        data_dir / "document_chunks.json",
        data_dir / "glossary_chunk.json",
    ]

    for p in candidates:
        if not p.exists():
            continue
        try:
            with p.open("r", encoding="utf-8") as f:
                items = json.load(f)
        except Exception:
            continue

        if not isinstance(items, list):
            continue

        for it in items:
            if not isinstance(it, dict):
                continue
            text = (it.get("text") or "").strip()
            if not text:
                continue

            # Map berdasarkan url (fti_chunks, instagram_chunks)
            url = (it.get("url") or "").strip()
            if url:
                url2texts.setdefault(url, []).append(text)

            # Map berdasarkan id (document_chunks punya id tapi tidak url)
            doc_id = (it.get("id") or "").strip()
            if doc_id and doc_id != url:
                url2texts.setdefault(doc_id, []).append(text)

            # Map berdasarkan title (karena _safe_doc_id bisa fallback ke title)
            title = (it.get("title") or "").strip()
            if title and title != url and title != doc_id:
                url2texts.setdefault(title, []).append(text)

            # Map berdasarkan metadata.id jika ada
            meta = it.get("metadata") or {}
            meta_id = (meta.get("id") or "").strip() if isinstance(meta, dict) else ""
            if meta_id and meta_id != url and meta_id != doc_id and meta_id != title:
                url2texts.setdefault(meta_id, []).append(text)

    return url2texts


def _load_corpus_doc_labels(data_dir: Path) -> Dict[str, Dict[str, Any]]:
    """
    Bangun mapping doc_id/url -> label dokumen (title, source, chunk_index, dll)
    dari preprocessing/data/*chunks.json.

    Ini dipakai untuk membuat metrik per document_chunks:
    - key  : id atau url (disesuaikan dengan apa yang muncul di retrieved_docs)
    - value: {
        "title": str,
        "source": str | None,
        "chunk_index": int | None,
      }
    """
    labels: Dict[str, Dict[str, Any]] = {}
    candidates = [
        data_dir / "fti_chunks.json",
        data_dir / "instagram_chunks.json",
        data_dir / "document_chunks.json",
        data_dir / "glossary_chunk.json",
    ]

    for p in candidates:
        if not p.exists():
            continue
        try:
            with p.open("r", encoding="utf-8") as f:
                items = json.load(f)
        except Exception:
            continue

        if not isinstance(items, list):
            continue

        for it in items:
            if not isinstance(it, dict):
                continue

            meta = it.get("metadata") or {}
            doc_id = (it.get("id") or it.get("url") or meta.get("id") or "").strip()
            if not doc_id:
                continue

            title = (
                (it.get("title") or "")
                or (meta.get("title") or "")
                or (meta.get("file") or "")
                or (it.get("url") or "")
                or doc_id
            )
            title = str(title).strip() or doc_id

            source = (it.get("source") or meta.get("source") or "").strip() or None
            chunk_index = it.get("chunk_index")
            try:
                chunk_index = int(chunk_index) if chunk_index is not None else None
            except Exception:
                chunk_index = None

            labels[doc_id] = {
                "title": title,
                "source": source,
                "chunk_index": chunk_index,
            }

            # Jaga-jaga: jika ada url terpisah dan berbeda dengan id, map juga.
            url = (it.get("url") or "").strip()
            if url and url not in labels:
                labels[url] = {
                    "title": title,
                    "source": source,
                    "chunk_index": chunk_index,
                }

    return labels


def _dedupe_keep_order(values: List[str]) -> List[str]:
    seen = set()
    out = []
    for v in values:
        if v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def build_ragas_dataset(
    logs: List[Dict[str, Any]],
    url2texts: Dict[str, List[str]],
    max_contexts: int = 15,
    max_chunks_per_url: int = 5,
) -> (Dataset, List[int]):
    """
    Bangun Dataset untuk Ragas + mapping index dataset -> index log asli.

    Return:
      - dataset Ragas
      - row_log_indices: list[int], panjang sama dengan jumlah baris dataset.
        row_log_indices[i] = index ke logs[] untuk baris dataset ke-i.
    """
    rows: List[Dict[str, Any]] = []
    row_log_indices: List[int] = []

    for idx, item in enumerate(logs):
        user_input = (item.get("query") or "").strip()
        response = (item.get("response") or "").strip()
        retrieved_urls = item.get("retrieved_docs") or []

        if not isinstance(retrieved_urls, list):
            retrieved_urls = []

        retrieved_urls = [str(x).strip() for x in retrieved_urls if x]

        if not user_input or not response:
            continue

        # Skip jawaban "Maaf" — ini bukan kegagalan RAG, tapi data memang tidak ada
        # Memasukkan jawaban ini akan menurunkan skor faithfulness & relevancy secara tidak adil
        response_lower = response.lower().lstrip()
        if response_lower.startswith("maaf"):
            continue

        # --- retrieved_contexts ---
        # Prioritas 1: Gunakan konteks asli yang disimpan saat chat (field "context")
        #   Ini PERSIS sama dengan yang dilihat LLM → faithfulness paling akurat
        # Prioritas 2: Fallback ke rekonstruksi dari URL → text lookup
        raw_context = (item.get("context") or "").strip()
        if raw_context:
            # Konteks asli tersedia — gunakan langsung sebagai satu blok teks
            retrieved_contexts = [raw_context]
        else:
            # Fallback: Convert URL -> text contexts
            retrieved_contexts: List[str] = []
            for url in retrieved_urls:
                texts = url2texts.get(url)
                if texts:
                    retrieved_contexts.extend(texts[:max_chunks_per_url])
                else:
                    retrieved_contexts.append(url)

            retrieved_contexts = _dedupe_keep_order([c for c in retrieved_contexts if c])
            if max_contexts and len(retrieved_contexts) > max_contexts:
                retrieved_contexts = retrieved_contexts[:max_contexts]

        # Bangun reference_contexts dari ground_truth URLs (jika ada),
        # dipakai oleh NonLLMContextRecall.
        gt_urls = item.get("ground_truth") or []
        if not isinstance(gt_urls, list):
            gt_urls = []
        gt_urls = [str(x).strip() for x in gt_urls if x]

        reference_contexts: List[str] = []
        if raw_context:
            # Jika konteks asli ada, gunakan juga sebagai reference
            reference_contexts = [raw_context]
        else:
            for url in gt_urls:
                texts = url2texts.get(url)
                if texts:
                    reference_contexts.extend(texts[:max_chunks_per_url])
                else:
                    reference_contexts.append(url)

            reference_contexts = _dedupe_keep_order([c for c in reference_contexts if c])
            if max_contexts and len(reference_contexts) > max_contexts:
                reference_contexts = reference_contexts[:max_contexts]

        rows.append(
            {
                # Schema v1 (akan di-map ke user_input/response/retrieved_contexts)
                "question": user_input,
                "answer": response,
                "contexts": retrieved_contexts,
                # Kolom tambahan untuk NonLLMContextRecall
                "reference_contexts": reference_contexts,
            }
        )
        row_log_indices.append(idx)

    if not rows:
        raise ValueError("Tidak ada baris valid untuk dievaluasi (cek eval_labeled.json)")

    return Dataset.from_list(rows), row_log_indices


class LocalSentenceTransformerEmbeddings:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_query(self, text: str) -> List[float]:
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._model.encode(texts, normalize_embeddings=True).tolist()


class SumoPodEmbeddings:
    """Embedding wrapper untuk SumoPod API (OpenAI-compatible)."""

    def __init__(self, model_name: str, api_key: str, base_url: str = "https://ai.sumopod.com"):
        import requests as _requests
        self._requests = _requests
        self.model_name = model_name
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/v1/embeddings"

    def _embed(self, texts: List[str]) -> List[List[float]]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "input": texts,
            "encoding_format": "float",
        }
        response = self._requests.post(self._url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        if "data" in data:
            sorted_data = sorted(data["data"], key=lambda x: x["index"])
            return [item["embedding"] for item in sorted_data]
        raise RuntimeError(f"Unexpected SumoPod embedding response: {data}")

    def embed_query(self, text: str) -> List[float]:
        results = self._embed([text])
        return results[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # Batch in chunks of 50
        all_embeddings = []
        for i in range(0, len(texts), 50):
            batch = texts[i:i + 50]
            all_embeddings.extend(self._embed(batch))
        return all_embeddings


def _make_ragas_judge_llm(provider: str, model: str):
    provider = (provider or "api-isnrdra").strip().lower()

    if provider == "api-isnrdra":
        api_key = (os.getenv("API_ISNRDRA_API_KEY") or "").strip()
        base_url = (os.getenv("API_ISNRDRA_BASE_URL") or "https://api.isnrdra.dev").strip().rstrip("/")
        default_headers = {}
    elif provider == "sumopod":
        api_key = (os.getenv("SUMOPOD_API_KEY") or "").strip()
        base_url = (os.getenv("SUMOPOD_BASE_URL") or "https://ai.sumopod.com").strip().rstrip("/")
        default_headers = {}
    elif provider == "openrouter":
        api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip() or (os.getenv("OPENAI_API_KEY") or "").strip()
        base_url = (os.getenv("OPENROUTER_BASE_URL") or "").strip() or "https://openrouter.ai/api/v1"
        default_headers = {
            "HTTP-Referer": (os.getenv("OPENROUTER_SITE_URL") or "http://localhost").strip(),
            "X-Title": (os.getenv("OPENROUTER_SITE_NAME") or "FTI RAG Chatbot").strip(),
        }
    else:
        raise RuntimeError(f"Provider RAGAS tidak didukung: {provider}")

    if not api_key:
        raise RuntimeError(f"API key untuk provider RAGAS '{provider}' belum diset")

    if not base_url.endswith("/v1"):
        base_url = base_url.rstrip("/") + "/v1"

    json_mode = (os.getenv("RAGAS_JSON_MODE", "true").lower() == "true")
    extra_body = {"response_format": {"type": "json_object"}} if json_mode else None

    return ChatOpenAI(
        model=model,
        temperature=0.0,
        api_key=api_key,
        base_url=base_url,
        default_headers=default_headers or None,
        extra_body=extra_body,
    )


def _safe_base_url_for_display(llm) -> str:
    base_url = getattr(llm, "openai_api_base", None) or getattr(llm, "base_url", None) or ""
    parsed = urlparse(str(base_url))
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    return str(base_url)


def _preflight_ragas_judge(llm, provider: str, model: str) -> None:
    try:
        response = llm.invoke(
            [
                {
                    "role": "system",
                    "content": "Return valid JSON only.",
                },
                {
                    "role": "user",
                    "content": 'Respond with {"ok": true}.',
                },
            ]
        )
    except Exception as exc:
        raise RuntimeError(
            "Preflight judge RAGAS gagal "
            f"(provider={provider}, model={model}, base_url={_safe_base_url_for_display(llm)}): {exc}"
        ) from exc

    content = getattr(response, "content", "")
    if isinstance(content, list):
        content = "".join(getattr(part, "text", "") if not isinstance(part, dict) else str(part.get("text", "")) for part in content)
    if not str(content).strip():
        raise RuntimeError(
            "Preflight judge RAGAS mengembalikan respons kosong "
            f"(provider={provider}, model={model}, base_url={_safe_base_url_for_display(llm)})"
        )


def _is_nan_number(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _all_llm_metrics_failed(metrics_dict: Dict[str, float]) -> bool:
    llm_metric_names = ("faithfulness", "answer_relevancy", "context_precision")
    values = [metrics_dict.get(name) for name in llm_metric_names if name in metrics_dict]
    return bool(values) and all(_is_nan_number(value) for value in values)


def main():
    # Load .env jika ada (agar OPENROUTER_API_KEY bisa dibaca tanpa set manual)
    project_root = Path(__file__).resolve().parents[1]
    env_path = project_root / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)

    parser = argparse.ArgumentParser(description="Evaluasi RAG dengan Ragas")
    parser.add_argument(
        "--input",
        type=str,
        default="logs/eval_labeled.json",
        help="Path ke file eval_labeled.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="logs/ragas_metrics.json",
        help="Path file output metrik Ragas (JSON)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="preprocessing/data",
        help="Folder yang berisi *chunks.json untuk lookup URL -> teks konteks",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=os.getenv("RAGAS_PROVIDER", "api-isnrdra"),
        help="Provider judge RAGAS. Mendukung api-isnrdra, sumopod, atau openrouter.",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=os.getenv("RAGAS_JUDGE_MODEL", "gpt-5.4"),
        help="Model judge untuk evaluasi RAGAS",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default=os.getenv("RAGAS_EMBED_MODEL", "intfloat/multilingual-e5-small"),
        help="Model embedding lokal untuk RAGAS",
    )
    parser.add_argument(
        "--max-contexts",
        type=int,
        default=int(os.getenv("RAGAS_MAX_CONTEXTS", "15")),
        help="Maks jumlah potongan konteks yang dipakai per sample",
    )
    parser.add_argument(
        "--max-chunks-per-url",
        type=int,
        default=int(os.getenv("RAGAS_MAX_CHUNKS_PER_URL", "5")),
        help="Maks jumlah chunk text yang diambil untuk satu URL",
    )
    parser.add_argument(
        "--auto-ground-truth",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Isi ground_truth otomatis dari retrieved_docs bila belum ada",
    )
    parser.add_argument(
        "--ground-truth-min-score",
        type=float,
        default=float(os.getenv("RAGAS_AUTO_GT_MIN_SCORE", "0.35")),
        help="Threshold similarity score minimal saat auto ground_truth",
    )
    parser.add_argument(
        "--ground-truth-top-k",
        type=int,
        default=int(os.getenv("RAGAS_AUTO_GT_TOP_K", "3")),
        help="Jumlah maksimum retrieved_docs untuk ground_truth otomatis",
    )
    args = parser.parse_args()

    # Selalu resolve path relatif terhadap project_root agar bisa dijalankan dari mana saja
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = project_root / input_path

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = project_root / data_dir

    input_path = ensure_ragas_input(
        input_path,
        auto_ground_truth=args.auto_ground_truth,
        ground_truth_min_score=args.ground_truth_min_score,
        ground_truth_top_k=args.ground_truth_top_k,
    )

    print(f"[INFO] Load logs dari: {input_path}")
    logs = load_logs(input_path)
    print(f"[INFO] Jumlah log: {len(logs)}")

    print(f"[INFO] Load corpus chunks untuk lookup konteks dari: {data_dir}")
    url2texts = _load_corpus_url_to_texts(data_dir)
    doc_labels = _load_corpus_doc_labels(data_dir)
    print(f"[INFO] URL->texts loaded: {len(url2texts)} URLs")
    print(f"[INFO] Doc labels loaded: {len(doc_labels)} keys")

    print("[INFO] Bangun dataset untuk Ragas...")
    dataset, row_log_indices = build_ragas_dataset(
        logs,
        url2texts=url2texts,
        max_contexts=args.max_contexts,
        max_chunks_per_url=args.max_chunks_per_url,
    )
    print(f"[INFO] Dataset size: {len(dataset)}")

    # LLM judge via provider terpilih
    llm = _make_ragas_judge_llm(args.provider, args.judge_model)
    _preflight_ragas_judge(llm, args.provider, args.judge_model)

    # Embedding: sumopod (default) atau local (fallback)
    embed_provider = (os.getenv("RAGAS_EMBED_PROVIDER") or "sumopod").strip().lower()
    if embed_provider == "sumopod":
        sumopod_key = (os.getenv("SUMOPOD_API_KEY") or "").strip()
        sumopod_base = (os.getenv("SUMOPOD_BASE_URL") or "https://ai.sumopod.com").strip()
        if sumopod_key:
            print(f"[INFO] RAGAS embedding: SumoPod ({args.embed_model})")
            embeddings = SumoPodEmbeddings(args.embed_model, sumopod_key, sumopod_base)
        else:
            print("[WARN] SUMOPOD_API_KEY tidak diset, fallback ke local embedding")
            embeddings = LocalSentenceTransformerEmbeddings(args.embed_model)
    else:
        print(f"[INFO] RAGAS embedding: Local ({args.embed_model})")
        embeddings = LocalSentenceTransformerEmbeddings(args.embed_model)

    # Preflight: cek embedding model valid (biar error-nya jelas di awal)
    try:
        _ = embeddings.embed_query("tes")
    except Exception as e:
        # Fallback ke local jika sumopod gagal
        if embed_provider == "sumopod":
            print(f"[WARN] SumoPod embedding gagal ({e}), fallback ke local")
            local_model = os.getenv("LOCAL_EMBED_MODEL", "intfloat/multilingual-e5-small")
            embeddings = LocalSentenceTransformerEmbeddings(local_model)
            try:
                _ = embeddings.embed_query("tes")
            except Exception as e2:
                raise RuntimeError(
                    f"Gagal membuat embedding lokal dengan model '{local_model}'. Detail: {e2}"
                )
        else:
            raise RuntimeError(
                f"Gagal membuat embedding dengan model '{args.embed_model}'. "
                f"Set `RAGAS_EMBED_MODEL` ke model yang valid. Detail: {e}"
            )

    # Turunkan strictness answer_relevancy agar tidak meminta n=3 generations (lebih stabil di OpenRouter)
    try:
        answer_relevancy.strictness = int(os.getenv("RAGAS_STRICTNESS", "1"))
    except Exception:
        pass

    # Metrics v1 (tipe Metric) agar lolos type-check evaluator
    context_precision_metric = ContextUtilization()
    context_precision_metric.name = "context_precision"
    context_recall_metric = NonLLMContextRecall()
    context_recall_metric.name = "context_recall"
    metrics = [faithfulness, answer_relevancy, context_precision_metric, context_recall_metric]

    # Beberapa versi Ragas tidak selalu berhasil inject dependency llm/embeddings ke metric object v1.
    # Set manual agar tidak error "LLM is not set".
    for m in metrics:
        if getattr(m, "llm", None) is None:
            try:
                setattr(m, "llm", llm)
            except Exception:
                pass
        if getattr(m, "embeddings", None) is None:
            try:
                setattr(m, "embeddings", embeddings)
            except Exception:
                pass

    print("[INFO] Jalankan evaluasi Ragas (ini akan memanggil LLM sebagai juri)...")
    result = evaluate(
        dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False,
    )

    # result adalah EvaluationResult; ambil ringkasan skor rata-rata per metric
    if hasattr(result, "_repr_dict"):
        metrics_dict = {k: float(v) for k, v in getattr(result, "_repr_dict").items()}
    else:
        # fallback (jaga-jaga bila result dict-like pada versi lain)
        metrics_dict = {k: float(v) for k, v in result.items()}  # type: ignore[attr-defined]

    if _all_llm_metrics_failed(metrics_dict):
        raise RuntimeError(
            "Semua metrik RAGAS yang membutuhkan judge LLM gagal "
            f"(provider={args.provider}, model={args.judge_model}, base_url={_safe_base_url_for_display(llm)}). "
            "Biasanya ini berarti request judge diblokir provider atau model tersebut tidak diizinkan."
        )

    # Ganti NaN dengan None agar JSON valid (NaN bukan valid JSON)
    for key in list(metrics_dict.keys()):
        if _is_nan_number(metrics_dict[key]):
            metrics_dict[key] = None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, ensure_ascii=False, indent=2)

    print(f"[OK] Hasil metrik Ragas (aggregate) disimpan ke: {output_path}")
    print(json.dumps(metrics_dict, indent=2, ensure_ascii=False))

    # ------------------------------------------------------------------
    # Simpan hasil per-sample agar tetap bisa dilihat per User query
    # dengan label:
    #   - user_query
    #   - retrieved_context_excerpt
    #   - answer_relevancy
    #   - context_precision
    #   - faithfulness
    # ------------------------------------------------------------------
    per_sample_path = output_path.parent / "ragas_eval_rows.json"
    rows_detail = []

    df = None
    try:
        # Ragas EvaluationResult biasanya punya to_pandas()
        if hasattr(result, "to_pandas"):
            df = result.to_pandas()  # type: ignore[assignment]
    except Exception:
        df = None

    # Untuk agregasi per-document_chunk
    doc_agg: Dict[str, Dict[str, Any]] = {}

    if df is not None:
        # Akses kolom secara defensif karena bisa beda versi Ragas
        for row_idx, (_, row) in enumerate(df.iterrows()):  # type: ignore[operator]
            # Ambil index log asli untuk baris ini
            try:
                log_idx = row_log_indices[row_idx]
            except Exception:
                log_idx = None

            # Fallback kalau mapping tidak valid
            log_item = logs[log_idx] if log_idx is not None and 0 <= log_idx < len(logs) else {}

            # Ambil query & answer langsung dari logs (lebih stabil daripada dari df)
            question = (log_item.get("query") or "").strip()
            answer = (log_item.get("response") or "").strip()

            # Contexts: coba pakai kolom df kalau ada, fallback ke empty
            # RAGAS v0.4+ rename "contexts" → "retrieved_contexts" setelah evaluasi
            contexts = None
            for col_name in ("retrieved_contexts", "contexts"):
                contexts = row.get(col_name) if hasattr(row, "get") else None
                if contexts is not None:
                    break
            if not contexts:
                contexts = []
            if not isinstance(contexts, (list, tuple)):
                contexts = [str(contexts)]

            # Potong tiap context biar hanya excerpt, tidak kepanjangan
            context_excerpt = [str(c)[:300] for c in contexts]

            def _safe_float(val):
                """Convert to float, return None if NaN or invalid."""
                try:
                    f = float(val)
                    return None if math.isnan(f) else f
                except Exception:
                    return None

            detail = {
                "log_index": int(log_idx) if log_idx is not None else None,
                "user_query": (question or "").strip(),
                "answer": (answer or "").strip(),
                "retrieved_context_excerpt": context_excerpt,
                "faithfulness": _safe_float(row["faithfulness"]) if "faithfulness" in row else None,  # type: ignore[call-overload]
                "answer_relevancy": _safe_float(row["answer_relevancy"]) if "answer_relevancy" in row else None,  # type: ignore[call-overload]
                "context_precision": _safe_float(row["context_precision"]) if "context_precision" in row else None,  # type: ignore[call-overload]
            }

            # context_recall opsional, tapi jika ada ikut disimpan
            if "context_recall" in getattr(row, "index", []):  # type: ignore[attr-defined]
                detail["context_recall"] = _safe_float(row.get("context_recall"))

            rows_detail.append(detail)

            # ----------------------------------------------------------
            # Kumpulkan agregat metrik per document_chunk
            # - ambil log_index -> logs[log_index] -> retrieved_docs
            # - setiap retrieved_doc dianggap berkontribusi pada skor ini
            # ----------------------------------------------------------
            if log_idx is None or log_idx < 0 or log_idx >= len(logs):
                continue
            log_item = logs[log_idx]
            retrieved_docs = log_item.get("retrieved_docs") or []
            if not isinstance(retrieved_docs, list):
                retrieved_docs = []

            # Ambil skor metrik untuk sample ini
            f_score = detail["faithfulness"]
            ar_score = detail["answer_relevancy"]
            cp_score = detail["context_precision"]

            for doc_id in retrieved_docs:
                doc_id_str = str(doc_id).strip()
                if not doc_id_str:
                    continue

                entry = doc_agg.setdefault(
                    doc_id_str,
                    {
                        "doc_id": doc_id_str,
                        "sum_faithfulness": 0.0,
                        "sum_answer_relevancy": 0.0,
                        "sum_context_precision": 0.0,
                        "count": 0,
                    },
                )

                # Hanya tambahkan jika skor ada (tidak None)
                if isinstance(f_score, (int, float)):
                    entry["sum_faithfulness"] += float(f_score)
                if isinstance(ar_score, (int, float)):
                    entry["sum_answer_relevancy"] += float(ar_score)
                if isinstance(cp_score, (int, float)):
                    entry["sum_context_precision"] += float(cp_score)

                entry["count"] += 1

        with per_sample_path.open("w", encoding="utf-8") as f:
            json.dump(rows_detail, f, ensure_ascii=False, indent=2)

        print(f"[OK] Hasil per-sample Ragas disimpan ke: {per_sample_path}")

        # --------------------------------------------------------------
        # Bangun metrik per document_chunk (vertical: document_chunks)
        # horizontal: answer_relevancy, context_precision, faithfulness
        # --------------------------------------------------------------
        doc_metrics_list: List[Dict[str, Any]] = []
        for doc_id, agg in doc_agg.items():
            count = agg.get("count") or 0
            if not count:
                continue

            count_f = float(count)
            avg_faithfulness = agg["sum_faithfulness"] / count_f
            avg_answer_relevancy = agg["sum_answer_relevancy"] / count_f
            avg_context_precision = agg["sum_context_precision"] / count_f

            label_info = doc_labels.get(doc_id, {})
            title = label_info.get("title") or doc_id
            source = label_info.get("source")
            chunk_index = label_info.get("chunk_index")

            doc_metrics_list.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "source": source,
                    "chunk_index": chunk_index,
                    "n_samples": count,
                    "faithfulness": avg_faithfulness,
                    "answer_relevancy": avg_answer_relevancy,
                    "context_precision": avg_context_precision,
                }
            )

        doc_metrics_json_path = output_path.parent / "ragas_doc_metrics.json"
        with doc_metrics_json_path.open("w", encoding="utf-8") as f:
            json.dump(doc_metrics_list, f, ensure_ascii=False, indent=2)

        print(
            f"[OK] Hasil metrik per-document_chunk disimpan ke: {doc_metrics_json_path}"
        )

        # Opsional: simpan juga versi CSV untuk mudah di-load ke Excel/Sheets
        doc_metrics_csv_path = output_path.parent / "ragas_doc_metrics.csv"
        with doc_metrics_csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "doc_id",
                    "title",
                    "source",
                    "chunk_index",
                    "n_samples",
                    "faithfulness",
                    "answer_relevancy",
                    "context_precision",
                ]
            )
            for row in doc_metrics_list:
                writer.writerow(
                    [
                        row.get("doc_id"),
                        row.get("title"),
                        row.get("source"),
                        row.get("chunk_index"),
                        row.get("n_samples"),
                        row.get("faithfulness"),
                        row.get("answer_relevancy"),
                        row.get("context_precision"),
                    ]
                )

        print(
            f"[OK] Hasil metrik per-document_chunk (CSV) disimpan ke: {doc_metrics_csv_path}"
        )
    else:
        print(
            "[WARN] Tidak dapat meng-export hasil per-sample (result.to_pandas() tidak tersedia)."
        )


if __name__ == "__main__":
    main()
