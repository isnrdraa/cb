# Cara Menjalankan Ragas

Setelah data pertanyaan-jawaban dari chatbot web sudah banyak terkumpul di `logs/eval_logs.json`, langkah menjalankan evaluasi Ragas adalah sebagai berikut.

## 1. Jalankan evaluasi Ragas

Perintah:

```bash
python tools/eval_with_ragas.py --input logs/eval_logs.json
```

Yang dilakukan script ini:

- membaca data dari `logs/eval_logs.json`
- membentuk `logs/eval_labeled.json`
- mengisi `ground_truth` otomatis
- menjalankan evaluasi Ragas

Output utama yang akan dihasilkan:

- `logs/eval_labeled.json`
- `logs/eval_logs_labeled.json`
- `logs/ragas_metrics.json`
- `logs/ragas_eval_rows.json`
- `logs/ragas_doc_metrics.json`
- `logs/ragas_doc_metrics.csv`

## 2. Jika ingin sekalian usage stats

Perintah:

```bash
python tools/run_eval_all.py
```

Script ini akan:

- menjalankan `eval_with_ragas.py --input logs/eval_logs.json`
- menjalankan `usage_stats.py --labeled --export`

## 3. Setelah evaluasi, jalankan visualisasi

Contoh visualisasi metrik utama:

```bash
python tools/visualize_metrics.py --input ../logs/ragas_metrics.json --type bar
```

Visualisasi lain yang tersedia:

```bash
python tools/visualize_metrics.py --input ../logs/ragas_doc_metrics.json --type ragas-doc
python tools/visualize_metrics.py --input ../logs/ragas_doc_metrics.json --type ragas-doc-heat
python tools/visualize_metrics.py --input ../logs/ragas_metrics.json --type ragas-eval-pie
```

## Ringkasnya

Urutan pakai yang paling umum:

```bash
python tools/eval_with_ragas.py --input logs/eval_logs.json
python tools/visualize_metrics.py --input ../logs/ragas_metrics.json --type bar
```

Atau kalau mau sekalian usage stats:

```bash
python tools/run_eval_all.py
python tools/visualize_metrics.py --input ../logs/ragas_metrics.json --type bar
```

## Catatan

- Log pertanyaan-jawaban dari chatbot web masuk ke `logs/eval_logs.json`
- `ground_truth` pada log mentah awalnya kosong
- `ground_truth` akan dibentuk saat menjalankan `eval_with_ragas.py`
- Pastikan environment Ragas dan API key yang dibutuhkan sudah tersedia sebelum menjalankan evaluasi

## Environment Dan API Key

`eval_with_ragas.py` akan mencoba membaca file `.env` di root project:

```bash
.env
```

Lokasinya adalah di folder root project, sejajar dengan folder `tools/`, `bot/`, dan `rag/`.

### Variable yang wajib

Minimal harus ada salah satu:

```env
OPENROUTER_API_KEY=...
```

atau:

```env
OPENAI_API_KEY=...
```

Di script saat ini, yang diprioritaskan adalah `OPENROUTER_API_KEY`. Kalau itu tidak ada, baru fallback ke `OPENAI_API_KEY`.

### Variable yang dipakai untuk Ragas

Variable penting yang dibaca oleh `tools/eval_with_ragas.py`:

```env
OPENROUTER_API_KEY=...
OPENAI_API_KEY=...
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_SITE_URL=http://localhost
OPENROUTER_SITE_NAME=FTI RAG Chatbot

RAGAS_JUDGE_MODEL=google/gemini-2.0-flash-001
RAGAS_EMBED_MODEL=text-embedding-3-small
RAGAS_JSON_MODE=true
RAGAS_STRICTNESS=1

RAGAS_MAX_CONTEXTS=8
RAGAS_MAX_CHUNKS_PER_URL=2
RAGAS_AUTO_GT_MIN_SCORE=0.0
RAGAS_AUTO_GT_TOP_K=5
```

### Fungsi masing-masing

- `OPENROUTER_API_KEY`: API key utama untuk judge model dan embedding model saat evaluasi Ragas
- `OPENAI_API_KEY`: fallback jika `OPENROUTER_API_KEY` tidak diisi
- `OPENROUTER_BASE_URL`: endpoint OpenAI-compatible untuk OpenRouter
- `OPENROUTER_SITE_URL` dan `OPENROUTER_SITE_NAME`: header tambahan untuk request ke OpenRouter
- `RAGAS_JUDGE_MODEL`: model LLM yang dipakai sebagai judge evaluator
- `RAGAS_EMBED_MODEL`: model embedding untuk metrik Ragas
- `RAGAS_JSON_MODE`: memaksa output judge ke format JSON object jika didukung model
- `RAGAS_STRICTNESS`: strictness untuk `answer_relevancy`
- `RAGAS_MAX_CONTEXTS`: jumlah maksimum context yang dipakai per sample
- `RAGAS_MAX_CHUNKS_PER_URL`: jumlah maksimum chunk per URL
- `RAGAS_AUTO_GT_MIN_SCORE`: threshold skor similarity untuk auto ground truth
- `RAGAS_AUTO_GT_TOP_K`: jumlah maksimum retrieved docs yang dipakai untuk auto ground truth

### Contoh `.env` minimal

```env
OPENROUTER_API_KEY=isi_api_key_kamu
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_SITE_URL=http://localhost
OPENROUTER_SITE_NAME=FTI RAG Chatbot
RAGAS_JUDGE_MODEL=google/gemini-2.0-flash-001
RAGAS_EMBED_MODEL=text-embedding-3-small
```

Kalau variable di atas belum ada, `eval_with_ragas.py` akan gagal saat mulai evaluasi karena tidak bisa membuat judge LLM atau embedding model.
