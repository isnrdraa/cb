# FTI RAG Chatbot

Chatbot berbasis Retrieval-Augmented Generation untuk knowledge base Fakultas Teknologi Informasi UKSW.

Project ini mencakup:

- web chatbot berbasis Flask
- retrieval berbasis FAISS + hybrid scoring
- ingestion dokumen lokal ke knowledge base
- penyimpanan history chat ke MySQL
- logging evaluasi untuk Ragas
- util evaluasi dan visualisasi di folder `tools/`
- halaman FAQ publik dan panel admin berbasis web

## Fitur Utama

- Web chat untuk tanya jawab berbasis corpus FTI
- Upload dokumen admin dan rebuild knowledge base
- Session chat tersimpan di database
- Logging query/response ke `logs/eval_logs.json`
- Evaluasi Ragas dari log chat
- Reports web untuk UAT, Ragas, usage stats, dan visualisasi
- FAQ publik di `/faq` dan dokumentasi admin di `/docs`
- Opsi menjalankan service web lewat `systemd`

## Struktur Folder Penting

- `bot/web/`: aplikasi web Flask
- `rag/`: retrieval, embeddings, runtime, LLM, conversation DB
- `preprocessing/`: build corpus dari data web dan dokumen
- `preprocessing/data/`: hasil chunk yang dipakai runtime
- `preprocessing/documents/`: dokumen lokal yang ikut jadi knowledge base
- `tools/`: evaluasi, usage stats, visualisasi, panduan Ragas
- `.env`: konfigurasi environment

## Kebutuhan Sistem

- Linux
- Python 3.10+
- MySQL / MariaDB
- `pip`
- opsional:
  - Ollama jika ingin LLM lokal
  - api-isnrdra atau OpenRouter jika ingin LLM cloud
  - OpenRouter jika ingin embedding cloud

Semua kebutuhan Python di project ini sebaiknya dijalankan lewat virtualenv project:

```bash
source /home/ardiva/chatbot/env/bin/activate
```

## Instalasi

Clone repo lalu masuk ke project:

```bash
cd /home/ardiva/chatbot/wo-ragaas/cb
```

Buat virtualenv jika belum ada:

```bash
python3 -m venv /home/ardiva/chatbot/env
source /home/ardiva/chatbot/env/bin/activate
```

Install dependency:

```bash
pip install -r requirements.txt
```

## Konfigurasi `.env`

Project ini membaca `.env` dari root project.

Gunakan file contoh yang sudah disediakan:

```bash
cp .env.example .env
```

File acuan:

- [\.env.example](/home/ardiva/chatbot/wo-ragaas/cb/.env.example)

Minimal review dan sesuaikan bagian berikut di `.env`:

```env
# ============ LLM PROVIDER ============
LLM_PROVIDER=api-isnrdra

# ============ API ISNRDRA ============
API_ISNRDRA_API_KEY=isi_api_key_kamu
API_ISNRDRA_BASE_URL=https://api.isnrdra.dev
API_ISNRDRA_MODEL=gpt-5.4
API_ISNRDRA_TEMPERATURE=0.15
API_ISNRDRA_MAX_TOKENS=2048
API_ISNRDRA_REASONING_EFFORT=medium

# ============ OPENROUTER ============
OPENROUTER_API_KEY=isi_api_key_kamu
OPENROUTER_MODEL=google/gemma-3-4b-it
OPENROUTER_TEMPERATURE=0.15
OPENROUTER_MAX_TOKENS=2048
OPENROUTER_SITE_URL=http://localhost:5000
OPENROUTER_SITE_NAME=FTI RAG Chatbot

# ============ EMBEDDING ============
EMBED_PROVIDER=local
EMBED_MODEL=intfloat/multilingual-e5-small

# ============ DATABASE ============
DB_HOST=127.0.0.1
DB_PORT=3306
DB_USER=chatbot
DB_PASS=ganti_password_ini
DB_NAME=chatbot_db

# ============ ADMIN WEB ============
ADMIN_USERNAME=admin
ADMIN_PASSWORD=ganti_password_admin
FLASK_SECRET_KEY=ganti_secret_key_flask

# ============ RETRIEVAL ============
CTX_LIMIT_CHARS=4000
TOPK_RETRIEVE=30
TOPK_RERANK=8
RANK_THRESHOLD=0.25
SEMANTIC_WEIGHT=0.7
LEXICAL_WEIGHT=0.3

# ============ CACHE ============
ENABLE_QUERY_CACHE=true
CACHE_MAX_SIZE=100
CACHE_TTL_SECONDS=3600

# ============ HISTORY ============
MAX_HISTORY_TURNS=5
HISTORY_TTL_HOURS=24
```

### Bagian Penting di `.env.example`

File `.env.example` saat ini sudah mencakup:

- Telegram bot
- Gemini
- Instagram scraper
- api-isnrdra
- OpenRouter
- Ollama
- embedding
- MySQL
- admin web
- cache dan retrieval
- memory conversation
- evaluasi Ragas

Kalau kamu hanya ingin menjalankan web chatbot, fokus utamanya:

- `LLM_PROVIDER`
- `EMBED_PROVIDER`
- `EMBED_MODEL`
- `API_ISNRDRA_*` atau `OPENROUTER_*` atau `GEMINI_*` atau `OLLAMA_*`
- `DB_*`
- `ADMIN_USERNAME`
- `ADMIN_PASSWORD`
- `FLASK_SECRET_KEY`

### Opsi Provider

Kalau ingin provider cloud `api-isnrdra`:

```env
LLM_PROVIDER=api-isnrdra
API_ISNRDRA_API_KEY=isi_api_key_kamu
API_ISNRDRA_BASE_URL=https://api.isnrdra.dev
API_ISNRDRA_MODEL=gpt-5.4
API_ISNRDRA_TEMPERATURE=0.15
API_ISNRDRA_MAX_TOKENS=2048
API_ISNRDRA_REASONING_EFFORT=medium
```

Kalau ingin LLM lokal lewat Ollama:

```env
LLM_PROVIDER=ollama
OLLAMA_API=http://127.0.0.1:11434/api/generate
OLLAMA_MODEL=gemma3:4b
OLLAMA_TIMEOUT=300
OLLAMA_NUM_CTX=2048
OLLAMA_NUM_PREDICT=384
OLLAMA_TEMPERATURE=0.4
```

Kalau ingin embedding lokal:

```env
EMBED_PROVIDER=local
EMBED_MODEL=intfloat/multilingual-e5-small
```

Kalau ingin Gemini:

```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=isi_api_key_kamu
GEMINI_MODEL=gemini-flash-latest
GEMINI_TEMPERATURE=0.2
GEMINI_MAX_OUTPUT_TOKENS=1024
```

### Variabel Ragas

Untuk evaluasi Ragas, `.env.example` juga sudah menyiapkan:

```env
RAGAS_JUDGE_MODEL=google/gemini-2.0-flash-001
RAGAS_PROVIDER=api-isnrdra
RAGAS_JUDGE_MODEL=gpt-5.4
RAGAS_EMBED_PROVIDER=local
RAGAS_EMBED_MODEL=intfloat/multilingual-e5-small
RAGAS_JSON_MODE=true
RAGAS_STRICTNESS=1
RAGAS_MAX_CONTEXTS=8
RAGAS_MAX_CHUNKS_PER_URL=2
RAGAS_AUTO_GT_MIN_SCORE=0.0
RAGAS_AUTO_GT_TOP_K=5
```

Kalau evaluasi Ragas mau dijalankan, pastikan API key yang dibutuhkan juga sudah valid.

## Setup Database

Project ini memakai MySQL untuk menyimpan session dan message chat.

Buat database dan user:

```sql
CREATE DATABASE chatbot_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

CREATE USER 'chatbot'@'127.0.0.1' IDENTIFIED BY 'ganti_password_ini';
GRANT ALL PRIVILEGES ON chatbot_db.* TO 'chatbot'@'127.0.0.1';
FLUSH PRIVILEGES;
```

Tabel akan dibuat otomatis saat web app start, lewat [conversation.py](/home/ardiva/chatbot/wo-ragaas/cb/rag/conversation.py).

Yang dibuat otomatis:

- `conversations`
- `conversation_messages`

## Menyiapkan Corpus

Runtime corpus dibaca dari:

- `preprocessing/data/fti_chunks.json`
- `preprocessing/data/instagram_chunks.json`
- `preprocessing/data/document_chunks.json`
- `preprocessing/data/glossary_chunk.json`

Kalau data chunks belum siap, jalankan preprocessing sesuai kebutuhan:

```bash
python preprocessing/buildfrom_json.py
python preprocessing/ingest_documents.py
```

Dokumen lokal yang ingin dijadikan knowledge base disimpan di:

```bash
preprocessing/documents/
```

Format yang didukung:

- PDF
- DOCX
- PPTX
- XLSX

## Menjalankan Web App Secara Manual

Aktifkan virtualenv:

```bash
source /home/ardiva/chatbot/env/bin/activate
```

Lalu jalankan:

```bash
python -m bot.web.app
```

Web app akan berjalan di:

```text
http://localhost:5000
```

Endpoint halaman yang relevan:

- `/` untuk chat utama
- `/faq` untuk panduan pengguna umum
- `/settings` untuk panel admin
- `/documents` untuk manajemen dokumen admin
- `/reports` untuk laporan UAT dan evaluasi
- `/docs` untuk dokumentasi teknis/admin

Catatan akses:

- `/faq` dapat diakses publik
- `/docs`, `/settings`, `/documents`, dan `/reports` membutuhkan login admin

## Menjalankan Evaluasi Ragas

Log chat web otomatis masuk ke:

```text
logs/eval_logs.json
```

Untuk evaluasi Ragas secara eksplisit dari raw logs terbaru:

```bash
python tools/eval_with_ragas.py --input logs/eval_logs.json
```

Untuk menjalankan evaluasi penuh beserta export usage stats:

```bash
python tools/run_eval_all.py
```

Flow `run_eval_all.py` saat ini:

- membaca `logs/eval_logs.json`
- membentuk `logs/eval_labeled.json`
- menghitung metrik Ragas
- mengekspor `logs/usage_stats.json`

## Menjalankan Service Web dengan systemd

File service yang disediakan:

- [fti-rag-web.service](/home/ardiva/chatbot/wo-ragaas/cb/fti-rag-web.service)

Pasang service:

```bash
sudo cp /home/ardiva/chatbot/wo-ragaas/cb/fti-rag-web.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable fti-rag-web
sudo systemctl start fti-rag-web
```

Cek status:

```bash
sudo systemctl status fti-rag-web
```

Lihat log:

```bash
journalctl -u fti-rag-web -f
```

## Reset Data Testing

Untuk pengujian fresh, panel admin menyediakan reset data testing yang akan:

- membersihkan query cache dan retrieval cache
- mengosongkan file log evaluasi
- menghapus artifact evaluasi lama
- menghapus data chat dan vote di database

Fitur ini tersedia melalui halaman `/settings` dan ditujukan hanya untuk kebutuhan testing.

Halaman penting:

- `/` : chat utama
- `/settings` : konfigurasi
- `/documents` : upload dan kelola dokumen

## Menjalankan Web App Dengan `systemd`

File unit service sudah disiapkan di:

- [fti-rag-web.service](/home/ardiva/chatbot/wo-ragaas/cb/fti-rag-web.service)

Isinya disesuaikan untuk:

- user: `ardiva`
- working directory: `/home/ardiva/chatbot/wo-ragaas/cb`
- python: `/home/ardiva/chatbot/env/bin/python3`

Install service:

```bash
sudo cp /home/ardiva/chatbot/wo-ragaas/cb/fti-rag-web.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable fti-rag-web
sudo systemctl start fti-rag-web
```

Cek status:

```bash
sudo systemctl status fti-rag-web
```

Lihat log:

```bash
journalctl -u fti-rag-web -f
```

Restart:

```bash
sudo systemctl restart fti-rag-web
```

Stop:

```bash
sudo systemctl stop fti-rag-web
```

## Upload Dokumen Knowledge Base

Upload dilakukan dari halaman admin dokumen.

Flow saat ini:

1. file diupload ke `preprocessing/documents/`
2. backend extract text
3. backend chunk dokumen
4. hasil ditulis ke `preprocessing/data/document_chunks.json`
5. backend rebuild index FAISS

Catatan:

- upload satu file saat ini masih memicu re-ingest semua dokumen lokal
- karena itu, jagalah isi folder `preprocessing/documents/` hanya untuk dokumen yang benar-benar relevan ke knowledge base

## Logging Evaluasi

Query dan jawaban dari web chat dicatat ke:

```bash
logs/eval_logs.json
```

Data ini dipakai untuk evaluasi Ragas.

## Menjalankan Evaluasi Ragas

Panduan detail ada di:

- [ragas_howto.md](/home/ardiva/chatbot/wo-ragaas/cb/tools/ragas_howto.md)

Flow ringkas:

```bash
python tools/eval_with_ragas.py
```

Atau sekalian usage stats:

```bash
python tools/run_eval_all.py
```

Visualisasi:

```bash
python tools/visualize_metrics.py --input ../logs/ragas_metrics.json --type bar
```

## Testing

Test yang tersedia:

- [test_rag_smoke.py](/home/ardiva/chatbot/wo-ragaas/cb/tests/test_rag_smoke.py)
- [test_web_api.py](/home/ardiva/chatbot/wo-ragaas/cb/tests/test_web_api.py)

Jalankan:

```bash
python -m unittest tests.test_rag_smoke
python -m unittest tests.test_web_api
```

Atau:

```bash
python -m unittest discover tests
```

## Troubleshooting

### 1. Web app gagal start karena database

Cek:

- `DB_HOST`
- `DB_PORT`
- `DB_USER`
- `DB_PASS`
- `DB_NAME`

Pastikan database bisa diakses oleh app.

### 2. Gagal build index karena corpus kosong

Pastikan file berikut ada dan berisi data:

- `preprocessing/data/fti_chunks.json`
- `preprocessing/data/document_chunks.json`

### 3. Gagal embedding OpenRouter

Pastikan:

- `OPENROUTER_API_KEY` valid
- `EMBED_PROVIDER=openrouter`
- `EMBED_MODEL` sesuai model embedding yang tersedia

Kalau kredit OpenRouter habis, ganti ke:

- `EMBED_PROVIDER=local`
- `EMBED_MODEL=intfloat/multilingual-e5-small`

### 4. RAGAS provider/model berbeda dengan chatbot

RAGAS punya pengaturan sendiri di halaman `/settings`.

- `RAGAS_PROVIDER`
- `RAGAS_JUDGE_MODEL`
- `RAGAS_EMBED_PROVIDER=local`
- `RAGAS_EMBED_MODEL=intfloat/multilingual-e5-small`

### 5. Chat jalan tapi jawaban buruk

Cek:

- isi `preprocessing/documents/`
- kualitas chunk di `preprocessing/data/document_chunks.json`
- nilai `TOPK_RETRIEVE`, `TOPK_RERANK`, dan `RANK_THRESHOLD`

### 5. Service systemd tidak jalan

Cek:

```bash
sudo systemctl status fti-rag-web
journalctl -u fti-rag-web -n 100
```

Biasanya masalah ada di:

- path Python salah
- dependency belum terinstall di virtualenv
- `.env` belum benar
- database tidak bisa diakses

## Catatan Keamanan

- Jangan commit `.env`
- Jangan commit API key asli
- Ganti `ADMIN_PASSWORD` default
- Gunakan password database yang kuat
- Jika app diekspos publik, pertimbangkan reverse proxy dan HTTPS

## Dokumen Tambahan

- [ARCHITECTURE.md](/home/ardiva/chatbot/wo-ragaas/cb/ARCHITECTURE.md)
- [AUDIT_POST_REFACTOR.md](/home/ardiva/chatbot/wo-ragaas/cb/AUDIT_POST_REFACTOR.md)
- [corpus_audit.md](/home/ardiva/chatbot/wo-ragaas/cb/corpus_audit.md)
