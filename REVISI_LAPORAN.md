# Revisi Laporan BAB IV dan BAB V

Dokumen ini membandingkan isi `LAPORAN.pdf` dengan implementasi aktual pada codebase saat ini. Fokus pemeriksaan ada pada BAB IV dan BAB V.

## Ringkasan

Secara umum, arah besar laporan sudah sesuai dengan sistem yang ada:

- chatbot memang memakai pendekatan RAG
- retrieval memang memakai hybrid semantic + lexical
- penyimpanan percakapan memang memakai MySQL
- antarmuka web, upload dokumen, settings, reports, dan evaluasi Ragas memang ada
- sistem memang mendukung lebih dari satu provider model (`openrouter`, `gemini`, `ollama`)

Namun ada beberapa bagian di BAB IV dan BAB V yang sudah tidak akurat terhadap codebase setelah refactor dan penambahan fitur baru. Revisi terutama dibutuhkan pada:

- penjelasan startup dan instalasi
- lokasi file dan pembagian tanggung jawab modul
- deskripsi arsitektur backend/web yang masih menyebut `app.py` sebagai pusat seluruh logika
- penjelasan cache embedding
- penjelasan flow evaluasi Ragas dan usage stats
- deskripsi deployment yang tidak sepenuhnya bisa diverifikasi hanya dari repo

## Bagian Yang Sudah Sesuai

### BAB IV

- `4.2.1 Retrieval-Augmented Generation`
  Sudah sesuai secara konsep. Sistem memang menjalankan alur retrieval lalu generation.

- `4.2.2 Use Case Diagram`
  Sudah sesuai secara umum. User memang dapat bertanya, melihat riwayat chat, dan memberi vote. Admin memang memiliki akses ke pengaturan, dokumen, dan laporan.

- `4.3.1 Data Acquisition dan Preparation`
  Sudah sesuai secara garis besar. Repo memang punya:
  - `scrapers/`
  - `preprocessing/buildfrom_json.py`
  - `preprocessing/ingest_documents.py`
  - output data di `preprocessing/data/`

- `4.3.2 Pengembangan RAG Core Engine`
  Sebagian besar sesuai. Konfigurasi ada di [rag/config.py](/home/ardiva/chatbot/wo-ragaas/cb/rag/config.py), inti RAG di [rag/core.py](/home/ardiva/chatbot/wo-ragaas/cb/rag/core.py), dan percakapan di [rag/conversation.py](/home/ardiva/chatbot/wo-ragaas/cb/rag/conversation.py).

- `4.3.4 Pengembangan Antarmuka`
  Sesuai bahwa sistem memiliki web interface dan Telegram bot:
  - [bot/web](/home/ardiva/chatbot/wo-ragaas/cb/bot/web)
  - [telegram_bot.py](/home/ardiva/chatbot/wo-ragaas/cb/bot/telegram_bot.py)

### BAB V

- `5.3.2 Arsitektur Backend`
  Sudah sesuai bahwa backend memakai Flask dan MySQL.

- `5.3.3 Keamanan Sistem`
  Sebagian besar sesuai dengan codebase:
  - rate limiting in-memory
  - validasi input kosong
  - sanitasi nama file upload
  - pencegahan path traversal

- `5.3.4 Skalabilitas Sistem`
  Secara umum sesuai bahwa sistem punya multi-provider LLM, query cache, configurable retrieval, dan background ingest.

## Bagian Yang Perlu Direvisi

### 1. BAB IV, 4.1, paragraf pertama

**Teks saat ini**
- Menyebut `Gemma3:4B di Ollama` sebagai model utama.

**Masalah**
- Pada codebase saat ini sistem tidak lagi terikat pada satu model utama.
- Provider aktif dikonfigurasi di [rag/config.py](/home/ardiva/chatbot/wo-ragaas/cb/rag/config.py) dan mendukung:
  - `openrouter`
  - `gemini`
  - `ollama`

**Saran revisi**
- Ubah kalimat agar tidak menyatakan satu model sebagai arsitektur final.
- Redaksi yang lebih aman:

> Sistem dikembangkan dengan arsitektur multi-provider, sehingga model generatif dapat dijalankan melalui OpenRouter, Gemini, atau Ollama sesuai konfigurasi environment. Pada tahap awal pengembangan, model lokal berbasis Ollama digunakan untuk eksperimen, namun implementasi akhir mendukung pemilihan provider dan model secara fleksibel.

---

### 2. BAB IV, 4.1, langkah instalasi poin iii-v

**Teks saat ini**
- `install dulu .venv`
- `jalankan .venv`
- `jalankan pipeline.py untuk Pembangunan data dan bot/web/app.py untuk stream`

**Masalah**
- Instruksi ini terlalu tidak presisi dan sebagian sudah usang.
- Startup web app yang konsisten sekarang adalah:
  - `python -m bot.web.app`
- Pada deployment bahkan sudah ada service file:
  - [fti-rag-web.service](/home/ardiva/chatbot/wo-ragaas/cb/fti-rag-web.service)
- Sistem juga butuh `.env` dan MySQL, yang belum dijelaskan di bagian ini.

**Saran revisi**
- Ganti menjadi langkah yang lebih akurat, misalnya:

> 1. Buat virtual environment Python.  
> 2. Aktivasi virtual environment.  
> 3. Install dependensi dari `requirements.txt`.  
> 4. Siapkan file `.env` dan koneksi database MySQL.  
> 5. Jalankan pipeline data bila korpus perlu dibangun ulang.  
> 6. Jalankan aplikasi web dengan `python -m bot.web.app` atau melalui service systemd.

---

### 3. BAB IV, 4.2.3, poin i

**Teks saat ini**
- Menyebut pesan masuk melalui path `bot/web/app.py` dengan fungsi `answer_query_with_history()`.

**Masalah**
- Pada codebase saat ini `bot/web/app.py` hanya bootstrap Flask, middleware, dan registrasi route.
- Endpoint chat web dibagi ke:
  - [routes_chat.py](/home/ardiva/chatbot/wo-ragaas/cb/bot/web/routes_chat.py)
  - [stream_service.py](/home/ardiva/chatbot/wo-ragaas/cb/bot/web/services/stream_service.py)
- Fungsi `answer_query_with_history()` ada di:
  - [rag/core.py](/home/ardiva/chatbot/wo-ragaas/cb/rag/core.py)

**Saran revisi**
- Ubah penjelasan menjadi:

> Pesan pengguna diterima melalui endpoint web pada modul `routes_chat.py` dan `services/stream_service.py`. Setelah validasi request, query diteruskan ke engine RAG di `rag/core.py`, salah satunya melalui fungsi `answer_query_with_history()`.

---

### 4. BAB IV, 4.2.3, poin iii

**Teks saat ini**
- Menyebut jika dokumen tidak ditemukan maka sistem mengembalikan respons “Informasi tidak ditemukan”.

**Masalah**
- Redaksi ini tidak sama dengan implementasi aktual.
- Saat tidak ada dokumen, respons yang dipakai saat ini antara lain:
  - `Maaf, saya tidak menemukan informasi yang relevan.`
  - `Maaf, tidak ditemukan informasi relevan dalam database kami.`

**Saran revisi**
- Ganti dengan deskripsi perilaku, bukan kutipan kalimat spesifik yang bisa berubah:

> Jika dokumen relevan tidak ditemukan, sistem mengembalikan jawaban fallback yang menyatakan informasi belum ditemukan pada basis pengetahuan.

---

### 5. BAB IV, 4.2.6, poin iv-vi

**Teks saat ini**
- Menjelaskan retrieval query embedding selalu melalui OpenRouter.
- Menyebut model `google/gemma-3-4b-it` secara fixed.

**Masalah**
- Ini tidak selalu benar untuk codebase saat ini.
- Provider embedding dan LLM sekarang configurable di [rag/config.py](/home/ardiva/chatbot/wo-ragaas/cb/rag/config.py).
- Embedding query bisa lewat OpenRouter atau local embedder.
- LLM bisa lewat OpenRouter, Gemini, atau Ollama.

**Saran revisi**
- Ubah menjadi:

> Pada tahap retrieval, embedding query dibentuk sesuai provider embedding yang aktif pada konfigurasi. Pada tahap generation, backend memanggil provider LLM yang aktif, yaitu OpenRouter, Gemini, atau Ollama.

---

### 6. BAB IV, 4.3, paragraf awal

**Teks saat ini**
- Menyebut validasi awal dilakukan melalui `tools/chat_cli.py`.

**Masalah**
- File tersebut sudah tidak ada lagi di folder `tools/`.
- Flow aktif sekarang tidak memakai `chat_cli.py`.

**Saran revisi**
- Hapus penyebutan `tools/chat_cli.py`.
- Ganti dengan:

> Validasi awal dilakukan melalui pengujian lokal pada modul RAG dan endpoint web, sebelum antarmuka pengguna dilengkapi secara penuh.

---

### 7. BAB IV, 4.3.3, paragraf pertama

**Teks saat ini**
- Menyebut sistem menggunakan `intfloat/multilingual-e5-large` sebagai model embedding.
- Menyebut seluruh embedding dokumen di-cache di memori, dan saat restart embedding selalu dihitung ulang karena indeks belum disimpan ke disk.

**Masalah**
- Model embedding saat ini configurable, bukan selalu satu model tetap.
- Default config masih bisa menunjuk `intfloat/multilingual-e5-large`, tetapi environment dapat mengubahnya.
- Yang lebih penting: embedding cache memang disimpan ke disk pada file:
  - [embeddings_cache.npz](/home/ardiva/chatbot/wo-ragaas/cb/preprocessing/data/embeddings_cache.npz)
- Build index bisa memanfaatkan cache disk tanpa memanggil API ulang, sesuai [rag/core.py](/home/ardiva/chatbot/wo-ragaas/cb/rag/core.py) dan [rag/embeddings.py](/home/ardiva/chatbot/wo-ragaas/cb/rag/embeddings.py).

**Saran revisi**
- Ubah menjadi:

> Sistem menggunakan model embedding yang dapat dikonfigurasi melalui environment. Untuk efisiensi, embedding dokumen disimpan pada cache disk (`embeddings_cache.npz`). Saat server dijalankan ulang, embedding dapat dimuat kembali dari cache tersebut untuk membangun ulang indeks FAISS tanpa selalu melakukan pemanggilan API embedding dari awal.

---

### 8. BAB IV, 4.3.5, paragraf pertama

**Teks saat ini**
- Menyebut evaluasi dan optimasi berfokus pada `tools/` yang mencakup modul pengujian performa.

**Masalah**
- Setelah pembersihan tools, file lama seperti `test_performance.py` sudah tidak dipakai lagi.
- Flow evaluasi yang aktif sekarang berpusat pada:
  - [eval_logging.py](/home/ardiva/chatbot/wo-ragaas/cb/tools/eval_logging.py)
  - [eval_with_ragas.py](/home/ardiva/chatbot/wo-ragaas/cb/tools/eval_with_ragas.py)
  - [run_eval_all.py](/home/ardiva/chatbot/wo-ragaas/cb/tools/run_eval_all.py)
  - [usage_stats.py](/home/ardiva/chatbot/wo-ragaas/cb/tools/usage_stats.py)
  - [visualize_metrics.py](/home/ardiva/chatbot/wo-ragaas/cb/tools/visualize_metrics.py)

**Saran revisi**
- Fokuskan bagian ini ke flow evaluasi yang benar-benar aktif, bukan tools lama.

---

### 9. BAB V, 5.1, paragraf awal dan 5.1.1

**Teks saat ini**
- Menyebut `File app.py berfungsi sebagai controller utama yang menangani seluruh routing HTTP dan logika orkestrasi`.

**Masalah**
- Ini tidak lagi akurat setelah refactor.
- `app.py` sekarang hanya bootstrap dan registrasi route.
- Routing dipisah ke:
  - `routes_public.py`
  - `routes_chat.py`
  - `routes_admin.py`
  - `routes_documents.py`
  - `routes_maintenance.py`
  - `routes_eval.py`

**Saran revisi**
- Ganti dengan:

> File `bot/web/app.py` berfungsi sebagai bootstrap aplikasi Flask, middleware request lifecycle, dan registrasi route. Tanggung jawab endpoint dipisah ke modul `routes_*`, sedangkan helper pendukung ditempatkan pada `services/`.

---

### 10. BAB V, 5.1.3, langkah instalasi poin 3-5

**Teks saat ini**
- Menyebut data dimasukkan ke `scraper/config` dan `scraper/documents`.
- Menyebut web app dijalankan langsung dari `/bot/web/app.py`.

**Masalah**
- Path yang benar di repo saat ini adalah:
  - `scrapers/config.py`
  - `preprocessing/documents/`
- Startup web yang konsisten sekarang:
  - `python -m bot.web.app`

**Saran revisi**
- Ubah kalimat menjadi:

> Data scraping dikonfigurasi melalui modul pada folder `scrapers/`, sedangkan dokumen lokal ditempatkan di `preprocessing/documents/`. Aplikasi web dijalankan dari root project dengan `python -m bot.web.app`.

---

### 11. BAB V, 5.1.4, poin i

**Teks saat ini**
- `Memasukkan api openrouter ke dalam .venv`

**Masalah**
- API key tidak diletakkan di `.venv`.
- Codebase membaca environment dari file `.env`.

**Saran revisi**
- Ganti menjadi:

> Menambahkan `OPENROUTER_API_KEY` dan konfigurasi lain yang diperlukan ke file `.env` pada root project.

---

### 12. BAB V, 5.2 Arsitektur Deployment Sistem

**Teks saat ini**
- Menjelaskan deployment VPS NAT, Cloudflare Tunnel, dan TLS termination seolah seluruhnya dapat diverifikasi dari project.

**Masalah**
- Dari repo ini yang bisa diverifikasi langsung hanya service web:
  - [fti-rag-web.service](/home/ardiva/chatbot/wo-ragaas/cb/fti-rag-web.service)
- Konfigurasi `cloudflared`, tunnel, dan DNS Cloudflare tidak ada di repo.
- Jadi bagian ini berpotensi benar untuk deployment aktual, tetapi tidak dapat dibuktikan hanya dari codebase.

**Saran revisi**
- Revisi framing-nya menjadi:

> Pada deployment saat ini, aplikasi web dijalankan sebagai service systemd dan dapat dipublikasikan melalui infrastruktur reverse proxy atau tunnel pada server produksi. Detail tunnel, DNS, dan terminasi TLS dikelola di lingkungan deployment dan tidak disimpan di dalam repository aplikasi.

---

### 13. BAB V, 5.3.1 Arsitektur Frontend

**Teks saat ini**
- Judulnya `Arsitektur Frontend`, tetapi tabel isinya campuran frontend, backend, database, provider model, dan deployment.

**Masalah**
- Secara struktur penulisan bab, ini membingungkan.

**Saran revisi**
- Ganti judul subseksi menjadi:

> 5.3.1 Teknologi yang Digunakan

Atau pisahkan menjadi:

- teknologi frontend
- teknologi backend
- teknologi storage dan deployment

---

### 14. BAB V, 5.3.2 Arsitektur Backend, tabel endpoint

**Teks saat ini**
- Tabel endpoint belum menggambarkan struktur route aktual setelah refactor.
- Endpoint evaluasi Ragas dan beberapa endpoint admin baru belum tercantum.

**Masalah**
- Repo saat ini memiliki route tambahan seperti:
  - `/api/eval/status`
  - `/api/eval/summary`
  - `/api/eval/run-ragas`
  - `/api/eval/run-all`
  - `/api/eval/visualize`
  - `/api/eval/artifacts/<artifact_name>`
  - `/api/testing/reset_all`

**Saran revisi**
- Perbarui tabel endpoint.
- Tambahkan catatan bahwa backend telah dipisah secara modular ke beberapa file `routes_*`.

---

### 15. BAB V, 5.3.2 bagian pipeline RAG

**Teks saat ini**
- Menyebut query expansion dengan sinonim.

**Status**
- Ini sesuai.

**Catatan revisi**
- Bagian ini boleh dipertahankan, tetapi akan lebih kuat bila menambahkan contoh yang benar-benar ada di kode, misalnya:
  - `prodi -> program studi`
  - `kaprodi -> ketua program studi`
  - `ti -> teknik informatika`

Referensi implementasi:
- [retrieval.py](/home/ardiva/chatbot/wo-ragaas/cb/rag/retrieval.py)

---

### 16. BAB V, 5.3.5 keterbatasan sistem, poin viii

**Teks saat ini**
- Menyebut evaluasi RAGAS masih memerlukan intervensi manual untuk menetapkan ground truth dan melabeli data evaluasi.

**Masalah**
- Pada codebase saat ini itu tidak sepenuhnya benar.
- Sistem sekarang bisa:
  - membentuk `eval_labeled.json` dari `eval_logs.json`
  - melakukan bootstrap `ground_truth` otomatis dari `retrieved_docs`
- Referensi:
  - [eval_logging.py](/home/ardiva/chatbot/wo-ragaas/cb/tools/eval_logging.py)
  - [eval_with_ragas.py](/home/ardiva/chatbot/wo-ragaas/cb/tools/eval_with_ragas.py)

**Saran revisi**
- Ganti dengan:

> Evaluasi berbasis RAGAS telah didukung oleh pipeline otomatis yang membentuk `eval_labeled.json` dari `eval_logs.json` serta melakukan bootstrap `ground_truth` dari dokumen hasil retrieval. Namun, ground truth otomatis ini tetap bersifat heuristik, sehingga validasi manual masih disarankan untuk evaluasi akademik yang lebih ketat.

---

### 17. BAB V, 5.4 Aksesibilitas via Antarmuka Web

**Teks saat ini**
- Menyebut dokumentasi sistem tersedia untuk pengguna umum.

**Masalah**
- Kondisi aplikasi saat ini:
  - `/faq` bersifat publik
  - `/docs` dibatasi hanya untuk admin
- Jadi dokumentasi perlu dibedakan antara dokumen pengguna umum dan dokumentasi teknis/admin.

**Saran revisi**
- Ubah menjadi:

> Sistem menyediakan halaman FAQ publik untuk pengguna umum, sedangkan dokumentasi teknis/admin dibatasi melalui halaman docs yang hanya dapat diakses oleh admin.

---

### 18. BAB V, 5.4, poin ii

**Teks saat ini**
- Menyebut admin dapat `menambah dokumen atau link untuk di scrape`.

**Masalah**
- Dari codebase saat ini, admin dapat:
  - upload/delete dokumen
  - rebuild cache
  - restart server
  - reset testing data
  - menjalankan evaluasi Ragas dari web
- Tetapi tidak ada panel web untuk menambah link scrape secara langsung.

**Saran revisi**
- Ganti kalimat menjadi:

> Admin dapat mengubah konfigurasi model dan retrieval, mengelola dokumen knowledge base, melihat laporan, menjalankan maintenance, dan memantau evaluasi sistem. Penambahan sumber scraping masih dikelola melalui pipeline/data source di luar panel web admin.

## Saran Akhir

Jika laporan akan direvisi, saya sarankan pendekatannya:

1. Pertahankan bagian konseptual yang masih benar.
2. Revisi semua bagian yang menyebut nama file, path, command, dan endpoint agar sinkron dengan repo saat ini.
3. Bedakan dengan jelas:
   - desain konseptual
   - implementasi aktual
   - deployment aktual
4. Hindari menulis klaim deployment yang tidak bisa dibuktikan dari repo, kecuali ada bukti konfigurasi server di lampiran.
5. Pada BAB V, tambahkan satu paragraf yang menjelaskan bahwa codebase telah direfactor menjadi route modular dan service layer tipis, karena ini memengaruhi deskripsi arsitektur implementasi.
