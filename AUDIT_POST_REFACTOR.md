# Post-Refactor Audit

Dokumen ini merangkum kondisi codebase setelah refactor `rag/` dan pemecahan route web.

## Yang Sudah Membaik

- Engine RAG tidak lagi menumpuk di satu file besar.
- Route web sudah dipisah per domain utama.
- Test dasar untuk RAG dan web API sudah ada.
- Startup checks dan request observability dasar sudah tersedia.
- Retrieval punya cache ringan dan precomputed lexical helper.

## Temuan yang Sudah Diperbaiki

### 1. Startup summary sempat membaca corpus dari lokasi lama

- Masalah: admin/stats summary membaca `rag.CORPUS`, padahal corpus sekarang hidup di `rag.runtime`.
- Dampak: jumlah dokumen bisa tampil `0` walau index sebenarnya sudah ter-load.
- Status: diperbaiki dengan membaca snapshot dari `rag.runtime`.

### 2. Rebuild cache sempat tidak menghapus file cache embedding

- Masalah: route maintenance mencoba akses `rag.emb`, padahal modul embedding sekarang berada di `rag.embeddings`.
- Dampak: rebuild index tetap jalan, tetapi file cache embedding tidak selalu ikut dibersihkan.
- Status: diperbaiki dengan memakai `rag.embeddings.EMBEDDINGS_CACHE_FILE`.

## Risiko Residual

### 1. `chat_stream` masih berada di `app.py`

- Ini bukan bug, tetapi masih menyisakan file bootstrap yang lebih besar dari ideal.
- Rekomendasi: pindahkan ke `routes_chat.py` saat refactor web lanjutan.

### 2. Beberapa utilitas lama mungkin masih ada di root project

- Project sudah dibersihkan dari folder referensi dan cache Python, tetapi file utilitas lama seperti `model.py` dan `pipeline.py` belum dihapus karena belum dipastikan tidak dipakai.
- Rekomendasi: lakukan audit dependensi kecil sebelum menghapus file root lain.

## Checklist Validasi

- `python -m unittest tests.test_rag_smoke tests.test_web_api -v`
- `python -m py_compile bot\\web\\app.py bot\\web\\routes_maintenance.py bot\\web\\services\\admin_service.py`

## Kesimpulan

Refactor utama sudah stabil dan struktur project sekarang jauh lebih mudah dirawat. Risiko terbesar yang tersisa bukan lagi di engine RAG, melainkan di cleanup web layer lanjutan dan audit file lama yang belum diverifikasi sepenuhnya.
