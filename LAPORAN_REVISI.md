# BAB IV HASIL DAN PEMBAHASAN

## 4.1 Persiapan Environment dan Instalasi

Pengembangan chatbot dilakukan dengan mempertimbangkan fleksibilitas pada pemilihan penyedia model bahasa dan model embedding. Pada tahap eksplorasi awal, model lokal melalui Ollama digunakan untuk mempermudah proses eksperimen dan validasi fungsional di lingkungan pengembangan. Namun demikian, implementasi sistem yang digunakan pada tahap akhir penelitian tidak dibatasi pada satu model atau satu penyedia layanan tertentu. Sistem dirancang agar dapat beroperasi dengan beberapa provider, yaitu OpenRouter, Gemini, dan Ollama, sesuai dengan konfigurasi yang ditetapkan pada environment. Dengan pendekatan ini, sistem memiliki fleksibilitas yang lebih baik dalam menyesuaikan kualitas jawaban, biaya komputasi, serta ketersediaan layanan model.

Agar sistem dapat dijalankan dengan baik, beberapa komponen utama perlu dipersiapkan, yaitu environment Python, dependensi aplikasi, file konfigurasi `.env`, basis data MySQL, serta korpus data yang menjadi sumber pengetahuan chatbot. Proses instalasi dilakukan dari root project, dimulai dengan pembuatan dan aktivasi virtual environment, kemudian dilanjutkan dengan instalasi seluruh dependensi melalui `requirements.txt`. Setelah itu, konfigurasi provider LLM, embedding, database, dan kredensial admin dimasukkan ke dalam file `.env`. Apabila korpus belum tersedia atau memerlukan pembaruan, maka pipeline data dijalankan terlebih dahulu untuk membentuk chunk yang siap digunakan oleh mesin RAG. Selanjutnya, aplikasi web dijalankan melalui perintah `python -m bot.web.app` atau melalui service `systemd` pada lingkungan server.

Secara ringkas, tahapan persiapan sistem dapat dijabarkan sebagai berikut:

1. membuat virtual environment Python;
2. mengaktifkan virtual environment;
3. menginstal dependensi dari `requirements.txt`;
4. menyiapkan file `.env`;
5. menyiapkan basis data MySQL;
6. menjalankan pipeline data apabila korpus perlu dibangun atau diperbarui;
7. menjalankan aplikasi web chatbot.

Susunan tahapan tersebut memungkinkan sistem dijalankan baik pada lingkungan pengembangan lokal maupun pada lingkungan deployment server secara lebih terstruktur dan konsisten.

## 4.2 Perancangan Fungsional dan Mapping

### 4.2.1 Retrieval-Augmented Generation

Sistem chatbot dibangun menggunakan pendekatan Retrieval-Augmented Generation (RAG). Pada pendekatan ini, jawaban yang dihasilkan model bahasa tidak hanya bergantung pada pengetahuan internal model, melainkan diperkuat oleh konteks yang diperoleh dari basis pengetahuan eksternal. Pemanfaatan pendekatan ini bertujuan untuk meningkatkan relevansi, keterlacakan, dan konsistensi jawaban terhadap sumber data yang tersedia.

Secara umum, alur kerja RAG dalam sistem ini terdiri atas tiga tahapan utama. Tahap pertama adalah penerimaan dan analisis query pengguna untuk menentukan strategi retrieval yang sesuai. Tahap kedua adalah proses retrieval terhadap korpus dengan pendekatan hybrid, yaitu penggabungan semantic search berbasis embedding dengan lexical search berbasis kecocokan kata kunci. Tahap ketiga adalah generation, yaitu penyusunan prompt dari query pengguna dan konteks dokumen terpilih, kemudian pengiriman prompt tersebut ke model bahasa untuk menghasilkan jawaban akhir.

Pada tahap indexing, dokumen dari berbagai sumber diproses menjadi unit-unit kecil (chunks), lalu diubah menjadi representasi vektor embedding dan dimasukkan ke dalam indeks FAISS. Ketika query pengguna diterima, sistem menghitung embedding query, menjalankan semantic search terhadap indeks tersebut, lalu menggabungkannya dengan lexical score yang dihitung dari metadata dan isi dokumen. Hasil penggabungan skor kemudian diurutkan untuk menentukan Top-K dokumen yang akan digunakan sebagai konteks.

Melalui mekanisme tersebut, proses generation tidak dibiarkan sepenuhnya bergantung pada model bahasa, tetapi dikendalikan oleh dokumen yang relevan dari basis pengetahuan. Dengan demikian, jawaban yang dihasilkan menjadi lebih kontekstual dan lebih mudah ditelusuri keterkaitannya dengan sumber data.

### 4.2.2 Use Case Diagram

Secara fungsional, sistem melibatkan dua aktor utama, yaitu pengguna umum dan administrator. Pengguna umum berinteraksi dengan chatbot melalui antarmuka web untuk memperoleh informasi, sedangkan administrator memiliki hak akses tambahan untuk melakukan pengelolaan sistem.

Pada sisi pengguna, use case utama yang tersedia meliputi:

1. mengajukan pertanyaan kepada chatbot;
2. melihat riwayat percakapan per sesi;
3. membuat sesi percakapan baru;
4. menghapus sesi percakapan yang dimiliki;
5. memberikan upvote atau downvote terhadap jawaban chatbot.

Pada sisi administrator, use case utama yang tersedia meliputi:

1. login ke panel admin;
2. mengubah konfigurasi provider, model, dan parameter retrieval;
3. mengunggah, menghapus, dan memproses ulang dokumen knowledge base;
4. mengakses halaman laporan dan evaluasi;
5. menjalankan maintenance seperti rebuild cache, restart server, dan reset data pengujian;
6. menjalankan evaluasi Ragas dan visualisasi metrik melalui antarmuka web.

Dengan pembagian tersebut, sistem mampu melayani kebutuhan pengguna umum sebagai pencari informasi sekaligus menyediakan kontrol manajerial bagi administrator.

### 4.2.3 Activity Diagram

Diagram aktivitas sistem menggambarkan alur pemrosesan pertanyaan dari pengguna hingga jawaban dikembalikan ke antarmuka web. Secara umum, alur prosesnya meliputi penerimaan pertanyaan, validasi request, retrieval dokumen, generation jawaban, pengiriman respons, serta penyimpanan data percakapan dan log evaluasi.

Tahapan proses tersebut dapat dijelaskan sebagai berikut:

1. **Pengguna mengirim pertanyaan**  
   Pertanyaan diterima melalui endpoint web, khususnya `/api/chat/stream` untuk mode streaming dan `/api/chat` untuk mode non-streaming. Pada implementasi saat ini, endpoint tersebut tidak lagi dipusatkan pada satu file monolitik, melainkan ditangani secara modular melalui `routes_chat.py` dan `services/stream_service.py`.

2. **Validasi request**  
   Backend memeriksa apakah input kosong, memvalidasi kepemilikan `chat_id`, serta menerapkan rate limiting berbasis `browser_id`.

3. **Proses retrieval**  
   Sistem menganalisis query, menyiapkan query expansion apabila diperlukan, menghitung embedding query, menjalankan semantic search terhadap indeks FAISS, menghitung skor leksikal, dan menggabungkan kedua skor tersebut dalam mekanisme hybrid retrieval.

4. **Validasi hasil retrieval**  
   Apabila tidak ditemukan dokumen yang cukup relevan, sistem akan mengembalikan jawaban fallback yang menyatakan bahwa informasi belum tersedia pada basis pengetahuan.

5. **Proses generation**  
   Dokumen hasil retrieval disusun menjadi context, kemudian context tersebut dimasukkan ke prompt template RAG dan dikirim ke provider LLM aktif sesuai konfigurasi.

6. **Streaming dan penyimpanan**  
   Pada mode streaming, jawaban dikirim ke frontend secara bertahap menggunakan Server-Sent Events (SSE). Setelah proses selesai, pertanyaan pengguna dan jawaban asisten disimpan ke MySQL, sedangkan log evaluasi dicatat ke `logs/eval_logs.json`.

### 4.2.4 Diagram Sequence

Diagram sequence menggambarkan urutan komunikasi antar komponen sistem ketika pengguna mengirimkan pertanyaan. Fokus utama dari diagram ini adalah hubungan antar lapisan frontend, backend, engine RAG, basis data, dan provider model.

Secara berurutan, komunikasi yang terjadi adalah sebagai berikut:

1. pengguna mengirim pertanyaan melalui antarmuka web;
2. frontend mengirim request ke backend Flask;
3. backend memvalidasi request dan meneruskan query ke engine RAG;
4. engine RAG melakukan retrieval terhadap korpus dan indeks FAISS;
5. dokumen terpilih disusun menjadi konteks dan dikirim ke provider LLM;
6. provider LLM menghasilkan jawaban dan mengembalikannya ke backend;
7. backend menyimpan data percakapan ke basis data MySQL;
8. backend mengirim jawaban ke frontend secara penuh atau streaming.

Urutan tersebut menunjukkan bahwa setiap komponen memiliki tanggung jawab yang jelas dan saling terhubung dalam satu siklus pemrosesan pertanyaan.

### 4.2.5 Diagram Komponen Sistem

Secara arsitektural, sistem chatbot terdiri atas beberapa lapisan utama, yaitu frontend, backend web, engine RAG, data pipeline, vector store, basis data, dan layanan eksternal.

1. **Frontend**  
   Frontend berupa antarmuka web berbasis HTML, CSS, dan JavaScript vanilla yang menyediakan halaman chat, settings, documents, reports, docs, dan faq.

2. **Backend Web**  
   Backend dibangun menggunakan Flask. Pada implementasi saat ini, backend telah dipisah menjadi beberapa modul route, yaitu:
   - `routes_public.py`
   - `routes_chat.py`
   - `routes_admin.py`
   - `routes_documents.py`
   - `routes_maintenance.py`
   - `routes_eval.py`

   Adapun `app.py` berfungsi sebagai bootstrap aplikasi, middleware request lifecycle, serta registrasi route.

3. **Engine RAG**  
   Engine RAG berada pada folder `rag/`, yang mencakup:
   - `core.py` untuk orchestration utama;
   - `retrieval.py` untuk hybrid retrieval;
   - `context.py` untuk penyusunan context;
   - `llm.py` untuk pemanggilan provider model;
   - `embeddings.py` untuk pengelolaan embedding dan cache embedding;
   - `conversation.py` untuk persistence percakapan;
   - `runtime.py` untuk menyimpan state corpus dan index di memori.

4. **Data Pipeline**  
   Pipeline data berada pada folder `scrapers/` dan `preprocessing/`, yang bertugas melakukan scraping, ingest dokumen, preprocessing, serta chunking.

5. **Vector Store**  
   Penyimpanan embedding dokumen dan semantic retrieval menggunakan FAISS.

6. **Basis Data**  
   Persistence sesi percakapan, isi pesan, dan vote dilakukan melalui MySQL.

7. **Layanan Eksternal**  
   Sistem mendukung integrasi ke OpenRouter, Gemini, maupun Ollama sesuai konfigurasi aktif.

### 4.2.6 Diagram Alur Komunikasi

Alur komunikasi sistem dapat dibagi ke dalam beberapa fase utama dari sudut pandang aliran data.

#### Fase 1: Penerimaan dan Validasi Request

1. frontend mengirim request ke endpoint backend;
2. backend memeriksa apakah input kosong;
3. sistem memeriksa rate limit berdasarkan `browser_id`;
4. sistem memvalidasi sesi percakapan dan kepemilikan `chat_id`.

#### Fase 2: Retrieval

1. query pengguna dibersihkan dan dianalisis;
2. query dapat diperluas dengan sinonim tertentu, misalnya:
   - `prodi` menjadi `program studi`;
   - `kaprodi` menjadi `ketua program studi`;
   - `ti` menjadi `teknik informatika`;
3. embedding query dihitung sesuai provider embedding aktif;
4. semantic search dijalankan terhadap indeks FAISS;
5. lexical scoring dihitung dari metadata dan teks dokumen;
6. semantic score dan lexical score digabungkan dalam hybrid retrieval;
7. dokumen terbaik dipilih sebagai Top-K.

#### Fase 3: Generation

1. context disusun dari dokumen hasil retrieval;
2. prompt RAG dibentuk berdasarkan template yang sesuai;
3. apabila tersedia, riwayat percakapan ditambahkan sebagai konteks tambahan;
4. request generation dikirim ke provider LLM aktif;
5. jawaban dihasilkan secara penuh atau streaming.

#### Fase 4: Post-Processing dan Penyimpanan

1. jawaban diteruskan ke frontend;
2. pertanyaan pengguna dan jawaban asisten disimpan ke basis data;
3. log evaluasi dicatat ke `logs/eval_logs.json`;
4. metadata seperti waktu proses, jumlah dokumen retrieval, dan ID pesan dikirim ke frontend.

## 4.3 Pengembangan Sistem

Pengembangan sistem dilakukan secara bertahap, dimulai dari pembangunan data pipeline, engine RAG, persistence percakapan, antarmuka pengguna, hingga modul evaluasi. Pendekatan bertahap ini dipilih agar kualitas retrieval dan generation dapat divalidasi lebih awal sebelum seluruh antarmuka pengguna dilengkapi.

### 4.3.1 Data Acquisition dan Preparation

Tahap pertama difokuskan pada pengumpulan dan persiapan data sumber pengetahuan yang akan digunakan sebagai basis jawaban chatbot. Aktivitas utama pada tahap ini meliputi:

1. **Web scraping**  
   Modul pada folder `scrapers/` digunakan untuk mengambil data dari website FTI UKSW. Hasil scraping disimpan dalam format JSON.

2. **Instagram scraping**  
   Sistem juga menyediakan scraper Instagram untuk mengambil postingan yang relevan dengan UKSW atau FTI.

3. **Document ingestion**  
   Dokumen lokal dalam format PDF, DOCX, PPTX, dan XLSX diproses melalui `preprocessing/ingest_documents.py`.

4. **Preprocessing dan chunking**  
   Teks hasil scraping dan ingestion dibersihkan, dinormalisasi, lalu dipotong menjadi chunk agar sesuai untuk proses embedding dan retrieval.

Output utama dari tahap ini adalah file chunk JSON pada folder `preprocessing/data/`, yang menjadi corpus aktif bagi runtime chatbot.

### 4.3.2 Pengembangan RAG Core Engine

Tahap kedua berfokus pada pembangunan engine RAG sebagai inti sistem. Komponen utamanya meliputi:

1. **Modul konfigurasi** pada `rag/config.py`  
   Modul ini menyimpan parameter provider model, retrieval, prompt, cache, dan konfigurasi sistem lainnya.

2. **Modul inti RAG** pada `rag/core.py`  
   Modul ini menangani:
   - pemuatan corpus dari berbagai sumber;
   - pembangunan embedding;
   - pembangunan indeks FAISS;
   - hybrid retrieval;
   - pembangunan context;
   - pemanggilan provider LLM;
   - query cache.

3. **Modul retrieval** pada `rag/retrieval.py`  
   Modul ini menangani query expansion, lexical scoring, semantic search, dan penggabungan skor retrieval.

4. **Modul percakapan** pada `rag/conversation.py`  
   Modul ini bertanggung jawab atas pembuatan sesi, penyimpanan pesan, pengambilan history, dan pengecekan ownership sesi percakapan.

Dalam implementasi ini, retrieval tidak dilakukan melalui pelatihan ulang model bahasa, melainkan melalui pengelolaan korpus, embedding, indeks, dan penyusunan context secara sistematis.

### 4.3.3 Pengembangan Embedding Cache

Untuk menjaga efisiensi, sistem menerapkan dua lapisan cache utama.

1. **Cache embedding dokumen**  
   Embedding dokumen disimpan ke file cache `embeddings_cache.npz` pada folder `preprocessing/data/`. Dengan demikian, ketika server dijalankan ulang, sistem dapat memanfaatkan kembali embedding yang telah tersimpan untuk membangun ulang indeks FAISS tanpa selalu memanggil layanan embedding dari awal.

2. **Query cache**  
   Sistem menggunakan `QueryCache` berbasis LRU dengan TTL untuk menyimpan hasil query yang sering diajukan. Jika query yang sama muncul kembali dan cache masih valid, sistem dapat mengembalikan hasil secara langsung tanpa harus mengulang keseluruhan proses retrieval dan generation.

Kombinasi kedua mekanisme ini menjadikan sistem lebih efisien baik dari sisi waktu respons maupun penggunaan sumber daya.

### 4.3.4 Pengembangan Antarmuka

Tahap selanjutnya adalah pembangunan antarmuka pengguna. Implementasi saat ini mencakup dua platform utama:

1. **Web interface**  
   Web interface dibangun menggunakan Flask pada sisi backend serta HTML, CSS, dan JavaScript vanilla pada sisi frontend. Antarmuka web mendukung:
   - chat interaktif;
   - streaming jawaban;
   - session chat;
   - halaman settings;
   - halaman documents;
   - halaman reports;
   - halaman FAQ publik;
   - halaman docs untuk administrator.

2. **Telegram bot**  
   Sistem juga menyediakan integrasi chatbot melalui Telegram sebagai alternatif media interaksi.

### 4.3.5 Pengembangan Evaluasi dan Optimasi

Tahap evaluasi dan optimasi bertujuan untuk mengukur kualitas retrieval, kualitas generation, serta performa sistem. Pada implementasi saat ini, folder `tools/` memuat utilitas evaluasi yang aktif, yaitu:

- `eval_logging.py`;
- `eval_with_ragas.py`;
- `run_eval_all.py`;
- `usage_stats.py`;
- `visualize_metrics.py`.

Aspek evaluasi yang dilakukan meliputi:

1. **Evaluasi retrieval**
   - ketepatan dokumen Top-K;
   - relevansi hasil retrieval;
   - pengaruh bobot semantic dan lexical retrieval.

2. **Evaluasi generation**
   - kesesuaian jawaban dengan konteks;
   - konsistensi jawaban;
   - pengukuran berbasis Ragas.

3. **Evaluasi performa**
   - retrieval time;
   - LLM latency;
   - total response time;
   - usage statistics.

Pada implementasi terbaru, `eval_with_ragas.py` dapat memproses `logs/eval_logs.json` sebagai sumber utama evaluasi. Script tersebut juga membentuk `eval_labeled.json` sebagai output antara dan melakukan bootstrap `ground_truth` dari `retrieved_docs` apabila diperlukan. Selanjutnya, `run_eval_all.py` digunakan untuk menjalankan evaluasi Ragas sekaligus mengekspor `usage_stats.json`.

Strategi optimasi yang diterapkan pada sistem meliputi:

1. penyesuaian bobot hybrid retrieval;
2. query caching;
3. pembatasan panjang context;
4. pengaturan parameter model;
5. monitoring waktu retrieval, generation, dan total respons.

# BAB V IMPLEMENTASI SISTEM

## 5.1 Struktur Model File dan Instalasi Alur Kerja

Struktur codebase chatbot disusun dalam beberapa lapisan agar tanggung jawab setiap komponen menjadi jelas dan mudah dipelihara. Secara umum, project ini terdiri atas:

- `scrapers/` untuk scraping data;
- `preprocessing/` untuk ingest, cleaning, dan chunking;
- `rag/` untuk engine retrieval dan generation;
- `bot/web/` untuk aplikasi web;
- `tools/` untuk evaluasi dan analitik.

### 5.1.1 Struktur Model File

#### i. Scraper

Lapisan scraper bertugas mengambil data mentah dari sumber eksternal yang relevan, terutama website FTI UKSW dan sumber lain yang didukung sistem. Data mentah hasil scraping disimpan dalam format JSON untuk diproses lebih lanjut pada tahap preprocessing.

Fungsi utamanya meliputi:

1. mengambil data dari website;
2. mengambil data dari Instagram apabila dibutuhkan;
3. menyimpan hasil scraping dalam bentuk JSON terstruktur.

#### ii. Preprocessing

Lapisan preprocessing bertanggung jawab atas pembersihan dan transformasi data mentah menjadi corpus siap pakai. Aktivitas utamanya mencakup:

1. ingest dokumen lokal;
2. penggabungan data hasil scraping dan dokumen;
3. cleaning serta normalisasi teks;
4. chunking dokumen menjadi unit-unit kecil;
5. penyimpanan file chunk JSON.

#### iii. Build Index dan RAG

Lapisan RAG bertanggung jawab untuk:

1. memuat data chunk;
2. membangun embedding;
3. membangun indeks FAISS;
4. menjalankan hybrid retrieval;
5. menyusun context untuk prompt;
6. memanggil provider LLM aktif.

#### iv. Layer Web dan Bot

Pada implementasi saat ini, aplikasi web tidak lagi dipusatkan pada satu file controller monolitik. File `bot/web/app.py` berfungsi sebagai bootstrap Flask, middleware request lifecycle, dan registrasi route. Tanggung jawab endpoint dipisahkan ke modul `routes_*`, sedangkan helper pendukung ditempatkan dalam folder `services/`.

Pembagian lapisannya adalah sebagai berikut:

1. **Layer UI**  
   Berupa HTML, CSS, dan JavaScript vanilla untuk antarmuka pengguna.

2. **Layer API**  
   Flask menangani route, session, ownership check, autentikasi admin, dan orkestrasi request.

3. **Layer Data**  
   MySQL menyimpan sesi percakapan, isi pesan, dan vote.

### 5.1.2 Instalasi dan Alur Kerja

Langkah implementasi dan instalasi sistem adalah sebagai berikut:

1. membuat virtual environment Python;
2. mengaktifkan virtual environment;
3. menginstal dependensi dari `requirements.txt`;
4. menyiapkan file `.env` untuk provider model, embedding, basis data, dan admin web;
5. menempatkan dokumen lokal pada `preprocessing/documents/` apabila diperlukan;
6. menjalankan pipeline data apabila corpus perlu dibangun atau diperbarui;
7. menjalankan aplikasi web dengan `python -m bot.web.app`;
8. pada deployment server, aplikasi dapat dijalankan melalui service `systemd`.

Secara operasional, alur kerja chatbot adalah:

1. pengguna mengirim pertanyaan;
2. backend memvalidasi request;
3. sistem menjalankan hybrid retrieval;
4. context dibangun dari hasil retrieval;
5. prompt dikirim ke provider LLM;
6. jawaban dikembalikan ke pengguna;
7. data percakapan dan log evaluasi disimpan.

### 5.1.3 Integrasi OpenRouter dan Alur Request-Response

Integrasi OpenRouter digunakan baik untuk generation maupun embedding, tergantung pada konfigurasi provider yang aktif. API key tidak disimpan di dalam virtual environment, melainkan dibaca melalui file `.env`. Pada tahap generation, backend menyusun request dan meneruskannya ke OpenRouter Chat Completions API. Pada tahap embedding, apabila `EMBED_PROVIDER=openrouter`, backend juga memanfaatkan OpenRouter Embeddings API.

Dalam mode streaming, endpoint `/api/chat/stream` memproses respons model secara iteratif dan meneruskan potongan jawaban ke frontend melalui SSE. Setelah proses generation selesai, data percakapan dan log evaluasi disimpan untuk kebutuhan histori dan analisis sistem.

## 5.2 Arsitektur Deployment Sistem

Pada deployment saat ini, aplikasi web dijalankan sebagai service `systemd` menggunakan file service `fti-rag-web.service`. Service tersebut menjalankan aplikasi melalui command `python -m bot.web.app` dari root project. Pendekatan ini dipilih agar aplikasi tetap berjalan stabil meskipun sesi terminal SSH terputus.

Adapun detail mengenai reverse proxy, tunnel, DNS, dan terminasi TLS berada pada lingkungan deployment dan tidak seluruhnya disimpan di repository aplikasi. Oleh karena itu, implementasi deployment yang dapat diverifikasi secara langsung dari codebase adalah bahwa aplikasi web dapat dijalankan sebagai service background dan membaca konfigurasi project dari root directory.

## 5.3 Arsitektur Sistem Secara Keseluruhan

### 5.3.1 Teknologi yang Digunakan

Teknologi yang digunakan dalam implementasi sistem meliputi:

- **Python** sebagai bahasa utama backend dan pipeline data;
- **Flask** sebagai framework aplikasi web;
- **FAISS** sebagai vector store untuk semantic retrieval;
- **OpenRouter** sebagai salah satu provider LLM dan embedding;
- **Gemini** sebagai salah satu provider LLM;
- **Ollama** sebagai opsi provider lokal;
- **MySQL** sebagai penyimpanan session percakapan dan vote;
- **JavaScript vanilla** untuk interaktivitas frontend;
- **Server-Sent Events** untuk streaming jawaban dari server ke browser.

Pemilihan teknologi tersebut didasarkan pada pertimbangan modularitas, kemudahan integrasi, efisiensi implementasi, serta kesesuaian dengan kebutuhan sistem RAG skala kecil hingga menengah.

### 5.3.2 Arsitektur Frontend dan Backend

Frontend dikembangkan menggunakan template HTML, CSS, dan JavaScript vanilla. Interaksi utama pengguna disediakan melalui:

- `templates/index.html` untuk halaman chat;
- `templates/settings.html` untuk pengaturan admin;
- `templates/documents.html` untuk manajemen dokumen;
- `templates/reports.html` untuk laporan UAT dan evaluasi Ragas;
- `templates/faq.html` untuk dokumentasi pengguna umum;
- `templates/docs.html` untuk dokumentasi teknis/admin.

Pada sisi backend, Flask menangani routing HTTP dan API. Struktur endpoint dipisahkan secara modular ke file `routes_*`, sehingga implementasi menjadi lebih terorganisasi dibanding pendekatan monolitik.

Contoh kelompok endpoint yang tersedia adalah sebagai berikut:

1. **Chat dan session**
   - `/api/chat/stream`
   - `/api/chat`
   - `/api/sessions`
   - `/api/sessions/new`
   - `/api/sessions/<chat_id>/messages`
   - `/api/messages/<message_id>/vote`

2. **Admin dan konfigurasi**
   - `/api/admin/login`
   - `/api/admin/logout`
   - `/api/config`
   - `/api/stats`

3. **Dokumen**
   - `/api/documents`
   - `/api/documents/upload`
   - `/api/documents/<filename>`
   - `/api/documents/status`

4. **Maintenance**
   - `/api/cache/rebuild`
   - `/api/server/restart`
   - `/api/testing/reset_all`

5. **Evaluasi**
   - `/api/eval/status`
   - `/api/eval/summary`
   - `/api/eval/run-ragas`
   - `/api/eval/run-all`
   - `/api/eval/visualize`
   - `/api/eval/artifacts/<artifact_name>`

MySQL digunakan untuk menyimpan data percakapan melalui dua tabel utama, yaitu `conversations` dan `conversation_messages`.

### 5.3.3 Pipeline RAG yang Diimplementasikan

Implementasi pipeline RAG pada sistem saat ini mencakup:

1. **Data loading**  
   Sistem memuat chunks dari beberapa sumber data, yaitu website FTI, Instagram, dokumen lokal, dan glossary.

2. **Embedding generation**  
   Embedding dapat dibentuk melalui OpenRouter atau model lokal sesuai konfigurasi provider embedding.

3. **FAISS indexing**  
   Embedding dokumen dimasukkan ke dalam indeks FAISS untuk semantic search.

4. **Hybrid retrieval**  
   Retrieval dilakukan dengan menggabungkan semantic score dan lexical score menggunakan bobot yang dapat diatur melalui konfigurasi.

5. **Query expansion**  
   Sistem memperluas query dengan sinonim tertentu untuk meningkatkan recall, misalnya `prodi`, `kaprodi`, dan `ti`.

6. **Context building**  
   Context dibentuk dari dokumen teratas dengan pembatasan jumlah karakter tertentu.

7. **LLM integration**  
   Jawaban dihasilkan melalui OpenRouter, Gemini, atau Ollama sesuai konfigurasi aktif.

8. **Caching**  
   Sistem menggunakan query cache untuk mengurangi latensi dan pemanggilan model berulang.

### 5.3.4 Keamanan Sistem

Beberapa mekanisme keamanan yang diterapkan pada sistem adalah sebagai berikut:

1. **Rate limiting**  
   Sistem membatasi jumlah request berdasarkan `browser_id` dengan pendekatan in-memory.

2. **Input validation**  
   Input kosong ditolak sebelum diproses lebih lanjut.

3. **File upload security**  
   Upload dokumen dibatasi pada ekstensi yang diizinkan dan nama file disanitasi.

4. **Path traversal prevention**  
   Operasi penghapusan dokumen menggunakan nama file yang telah dinormalisasi.

5. **Admin session check**  
   Halaman dan API admin dibatasi oleh session login admin.

6. **API key management**  
   API key dibaca dari file `.env`, bukan disimpan pada source code.

### 5.3.5 Skalabilitas Sistem

Sistem dirancang dengan mempertimbangkan aspek skalabilitas pada beberapa level, yaitu:

1. **Multi-provider LLM**  
   Sistem dapat berpindah antar provider tanpa perubahan besar pada arsitektur.

2. **Embedding cache**  
   Embedding dokumen disimpan pada cache disk untuk mengurangi waktu startup dan biaya komputasi.

3. **Query cache**  
   Hasil query yang sering muncul dapat dikembalikan dari cache.

4. **Background processing**  
   Ingest dokumen dijalankan pada background thread sehingga antarmuka admin tetap responsif selama proses berlangsung.

5. **Configurable retrieval**  
   Parameter retrieval dan model dapat diubah melalui panel web admin.

6. **Relational persistence**  
   Data percakapan dan vote disimpan di MySQL sehingga dapat dianalisis lebih lanjut untuk laporan UAT dan evaluasi.

Walaupun demikian, skalabilitas horizontal masih terbatas karena runtime corpus dan indeks FAISS saat ini berjalan sebagai state in-memory pada satu instansi proses.

### 5.3.6 Keterbatasan Sistem

Sistem chatbot yang dibangun masih memiliki beberapa keterbatasan sebagai berikut:

1. **Ketergantungan pada layanan eksternal**  
   Apabila provider aktif seperti OpenRouter atau Gemini mengalami gangguan, kualitas layanan dapat menurun atau permintaan gagal diproses.

2. **Keterbatasan knowledge base**  
   Chatbot hanya dapat menjawab berdasarkan data yang tersedia pada corpus aktif.

3. **Keterbatasan pemahaman bahasa dan konteks**  
   Pada pertanyaan yang ambigu atau terlalu kompleks, kualitas jawaban dapat menurun.

4. **Keterbatasan memori percakapan**  
   Sistem hanya menggunakan history percakapan yang terbatas.

5. **Rate limiting sederhana**  
   Rate limiting masih berbasis in-memory dan belum persisten antar restart.

6. **Skalabilitas horizontal terbatas**  
   FAISS dan runtime state belum dirancang untuk banyak instansi backend secara simultan.

7. **Evaluasi ground truth otomatis bersifat heuristik**  
   Meskipun pipeline evaluasi saat ini dapat membentuk `eval_labeled.json` dan melakukan bootstrap `ground_truth` dari `retrieved_docs`, hasil tersebut belum dapat dianggap setara dengan pelabelan manual. Oleh sebab itu, validasi manusia masih diperlukan untuk evaluasi akademik yang lebih ketat.

## 5.4 Aksesibilitas via Antarmuka Web

Chatbot FTI diakses terutama melalui antarmuka web. Platform ini menyediakan pengalaman pengguna yang lebih kaya dibanding antarmuka teks biasa karena mendukung streaming jawaban, session chat, sumber dokumen, dan fitur evaluasi.

### 5.4.1 Panel Pengguna

Bagi pengguna umum, antarmuka web menyediakan:

1. pengiriman pertanyaan melalui chat;
2. streaming jawaban secara real-time;
3. riwayat percakapan per sesi;
4. halaman FAQ publik sebagai dokumentasi penggunaan;
5. fitur upvote dan downvote untuk evaluasi jawaban.

Kelebihan antarmuka web antara lain:

1. input pertanyaan yang lebih fleksibel;
2. umpan balik visual saat jawaban sedang dihasilkan;
3. tampilan sumber dan metadata jawaban yang lebih rapi.

### 5.4.2 Panel Administrator

Administrator memiliki akses ke panel tambahan melalui halaman settings, documents, reports, dan docs. Melalui panel ini, administrator dapat:

1. mengubah provider dan model aktif;
2. menyesuaikan parameter retrieval;
3. mengelola dokumen knowledge base;
4. melihat laporan percakapan dan vote;
5. menjalankan evaluasi Ragas;
6. membangun visualisasi metrik;
7. menjalankan maintenance seperti rebuild cache, restart server, dan reset data pengujian.

Perlu dicatat bahwa dokumentasi pengguna umum dipisahkan dari dokumentasi teknis. Halaman FAQ dapat diakses secara publik, sedangkan halaman docs dibatasi hanya untuk administrator.
