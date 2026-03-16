# FTI RAG Assistant Architecture

Dokumen ini merangkum struktur codebase setelah refactor tahap 1 dan 2, supaya tim lebih cepat membaca arah project tanpa harus membuka semua file satu per satu.

## Gambaran Singkat

- `bot/web/`: web app Flask, route handlers, template HTML, static assets, dan service layer tipis.
- `rag/`: engine retrieval-augmented generation, termasuk loading data, embedding, retrieval, context building, LLM calls, dan runtime state.
- `config/`: path dan konfigurasi dasar project.
- `tests/`: smoke test RAG dan test endpoint web.
- `tools/`: utility operasional lokal.

## Struktur Utama

```text
div/
|- bot/
|  `- web/
|     |- app.py
|     |- routes_public.py
|     |- routes_chat.py
|     |- routes_admin.py
|     |- routes_documents.py
|     |- routes_maintenance.py
|     |- services/
|     |  |- admin_service.py
|     |  `- chat_service.py
|     |- templates/
|     `- static/
|- config/
|  `- paths.py
|- rag/
|  |- __init__.py
|  |- config.py
|  |- runtime.py
|  |- core.py
|  |- data_loader.py
|  |- embeddings.py
|  |- retrieval.py
|  |- context.py
|  |- llm.py
|  |- cache.py
|  `- conversation.py
|- tests/
|  |- test_rag_smoke.py
|  `- test_web_api.py
|- FTI_RAG_API.postman_collection.json
`- FTI_RAG_API.postman_environment.json
```

## Alur Request

```mermaid
flowchart TD
    A["Browser / Postman"] --> B["Flask route"]
    B --> C["Service layer"]
    C --> D["Conversation store"]
    C --> E["RAG core"]
    E --> F["Runtime snapshot"]
    E --> G["Retrieval"]
    G --> H["Context builder"]
    H --> I["LLM provider"]
    I --> C
    C --> B
    B --> A
```

## Tanggung Jawab Per Layer

### Web Layer

- `app.py`: bootstrap Flask, middleware request logging, config load, route registration.
- `routes_*.py`: endpoint HTTP per domain.
- `services/*.py`: helper tipis agar route tidak terlalu gemuk.

### Engine Layer

- `core.py`: orchestration utama untuk answer flow.
- `runtime.py`: menyimpan `CORPUS`, `INDEX`, dan lock.
- `retrieval.py`: hybrid retrieval, lexical scoring, query expansion, retrieval cache.
- `embeddings.py`: embedding provider dan file cache embeddings.
- `context.py`: menyusun context untuk prompt.
- `llm.py`: adapter provider LLM.
- `cache.py`: query cache utilitas umum.

## Catatan Desain

- Ownership check ada di layer web + conversation store, jadi session web tidak bisa diakses silang hanya dengan menebak `chat_id`.
- Retrieval sekarang sudah punya cache ringan per query untuk membantu latency pada pertanyaan berulang.
- `chat_stream` masih berada di `bot/web/app.py`; ini aman, tetapi masih bisa dipisah lagi pada refactor lanjutan jika ingin `app.py` lebih ramping.
