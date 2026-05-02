import json
import logging
import time
import uuid

from tools.eval_logging import log_eval_event

logger = logging.getLogger("fti_web.stream")


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _build_openrouter_messages(cfg, history_for_llm, prompt: str) -> list[dict]:
    messages = [{"role": "system", "content": cfg.SYSTEM_PROMPT}]
    for msg in history_for_llm:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": prompt})
    return messages


def _stream_openrouter(req_lib, cfg, prompt: str, history_for_llm):
    headers = {
        "Authorization": f"Bearer {cfg.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": cfg.OPENROUTER_SITE_URL,
        "X-Title": cfg.OPENROUTER_SITE_NAME,
    }
    payload = {
        "model": cfg.OPENROUTER_MODEL,
        "messages": _build_openrouter_messages(cfg, history_for_llm, prompt),
        "temperature": cfg.OPENROUTER_TEMPERATURE,
        "max_tokens": cfg.OPENROUTER_MAX_TOKENS,
        "stream": True,
    }
    response = req_lib.post(
        cfg.OPENROUTER_API_URL,
        headers=headers,
        json=payload,
        stream=True,
        timeout=60,
    )
    response.raise_for_status()
    for line in response.iter_lines():
        if not line:
            continue
        line_text = line.decode("utf-8")
        if not line_text.startswith("data: "):
            continue
        data_str = line_text[6:]
        if data_str.strip() == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        choices = chunk.get("choices") or []
        if not choices:
            continue
        text = choices[0].get("delta", {}).get("content", "")
        if text:
            yield text


def _stream_api_isnrdra(req_lib, cfg, prompt: str, history_for_llm):
    headers = {
        "Authorization": f"Bearer {cfg.API_ISNRDRA_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg.API_ISNRDRA_MODEL,
        "messages": _build_openrouter_messages(cfg, history_for_llm, prompt),
        "temperature": cfg.API_ISNRDRA_TEMPERATURE,
        "max_tokens": cfg.API_ISNRDRA_MAX_TOKENS,
        "stream": True,
    }
    if cfg.API_ISNRDRA_REASONING_EFFORT:
        payload["reasoning_effort"] = cfg.API_ISNRDRA_REASONING_EFFORT
    response = req_lib.post(
        cfg.API_ISNRDRA_API_URL,
        headers=headers,
        json=payload,
        stream=True,
        timeout=60,
    )
    response.raise_for_status()
    for line in response.iter_lines():
        if not line:
            continue
        line_text = line.decode("utf-8")
        if not line_text.startswith("data: "):
            continue
        data_str = line_text[6:]
        if data_str.strip() == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        choices = chunk.get("choices") or []
        if not choices:
            continue
        text = choices[0].get("delta", {}).get("content", "")
        if text:
            yield text


def _stream_sumopod(req_lib, cfg, prompt: str, history_for_llm):
    headers = {
        "Authorization": f"Bearer {cfg.SUMOPOD_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg.SUMOPOD_MODEL,
        "messages": _build_openrouter_messages(cfg, history_for_llm, prompt),
        "temperature": cfg.SUMOPOD_TEMPERATURE,
        "max_tokens": cfg.SUMOPOD_MAX_TOKENS,
        "stream": True,
    }
    response = req_lib.post(
        cfg.SUMOPOD_API_URL,
        headers=headers,
        json=payload,
        stream=True,
        timeout=60,
    )
    response.raise_for_status()
    for line in response.iter_lines():
        if not line:
            continue
        line_text = line.decode("utf-8")
        if not line_text.startswith("data: "):
            continue
        data_str = line_text[6:]
        if data_str.strip() == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        choices = chunk.get("choices") or []
        if not choices:
            continue
        text = choices[0].get("delta", {}).get("content", "")
        if text:
            yield text


def _stream_gemini(cfg, prompt: str):
    import google.generativeai as genai

    genai.configure(api_key=cfg.GEMINI_API_KEY)
    model = genai.GenerativeModel(cfg.GEMINI_MODEL)
    response = model.generate_content(f"{cfg.SYSTEM_PROMPT}\n\n{prompt}", stream=True)
    for chunk in response:
        if chunk.text:
            yield chunk.text


def _stream_ollama(req_lib, cfg, prompt: str):
    payload = {
        "model": cfg.OLLAMA_MODEL,
        "prompt": prompt,
        "system": cfg.SYSTEM_PROMPT,
        "stream": True,
        "keep_alive": "10m",
        "options": {
            "num_ctx": cfg.OLLAMA_NUM_CTX,
            "num_predict": cfg.OLLAMA_NUM_PREDICT,
            "temperature": cfg.OLLAMA_TEMPERATURE,
            "num_batch": cfg.OLLAMA_NUM_BATCH,
            "num_gpu": cfg.OLLAMA_NUM_GPU,
        },
    }
    response = req_lib.post(
        cfg.OLLAMA_API,
        json=payload,
        stream=True,
        timeout=(5, cfg.OLLAMA_TIMEOUT),
    )
    response.raise_for_status()
    for line in response.iter_lines():
        if not line:
            continue
        chunk = json.loads(line)
        text = chunk.get("response", "")
        if text:
            yield text
        if chunk.get("done"):
            break


def register_stream_route(app, request, jsonify, Response, rag, cfg, conv, is_rate_limited):
    @app.route("/api/chat/stream", methods=["POST"])
    def chat_stream():
        import requests as req_lib

        data = request.get_json(silent=True) or {}
        query = (data.get("message") or "").strip()
        chat_id = (data.get("chat_id") or "").strip()
        ground_truth = data.get("ground_truth", [])
        intent = data.get("intent", "")

        if not query:
            return jsonify({"error": "Empty message"}), 400

        browser_id = (data.get("browser_id") or "").strip() or str(uuid.uuid4())
        if is_rate_limited(browser_id):
            return jsonify({"error": "Terlalu banyak permintaan. Coba lagi dalam 1 menit."}), 429

        if not chat_id:
            chat_id = conv.create_new_conversation("web", browser_id)
        elif not conv.is_conversation_owned_by_user(chat_id, "web", browser_id):
            return jsonify({"error": "Unauthorized chat_id"}), 403

        def generate():
            start_time = time.time()
            full_answer = ""
            docs = []
            retrieval_ms = 0

            try:
                history = conv.get_history(chat_id)
                history_for_llm = history
                allow_query_cache = not history

                if allow_query_cache and rag.QUERY_CACHE is not None:
                    cached = rag.QUERY_CACHE.get(query)
                    if cached:
                        cached_answer = (cached.get("answer") or "").strip()
                        cached_sources = (cached.get("sources") or "").strip()
                        if cached_answer:
                            total_ms = int((time.time() - start_time) * 1000)
                            conv.add_message(chat_id, "user", query)
                            assistant_message_id = conv.add_message(chat_id, "assistant", cached_answer)
                            logger.info("chat_stream cache_hit query=%r chat_id=%s", query, chat_id)
                            yield _sse({"type": "status", "message": "Menggunakan jawaban cache...", "chat_id": chat_id})
                            yield _sse({"type": "content", "text": cached_answer, "chat_id": chat_id})
                            if cached_sources:
                                yield _sse({"type": "sources", "text": cached_sources, "docs_count": 0})
                            yield _sse({"type": "done", "time_ms": total_ms, "chat_id": chat_id, "message_id": assistant_message_id})
                            log_eval_event(
                                query,
                                {
                                    "answer": cached_answer,
                                    "retrieved_docs": cached.get("retrieved_docs") or [],
                                    "time_ms": total_ms,
                                    "retrieval_ms": cached.get("retrieval_ms", 0),
                                    "llm_ms": cached.get("llm_ms", 0),
                                },
                                extra={"ground_truth": ground_truth, "intent": intent, "status": "success"},
                            )
                            return

                yield _sse({"type": "status", "message": "Mencari dokumen...", "chat_id": chat_id})
                retrieval_start = time.time()
                docs = rag.hybrid_retrieve(query, cfg.TOPK_RERANK)
                retrieval_ms = int((time.time() - retrieval_start) * 1000)
                yield _sse({"type": "status", "message": f"Ditemukan {len(docs)} dokumen ({retrieval_ms}ms)"})

                if not docs:
                    full_answer = "Maaf, tidak ditemukan informasi relevan dalam database kami."
                    yield _sse({"type": "content", "text": full_answer})
                    yield _sse({"type": "done", "time_ms": int((time.time() - start_time) * 1000), "chat_id": chat_id})
                    conv.add_message(chat_id, "user", query)
                    conv.add_message(chat_id, "assistant", full_answer)
                    log_eval_event(query, {"answer": full_answer, "retrieved_docs": [], "time_ms": int((time.time() - start_time) * 1000), "retrieval_ms": retrieval_ms, "llm_ms": 0}, extra={"ground_truth": ground_truth, "intent": intent, "status": "success"})
                    return

                context = rag.build_context(docs, cfg.MAX_CONTEXT_CHARS)
                sources = rag.build_sources_list(docs)
                template = rag.select_prompt_template(query, docs)
                prompt = template.format(context=context, query=query)

                yield _sse({"type": "status", "message": f"Generating via {cfg.LLM_PROVIDER}..."})

                if cfg.LLM_PROVIDER == "api-isnrdra":
                    chunks = _stream_api_isnrdra(req_lib, cfg, prompt, history_for_llm)
                elif cfg.LLM_PROVIDER == "sumopod":
                    chunks = _stream_sumopod(req_lib, cfg, prompt, history_for_llm)
                elif cfg.LLM_PROVIDER == "openrouter":
                    chunks = _stream_openrouter(req_lib, cfg, prompt, history_for_llm)
                elif cfg.LLM_PROVIDER == "gemini":
                    chunks = _stream_gemini(cfg, prompt)
                else:
                    chunks = _stream_ollama(req_lib, cfg, prompt)

                for text in chunks:
                    full_answer += text
                    yield _sse({"type": "content", "text": text})

                full_answer = full_answer.strip()
                if not full_answer:
                    raise RuntimeError("LLM tidak mengembalikan jawaban.")

                conv.add_message(chat_id, "user", query)
                assistant_message_id = conv.add_message(chat_id, "assistant", full_answer)

                total_ms = int((time.time() - start_time) * 1000)
                llm_ms = total_ms - retrieval_ms
                logger.info("chat_stream query=%r chat_id=%s docs=%s retrieval_ms=%s llm_ms=%s", query, chat_id, len(docs), retrieval_ms, llm_ms)

                if allow_query_cache and rag.QUERY_CACHE is not None:
                    rag.QUERY_CACHE.set(query, {
                        "answer": full_answer,
                        "sources": sources,
                        "retrieved_docs": docs,
                        "time_ms": 0,
                        "cache_hit": False,
                        "retrieval_ms": retrieval_ms,
                        "llm_ms": llm_ms,
                    })

                yield _sse({"type": "sources", "text": sources, "docs_count": len(docs)})
                yield _sse({"type": "done", "time_ms": total_ms, "retrieval_ms": retrieval_ms, "chat_id": chat_id, "message_id": assistant_message_id})
                log_eval_event(query, {"answer": full_answer, "retrieved_docs": docs, "context": context, "time_ms": total_ms, "retrieval_ms": retrieval_ms, "llm_ms": llm_ms}, extra={"ground_truth": ground_truth, "intent": intent, "status": "success"})
            except Exception as exc:
                logger.error("chat_stream error_category=%s message=%s", type(exc).__name__, exc)
                yield _sse({"type": "error", "message": str(exc)})
                log_eval_event(query, {"answer": "", "retrieved_docs": docs, "context": "", "time_ms": int((time.time() - start_time) * 1000), "retrieval_ms": retrieval_ms, "llm_ms": 0}, extra={"ground_truth": ground_truth, "intent": intent, "status": "error"})

        return Response(generate(), mimetype="text/event-stream")
