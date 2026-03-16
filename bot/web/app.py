"""FTI RAG Web Interface - Flask Backend with Persistent Settings & Chat Sessions"""

import sys
import uuid
import json
import time
import logging
import os
import re
import hmac
import threading
import shutil
from pathlib import Path
from functools import wraps
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask, render_template, request, jsonify, session, redirect, url_for, g
from flask_cors import CORS
from rag import core as rag
from rag import config as cfg
from rag import conversation as conv
from bot.web.routes_public import register_public_routes
from bot.web.routes_chat import register_chat_routes
from bot.web.routes_admin import register_admin_routes
from bot.web.routes_documents import create_document_state, register_document_routes
from bot.web.routes_maintenance import register_maintenance_routes
from bot.web.services.admin_service import build_runtime_checks, build_startup_summary
from tools.eval_logging import log_eval_event, sync_labeled_from_logs, EVAL_LOG_JSON

# Load .env jika ada
_env_path = Path(__file__).resolve().parents[2] / '.env'
if _env_path.exists():
    from dotenv import load_dotenv
    load_dotenv(_env_path, override=False)

app = Flask(__name__, static_folder='static', template_folder='templates')
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'fti-rag-dev-secret-please-change')
CORS(app, supports_credentials=True)

# Admin auth
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin").strip()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "change-me").strip()


def _is_admin_logged_in() -> bool:
    return bool(session.get("is_admin") is True)


def require_admin_page(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not _is_admin_logged_in():
            return redirect(url_for("admin_login_page"))
        return fn(*args, **kwargs)
    return wrapper


def require_admin_api(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not _is_admin_logged_in():
            return jsonify({"error": "Unauthorized"}), 401
        return fn(*args, **kwargs)
    return wrapper

# Logging Config
log = logging.getLogger('werkzeug')
log.setLevel(logging.WARNING)
app_logger = logging.getLogger("fti_web")
app_logger.setLevel(logging.INFO)


@app.before_request
def _before_request_logging():
    g.request_start = time.time()
    g.request_id = uuid.uuid4().hex[:12]


@app.after_request
def _after_request_logging(response):
    request_id = getattr(g, "request_id", "-")
    start = getattr(g, "request_start", None)
    latency_ms = int((time.time() - start) * 1000) if start else -1
    response.headers["X-Request-ID"] = request_id
    app_logger.info(
        "[req=%s] %s %s -> %s (%sms)",
        request_id,
        request.method,
        request.path,
        response.status_code,
        latency_ms,
    )
    return response

# Rate Limiting (in-memory, per browser_id)
_rate_store: dict = defaultdict(list)
RATE_LIMIT_MAX = 20       # max request
RATE_LIMIT_WINDOW = 60    # dalam detik
_RATE_STORE_CLEANUP_INTERVAL = 300  # cleanup setiap 5 menit
_last_rate_cleanup = time.time()


def _is_rate_limited(browser_id: str) -> bool:
    """Return True jika browser_id melebihi batas. Juga cleanup stale entries."""
    global _last_rate_cleanup
    now = time.time()
    window_start = now - RATE_LIMIT_WINDOW

    # Periodic cleanup: hapus semua entries yang tidak aktif (cegah memory leak)
    if now - _last_rate_cleanup > _RATE_STORE_CLEANUP_INTERVAL:
        stale_keys = [k for k, v in _rate_store.items() if not v or max(v) < window_start]
        for k in stale_keys:
            del _rate_store[k]
        _last_rate_cleanup = now

    timestamps = _rate_store[browser_id]
    # Buang timestamps yang sudah kadaluarsa
    timestamps[:] = [t for t in timestamps if t > window_start]
    if len(timestamps) >= RATE_LIMIT_MAX:
        return True
    timestamps.append(now)
    return False


# Persistent Settings
SETTINGS_FILE = Path(__file__).parent / 'settings.json'

def _get_current_model_safe():
    """Ambil model aktif berdasarkan provider, tidak pernah return string kosong."""
    if cfg.LLM_PROVIDER == 'openrouter':
        return cfg.OPENROUTER_MODEL or 'google/gemini-2.5-flash-lite'
    elif cfg.LLM_PROVIDER == 'gemini':
        return cfg.GEMINI_MODEL or 'gemini-2.0-flash'
    return cfg.OLLAMA_MODEL or 'gemma3:4b'


DEFAULT_SETTINGS = {
    'provider': cfg.LLM_PROVIDER,
    'model': _get_current_model_safe(),
    'temperature': cfg.OPENROUTER_TEMPERATURE if cfg.LLM_PROVIDER == 'openrouter' else (
        cfg.GEMINI_TEMPERATURE if cfg.LLM_PROVIDER == 'gemini' else cfg.OLLAMA_TEMPERATURE),
    'num_predict': cfg.OPENROUTER_MAX_TOKENS if cfg.LLM_PROVIDER == 'openrouter' else (
        cfg.GEMINI_MAX_TOKENS if cfg.LLM_PROVIDER == 'gemini' else cfg.OLLAMA_NUM_PREDICT),
    'num_ctx': cfg.OLLAMA_NUM_CTX,
    'topk_retrieve': cfg.TOPK_RETRIEVE,
    'topk_rerank': cfg.TOPK_RERANK,
    'min_score': cfg.MIN_SCORE_THRESHOLD,
    'max_context': cfg.MAX_CONTEXT_CHARS,
    'semantic_weight': cfg.SEMANTIC_WEIGHT,
}


def _get_current_model():
    if cfg.LLM_PROVIDER == 'openrouter':
        return cfg.OPENROUTER_MODEL
    elif cfg.LLM_PROVIDER == 'gemini':
        return cfg.GEMINI_MODEL
    return cfg.OLLAMA_MODEL


def _get_current_temperature():
    if cfg.LLM_PROVIDER == 'openrouter':
        return cfg.OPENROUTER_TEMPERATURE
    elif cfg.LLM_PROVIDER == 'gemini':
        return cfg.GEMINI_TEMPERATURE
    return cfg.OLLAMA_TEMPERATURE


def _get_current_max_tokens():
    if cfg.LLM_PROVIDER == 'openrouter':
        return cfg.OPENROUTER_MAX_TOKENS
    elif cfg.LLM_PROVIDER == 'gemini':
        return cfg.GEMINI_MAX_TOKENS
    return cfg.OLLAMA_NUM_PREDICT


def load_persistent_settings():
    """Load settings."""
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, 'r') as f:
                saved = json.load(f)
            _apply_settings(saved)
            print(f"[Web] Settings loaded from {SETTINGS_FILE}")
            return saved
        except Exception as e:
            print(f"[Web] Failed to load settings: {e}")
    return None


def save_persistent_settings(settings: dict):
    """Save settings."""
    try:
        with open(SETTINGS_FILE, 'w') as f:
            json.dump(settings, f, indent=2)
        print(f"[Web] Settings saved to {SETTINGS_FILE}")
    except Exception as e:
        print(f"[Web] Failed to save settings: {e}")


def _apply_settings(settings: dict):
    """Apply settings."""
    if 'provider' in settings:
        cfg.LLM_PROVIDER = settings['provider']
    
    provider = cfg.LLM_PROVIDER
    
    if 'model' in settings:
        if provider == 'openrouter':
            cfg.OPENROUTER_MODEL = settings['model']
        elif provider == 'gemini':
            cfg.GEMINI_MODEL = settings['model']
        else:
            cfg.OLLAMA_MODEL = settings['model']
    
    if 'temperature' in settings:
        t = float(settings['temperature'])
        if provider == 'openrouter':
            cfg.OPENROUTER_TEMPERATURE = t
        elif provider == 'gemini':
            cfg.GEMINI_TEMPERATURE = t
        else:
            cfg.OLLAMA_TEMPERATURE = t
    
    if 'num_predict' in settings:
        n = int(settings['num_predict'])
        if provider == 'openrouter':
            cfg.OPENROUTER_MAX_TOKENS = n
        elif provider == 'gemini':
            cfg.GEMINI_MAX_TOKENS = n
        else:
            cfg.OLLAMA_NUM_PREDICT = n
    
    if 'num_ctx' in settings:
        cfg.OLLAMA_NUM_CTX = int(settings['num_ctx'])
    if 'topk_retrieve' in settings:
        cfg.TOPK_RETRIEVE = int(settings['topk_retrieve'])
    if 'topk_rerank' in settings:
        cfg.TOPK_RERANK = int(settings['topk_rerank'])
    if 'min_score' in settings:
        cfg.MIN_SCORE_THRESHOLD = float(settings['min_score'])
    if 'max_context' in settings:
        cfg.MAX_CONTEXT_CHARS = int(settings['max_context'])
    if 'semantic_weight' in settings:
        sem = float(settings['semantic_weight'])
        cfg.SEMANTIC_WEIGHT = sem
        cfg.LEXICAL_WEIGHT = 1.0 - sem

    # Invalidate query cache agar jawaban lama tidak muncul dengan setting baru
    if rag.QUERY_CACHE is not None:
        rag.QUERY_CACHE.clear()
        print("[Web] Query cache cleared (settings changed)")


# Routes
register_public_routes(
    app=app,
    render_template=render_template,
    request=request,
    jsonify=jsonify,
    session=session,
    redirect=redirect,
    url_for=url_for,
    hmac=hmac,
    is_admin_logged_in=_is_admin_logged_in,
    admin_username=ADMIN_USERNAME,
    admin_password=ADMIN_PASSWORD,
    require_admin_page=require_admin_page,
)

_document_state = create_document_state()

register_chat_routes(
    app=app,
    request=request,
    jsonify=jsonify,
    session=session,
    rag=rag,
    cfg=cfg,
    conv=conv,
    get_current_model=_get_current_model,
    is_rate_limited=_is_rate_limited,
)

register_admin_routes(
    app=app,
    request=request,
    jsonify=jsonify,
    cfg=cfg,
    rag=rag,
    conv=conv,
    require_admin_api=require_admin_api,
    is_admin_logged_in=_is_admin_logged_in,
    apply_settings=_apply_settings,
    save_persistent_settings=save_persistent_settings,
    get_current_model=_get_current_model,
    get_current_temperature=_get_current_temperature,
    get_current_max_tokens=_get_current_max_tokens,
)

register_document_routes(
    app=app,
    request=request,
    jsonify=jsonify,
    require_admin_api=require_admin_api,
    rag=rag,
    cfg=cfg,
    state=_document_state,
)

register_maintenance_routes(
    app=app,
    request=request,
    jsonify=jsonify,
    require_admin_api=require_admin_api,
    rag=rag,
    eval_log_json=EVAL_LOG_JSON,
    sync_labeled_from_logs=sync_labeled_from_logs,
)


# Chat API (Streaming)

@app.route('/api/chat/stream', methods=['POST'])
def chat_stream():
    """Chat stream."""
    from flask import Response
    import requests as req_lib

    data = request.get_json(silent=True) or {}
    query = data.get('message', '').strip()
    chat_id = data.get('chat_id', '').strip()
    ground_truth = data.get('ground_truth', [])
    intent = data.get('intent', '')

    if not query:
        return jsonify({'error': 'Empty message'}), 400

    # Get browser_id from request body
    browser_id = data.get('browser_id', '').strip()
    if not browser_id:
        browser_id = str(uuid.uuid4())

    # Rate limiting
    if _is_rate_limited(browser_id):
        return jsonify({'error': 'Terlalu banyak permintaan. Coba lagi dalam 1 menit.'}), 429

    # Get or create chat session
    if not chat_id:
        chat_id = conv.create_new_conversation("web", browser_id)
    elif not conv.is_conversation_owned_by_user(chat_id, "web", browser_id):
        return jsonify({'error': 'Unauthorized chat_id'}), 403

    def generate():
        start_time = time.time()
        full_answer = ""

        try:
            # Get conversation history
            history = conv.get_history(chat_id)
            disable_history_for_query = rag.is_role_query(query)
            history_for_llm = [] if disable_history_for_query else history
            allow_query_cache = (not history) or disable_history_for_query

            # Query cache shortcut untuk query tanpa konteks history (atau role query)
            if allow_query_cache and rag.QUERY_CACHE is not None:
                cached = rag.QUERY_CACHE.get(query)
                if cached:
                    cached_answer = (cached.get("answer") or "").strip()
                    cached_sources = (cached.get("sources") or "").strip()
                    if cached_answer:
                        conv.add_message(chat_id, "user", query)
                        assistant_message_id = conv.add_message(chat_id, "assistant", cached_answer)
                        yield f"data: {json.dumps({'type': 'status', 'message': 'Menggunakan jawaban cache...', 'chat_id': chat_id})}\n\n"
                        yield f"data: {json.dumps({'type': 'content', 'text': cached_answer, 'chat_id': chat_id})}\n\n"
                        if cached_sources:
                            yield f"data: {json.dumps({'type': 'sources', 'text': cached_sources, 'docs_count': 0})}\n\n"
                        yield f"data: {json.dumps({'type': 'done', 'time_ms': int((time.time() - start_time) * 1000), 'chat_id': chat_id, 'message_id': assistant_message_id})}\n\n"
                        return

            # Retrieval
            yield f"data: {json.dumps({'type': 'status', 'message': 'Mencari dokumen...', 'chat_id': chat_id})}\n\n"

            ret_start = time.time()
            docs = rag.hybrid_retrieve(query, cfg.TOPK_RERANK)
            retrieval_ms = int((time.time() - ret_start) * 1000)

            yield f"data: {json.dumps({'type': 'status', 'message': f'Ditemukan {len(docs)} dokumen ({retrieval_ms}ms)'})}\n\n"

            if not docs:
                full_answer = 'Maaf, tidak ditemukan informasi relevan dalam database kami.'
                yield f"data: {json.dumps({'type': 'content', 'text': full_answer})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'time_ms': int((time.time() - start_time) * 1000), 'chat_id': chat_id})}\n\n"
                conv.add_message(chat_id, "user", query)
                conv.add_message(chat_id, "assistant", full_answer)
                log_eval_event(
                    query,
                    {
                        "answer": full_answer,
                        "retrieved_docs": [],
                        "time_ms": int((time.time() - start_time) * 1000),
                        "retrieval_ms": retrieval_ms,
                        "llm_ms": 0,
                    },
                    extra={
                        "ground_truth": ground_truth,
                        "intent": intent,
                        "status": "success",
                    },
                )
                return

            # Build context
            context = rag.build_context(docs, cfg.MAX_CONTEXT_CHARS)
            sources = rag.build_sources_list(docs)

            # Build prompt
            is_vm = rag.is_visi_misi_query(query)
            template = cfg.VISI_MISI_PROMPT_TEMPLATE if is_vm else cfg.RAG_PROMPT_TEMPLATE
            prompt = template.format(context=context, query=query)

            yield f"data: {json.dumps({'type': 'status', 'message': f'Generating via {cfg.LLM_PROVIDER}...'})}\n\n"

            # Stream based on provider
            if cfg.LLM_PROVIDER == "openrouter":
                headers = {
                    "Authorization": f"Bearer {cfg.OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": cfg.OPENROUTER_SITE_URL,
                    "X-Title": cfg.OPENROUTER_SITE_NAME,
                }
                messages = [{"role": "system", "content": cfg.SYSTEM_PROMPT}]
                for msg in history_for_llm:
                    messages.append({"role": msg["role"], "content": msg["content"]})
                messages.append({"role": "user", "content": prompt})

                payload = {
                    "model": cfg.OPENROUTER_MODEL,
                    "messages": messages,
                    "temperature": cfg.OPENROUTER_TEMPERATURE,
                    "max_tokens": cfg.OPENROUTER_MAX_TOKENS,
                    "stream": True,
                }

                response = req_lib.post(
                    cfg.OPENROUTER_API_URL,
                    headers=headers,
                    json=payload,
                    stream=True,
                    timeout=60
                )
                response.raise_for_status()

                for line in response.iter_lines():
                    if line:
                        line_text = line.decode('utf-8')
                        if line_text.startswith('data: '):
                            data_str = line_text[6:]
                            if data_str.strip() == '[DONE]':
                                break
                            try:
                                chunk = json.loads(data_str)
                                if 'choices' in chunk and len(chunk['choices']) > 0:
                                    delta = chunk['choices'][0].get('delta', {})
                                    text = delta.get('content', '')
                                    if text:
                                        full_answer += text
                                        yield f"data: {json.dumps({'type': 'content', 'text': text})}\n\n"
                            except json.JSONDecodeError:
                                continue

            elif cfg.LLM_PROVIDER == "gemini":
                # Gemini via google-generativeai
                import google.generativeai as genai
                genai.configure(api_key=cfg.GEMINI_API_KEY)
                model = genai.GenerativeModel(cfg.GEMINI_MODEL)
                
                full_prompt = f"{cfg.SYSTEM_PROMPT}\n\n{prompt}"
                response = model.generate_content(full_prompt, stream=True)
                
                for chunk in response:
                    if chunk.text:
                        full_answer += chunk.text
                        yield f"data: {json.dumps({'type': 'content', 'text': chunk.text})}\n\n"
            else:
                # Ollama streaming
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
                    }
                }

                response = req_lib.post(
                    cfg.OLLAMA_API, json=payload, stream=True,
                    timeout=(5, cfg.OLLAMA_TIMEOUT)
                )
                response.raise_for_status()

                for line in response.iter_lines():
                    if line:
                        chunk = json.loads(line)
                        if 'response' in chunk:
                            text = chunk['response']
                            if text:
                                full_answer += text
                                yield f"data: {json.dumps({'type': 'content', 'text': text})}\n\n"
                        if chunk.get('done'):
                            break

            full_answer = full_answer.strip()
            if not full_answer:
                raise RuntimeError("LLM tidak mengembalikan jawaban.")

            # Save to DB
            conv.add_message(chat_id, "user", query)
            assistant_message_id = conv.add_message(chat_id, "assistant", full_answer)

            if allow_query_cache and rag.QUERY_CACHE is not None:
                rag.QUERY_CACHE.set(query, {
                    "answer": full_answer,
                    "sources": sources,
                    "retrieved_docs": [],
                    "time_ms": 0,
                    "cache_hit": False,
                    "retrieval_ms": retrieval_ms,
                    "llm_ms": 0,
                })


            total_ms = int((time.time() - start_time) * 1000)
            llm_ms = total_ms - retrieval_ms
            yield f"data: {json.dumps({'type': 'sources', 'text': sources, 'docs_count': len(docs)})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'time_ms': total_ms, 'retrieval_ms': retrieval_ms, 'chat_id': chat_id, 'message_id': assistant_message_id})}\n\n"

            # Log evaluasi setelah streaming selesai
            log_eval_event(
                query,
                {
                    "answer": full_answer.strip(),
                    "retrieved_docs": docs,
                    "time_ms": total_ms,
                    "retrieval_ms": retrieval_ms,
                    "llm_ms": llm_ms,
                },
                extra={
                    "ground_truth": ground_truth,
                    "intent": intent,
                    "status": "success",
                },
            )

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
            log_eval_event(
                query,
                {
                    "answer": "",
                    "retrieved_docs": docs if 'docs' in locals() else [],
                    "time_ms": int((time.time() - start_time) * 1000) if 'start_time' in locals() else 0,
                    "retrieval_ms": retrieval_ms if 'retrieval_ms' in locals() else 0,
                    "llm_ms": 0,
                },
                extra={
                    "ground_truth": ground_truth,
                    "intent": intent,
                    "status": "error",
                },
            )

    return Response(generate(), mimetype='text/event-stream')


# Startup

def print_banner():
    print("\n" + "=" * 55)
    print("  FTI RAG Web Interface")
    print("=" * 55)
    for line in build_startup_summary(cfg, rag, _get_current_model):
        print(line)
    print(f"  URL          : http://localhost:5000")
    print(f"  Settings     : http://localhost:5000/settings")
    print("=" * 55)
    print("  Ready! Open the URL in your browser.")
    print("  Press Ctrl+C to stop\n")


def run_startup_checks():
    db_ok = True
    db_error = ""
    try:
        conn = conv.get_connection()
        conn.close()
    except Exception as e:
        db_ok = False
        db_error = str(e)

    print("-" * 55)
    print("  Startup Checks")
    print("-" * 55)
    for line in build_runtime_checks(cfg, rag, db_ok, db_error):
        print(line)
    print("-" * 55)


if __name__ == '__main__':
    print("[Web] Initializing RAG system...")
    rag.initialize()
    print("[Web] RAG ready!")

    # Load persistent settings
    load_persistent_settings()

    print_banner()
    run_startup_checks()

    app.run(debug=False, host='0.0.0.0', port=5000)
