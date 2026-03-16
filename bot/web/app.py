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

from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_cors import CORS
from rag import core as rag
from rag import config as cfg
from rag import conversation as conv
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

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/docs')
def docs_page():
    return render_template('docs.html')


@app.route('/admin/login')
def admin_login_page():
    if _is_admin_logged_in():
        return redirect(url_for("settings_page"))
    return render_template('admin_login.html')


@app.route('/api/admin/login', methods=['POST'])
def admin_login_api():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = (data.get("password") or "").strip()
    if not username or not password:
        return jsonify({"error": "Username dan password wajib diisi."}), 400

    if hmac.compare_digest(username, ADMIN_USERNAME) and hmac.compare_digest(password, ADMIN_PASSWORD):
        session["is_admin"] = True
        return jsonify({"status": "ok"})
    return jsonify({"error": "Kredensial admin tidak valid."}), 401


@app.route('/api/admin/logout', methods=['POST'])
def admin_logout_api():
    session.pop("is_admin", None)
    return jsonify({"status": "ok"})


@app.route('/settings')
@require_admin_page
def settings_page():
    return render_template('settings.html')


@app.route('/reports')
@require_admin_page
def reports_page():
    """Reports page."""
    return render_template('reports.html')


@app.route('/api/reports', methods=['GET'])
@require_admin_api
def get_reports():
    """Reports API."""
    try:
        conversation_id = request.args.get('conversation_id', '').strip()
        
        conn = conv.get_connection()
        try:
            with conn.cursor() as cursor:
                # Get all Q&A pairs with votes
                # Query efisien: pakai self-join berdasarkan id (user msg tepat sebelum assistant)
                base_sql = """
                    SELECT
                        a.conversation_id,
                        COALESCE(u.content, '[No question]') AS question,
                        a.content AS answer,
                        a.vote,
                        a.id AS message_id,
                        a.created_at
                    FROM conversation_messages a
                    LEFT JOIN conversation_messages u
                      ON u.id = (
                          SELECT MAX(id) FROM conversation_messages
                          WHERE conversation_id = a.conversation_id
                            AND role = 'user'
                            AND id < a.id
                      )
                    WHERE a.role = 'assistant'
                """
                if conversation_id:
                    cursor.execute(base_sql + " AND a.conversation_id = %s ORDER BY a.created_at DESC", (conversation_id,))
                else:
                    cursor.execute(base_sql + " ORDER BY a.created_at DESC")
                
                rows = cursor.fetchall()
                
                # Calculate stats
                total_upvotes = sum(1 for r in rows if r.get('vote') == 1)
                total_downvotes = sum(1 for r in rows if r.get('vote') == -1)
                total_responses = len(rows)
                
                # Get unique conversation count
                if conversation_id:
                    total_conversations = 1
                else:
                    cursor.execute("SELECT COUNT(DISTINCT id) as count FROM conversations")
                    total_conversations = cursor.fetchone()['count']
                
                # Get list of all conversation IDs for dropdown
                cursor.execute("""
                    SELECT DISTINCT id, created_at 
                    FROM conversations 
                    ORDER BY created_at DESC
                """)
                conversation_list = [{'id': row['id'], 'created_at': row['created_at'].isoformat()} 
                                    for row in cursor.fetchall()]
                
                # Format results
                results = []
                for idx, row in enumerate(rows, 1):
                    results.append({
                        'no': idx,
                        'conversation_id': row['conversation_id'],
                        'question': row['question'],
                        'answer': row['answer'],
                        'vote': row.get('vote'),
                        'message_id': row['message_id'],
                        'created_at': row['created_at'].isoformat() if row.get('created_at') else ''
                    })
                
                return jsonify({
                    'status': 'ok',
                    'data': results,
                    'stats': {
                        'total_upvotes': total_upvotes,
                        'total_downvotes': total_downvotes,
                        'total_responses': total_responses,
                        'total_conversations': total_conversations
                    },
                    'conversations': conversation_list
                })
        finally:
            conn.close()
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# Chat Session APIs

@app.route('/api/sessions', methods=['GET'])
def list_sessions():
    """List sessions."""
    try:
        browser_id = request.args.get('browser_id', '').strip()
        if not browser_id:
            return jsonify({'sessions': []})
        
        sessions = conv.get_user_sessions("web", browser_id)
        return jsonify({'sessions': sessions})
    except Exception as e:
        return jsonify({'sessions': [], 'error': str(e)})


@app.route('/api/sessions/new', methods=['POST'])
def create_session():
    """Create session."""
    try:
        data = request.get_json(silent=True) or {}
        browser_id = data.get('browser_id', '').strip()
        if not browser_id:
            browser_id = str(uuid.uuid4())
        
        chat_id = conv.create_new_conversation("web", browser_id)
        return jsonify({'chat_id': chat_id})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/sessions/<chat_id>/messages', methods=['GET'])
def get_session_messages(chat_id):
    """Get messages."""
    try:
        browser_id = request.args.get('browser_id', '').strip()
        if not browser_id:
            return jsonify({'error': 'browser_id is required'}), 400

        messages = conv.get_full_history_owned(chat_id, "web", browser_id)
        if messages is None:
            return jsonify({'error': 'Unauthorized'}), 403
        return jsonify({'messages': messages, 'chat_id': chat_id})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/sessions/<chat_id>/delete', methods=['POST'])
def delete_session(chat_id):
    """Delete session."""
    try:
        data = request.get_json(silent=True) or {}
        browser_id = (data.get('browser_id') or '').strip()
        if not browser_id:
            return jsonify({'error': 'browser_id is required'}), 400

        deleted = conv.delete_conversation_owned(chat_id, "web", browser_id)
        if not deleted:
            return jsonify({'error': 'Unauthorized'}), 403
        return jsonify({'status': 'ok'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/messages/<int:message_id>/vote', methods=['POST'])
def vote_message(message_id):
    """Vote message."""
    try:
        data = request.get_json(silent=True) or {}
        vote_value = data.get('vote')  # 1 or -1
        browser_id = (data.get('browser_id') or '').strip()
        
        if vote_value not in [1, -1]:
            return jsonify({'error': 'Vote must be 1 (upvote) or -1 (downvote)'}), 400
        if not browser_id:
            return jsonify({'error': 'browser_id is required'}), 400
        if not conv.is_message_owned_by_user(message_id, "web", browser_id):
            return jsonify({'error': 'Unauthorized'}), 403
        
        conn = conv.get_connection()
        try:
            with conn.cursor() as cursor:
                # Update vote
                cursor.execute(
                    "UPDATE conversation_messages SET vote = %s WHERE id = %s",
                    (vote_value, message_id)
                )
                
                # Log downvote for UAT tracking
                if vote_value == -1:
                    cursor.execute("""
                        SELECT cm_user.content
                        FROM conversation_messages cm_assistant
                        JOIN conversation_messages cm_user 
                          ON cm_user.conversation_id = cm_assistant.conversation_id
                          AND cm_user.created_at < cm_assistant.created_at
                          AND cm_user.role = 'user'
                        WHERE cm_assistant.id = %s
                          AND cm_assistant.role = 'assistant'
                        ORDER BY cm_user.created_at DESC
                        LIMIT 1
                    """, (message_id,))
                    
                    result = cursor.fetchone()
                    if result:
                        user_query = result['content']
                        print(f"[Vote] Downvote: '{user_query[:50]}...'")
                
            conn.commit()
        finally:
            conn.close()
        
        return jsonify({'status': 'ok', 'vote': vote_value})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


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


# Chat Fallback

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.get_json(silent=True) or {}
    query = data.get('message', '').strip()
    chat_id = data.get('chat_id', '').strip()
    browser_id = (data.get('browser_id') or '').strip()
    ground_truth = data.get('ground_truth', [])
    intent = data.get('intent', '')

    if not query:
        return jsonify({'error': 'Empty message'}), 400

    try:
        req_start = time.time()

        # Keep /api/chat consistent with the browser_id-based ownership model
        # used by the other user endpoints, while preserving browser fallback.
        if browser_id:
            session['browser_id'] = browser_id
        else:
            if 'browser_id' not in session:
                session['browser_id'] = str(uuid.uuid4())
            browser_id = session['browser_id']

        if not chat_id:
            chat_id = conv.create_new_conversation("web", browser_id)
        elif not conv.is_conversation_owned_by_user(chat_id, "web", browser_id):
            return jsonify({'error': 'Unauthorized chat_id'}), 403

        history = conv.get_history(chat_id)
        history_for_llm = None if rag.is_role_query(query) else history
        result = rag.answer_query_with_history(query, conversation_history=history_for_llm, return_sources=True)

        if "time_ms" not in result:
            result["time_ms"] = int((time.time() - req_start) * 1000)

        conv.add_message(chat_id, "user", query)
        conv.add_message(chat_id, "assistant", result.get('answer', ''))

        # Log evaluasi otomatis
        log_eval_event(
            query,
            result,
            extra={
                "ground_truth": ground_truth,
                "intent": intent,
                "status": "success",
            },
        )

        return jsonify({
            'answer': result.get('answer', ''),
            'sources': result.get('sources', ''),
            'time_ms': result.get('time_ms', 0),
            'docs_count': len(result.get('retrieved_docs', [])),
            'model_used': _get_current_model(),
            'chat_id': chat_id,
        })

    except Exception as e:
        print(f"[Web] Error: {e}")
        log_eval_event(
            query,
            {
                "answer": "",
                "retrieved_docs": [],
                "time_ms": int((time.time() - req_start) * 1000) if 'req_start' in locals() else 0,
                "retrieval_ms": 0,
                "llm_ms": 0,
            },
            extra={
                "ground_truth": ground_truth,
                "intent": intent,
                "status": "error",
            },
        )
        return jsonify({'error': str(e)}), 500


# Config API

@app.route('/api/config', methods=['GET', 'POST'])
def config_api():
    if request.method == 'POST':
        if not _is_admin_logged_in():
            return jsonify({'error': 'Unauthorized'}), 401
        data = request.get_json(silent=True) or {}
        _apply_settings(data)

        # Build current state for saving
        save_data = {
            'provider': cfg.LLM_PROVIDER,
            'model': _get_current_model(),
            'temperature': _get_current_temperature(),
            'num_predict': _get_current_max_tokens(),
            'num_ctx': cfg.OLLAMA_NUM_CTX,
            'topk_retrieve': cfg.TOPK_RETRIEVE,
            'topk_rerank': cfg.TOPK_RERANK,
            'min_score': cfg.MIN_SCORE_THRESHOLD,
            'max_context': cfg.MAX_CONTEXT_CHARS,
            'semantic_weight': cfg.SEMANTIC_WEIGHT,
        }
        save_persistent_settings(save_data)

        print(f"[Web] Settings updated & saved:")
        print(f"      Provider: {cfg.LLM_PROVIDER} | Model: {_get_current_model()}")
        print(f"      Temp: {_get_current_temperature()} | MaxTokens: {_get_current_max_tokens()}")
        print(f"      TopK: {cfg.TOPK_RETRIEVE}/{cfg.TOPK_RERANK} | MinScore: {cfg.MIN_SCORE_THRESHOLD}")
        print(f"      Weights: Sem={cfg.SEMANTIC_WEIGHT} / Lex={cfg.LEXICAL_WEIGHT}")

        return jsonify({'status': 'ok', 'settings': save_data})

    # GET
    return jsonify({
        'provider': cfg.LLM_PROVIDER,
        'model': _get_current_model(),
        'temperature': _get_current_temperature(),
        'num_predict': _get_current_max_tokens(),
        'num_ctx': cfg.OLLAMA_NUM_CTX,
        'topk_retrieve': cfg.TOPK_RETRIEVE,
        'topk_rerank': cfg.TOPK_RERANK,
        'min_score': cfg.MIN_SCORE_THRESHOLD,
        'max_context': cfg.MAX_CONTEXT_CHARS,
        'semantic_weight': cfg.SEMANTIC_WEIGHT,
    })


@app.route('/api/stats', methods=['GET'])
@require_admin_api
def get_stats():
    corpus = getattr(rag, 'CORPUS', [])
    cache = getattr(rag, 'QUERY_CACHE', None)

    return jsonify({
        'total_docs': len(corpus),
        'cache_size': len(cache.cache) if cache else 0,
        'cache_max': cache.max_size if cache else 0,
    })


@app.route('/api/conversation/reset', methods=['POST'])
def reset_conversation():
    """Reset session."""
    try:
        data = request.get_json(silent=True) or {}
        chat_id = data.get('chat_id', '')
        browser_id = (data.get('browser_id') or '').strip()
        if chat_id:
            if not browser_id:
                return jsonify({'error': 'browser_id is required'}), 400
            if not conv.is_conversation_owned_by_user(chat_id, "web", browser_id):
                return jsonify({'error': 'Unauthorized'}), 403
            conv.clear_conversation(chat_id)
            return jsonify({'status': 'ok', 'message': 'Chat cleared'})
        return jsonify({'status': 'ok', 'message': 'No active chat'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# Document Management APIs

# Folder dokumen dan path output chunks (dari cfg)
_DOCUMENTS_DIR = cfg.DOCUMENTS_DIR
_DOCUMENT_CHUNKS_JSON = cfg.DOCUMENT_CHUNKS_JSON
_ALLOWED_EXTENSIONS = {'.pdf', '.docx', '.pptx', '.xlsx'}

# Status background ingest job
_ingest_status: dict = {
    'running': False,
    'message': 'Idle',
    'progress': 0,         # 0–100
    'last_result': None,   # 'ok' atau 'error'
    'last_error': '',
    'docs_count': 0,
}
_ingest_lock = threading.Lock()


def _run_ingest_background():
    """Jalankan ingest + rebuild index di background thread."""
    global _ingest_status

    # Pastikan preprocessing/ ada di sys.path agar ingest bisa import preprocess & chunking
    _prep_dir = str(Path(__file__).resolve().parents[2] / 'preprocessing')
    if _prep_dir not in sys.path:
        sys.path.insert(0, _prep_dir)

    with _ingest_lock:
        _ingest_status.update({'running': True, 'progress': 5, 'message': 'Memproses dokumen...', 'last_error': ''})

    try:
        from ingest_documents import (
            extract_pdf, extract_docx, extract_pptx, extract_xlsx, make_id
        )
        from preprocess import normalize_text
        from chunking import chunk_text_safe

        CHUNK_SIZE = 1400
        CHUNK_OVERLAP = 180
        MAX_CHUNKS_PER_DOC = 18

        _DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

        files = sorted(
            f for f in _DOCUMENTS_DIR.iterdir()
            if f.is_file() and f.suffix.lower() in _ALLOWED_EXTENSIONS
        )

        all_chunks = []
        total = max(len(files), 1)

        with _ingest_lock:
            _ingest_status.update({'message': f'Mengekstrak {len(files)} file...', 'progress': 10})

        for i, path in enumerate(files):
            ext = path.suffix.lower()
            try:
                if ext == '.pdf':
                    raw = extract_pdf(path)
                elif ext == '.docx':
                    raw = extract_docx(path)
                elif ext == '.pptx':
                    raw = extract_pptx(path)
                elif ext == '.xlsx':
                    raw = extract_xlsx(path)
                else:
                    continue

                if not raw.strip():
                    continue

                clean = normalize_text(raw)
                chunks = chunk_text_safe(clean, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, max_chunks=MAX_CHUNKS_PER_DOC)

                for idx, text in enumerate(chunks):
                    all_chunks.append({
                        'id': make_id(f'doc_{path.name}_{idx}', text),
                        'source': str(path),
                        'title': path.stem,
                        'chunk_index': idx,
                        'text': text,
                        'metadata': {
                            'type': 'document',
                            'ext': ext,
                            'file': path.name,
                        },
                    })
            except Exception as ex:
                print(f"[DocMgr] Gagal proses {path.name}: {ex}")

            pct = 10 + int((i + 1) / total * 50)
            with _ingest_lock:
                _ingest_status.update({'progress': pct, 'message': f'Mengekstrak ({i+1}/{len(files)})...'})

        # Simpan ke document_chunks.json
        _DOCUMENT_CHUNKS_JSON.parent.mkdir(parents=True, exist_ok=True)
        with open(_DOCUMENT_CHUNKS_JSON, 'w', encoding='utf-8') as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=2)

        with _ingest_lock:
            _ingest_status.update({'progress': 65, 'message': 'Membangun ulang index FAISS...'})

        # Rebuild FAISS index
        rag.build_index(force_rebuild=True)

        corpus_size = len(getattr(rag, 'CORPUS', []))
        with _ingest_lock:
            _ingest_status.update({
                'running': False,
                'progress': 100,
                'message': f'Selesai! {len(all_chunks)} chunk dari {len(files)} file diindeks.',
                'last_result': 'ok',
                'docs_count': corpus_size,
            })
        print(f"[DocMgr] ✓ Ingest selesai: {len(all_chunks)} chunks, {corpus_size} total corpus")

    except Exception as e:
        with _ingest_lock:
            _ingest_status.update({
                'running': False,
                'progress': 0,
                'message': f'Error: {e}',
                'last_result': 'error',
                'last_error': str(e),
            })
        print(f"[DocMgr] ✗ Ingest gagal: {e}")


@app.route('/documents')
@require_admin_page
def documents_page():
    """Halaman manajemen dokumen RAG."""
    return render_template('documents.html')


@app.route('/api/documents', methods=['GET'])
@require_admin_api
def list_documents():
    """List semua file dokumen di DOCUMENTS_DIR."""
    try:
        _DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        files = []
        for f in sorted(_DOCUMENTS_DIR.iterdir()):
            if f.is_file() and f.suffix.lower() in _ALLOWED_EXTENSIONS:
                stat = f.stat()
                files.append({
                    'name': f.name,
                    'size': stat.st_size,
                    'size_kb': round(stat.st_size / 1024, 1),
                    'ext': f.suffix.lower().lstrip('.'),
                    'modified': time.strftime('%Y-%m-%d %H:%M', time.localtime(stat.st_mtime)),
                })
        return jsonify({'status': 'ok', 'files': files, 'total': len(files)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/documents/upload', methods=['POST'])
@require_admin_api
def upload_document():
    """Upload dokumen baru, lalu trigger ingest di background."""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'Tidak ada file yang dikirim'}), 400

        file = request.files['file']
        if not file.filename:
            return jsonify({'error': 'Nama file kosong'}), 400

        ext = Path(file.filename).suffix.lower()
        if ext not in _ALLOWED_EXTENSIONS:
            return jsonify({'error': f'Tipe file tidak didukung. Gunakan: {", ".join(_ALLOWED_EXTENSIONS)}'}), 400

        # Sanitasi nama file
        safe_name = re.sub(r'[^\w\-. ]', '_', file.filename).strip()
        dest = _DOCUMENTS_DIR / safe_name
        _DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        file.save(str(dest))
        print(f"[DocMgr] File diunggah: {safe_name} ({dest.stat().st_size // 1024} KB)")

        # Trigger ingest di background jika tidak sedang berjalan
        with _ingest_lock:
            already_running = _ingest_status['running']

        if not already_running:
            t = threading.Thread(target=_run_ingest_background, daemon=True)
            t.start()

        return jsonify({'status': 'ok', 'message': f'File "{safe_name}" berhasil diunggah. Proses chunking dimulai...', 'filename': safe_name})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/documents/<path:filename>', methods=['DELETE'])
@require_admin_api
def delete_document(filename):
    """Hapus dokumen, lalu trigger re-ingest di background."""
    try:
        # Sanitasi: pastikan tidak ada path traversal
        safe_name = Path(filename).name
        target = _DOCUMENTS_DIR / safe_name

        if not target.exists():
            return jsonify({'error': 'File tidak ditemukan'}), 404

        if target.suffix.lower() not in _ALLOWED_EXTENSIONS:
            return jsonify({'error': 'File ini tidak dikelola oleh sistem'}), 400

        target.unlink()
        print(f"[DocMgr] File dihapus: {safe_name}")

        # Trigger re-ingest
        with _ingest_lock:
            already_running = _ingest_status['running']

        if not already_running:
            t = threading.Thread(target=_run_ingest_background, daemon=True)
            t.start()

        return jsonify({'status': 'ok', 'message': f'File "{safe_name}" dihapus. Proses re-ingest dimulai...'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/documents/status', methods=['GET'])
@require_admin_api
def ingest_status():
    """Polling status background ingest job."""
    with _ingest_lock:
        return jsonify(dict(_ingest_status))


# Server Management APIs

@app.route('/api/server/restart', methods=['POST'])
@require_admin_api
def restart_server():
    """Restart server process."""
    try:
        print("\n[Web] ⟳ Server restart requested from web UI...")

        def delayed_restart():
            import time as t
            t.sleep(0.5)
            try:
                # Restart current Python process regardless of debug mode.
                os.execv(sys.executable, [sys.executable, *sys.argv])
            except Exception as ex:
                print(f"[Web] Restart fallback (exit): {ex}")
                os._exit(0)

        threading.Thread(target=delayed_restart, daemon=True).start()
        return jsonify({'status': 'ok', 'message': 'Server sedang restart...'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/cache/rebuild', methods=['POST'])
@require_admin_api
def rebuild_cache():
    """Hapus embedding cache dan rebuild index."""
    try:
        print("\n[Web] Invalidating embedding cache...")

        cache_file = getattr(rag, 'EMBEDDINGS_CACHE_FILE', None)
        if cache_file and cache_file.exists():
            cache_file.unlink()
            print(f"[Web] Deleted cache: {cache_file}")
        else:
            print("[Web] No cache file found, will build fresh.")

        print("[Web] Rebuilding index...")
        rag.build_index(force_rebuild=True)

        corpus_size = len(getattr(rag, 'CORPUS', []))
        print(f"[Web] ✓ Index rebuilt! {corpus_size} documents indexed.")

        return jsonify({
            'status': 'ok',
            'message': f'Cache dihapus dan index dibangun ulang ({corpus_size} dokumen)',
            'total_docs': corpus_size
        })
    except Exception as e:
        print(f"[Web] ✗ Rebuild failed: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/eval/update_ground_truth', methods=['POST'])
@require_admin_api
def update_ground_truth():
    """
    Update ground_truth untuk log entry yang sudah ada di eval_logs.json.

    Request body:
    {
        "query": "Apa visi misi FTI?",       // atau gunakan "timestamp"
        "timestamp": "2026-02-14T04:07:36.665218",
        "ground_truth": ["doc_id_1", "doc_id_2", ...]
    }
    """
    try:
        data = request.get_json(silent=True) or {}
        query = data.get('query', '').strip()
        timestamp = data.get('timestamp', '').strip()
        ground_truth = data.get('ground_truth', [])

        if not ground_truth:
            return jsonify({'error': 'ground_truth is required'}), 400

        if not query and not timestamp:
            return jsonify({'error': 'Either query or timestamp is required'}), 400

        if not EVAL_LOG_JSON.exists():
            return jsonify({'error': 'Log file not found'}), 404

        with EVAL_LOG_JSON.open("r", encoding="utf-8") as f:
            logs = json.load(f)

        if not isinstance(logs, list):
            return jsonify({'error': 'Invalid log format'}), 500

        updated = False
        for log_entry in logs:
            match = False
            if timestamp and log_entry.get("timestamp") == timestamp:
                match = True
            elif query and log_entry.get("query", "").strip() == query:
                match = True

            if match:
                log_entry["ground_truth"] = ground_truth
                updated = True
                break

        if not updated:
            return jsonify({'error': 'Log entry not found'}), 404

        with EVAL_LOG_JSON.open("w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)
            f.flush()

        # Sinkronkan eval_labeled.json setelah update
        try:
            sync_labeled_from_logs(logs)
        except Exception as e:
            print(f"[EvalLog] Warning: gagal sync labeled setelah update_ground_truth: {e}")

        return jsonify({
            'status': 'ok',
            'message': 'Ground truth updated successfully',
            'updated_entry': {
                'query': query or timestamp,
                'ground_truth': ground_truth
            }
        })

    except Exception as e:
        print(f"[Eval] Error updating ground_truth: {e}")
        return jsonify({'error': str(e)}), 500


# Startup

def print_banner():
    print("\n" + "=" * 55)
    print("  FTI RAG Web Interface")
    print("=" * 55)
    print(f"  LLM Provider : {cfg.LLM_PROVIDER}")
    print(f"  LLM Model    : {_get_current_model()}")
    print(f"  Embed Provider: {cfg.EMBED_PROVIDER}")
    print(f"  Embed Model  : {cfg.EMBED_MODEL}")
    print(f"  Documents    : {len(rag.CORPUS)}")
    print(f"  URL          : http://localhost:5000")
    print(f"  Settings     : http://localhost:5000/settings")
    print("=" * 55)
    print("  Ready! Open the URL in your browser.")
    print("  Press Ctrl+C to stop\n")


if __name__ == '__main__':
    print("[Web] Initializing RAG system...")
    rag.initialize()
    print("[Web] RAG ready!")

    # Load persistent settings
    load_persistent_settings()

    print_banner()

    app.run(debug=False, host='0.0.0.0', port=5000)
