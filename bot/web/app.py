"""FTI RAG Web Interface - Flask Backend with Persistent Settings & Chat Sessions"""

import sys
import uuid
import time
import logging
import os
import hmac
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
from bot.web.services.settings_service import (
    apply_settings,
    get_current_max_tokens,
    get_current_model,
    get_current_model_safe,
    get_current_temperature,
    load_persistent_settings,
    save_persistent_settings,
)
from tools.eval_logging import sync_labeled_from_logs, EVAL_LOG_JSON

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


DEFAULT_SETTINGS = {
    'provider': cfg.LLM_PROVIDER,
    'model': get_current_model_safe(cfg),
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
    get_current_model=lambda: get_current_model(cfg),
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
    apply_settings=lambda settings: apply_settings(cfg, settings),
    save_persistent_settings=save_persistent_settings,
    get_current_model=lambda: get_current_model(cfg),
    get_current_temperature=lambda: get_current_temperature(cfg),
    get_current_max_tokens=lambda: get_current_max_tokens(cfg),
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

# Startup

def print_banner():
    print("\n" + "=" * 55)
    print("  FTI RAG Web Interface")
    print("=" * 55)
    for line in build_startup_summary(cfg, rag, lambda: get_current_model(cfg)):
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
    load_persistent_settings(cfg)

    print_banner()
    run_startup_checks()

    app.run(debug=False, host='0.0.0.0', port=5000)
