# Telegram Bot

import os
import sys
import time
import logging
from pathlib import Path

from dotenv import load_dotenv
from telegram import Update, BotCommand, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    Application, CommandHandler, MessageHandler, 
    CallbackQueryHandler, ContextTypes, filters
)

# Env

from telegram_formatter import trim_mdv2, format_markdownish_to_mdv2
from rag import core as rag
from rag import config as cfg
from rag import conversation as conv
from bot import callbacks

# Logging
logger = logging.getLogger(__name__)

# Config
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_MAX_CHARS = int(os.getenv("TELEGRAM_MAX_CHARS", "3500"))

if not BOT_TOKEN:
    print("[ERROR] TELEGRAM_BOT_TOKEN not found in .env")
    sys.exit(1)

callbacks.TELEGRAM_MAX_CHARS = TELEGRAM_MAX_CHARS

# Logging Utils
def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")

def log_query(user: str, query: str, docs: int, timing: dict, cache_hit: bool):
    cache_label = "⚡ CACHE" if cache_hit else ""
    query_short = (query[:50] + "...") if len(query) > 50 else query
    
    print(f"\n[{time.strftime('%H:%M:%S')}] 💬 Query dari @{user}")
    print(f"    ├─ \"{query_short}\"")
    print(f"    ├─ Docs: {docs} | Retrieval: {timing['retrieval']}ms | LLM: {timing['llm']}ms")
    print(f"    └─ Total: {timing['total']}ms {cache_label}")

# Helper Utils
def get_current_model():
    """Get current LLM model based on provider"""
    if cfg.LLM_PROVIDER == 'api-isnrdra':
        return cfg.API_ISNRDRA_MODEL
    elif cfg.LLM_PROVIDER == 'openrouter':
        return cfg.OPENROUTER_MODEL
    elif cfg.LLM_PROVIDER == 'gemini':
        return cfg.GEMINI_MODEL
    return cfg.OLLAMA_MODEL

def print_banner(docs: int):
    print("\n" + "=" * 55)
    print("  FTI RAG Bot - Started")
    print("=" * 55)
    print(f"  LLM Provider  : {cfg.LLM_PROVIDER}")
    print(f"  LLM Model     : {get_current_model()}")
    print(f"  Embed Provider: {cfg.EMBED_PROVIDER}")
    print(f"  Embed Model   : {cfg.EMBED_MODEL}")
    print(f"  Documents     : {docs}")
    print(f"  Time          : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 55)
    print("  Ready! Waiting for messages...")
    print("  Press Ctrl+C to stop\n")

# Response Utils
NO_INFO_MARKERS = [
    "tidak tersedia dalam database saya",
    "tidak menemukan informasi yang relevan dalam database",
]

def apply_noinfo_guard(answer: str, sources: str, docs_count: int):
    if answer and any(m in answer.lower() for m in NO_INFO_MARKERS):
        return "Maaf, informasi tersebut tidak tersedia dalam database saya.", "", 0
    return answer, sources, docs_count

async def send_formatted(update: Update, text: str, reply_markup=None):
    formatted = trim_mdv2(format_markdownish_to_mdv2(text), TELEGRAM_MAX_CHARS)
    await update.message.reply_text(
        formatted,
        parse_mode=ParseMode.MARKDOWN_V2,
        disable_web_page_preview=True,
        reply_markup=reply_markup,
    )

# Commands
WELCOME_TEXT = """
## Selamat datang di FTI RAG Bot

Saya adalah chatbot yang bisa menjawab pertanyaan tentang:

- Fakultas Teknologi Informasi (FTI) UKSW
- Program studi di FTI
- Visi, misi, dan fasilitas
- Dokumen akademik (KUKM, jadwal, dll.)

**Cara menggunakan:**
Kirim pertanyaan Anda, saya akan menjawab berdasarkan database resmi FTI.

**Perintah:**
- /start  Tampilkan pesan ini
- /help   Bantuan penggunaan
- /stats  Statistik sistem
- /cache_clear  Hapus cache query
- /config Info konfigurasi singkat
"""

HELP_TEXT = """
## Bantuan FTI RAG Bot

**Cara bertanya:**
Kirim pertanyaan dalam bahasa Indonesia tentang FTI UKSW.

**Tips:**
- Tanya spesifik (misal: "visi misi FTI" bukan cuma "FTI")
- Gunakan kata kunci yang jelas
- Satu pertanyaan per pesan

**Perintah:**
- /start
- /help
- /stats
- /config
- /cache_clear
"""

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await send_formatted(update, WELCOME_TEXT)

async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await send_formatted(update, HELP_TEXT)

async def cmd_stats(update: Update, context: ContextTypes.DEFAULT_TYPE):
    corpus = rag.get_corpus_snapshot()
    sources_count = {}
    for doc in corpus:
        src = doc.get("source", "unknown")
        sources_count[src] = sources_count.get(src, 0) + 1

    lines = [
        "## Statistik Sistem",
        "",
        f"Total dokumen: {len(corpus)}",
        "",
        "**By source:**",
    ]
    for src, count in sorted(sources_count.items(), key=lambda x: -x[1])[:10]:
        lines.append(f"- {src}: {count}")

    cache = getattr(rag, "QUERY_CACHE", None)
    if cache:
        lines.extend(["", f"Cache: {len(cache.cache)}/{cache.max_size} queries"])

    lines.extend(["", f"LLM: {cfg.LLM_PROVIDER} / {get_current_model()}", f"Top-K rerank: {cfg.TOPK_RERANK}"])
    await send_formatted(update, "\n".join(lines))

async def cmd_cache_clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cache = getattr(rag, "QUERY_CACHE", None)
    if cache:
        old_size = len(cache.cache)
        cache.clear()
        await send_formatted(update, f"Cache cleared! ({old_size} queries dihapus)")
    else:
        await send_formatted(update, "Cache tidak diaktifkan.")

async def cmd_config(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = f"""## Konfigurasi Sistem

**LLM**
- Provider: {cfg.LLM_PROVIDER.upper()}
- Model: {get_current_model()}

**Embedding**
- Provider: {cfg.EMBED_PROVIDER.upper()}
- Model: {cfg.EMBED_MODEL}

**Retrieval**
- Top-K retrieve: {cfg.TOPK_RETRIEVE}
- Top-K rerank: {cfg.TOPK_RERANK}
- Min score: {cfg.MIN_SCORE_THRESHOLD}
- Max context (chars): {cfg.MAX_CONTEXT_CHARS}

**Fitur**
- Query cache: {'aktif' if cfg.ENABLE_QUERY_CACHE else 'nonaktif'}
"""
    await send_formatted(update, text)

# Messages
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return

    query = update.message.text.strip()
    if not query:
        return

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)
    user = update.effective_user.username or str(update.effective_user.id)
    chat_id = str(update.effective_chat.id)

    try:
        # Get or create conversation for this chat
        conversation_id = conv.get_or_create_conversation("telegram", chat_id)
        
        # Get conversation history
        history = conv.get_history(conversation_id)
        
        # Answer with history context
        result = rag.answer_query_with_history(query, conversation_history=history, return_sources=True)

        answer = (result.get("answer") or "").strip()
        sources = (result.get("sources") or "").strip()
        docs_count = len(result.get("retrieved_docs") or [])

        log_query(
            user=user,
            query=query,
            docs=docs_count,
            timing={
                "retrieval": result.get("retrieval_ms", 0),
                "llm": result.get("llm_ms", 0),
                "total": result.get("time_ms", 0),
            },
            cache_hit=False,
        )

        answer, sources, docs_count = apply_noinfo_guard(answer, sources, docs_count)
        
        # Save messages to conversation history
        conv.add_message(conversation_id, "user", query)
        conv.add_message(conversation_id, "assistant", answer)

        keyboard = []
        if sources and docs_count > 0:
            context.user_data[f"query_{update.message.message_id}"] = {
                "sources": sources,
                "query": query,
                "answer": answer,
            }
            keyboard.append([InlineKeyboardButton("📚 Lihat Sumber", callback_data=f"sources_{update.message.message_id}")])
        keyboard.append([InlineKeyboardButton("💬 Bertanya Lagi", callback_data="ask_again")])
        keyboard.append([InlineKeyboardButton("🗑️ Reset Chat", callback_data=f"reset_conv_{conversation_id}")])

        await send_formatted(update, answer, InlineKeyboardMarkup(keyboard))

    except Exception as e:
        log(f"❌ Error: {e}")
        logger.exception("Traceback:")
        await send_formatted(update, "Maaf, terjadi error saat memproses pertanyaan.\n\nCoba lagi beberapa saat lagi atau hubungi admin.")

# Bot Setup
BOT_COMMANDS = [
    BotCommand("start", "Mulai bot"),
    BotCommand("help", "Bantuan"),
    BotCommand("stats", "Statistik sistem"),
    BotCommand("config", "Konfigurasi RAG"),
    BotCommand("cache_clear", "Hapus cache query"),
]

def create_app() -> Application:
    app = Application.builder().token(BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("stats", cmd_stats))
    app.add_handler(CommandHandler("cache_clear", cmd_cache_clear))
    app.add_handler(CommandHandler("config", cmd_config))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_handler(CallbackQueryHandler(callbacks.handle_callback))
    app.add_error_handler(callbacks.error_handler)

    async def post_init(application: Application):
        await application.bot.set_my_commands(BOT_COMMANDS)
    
    app.post_init = post_init
    return app

def main():
    log("Initializing RAG system...")
    try:
        rag.initialize()
    except Exception as e:
        log(f"❌ Failed to initialize RAG: {e}")
        sys.exit(1)

    app = create_app()
    print_banner(docs=rag.get_corpus_size())
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Bot stopped by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)
