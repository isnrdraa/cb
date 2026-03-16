"""
FTI RAG Telegram Bot
Akses FTI RAG System via Telegram
"""
import os
import sys
import time
import logging
from pathlib import Path

from telegram import Update, BotCommand
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

# Import RAG system
import fti_rag as rag
import rag_config as cfg

# ============ LOGGING ============
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# ============ BOT TOKEN ============
# Get from environment variable or use placeholder
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_BOT_TOKEN_HERE")

if BOT_TOKEN == "YOUR_BOT_TOKEN_HERE":
    logger.warning("⚠️  BOT_TOKEN masih placeholder!")
    logger.warning("Set environment variable: TELEGRAM_BOT_TOKEN=your_token")
    logger.warning("Atau edit langsung di file ini (line 28)")

# ============ BOT HANDLERS ============

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /start command"""
    welcome_text = """
🤖 **Selamat datang di FTI RAG Bot!**

Saya adalah chatbot yang bisa menjawab pertanyaan tentang:
- Fakultas Teknologi Informasi (FTI) UKSW
- Program Studi di FTI
- Visi, Misi, Fasilitas
- Dokumen akademik (KUKM, jadwal, dll)

**Cara menggunakan:**
Kirim pertanyaan Anda, saya akan menjawab berdasarkan database resmi FTI.

**Perintah tersedia:**
/start - Tampilkan pesan ini
/help - Bantuan penggunaan
/stats - Statistik sistem
/cache_clear - Hapus cache query
/config - Info konfigurasi

**Contoh pertanyaan:**
• Apa visi misi FTI UKSW?
• Berapa program studi di FTI?
• Apa itu KUKM?
• Bagaimana sistem pembelajaran di FTI?

Silakan tanya apa saja! 😊
"""
    await update.message.reply_text(
        welcome_text,
        parse_mode=ParseMode.MARKDOWN
    )

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /help command"""
    help_text = """
📖 **BANTUAN - FTI RAG Bot**

**Cara bertanya:**
Kirim pertanyaan dalam bahasa Indonesia tentang FTI UKSW.

**Tips untuk jawaban terbaik:**
✓ Tanya spesifik (misal: "visi misi FTI" bukan cuma "FTI")
✓ Gunakan kata kunci yang jelas
✓ Satu pertanyaan per pesan

**Performance:**
⚡ Query pertama: 10-15 detik
⚡ Query berikutnya: 5-10 detik
⚡ Query yang sama: <1 detik (dari cache!)

**Perintah:**
/start - Pesan selamat datang
/help - Bantuan ini
/stats - Statistik sistem
/cache_clear - Hapus cache
/config - Info konfigurasi

**Masalah?**
Jika bot lambat atau error, coba:
1. Tunggu sebentar, model mungkin sedang loading
2. Ulangi pertanyaan
3. Gunakan /cache_clear jika stuck
"""
    await update.message.reply_text(
        help_text,
        parse_mode=ParseMode.MARKDOWN
    )

async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /stats command"""
    total_docs = len(rag.CORPUS)
    
    # Count by source
    sources = {}
    for doc in rag.CORPUS:
        src = doc.get("source", "unknown")
        sources[src] = sources.get(src, 0) + 1
    
    # Cache stats
    cache_info = ""
    if rag.QUERY_CACHE:
        cache_size = len(rag.QUERY_CACHE.cache)
        cache_max = rag.QUERY_CACHE.max_size
        cache_info = f"📦 Cache: {cache_size}/{cache_max} queries\n"
    
    stats_text = f"""
📊 **Statistik Sistem**

📚 Total dokumen: {total_docs}

📁 By source:
"""
    
    for src, count in sorted(sources.items(), key=lambda x: -x[1])[:10]:
        stats_text += f"  • {src}: {count}\n"
    
    stats_text += f"\n{cache_info}"
    stats_text += f"\n⚙️ Model: {cfg.OLLAMA_MODEL}"
    stats_text += f"\n🔍 Top-K: {cfg.TOPK_RERANK} dokumen"
    
    await update.message.reply_text(stats_text)

async def cache_clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /cache_clear command"""
    if rag.QUERY_CACHE:
        old_size = len(rag.QUERY_CACHE.cache)
        rag.QUERY_CACHE.clear()
        await update.message.reply_text(
            f"✅ Cache cleared! ({old_size} queries dihapus)"
        )
    else:
        await update.message.reply_text("ℹ️ Cache tidak diaktifkan")

async def config_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /config command"""
    config_text = f"""
⚙️ **Konfigurasi Sistem**

**LLM:**
• Provider: {cfg.LLM_PROVIDER.upper()}
• Model: {cfg.OLLAMA_MODEL}
• Context: {cfg.OLLAMA_NUM_CTX} tokens
• Max predict: {cfg.OLLAMA_NUM_PREDICT} tokens

**Retrieval:**
• Top-K retrieve: {cfg.TOPK_RETRIEVE}
• Top-K rerank: {cfg.TOPK_RERANK}
• Min score: {cfg.MIN_SCORE_THRESHOLD}
• Max context: {cfg.MAX_CONTEXT_CHARS} chars

**Features:**
• Query cache: {"✅" if cfg.ENABLE_QUERY_CACHE else "❌"}
• Performance log: {"✅" if cfg.ENABLE_PERFORMANCE_LOG else "❌"}

**Data:**
• FTI chunks: {cfg.FTI_CHUNKS_JSON.name}
• Doc chunks: {cfg.DOCUMENT_CHUNKS_JSON.name}
"""
    await update.message.reply_text(config_text)

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle text messages (queries)"""
    query = update.message.text.strip()
    
    if not query:
        return
    
    # Show typing indicator
    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id,
        action=ChatAction.TYPING
    )
    
    logger.info(f"Query from {update.effective_user.username or update.effective_user.id}: {query[:50]}")
    
    try:
        # Process query
        start_time = time.time()
        result = rag.answer_query(query)
        
        answer = result['answer']
        sources = result['sources']
        total_time = result['time_ms']
        cache_hit = result.get('cache_hit', False)
        
        # Format response
        response = answer
        
        # Add sources if available
        if sources:
            response += f"\n\n📚 {sources}"
        
        # Add performance info
        if cache_hit:
            perf_info = f"\n\n⚡ {total_time}ms [CACHED]"
        else:
            retrieval_time = result.get('retrieval_ms', 0)
            llm_time = result.get('llm_ms', 0)
            docs_count = len(result['retrieved_docs'])
            perf_info = f"\n\n⏱️ {total_time}ms (retrieval: {retrieval_time}ms, LLM: {llm_time}ms)\n📄 {docs_count} dokumen"
        
        response += perf_info
        
        # Send response (handle long messages)
        if len(response) > 4000:
            # Split into chunks
            chunks = []
            current = ""
            for line in response.split('\n'):
                if len(current) + len(line) + 1 > 4000:
                    chunks.append(current)
                    current = line
                else:
                    current += '\n' + line if current else line
            if current:
                chunks.append(current)
            
            # Send chunks
            for chunk in chunks:
                await update.message.reply_text(chunk)
        else:
            await update.message.reply_text(response)
        
        elapsed = time.time() - start_time
        logger.info(f"Response sent in {elapsed:.2f}s (query: {total_time}ms)")
    
    except Exception as e:
        logger.error(f"Error processing query: {e}", exc_info=True)
        await update.message.reply_text(
            f"❌ Maaf, terjadi error saat memproses pertanyaan.\n\n"
            f"Error: {str(e)[:200]}\n\n"
            f"Coba lagi atau hubungi admin."
        )

async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle errors"""
    logger.error(f"Update {update} caused error {context.error}", exc_info=context.error)
    
    if update and update.effective_message:
        await update.effective_message.reply_text(
            "❌ Terjadi error. Silakan coba lagi."
        )

# ============ MAIN ============

def main():
    """Run the bot"""
    # Check token
    if BOT_TOKEN == "YOUR_BOT_TOKEN_HERE" or not BOT_TOKEN:
        logger.error("❌ BOT_TOKEN tidak valid!")
        logger.error("Set environment variable: TELEGRAM_BOT_TOKEN=your_token")
        logger.error("Atau edit file telegram_bot.py line 28")
        sys.exit(1)
    
    # Initialize RAG system
    logger.info("Initializing RAG system...")
    try:
        rag.initialize()
        logger.info(f"✅ RAG system ready! {len(rag.CORPUS)} documents loaded")
    except Exception as e:
        logger.error(f"❌ Failed to initialize RAG: {e}")
        sys.exit(1)
    
    # Create application
    logger.info("Starting Telegram bot...")
    app = Application.builder().token(BOT_TOKEN).build()
    
    # Register commands
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("stats", stats_command))
    app.add_handler(CommandHandler("cache_clear", cache_clear_command))
    app.add_handler(CommandHandler("config", config_command))
    
    # Register message handler
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    # Register error handler
    app.add_error_handler(error_handler)
    
    # Set bot commands (for UI)
    async def post_init(application: Application):
        await application.bot.set_my_commands([
            BotCommand("start", "Mulai bot"),
            BotCommand("help", "Bantuan"),
            BotCommand("stats", "Statistik"),
            BotCommand("config", "Konfigurasi"),
            BotCommand("cache_clear", "Hapus cache"),
        ])
    
    app.post_init = post_init
    
    # Run bot
    logger.info("✅ Bot is running!")
    logger.info(f"Model: {cfg.OLLAMA_MODEL}")
    logger.info(f"Documents: {len(rag.CORPUS)}")
    logger.info("Press Ctrl+C to stop")
    
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\n👋 Bot stopped by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}", exc_info=True)
        sys.exit(1)

