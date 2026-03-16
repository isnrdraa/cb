"""Callback Handlers"""
import logging
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ParseMode
from telegram.ext import ContextTypes

from telegram_formatter import format_markdownish_to_mdv2, trim_mdv2

logger = logging.getLogger(__name__)

# Constants
TELEGRAM_MAX_CHARS = 3500


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle callbacks."""
    query = update.callback_query
    await query.answer()

    if query.data.startswith("sources_"):
        # Sources button
        await _handle_sources_button(query, context)
    
    elif query.data == "ask_again":
        # Ask again button
        await _handle_ask_again_button(query)
    
    elif query.data.startswith("reset_conv_"):
        # Reset button
        await _handle_reset_conversation(query)


async def _handle_sources_button(query, context: ContextTypes.DEFAULT_TYPE):
    """Handle 'Sources'."""
    message_id = int(query.data.split("_")[1])
    data_key = f"query_{message_id}"
    
    if data_key in context.user_data:
        sources = context.user_data[data_key]["sources"]
        
        # Format
        formatted_sources = format_markdownish_to_mdv2(
            f"*Sumber Referensi:*\n\n{sources}"
        )
        formatted_sources = trim_mdv2(formatted_sources, TELEGRAM_MAX_CHARS)
        
        # Send new message
        await query.message.reply_text(
            formatted_sources,
            parse_mode=ParseMode.MARKDOWN_V2,
            disable_web_page_preview=True,
        )
        
        # Remove button
        keyboard = [[InlineKeyboardButton("💬 Bertanya Lagi", callback_data="ask_again")]]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        try:
            await query.edit_message_reply_markup(reply_markup=reply_markup)
        except Exception:
            pass
        
        # Cleanup
        # del context.user_data[data_key]
    else:
        await query.answer("Maaf, sumber referensi tidak tersedia lagi.", show_alert=True)


async def _handle_ask_again_button(query):
    """Handle 'Ask Again'."""
    await query.edit_message_reply_markup(reply_markup=None)
    await query.answer("Silakan kirim pertanyaan baru Anda! 😊")


async def _handle_reset_conversation(query):
    """Handle 'Reset'."""
    try:
        from rag import conversation as conv
        
        conversation_id = query.data.replace("reset_conv_", "")
        conv.clear_conversation(conversation_id)
        
        await query.edit_message_reply_markup(reply_markup=None)
        await query.answer("✅ Riwayat percakapan telah direset!", show_alert=True)
    except Exception as e:
        logger.error(f"Failed to reset conversation: {e}")
        await query.answer("Gagal mereset riwayat percakapan.", show_alert=True)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE):
    """Global error handler."""
    logger.error("Update %s caused error %s", update, context.error, exc_info=context.error)
    try:
        if update and getattr(update, "effective_message", None):
            await update.effective_message.reply_text(
                "Maaf, terjadi error di bot. Silakan coba lagi."
            )
    except Exception:
        pass
