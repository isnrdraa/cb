import os
import time
from io import BytesIO
from pathlib import Path
import tempfile
import db  # pastikan db.py bisa diimport
from pdf import pdf_to_chunking_json

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    filters,
)

from infiter_site import is_campus_query
import uksw_rag as core

try:
    import PyPDF2
except ImportError:
    PyPDF2 = None

try:
    import config
except ImportError:
    config = None

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()

if not TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN belum di-set di .env")


def _iter_config_urls() -> list[str]:
    """
    Kumpulkan semua URL dari config.* yang berbentuk string / list / tuple / dict.
    Tujuannya supaya nggak cuma BASE_URLS yang kepakai.
    """
    urls: set[str] = set()
    if not config:
        return []

    def _collect(val):
        if isinstance(val, str):
            v = val.strip()
            if v.startswith("http"):
                urls.add(v)
        elif isinstance(val, (list, tuple, set)):
            for x in val:
                _collect(x)
        elif isinstance(val, dict):
            for x in val.values():
                _collect(x)

    for name in dir(config):
        if name.startswith("_"):
            continue
        try:
            value = getattr(config, name)
        except Exception:
            continue
        _collect(value)

    return sorted(urls)


def _section_keyboard_from_docs(docs):
    secs = sorted({(d.get("section") or "").strip() for d in docs if d.get("section")})
    rows, row = [], []
    for s in secs:
        disp = s if len(s) <= 28 else s[:25] + "…"
        row.append(InlineKeyboardButton(disp, callback_data=f"sec::{s}"))
        if len(row) == 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    if not rows:
        rows = [[InlineKeyboardButton("(tidak ada section)", callback_data="noop")]]
    return InlineKeyboardMarkup(rows)


def _extract_text_from_pdf_bytes(data: bytes, max_chars: int = 8000) -> str:
    """
    Ekstrak teks sederhana dari PDF untuk dianalisis LLM.
    Memerlukan PyPDF2; kalau tidak terpasang, mengembalikan string kosong.
    """
    if PyPDF2 is None:
        return ""

    try:
        reader = PyPDF2.PdfReader(BytesIO(data))
    except Exception:
        return ""

    parts: list[str] = []
    total = 0
    for i, page in enumerate(reader.pages):
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        txt = txt.strip()
        if not txt:
            continue

        chunk = f"[Halaman {i+1}]\n{txt}"
        parts.append(chunk)
        total += len(chunk)
        if total >= max_chars:
            break

    return "\n\n".join(parts)[:max_chars]


async def safe_reply(message, text: str, chunk: int = 3500):
    text = text or ""
    for part in core.split_into_chunks(text, max_len=chunk):
        if not part:
            continue
        await message.reply_text(part)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Halo 👋\n"
        "Bot UKSW/FTI RAG siap.\n"
        "- Sumber utama: DB lokal (uksw_pages, fti_pages, fti_news + JSON)\n"
        "- Web fallback: pencarian web terarah (mis. via Gemini + Google Search jika diaktifkan)\n"
        "Perintah: /menu /reload"
    )


async def menu_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    kb = _section_keyboard_from_docs(core.DOCS_CACHE)
    await update.message.reply_text("Section yang tersedia:", reply_markup=kb)


async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    data = q.data or ""
    if data.startswith("sec::"):
        section = data.split("::", 1)[1]
        titles = [
            d.get("title")
            for d in core.DOCS_CACHE
            if (d.get("section") == section and d.get("title"))
        ][:12]
        msg = "Section: " + (section or "(kosong)") + "\n\n" + (
            "\n".join([f"- {t}" for t in titles]) if titles else "(tidak ada judul)"
        )
        await q.edit_message_text(msg)


async def reload_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id, action=ChatAction.TYPING
    )
    t0 = time.time()
    core.init_index_and_docs()
    dt = time.time() - t0
    await update.message.reply_text(
        f"Index dimuat ulang. Dokumen: {len(core.DOCS_CACHE)} (waktu {dt:.1f}s)"
    )


async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    qtext = (update.message.text or "").strip()
    if not qtext:
        return

    ql = qtext.lower()

    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id, action=ChatAction.TYPING
    )

    def _call_llm_ollama_first(prompt: str) -> str:
        """
        Helper: pakai Ollama dulu, kalau error dan ada Gemini, baru fallback ke Gemini.
        """
        try:
            return core.call_ollama_strict(prompt)
        except Exception as e:
            print(f"[llm] Ollama gagal, coba Gemini: {e}")
            if getattr(core, "GEMINI_API_KEY", ""):
                try:
                    return core.call_gemini(prompt)
                except Exception as e2:
                    print(f"[llm] Gemini juga gagal: {e2}")
                    return ""
            return ""

    try:
        campus_mode = is_campus_query(qtext)

        # 1) MODE KAMPUS: pakai DB lokal sebagai konteks, LLM jadi jawaban utama
        if campus_mode:
            ctxs = core.deep_retrieve(qtext, topn=core.TOPK_RERANK)

            if ctxs:
                use_llm = getattr(core, "USE_LLM_EXPLANATION", True)
                final_text = ""

                # 1.a) Jawaban utama: ringkasan alami dari LLM berbasis konteks DB
                if use_llm:
                    prompt = core.build_prompt_strict(
                        qtext,
                        ctxs,
                        ctx_limit=core.CTX_LIMIT_CHARS,
                    )
                    llm_ans = _call_llm_ollama_first(prompt)

                    marker = "Tidak ditemukan di konteks."
                    if llm_ans and not core.is_no_info_answer(llm_ans):
                        llm_ans = llm_ans.strip()
                        if marker in llm_ans and llm_ans != marker:
                            llm_ans = llm_ans.replace(marker, "").strip()
                        if llm_ans:
                            final_text = llm_ans

                # 1.b) Kalau LLM gagal atau dimatikan → fallback ke jawaban DB terformat
                if not final_text:
                    final_text = core.build_db_answer(
                        qtext,
                        ctxs,
                        max_sources=core.MAX_SOURCES,
                        max_chars_per_source=core.CTX_LIMIT_CHARS,
                    )

                # 1.c) Tambahkan daftar sumber singkat di bawah jawaban
                try:
                    src_lines = core.build_source_lines(
                        ctxs, max_sources=core.MAX_SOURCES
                    )
                except Exception:
                    src_lines = []

                if src_lines:
                    final_text = (
                        final_text.rstrip()
                        + "\n\nSumber:\n"
                        + "\n".join(src_lines)
                    )

                await safe_reply(update.message, final_text)
                return

            # 2) DB kampus kosong → coba web dulu
            if core.USE_WEB_FALLBACK:
                web_full = core.answer_from_web(qtext)
                # Jangan anggap "Tidak ditemukan..." sebagai jawaban sukses
                if web_full and "Tidak ditemukan informasi yang relevan di website resmi UKSW." not in web_full:
                    await safe_reply(update.message, web_full)
                    return

            # 3) DB & web zonk → LLM umum + disclaimer (OLLAMA dulu, Gemini fallback)
            prompt_gen = (
                "Pertanyaan berikut berkaitan dengan UKSW / FTI, tetapi tidak ditemukan di database lokal "
                "maupun hasil web yang relevan.\n"
                "Jawab sebaik mungkin berdasarkan pengetahuan umum, singkat, dan sertakan peringatan bahwa "
                "jawaban bukan berasal dari data resmi kampus.\n\n"
                f"Pertanyaan: {qtext}"
            )
            gen_ans = _call_llm_ollama_first(prompt_gen)
            gen_ans = (gen_ans or "").strip()
            if gen_ans:
                gen_ans += "\n\n(Disclaimer: Jawaban ini tidak berasal dari database lokal UKSW/FTI.)"
                await safe_reply(update.message, gen_ans)
            else:
                await update.message.reply_text(
                    "Maaf, saya tidak menemukan informasi yang relevan di data kampus maupun web."
                )
            return

        # 2) MODE NON-KAMPUS: langsung web / LLM umum
        if core.USE_WEB_FALLBACK:
            web_full = core.answer_from_web(qtext)
            if web_full and "Tidak ditemukan informasi yang relevan di website resmi UKSW." not in web_full:
                await safe_reply(update.message, web_full)
                return

        prompt_gen = (
            "Jawab pertanyaan berikut dengan pengetahuan umum yang akurat dan ringkas. "
            "Jika relevan, sertakan referensi atau contoh.\n\n"
            f"Pertanyaan: {qtext}"
        )
        gen_ans = _call_llm_ollama_first(prompt_gen)
        gen_ans = (gen_ans or "").strip()
        if gen_ans:
            await safe_reply(update.message, gen_ans)
        else:
            await update.message.reply_text(
                "Maaf, saya tidak menemukan informasi yang relevan."
            )

    except Exception as e:
        await update.message.reply_text(f"Error: {e}")

async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    doc = msg.document
    if not doc:
        return

    mime = (doc.mime_type or "").lower()
    filename = (doc.file_name or "upload.pdf")

    if "pdf" not in mime and not filename.lower().endswith(".pdf"):
        return

    file = await doc.get_file()
    pdf_bytes = await file.download_as_bytearray()

    # 1) Simpan sementara supaya loader gampang
    with tempfile.TemporaryDirectory() as td:
        pdf_path = str(Path(td) / filename)
        Path(pdf_path).write_bytes(bytes(pdf_bytes))

        # 2) PDF -> chunking json
        chunking_json_path = pdf_to_chunking_json(pdf_path, update.effective_chat.id, filename)

    # 3) Insert ke DB (tanpa truncate)
    doc_id = db.insert_pdf_from_chunking(
        chunking_json_path,
        chat_id=update.effective_chat.id
    )

    # 4) Rebuild index biar langsung bisa ditanya (cara simpel)
    core.init_index_and_docs()

    await msg.reply_text(
        f" PDF masuk RAG.\n"
        f"- JSON: {Path(chunking_json_path).name}\n"
        f"- doc_id: {doc_id}\n"
        f"Silakan tanya isi PDF sekarang."
    )

def main():
    # init index & cache sekali di awal
    core.init_index_and_docs()

    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("menu", menu_cmd))
    app.add_handler(CommandHandler("reload", reload_cmd))
    app.add_handler(CallbackQueryHandler(on_callback))
    # URUTAN penting: dokumen dulu, lalu foto, lalu teks
    app.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, chat))

    print(
        "Bot UKSW/FTI RAG hybrid jalan. Model primer:",
        core.PRIMARY_MODEL,
        "| Fallbacks:",
        core.FALLBACKS,
    )
    app.run_polling()

if __name__ == "__main__":
    main()
