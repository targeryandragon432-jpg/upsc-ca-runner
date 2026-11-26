"""Always-on local Telegram polling bot for UPSC CSE Current Affairs -> Obsidian."""

import asyncio
import datetime as dt
import html
import logging
from zoneinfo import ZoneInfo

from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from ai_processor import generate_quiz_from_notes, process_image_to_note, process_pdf_to_notes
from config import (
    ALLOWED_USER_IDS,
    AUTO_QUIZ_ON_PDF,
    CA_FOLDER_NAME,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    MAX_PDF_SIZE_MB,
    OBSIDIAN_VAULT_PATH,
    QUIZ_DAY,
    QUIZ_MODE,
    QUIZ_NUM_QUESTIONS,
    QUIZ_TIME,
    TELEGRAM_BOT_TOKEN,
    TEMP_DIR,
    validate_config,
)
from obsidian_writer import read_recent_notes, save_topic_notes, save_weekly_quiz
from pdf_extractor import (
    cleanup_temp_pdf,
    download_pdf_from_url,
    extract_pdf_image_blobs_with_pages,
    extract_pdf_toc_topics,
    get_pdf_page_count,
)
from telegram_utils import format_summary_html, is_authorized, send_long_html, send_mcqs_to_chat

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
DAY_MAP = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update.effective_user.id if update.effective_user else None):
        await update.message.reply_text("⛔ Unauthorized user.")
        return
    msg = (
        "📚 <b>UPSC CSE Current Affairs → Obsidian Bot</b>\n\n"
        "Send any Current Affairs <b>PDF</b> (up to 20 MB) and I will:\n"
        "1. Read it with <b>Gemini</b> (Smart Hybrid PDF/batching + Groq fallback)\n"
        "2. Categorize topics into <b>GS1, GS2, GS3, GS4 &amp; Prelims</b> folders\n"
        "3. Generate <b>Prelims Pointers</b>, <b>Detailed Analysis</b> &amp; <b>Mains Practice Qs</b>\n"
        "4. Send <b>UPSC Prelims-style Statement MCQs</b> right here\n\n"
        "<b>Commands:</b>\n"
        "• /status — check vault, AI &amp; quiz config\n"
        "• /quiz <code>[days]</code> — generate Prelims quiz from last N days (default 7)\n"
        "• /help — show this help"
    )
    await update.message.reply_text(msg, parse_mode=ParseMode.HTML)


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await start_cmd(update, context)


async def status_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update.effective_user.id if update.effective_user else None):
        return
    ca_dir = OBSIDIAN_VAULT_PATH / CA_FOLDER_NAME
    note_count = len(list(ca_dir.rglob("*.md"))) if ca_dir.exists() else 0
    primary = f"Gemini ({GEMINI_MODEL})" if GEMINI_API_KEY else "Not set"
    fallback = f"Groq ({GROQ_MODEL})" if GROQ_API_KEY else "Disabled"
    msg = (
        "⚙️ <b>Bot Status</b>\n"
        f"• <b>Vault:</b> <code>{html.escape(str(OBSIDIAN_VAULT_PATH))}</code>\n"
        f"• <b>Saved Notes:</b> {note_count}\n"
        f"• <b>Primary AI:</b> {html.escape(primary)}\n"
        f"• <b>Fallback AI:</b> {html.escape(fallback)}\n"
        f"• <b>Weekly Quiz:</b> {QUIZ_DAY.upper()} {QUIZ_TIME} IST ({QUIZ_NUM_QUESTIONS} Qs, mode={QUIZ_MODE})"
    )
    await update.message.reply_text(msg, parse_mode=ParseMode.HTML)


async def handle_pdf(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    if not is_authorized(user.id if user else None):
        await update.message.reply_text("⛔ Unauthorized user.")
        return

    doc = update.message.document
    if not doc:
        return

    filename = doc.file_name or "current_affairs.pdf"
    if not filename.lower().endswith(".pdf") and doc.mime_type != "application/pdf":
        await update.message.reply_text("Please send a valid PDF file.")
        return

    if doc.file_size and doc.file_size > MAX_PDF_SIZE_MB * 1024 * 1024:
        await update.message.reply_text(
            f"⚠️ PDF exceeds Telegram's {MAX_PDF_SIZE_MB} MB bot download limit.\n"
            "Send a Google Drive or direct PDF link instead and I'll download & process the full PDF automatically!"
        )
        return

    name_size_sig = f"{filename}:{doc.file_size}"
    seen: set[str] = context.bot_data.setdefault("processed_files", set())
    if doc.file_unique_id in seen or name_size_sig in seen:
        await update.message.reply_text(
            f"⏭️ Skipped duplicate PDF: <b>{html.escape(filename)}</b> (already processed).",
            parse_mode=ParseMode.HTML,
        )
        return

    status_msg = await update.message.reply_text(f"📥 Downloading <b>{html.escape(filename)}</b>...", parse_mode=ParseMode.HTML)
    pdf_path = TEMP_DIR / f"{user.id}_{filename}"

    try:
        tg_file = await doc.get_file()
        await tg_file.download_to_drive(custom_path=str(pdf_path))
        pages = get_pdf_page_count(pdf_path)

        await status_msg.edit_text(
            f"🧠 Processing <b>{html.escape(filename)}</b> ({pages} pages) with UPSC CSE Syllabus mapping...",
            parse_mode=ParseMode.HTML,
        )
        await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)

        caption = update.message.caption or ""
        blobs_with_pages = await asyncio.to_thread(extract_pdf_image_blobs_with_pages, pdf_path)
        image_blobs = [(idx, ext, data) for idx, _p, ext, data in blobs_with_pages]
        _toc, monthly_label = await asyncio.to_thread(extract_pdf_toc_topics, pdf_path)
        processed, provider_used = await asyncio.to_thread(
            process_pdf_to_notes,
            pdf_path,
            caption,
            None,
            blobs_with_pages,
        )
        saved_paths = await asyncio.to_thread(
            save_topic_notes,
            processed,
            filename,
            None,
            None,
            None,
            image_blobs,
            monthly_label,
        )
        seen.update([doc.file_unique_id, name_size_sig])

        summary_html = format_summary_html(processed, provider_used, len(saved_paths))
        if len(summary_html) <= 3800:
            await status_msg.edit_text(summary_html, parse_mode=ParseMode.HTML)
        else:
            await status_msg.delete()
            await send_long_html(context.bot, update.effective_chat.id, summary_html)

        if AUTO_QUIZ_ON_PDF and processed.mcqs:
            await context.bot.send_message(
                chat_id=update.effective_chat.id,
                text=f"❓ <b>Prelims Practice MCQs ({len(processed.mcqs)})</b>",
                parse_mode=ParseMode.HTML,
            )
            fallback_map = await send_mcqs_to_chat(context.bot, update.effective_chat.id, processed.mcqs)
            context.user_data["mcq_fallback"] = fallback_map
    except Exception as exc:
        logger.exception("PDF processing failed")
        await status_msg.edit_text(
            f"❌ Error processing PDF: <code>{html.escape(str(exc))}</code>",
            parse_mode=ParseMode.HTML,
        )
    finally:
        cleanup_temp_pdf(pdf_path)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Process a forwarded/uploaded photo or infographic using Gemini Vision."""
    user = update.effective_user
    if not is_authorized(user.id if user else None) or not update.message.photo:
        return

    caption = update.message.caption or ""
    status_msg = await update.message.reply_text("🖼️ Reading image with Gemini Vision...")
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)

    try:
        largest = update.message.photo[-1]
        tg_file = await largest.get_file()
        img_bytes = bytes(await tg_file.download_as_bytearray())

        processed, provider_used = await asyncio.to_thread(
            process_image_to_note,
            img_bytes,
            "image/jpeg",
            caption,
        )
        image_blobs = [(0, ".jpg", img_bytes)]
        saved_paths = await asyncio.to_thread(
            save_topic_notes,
            processed,
            "Telegram Photo",
            None,
            None,
            None,
            image_blobs,
        )

        summary_html = format_summary_html(processed, provider_used, len(saved_paths))
        if len(summary_html) <= 3800:
            await status_msg.edit_text(summary_html, parse_mode=ParseMode.HTML)
        else:
            await status_msg.delete()
            await send_long_html(context.bot, update.effective_chat.id, summary_html)

        if AUTO_QUIZ_ON_PDF and processed.mcqs:
            await context.bot.send_message(
                chat_id=update.effective_chat.id,
                text=f"❓ <b>Prelims Practice MCQs ({len(processed.mcqs)})</b>",
                parse_mode=ParseMode.HTML,
            )
            fallback_map = await send_mcqs_to_chat(context.bot, update.effective_chat.id, processed.mcqs)
            context.user_data["mcq_fallback"] = fallback_map
    except Exception as exc:
        logger.exception("Photo processing failed")
        await status_msg.edit_text(
            f"❌ Error processing image: <code>{html.escape(str(exc))}</code>",
            parse_mode=ParseMode.HTML,
        )


async def _run_quiz_for_chat(
    chat_id: int,
    days: int,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    notes_text = await asyncio.to_thread(read_recent_notes, days)
    if not notes_text.strip():
        await context.bot.send_message(chat_id=chat_id, text=f"No Obsidian notes found in the last {days} day(s).")
        return

    status = await context.bot.send_message(
        chat_id=chat_id,
        text=f"⏳ Generating {QUIZ_NUM_QUESTIONS} UPSC Prelims MCQs from last {days} day(s) of notes...",
    )
    mcqs, provider = await asyncio.to_thread(generate_quiz_from_notes, notes_text, QUIZ_NUM_QUESTIONS)
    if not mcqs:
        await status.edit_text("⚠️ Could not generate MCQs from the available notes.")
        return

    if QUIZ_MODE in ("file", "both", "obsidian"):
        quiz_path = await asyncio.to_thread(save_weekly_quiz, mcqs)
        await status.edit_text(
            f"✅ Generated <b>{len(mcqs)} Prelims MCQs</b> via {html.escape(provider)}.\n"
            f"📄 Saved to Obsidian: <code>{html.escape(quiz_path.name)}</code>",
            parse_mode=ParseMode.HTML,
        )
    else:
        await status.edit_text(
            f"✅ Generated <b>{len(mcqs)} Prelims MCQs</b> via {html.escape(provider)}.",
            parse_mode=ParseMode.HTML,
        )

    if QUIZ_MODE in ("telegram", "both"):
        fallback_map = await send_mcqs_to_chat(context.bot, chat_id, mcqs)
        if context.user_data is not None:
            context.user_data["mcq_fallback"] = fallback_map


async def quiz_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update.effective_user.id if update.effective_user else None):
        return
    days = 7
    if context.args and context.args[0].isdigit():
        days = max(1, min(60, int(context.args[0])))
    await _run_quiz_for_chat(update.effective_chat.id, days, context)


async def handle_mcq_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    fallback_map = context.user_data.get("mcq_fallback", {})
    _, q_idx_s, opt_idx_s = query.data.split(":")
    mcq = fallback_map.get(int(q_idx_s))
    if not mcq:
        await query.answer("Quiz session expired. Run /quiz again.", show_alert=True)
        return
    opt_idx = int(opt_idx_s)
    labels = ["A", "B", "C", "D"]
    if opt_idx == mcq.correct_index:
        msg = f"✅ Correct ({labels[opt_idx]})! {mcq.explanation}"
    else:
        msg = f"❌ Wrong. Answer: {labels[mcq.correct_index]}. {mcq.explanation}"
    await query.answer(msg[:200], show_alert=True)


async def scheduled_weekly_quiz(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Sunday scheduled job to send weekly Prelims quiz to all allowed users."""
    for uid in ALLOWED_USER_IDS:
        try:
            await _run_quiz_for_chat(uid, 7, context)
        except Exception:
            logger.exception("Scheduled weekly quiz failed for user %s", uid)


async def handle_url(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Download and process a PDF from a direct URL or Google Drive link (bypasses 20 MB limit)."""
    user = update.effective_user
    if not is_authorized(user.id if user else None) or not update.message.text:
        return
    url = update.message.text.strip().split()[0]
    if not (url.startswith("http://") or url.startswith("https://")):
        return

    status_msg = await update.message.reply_text("🔗 Downloading PDF from link (bypasses 20 MB limit)...")
    pdf_path = TEMP_DIR / f"{user.id}_url_ca.pdf"
    try:
        pdf_path = await asyncio.to_thread(download_pdf_from_url, url, TEMP_DIR, f"{user.id}_url_ca.pdf")
        pages = get_pdf_page_count(pdf_path)
        await status_msg.edit_text(f"🧠 Processing downloaded PDF ({pages} pages) in 20-page batches...")
        blobs_with_pages = await asyncio.to_thread(extract_pdf_image_blobs_with_pages, pdf_path)
        image_blobs = [(idx, ext, data) for idx, _p, ext, data in blobs_with_pages]
        processed, provider_used = await asyncio.to_thread(
            process_pdf_to_notes,
            pdf_path,
            "",
            None,
            blobs_with_pages,
        )
        saved_paths = await asyncio.to_thread(
            save_topic_notes,
            processed,
            "Monthly CA Link",
            None,
            None,
            None,
            image_blobs,
        )
        summary_html = format_summary_html(processed, provider_used, len(saved_paths))
        if len(summary_html) <= 3800:
            await status_msg.edit_text(summary_html, parse_mode=ParseMode.HTML)
        else:
            await status_msg.delete()
            await send_long_html(context.bot, update.effective_chat.id, summary_html)
        if AUTO_QUIZ_ON_PDF and processed.mcqs:
            fallback_map = await send_mcqs_to_chat(context.bot, update.effective_chat.id, processed.mcqs)
            context.user_data["mcq_fallback"] = fallback_map
    except Exception as exc:
        logger.exception("URL PDF processing failed")
        await status_msg.edit_text(f"❌ Failed on PDF link: <code>{html.escape(str(exc))}</code>", parse_mode=ParseMode.HTML)
    finally:
        cleanup_temp_pdf(pdf_path)


def main() -> None:
    validate_config()
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("status", status_cmd))
    app.add_handler(CommandHandler("quiz", quiz_cmd))
    app.add_handler(MessageHandler(filters.Regex(r"^\\quiz(?:\s+\d+)?$"), quiz_cmd))
    app.add_handler(MessageHandler(filters.Document.PDF, handle_pdf))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND & filters.Regex(r"https?://"), handle_url))
    app.add_handler(CallbackQueryHandler(handle_mcq_callback, pattern=r"^mcq:"))

    if app.job_queue and ALLOWED_USER_IDS:
        hour, minute = (int(x) for x in QUIZ_TIME.split(":"))
        target_day = DAY_MAP.get(QUIZ_DAY, 6)
        app.job_queue.run_daily(
            scheduled_weekly_quiz,
            time=dt.time(hour=hour, minute=minute, tzinfo=IST),
            days=(target_day,),
            name="weekly_upsc_quiz",
        )
        logger.info("Scheduled weekly quiz for %s at %s IST.", QUIZ_DAY.upper(), QUIZ_TIME)

    logger.info("Local UPSC CA Bot running. Press Ctrl+C to stop.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
