"""One-shot batch runner for GitHub Actions (fetches pending Telegram updates, processes PDFs/quizzes, updates bot_state.json)."""

import argparse
import asyncio
import html
import json
import logging
from pathlib import Path

from telegram import Bot
from telegram.constants import ParseMode

from ai_processor import generate_quiz_from_notes, process_image_to_note, process_pdf_to_notes
from config import (
    ALLOWED_USER_IDS,
    AUTO_QUIZ_ON_PDF,
    CA_FOLDER_NAME,
    OBSIDIAN_VAULT_PATH,
    QUIZ_MODE,
    QUIZ_NUM_QUESTIONS,
    STATE_FILE,
    TELEGRAM_BOT_TOKEN,
    TEMP_DIR,
    validate_config,
)
from obsidian_writer import deduplicate_vault_notes, read_recent_notes, save_topic_notes, save_weekly_quiz
from pdf_extractor import (
    cleanup_temp_pdf,
    download_pdf_from_url,
    extract_pdf_image_blobs_with_pages,
    extract_pdf_toc_topics,
)
from telegram_utils import format_summary_html, is_authorized, send_long_html, send_mcqs_to_chat

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def _format_failure_msg(label: str, exc: Exception) -> str:
    err = str(exc)
    if "🕒" in err:
        return f"❌ Failed on {label}:\n<code>{html.escape(err)}</code>\n\n🔁 <b>Please re-send this item</b> after that time (failed items are not auto-retried)."
    return (
        f"❌ Failed on {label}: <code>{html.escape(err)}</code>\n\n"
        "🔁 <b>Please re-send this item in ~5–10 minutes</b> (failed items are not auto-retried)."
    )


def _load_state() -> dict:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            data.setdefault("processed_files", [])
            return data
        except Exception:
            pass
    return {"last_update_id": 0, "processed_files": []}


def _save_state(state: dict) -> None:
    if "processed_files" in state:
        state["processed_files"] = state["processed_files"][-100:]
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


async def _send_quiz(bot: Bot, chat_id: int, days: int = 7) -> None:
    notes_text = read_recent_notes(days=days)
    if not notes_text.strip():
        await bot.send_message(chat_id=chat_id, text=f"No Obsidian notes found in the last {days} day(s).")
        return

    mcqs, provider = generate_quiz_from_notes(notes_text, QUIZ_NUM_QUESTIONS)
    if not mcqs:
        await bot.send_message(chat_id=chat_id, text="⚠️ Could not generate MCQs from recent notes.")
        return

    if QUIZ_MODE in ("file", "both", "obsidian"):
        quiz_path = save_weekly_quiz(mcqs)
        await bot.send_message(
            chat_id=chat_id,
            text=(
                f"❓ <b>UPSC Prelims Quiz ({len(mcqs)} Qs)</b> via {html.escape(provider)}\n"
                f"📄 Saved: <code>{html.escape(quiz_path.name)}</code>"
            ),
            parse_mode=ParseMode.HTML,
        )

    if QUIZ_MODE in ("telegram", "both"):
        await send_mcqs_to_chat(bot, chat_id, mcqs, include_inline_buttons=False)


async def _process_pdf_inbox(bot: Bot) -> None:
    """Process any large PDFs (>20 MB) uploaded to <OBSIDIAN_VAULT_PATH>/_PDF_INBOX/ and delete after."""
    inbox_dir = OBSIDIAN_VAULT_PATH / "_PDF_INBOX"
    if not inbox_dir.exists():
        return
    pdfs = sorted(inbox_dir.glob("*.pdf"))
    if not pdfs:
        return

    logger.info("Found %d PDF(s) in _PDF_INBOX.", len(pdfs))
    for pdf_path in pdfs:
        try:
            blobs_with_pages = extract_pdf_image_blobs_with_pages(pdf_path)
            image_blobs = [(idx, ext, data) for idx, _p, ext, data in blobs_with_pages]
            _toc, monthly_label = extract_pdf_toc_topics(pdf_path)
            processed, provider = process_pdf_to_notes(
                pdf_path,
                image_blobs_with_pages=blobs_with_pages,
            )
            saved_paths = save_topic_notes(
                processed,
                pdf_path.name,
                image_blobs=image_blobs,
                monthly_label=monthly_label,
            )
            summary = format_summary_html(processed, provider, len(saved_paths))
            for uid in ALLOWED_USER_IDS:
                await send_long_html(bot, uid, summary)
                if AUTO_QUIZ_ON_PDF and processed.mcqs:
                    await send_mcqs_to_chat(bot, uid, processed.mcqs, include_inline_buttons=False)
        except Exception as exc:
            logger.exception("Inbox PDF processing failed for %s", pdf_path.name)
            for uid in ALLOWED_USER_IDS:
                await bot.send_message(
                    chat_id=uid,
                    text=_format_failure_msg(f"_PDF_INBOX/<b>{html.escape(pdf_path.name)}</b>", exc),
                    parse_mode=ParseMode.HTML,
                )
        finally:
            cleanup_temp_pdf(pdf_path)


async def run_batch(weekly_quiz: bool = False, dedup: bool = False, telegram_only: bool = False) -> None:
    validate_config()
    bot = Bot(token=TELEGRAM_BOT_TOKEN)
    state = _load_state()
    offset = int(state.get("last_update_id", 0)) + 1

    async with bot:
        updates = await bot.get_updates(offset=offset, timeout=10, allowed_updates=["message"])
        logger.info("Fetched %d pending Telegram update(s).", len(updates))

        for upd in updates:
            state["last_update_id"] = max(int(state.get("last_update_id", 0)), upd.update_id)
            msg = upd.message
            if not msg or not msg.from_user or not is_authorized(msg.from_user.id):
                continue

            chat_id = msg.chat_id
            text = (msg.text or "").strip()

            if msg.document and (
                (msg.document.file_name or "").lower().endswith(".pdf")
                or msg.document.mime_type == "application/pdf"
            ):
                filename = msg.document.file_name or "current_affairs.pdf"
                file_sig = f"{msg.document.file_unique_id}:{filename}:{msg.document.file_size}"
                name_size_sig = f"{filename}:{msg.document.file_size}"
                seen_sigs = set(state.get("processed_files", []))
                if file_sig in seen_sigs or name_size_sig in seen_sigs:
                    logger.info("Skipping duplicate PDF upload: %s", filename)
                    await bot.send_message(
                        chat_id=chat_id,
                        text=f"⏭️ Skipped duplicate PDF: <b>{html.escape(filename)}</b> (already processed).",
                        parse_mode=ParseMode.HTML,
                    )
                    continue

                pdf_path = TEMP_DIR / f"{msg.from_user.id}_{filename}"
                try:
                    tg_file = await msg.document.get_file()
                    await tg_file.download_to_drive(custom_path=str(pdf_path))
                    caption = msg.caption or ""
                    blobs_with_pages = extract_pdf_image_blobs_with_pages(pdf_path)
                    image_blobs = [(idx, ext, data) for idx, _p, ext, data in blobs_with_pages]
                    _toc, monthly_label = extract_pdf_toc_topics(pdf_path)
                    processed, provider = process_pdf_to_notes(
                        pdf_path,
                        caption=caption,
                        image_blobs_with_pages=blobs_with_pages,
                    )
                    saved_paths = save_topic_notes(
                        processed,
                        filename,
                        image_blobs=image_blobs,
                        monthly_label=monthly_label,
                    )
                    state.setdefault("processed_files", []).extend([file_sig, name_size_sig])
                    summary = format_summary_html(processed, provider, len(saved_paths))
                    await send_long_html(bot, chat_id, summary)
                    if AUTO_QUIZ_ON_PDF and processed.mcqs:
                        await send_mcqs_to_chat(bot, chat_id, processed.mcqs, include_inline_buttons=False)
                except Exception as exc:
                    logger.exception("Batch PDF processing failed for %s", filename)
                    await bot.send_message(
                        chat_id=chat_id,
                        text=_format_failure_msg(f"<b>{html.escape(filename)}</b>", exc),
                        parse_mode=ParseMode.HTML,
                    )
                finally:
                    cleanup_temp_pdf(pdf_path)

            elif msg.photo:
                try:
                    tg_file = await msg.photo[-1].get_file()
                    img_bytes = bytes(await tg_file.download_as_bytearray())
                    processed, provider = process_image_to_note(img_bytes, "image/jpeg", msg.caption or "")
                    saved_paths = save_topic_notes(
                        processed,
                        "Telegram Photo",
                        image_blobs=[(0, ".jpg", img_bytes)],
                    )
                    summary = format_summary_html(processed, provider, len(saved_paths))
                    await send_long_html(bot, chat_id, summary)
                    if AUTO_QUIZ_ON_PDF and processed.mcqs:
                        await send_mcqs_to_chat(bot, chat_id, processed.mcqs, include_inline_buttons=False)
                except Exception as exc:
                    logger.exception("Batch photo processing failed")
                    await bot.send_message(
                        chat_id=chat_id,
                        text=_format_failure_msg("photo", exc),
                        parse_mode=ParseMode.HTML,
                    )

            elif text.startswith("http://") or text.startswith("https://"):
                url = text.split()[0]
                pdf_path = TEMP_DIR / f"{msg.from_user.id}_url_ca.pdf"
                try:
                    pdf_path = download_pdf_from_url(url, TEMP_DIR, f"{msg.from_user.id}_url_ca.pdf")
                    blobs_with_pages = extract_pdf_image_blobs_with_pages(pdf_path)
                    image_blobs = [(idx, ext, data) for idx, _p, ext, data in blobs_with_pages]
                    processed, provider = process_pdf_to_notes(
                        pdf_path,
                        image_blobs_with_pages=blobs_with_pages,
                    )
                    saved_paths = save_topic_notes(processed, "Monthly CA Link", image_blobs=image_blobs)
                    summary = format_summary_html(processed, provider, len(saved_paths))
                    await send_long_html(bot, chat_id, summary)
                    if AUTO_QUIZ_ON_PDF and processed.mcqs:
                        await send_mcqs_to_chat(bot, chat_id, processed.mcqs, include_inline_buttons=False)
                except Exception as exc:
                    logger.exception("Batch URL PDF processing failed")
                    await bot.send_message(
                        chat_id=chat_id,
                        text=_format_failure_msg("PDF link", exc),
                        parse_mode=ParseMode.HTML,
                    )
                finally:
                    cleanup_temp_pdf(pdf_path)

            elif text.startswith("/quiz") or text.startswith("\\quiz"):
                parts = text.split()
                days = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 7
                await _send_quiz(bot, chat_id, days=max(1, min(60, days)))

            elif text.startswith("/status"):
                ca_dir = OBSIDIAN_VAULT_PATH / CA_FOLDER_NAME
                count = len(list(ca_dir.rglob("*.md"))) if ca_dir.exists() else 0
                await bot.send_message(
                    chat_id=chat_id,
                    text=f"☁️ Cloud batch mode active. Saved notes: <b>{count}</b>",
                    parse_mode=ParseMode.HTML,
                )

        if not telegram_only:
            await _process_pdf_inbox(bot)

        if dedup:
            merged = deduplicate_vault_notes()
            logger.info("Scheduled dedup merged %d duplicate pair(s).", len(merged))
            if merged:
                lines = ["🧹 <b>Daily Duplicate Check</b>", f"Merged {len(merged)} duplicate note(s):"]
                for kept, rem in merged:
                    lines.append(f"• <code>{html.escape(rem)}</code> → <b>{html.escape(kept)}</b>")
                msg_text = "\n".join(lines)
                for uid in ALLOWED_USER_IDS:
                    await bot.send_message(chat_id=uid, text=msg_text, parse_mode=ParseMode.HTML)

        if weekly_quiz:
            for uid in ALLOWED_USER_IDS:
                await _send_quiz(bot, uid, days=7)

    _save_state(state)
    logger.info("Batch run complete. last_update_id=%s", state["last_update_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description="UPSC CA Bot One-Shot Batch Runner")
    parser.add_argument("--weekly-quiz", action="store_true", help="Generate and send weekly Prelims quiz")
    parser.add_argument("--dedup", action="store_true", help="Run daily vault duplicate scan and merge")
    parser.add_argument("--telegram-only", action="store_true", help="Process only Telegram updates (skip _PDF_INBOX)")
    args = parser.parse_args()
    asyncio.run(run_batch(weekly_quiz=args.weekly_quiz, dedup=args.dedup, telegram_only=args.telegram_only))


if __name__ == "__main__":
    main()
