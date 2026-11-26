"""Shared Telegram helpers for authorization, quiz delivery, and formatting."""

import asyncio
import html

from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup, Poll
from telegram.constants import ParseMode

from config import ALLOWED_USER_IDS
from models import PrelimsMCQ, ProcessedDocument


def is_authorized(user_id: int | None) -> bool:
    """Return True if ALLOWED_USER_IDS is empty or contains user_id."""
    if not ALLOWED_USER_IDS:
        return True
    return user_id in ALLOWED_USER_IDS


def format_summary_html(doc: ProcessedDocument, provider_used: str, saved_count: int) -> str:
    """Format a concise Telegram summary of saved GS notes and Mains questions."""
    by_paper: dict[str, list[str]] = {}
    mains_count = 0
    for t in doc.topics:
        by_paper.setdefault(t.gs_paper, []).append(t.title)
        if t.mains_question:
            mains_count += 1

    lines = [
        f"✅ <b>Processed:</b> {html.escape(doc.document_title)}",
        f"🤖 <b>AI:</b> {html.escape(provider_used)} | 🗂️ <b>Notes Saved:</b> {saved_count} | ✍️ <b>Mains Qs:</b> {mains_count}",
        "",
    ]
    for paper in ("GS1", "GS2", "GS3", "GS4", "Prelims"):
        titles = by_paper.get(paper)
        if not titles:
            continue
        lines.append(f"<b>{paper}</b> ({len(titles)})")
        for title in titles:
            lines.append(f"  • {html.escape(title)}")
    return "\n".join(lines)


async def send_long_html(bot: Bot, chat_id: int, text: str, limit: int = 3800) -> None:
    """Send HTML text split on line boundaries so large summaries never hit Telegram's 4096-char limit."""
    if len(text) <= limit:
        await bot.send_message(chat_id=chat_id, text=text, parse_mode=ParseMode.HTML)
        return
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in text.splitlines(keepends=True):
        if cur_len + len(line) > limit and cur:
            chunks.append("".join(cur))
            cur = []
            cur_len = 0
        cur.append(line)
        cur_len += len(line)
    if cur:
        chunks.append("".join(cur))
    for chunk in chunks:
        await bot.send_message(chat_id=chat_id, text=chunk, parse_mode=ParseMode.HTML)
        await asyncio.sleep(0.2)


async def send_mcqs_to_chat(
    bot: Bot,
    chat_id: int,
    mcqs: list[PrelimsMCQ],
    include_inline_buttons: bool = True,
) -> dict[int, PrelimsMCQ]:
    """
    Send MCQs as native Telegram Quiz Polls; fall back to HTML message (+ optional inline buttons)
    for long UPSC statement-based questions that exceed Telegram Poll limits.
    Returns a mapping of fallback question index -> PrelimsMCQ for callback handling.
    """
    labels = ["A", "B", "C", "D"]
    fallback_map: dict[int, PrelimsMCQ] = {}

    for idx, mcq in enumerate(mcqs, start=1):
        q_text = f"Q{idx} [{mcq.gs_paper}]. {mcq.question}"
        fits_poll = (
            len(q_text) <= 300
            and all(len(opt) <= 100 for opt in mcq.options)
            and len(mcq.explanation) <= 200
        )
        if fits_poll:
            await bot.send_poll(
                chat_id=chat_id,
                question=q_text,
                options=mcq.options,
                type=Poll.QUIZ,
                correct_option_id=mcq.correct_index,
                explanation=mcq.explanation or None,
                is_anonymous=False,
            )
        else:
            fallback_map[idx - 1] = mcq
            lines = [f"<b>Q{idx} [{html.escape(mcq.gs_paper)}].</b>\n{html.escape(mcq.question)}\n"]
            for opt_i, opt in enumerate(mcq.options):
                lines.append(f"<b>{labels[opt_i]})</b> {html.escape(opt)}")
            markup = None
            if include_inline_buttons:
                buttons = [
                    InlineKeyboardButton(labels[opt_i], callback_data=f"mcq:{idx - 1}:{opt_i}")
                    for opt_i in range(4)
                ]
                markup = InlineKeyboardMarkup([buttons])
            else:
                ans_l = labels[mcq.correct_index]
                lines.append(
                    f"\n<tg-spoiler><b>Answer:</b> {ans_l}) {html.escape(mcq.options[mcq.correct_index])}\n"
                    f"{html.escape(mcq.explanation)}</tg-spoiler>"
                )
            await bot.send_message(
                chat_id=chat_id,
                text="\n".join(lines),
                parse_mode=ParseMode.HTML,
                reply_markup=markup,
            )
        await asyncio.sleep(0.25)

    return fallback_map
