"""AI processing with Gemini (primary, native PDF) and Groq (automatic fallback)."""

import base64
import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import httpx
from google import genai
from google.genai import types
from groq import Groq

from config import (
    GEMINI_API_KEY,
    GEMINI_API_KEY_2,
    GEMINI_MODELS,
    GROQ_API_KEY,
    GROQ_MODEL,
    OBSIDIAN_VAULT_PATH,
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL,
    QUIZ_NUM_QUESTIONS,
)
from models import MainsQuestion, PrelimsMCQ, ProcessedDocument, QuizPack, TopicNote
from pdf_extractor import extract_pdf_text_batches, extract_pdf_toc_topics, split_pdf_batches
from obsidian_writer import _titles_are_similar
from syllabus import discover_vault_index_links, get_syllabus_reference, normalize_gs_paper

logger = logging.getLogger(__name__)


def detect_pdf_type(
    filename: str,
    caption: str = "",
    toc_count: int = 0,
) -> Literal["prelims_mcq", "monthly_digest", "daily_ca"]:
    """Detect whether a PDF is a Prelims MCQ compilation, a Monthly Digest, or a Daily CA PDF."""
    combined = f"{filename} {caption}".lower()
    if any(k in combined for k in ("mcq", "prelim bits", "pbca", "test series", "quiz")):
        return "prelims_mcq"
    if toc_count >= 10 or any(k in combined for k in ("digest", "monthly", "magazine", "pt365", "clippings", "freshlens", "sca ")):
        return "monthly_digest"
    return "daily_ca"


def _notes_prompt(
    filename: str,
    batch_label: str = "",
    caption: str = "",
    pdf_type: str = "daily_ca",
    num_images: int = 0,
) -> str:
    batch_note = f" ({batch_label})" if batch_label else ""
    syllabus_ref = get_syllabus_reference(OBSIDIAN_VAULT_PATH)
    vault_links = ", ".join(discover_vault_index_links(OBSIDIAN_VAULT_PATH))

    caption_block = ""
    if caption.strip():
        caption_block = (
            f"\nTELEGRAM CAPTION / TOPIC CHECKLIST (ensure every listed topic/tag is covered):\n"
            f"{caption.strip()}\n"
        )

    image_block = ""
    if num_images > 0:
        image_block = (
            "\nIMAGE MATCHING RULE:\n"
            "Attached are extracted news images labeled IMAGE_<n>. "
            "For each topic, inspect those images and put the exact matching integer index <n> "
            "in `image_indices` so each topic note embeds ONLY its own news image.\n"
        )

    if pdf_type == "prelims_mcq":
        type_rules = (
            "PRELIMS MCQ COMPILATION RULES:\n"
            "1. Extract ALL multiple-choice questions present in this PDF accurately into `mcqs` "
            "(keep each question <= 275 chars, each of the 4 options <= 90 chars, explanation <= 185 chars).\n"
            "2. Also extract the underlying high-yield topics into `topics` with `gs_paper`, `syllabus_topic`, "
            "`vault_links`, `prelims_pointers`, `detailed_analysis`, and a `mains_question` for any topic with Mains relevance.\n"
        )
    elif pdf_type == "monthly_digest":
        type_rules = (
            "MONTHLY DIGEST PDF RULES:\n"
            "1. Extract EVERY numbered/titled article in these pages (do not skip short items).\n"
            "2. Classify each into GS1, GS2, GS3, GS4, or Prelims based on UPSC CSE syllabus.\n"
            "3. Provide exact syllabus_topic, tags, matching vault_links, high-yield prelims_pointers, "
            "and thorough detailed_analysis.\n"
            "4. Include a UPSC mains_question (intro, body_points, way_forward) for analytical GS1-GS4 topics.\n"
            "5. Generate 3-5 UPSC Prelims-style MCQs from this batch.\n"
        )
    else:
        type_rules = (
            "DAILY CA / COLLAGE PDF RULES:\n"
            "1. Extract every distinct current affairs topic in this document (including every topic in the caption checklist).\n"
            "2. Classify each topic into exactly one gs_paper: 'GS1', 'GS2', 'GS3', 'GS4', or 'Prelims'.\n"
            "3. Provide exact UPSC CSE syllabus_topic, concise lowercase Obsidian tags, "
            "matching vault_links from the list above (1-3 exact names), 1-based page_numbers, "
            "and matching image_indices.\n"
            "4. Populate full UPSC CSE data: high-yield prelims_pointers, thorough detailed_analysis, "
            "and a realistic UPSC mains_question (intro, body_points, way_forward) for GS1-GS4 topics.\n"
            "5. Generate 5-8 UPSC Prelims-style MCQs (mix of 'Consider the following statements...' and conceptual). "
            "Keep each question <= 275 chars, each option <= 90 chars, explanation <= 185 chars.\n"
        )

    return (
        f"You are an expert UPSC Civil Services Examination (CSE) mentor and content analyst.\n"
        f"Analyze the attached Current Affairs PDF '{filename}'{batch_note} and extract structured, "
        f"high-yield UPSC CSE study material.\n\n"
        f"{syllabus_ref}\n\n"
        f"EXISTING VAULT INDEX NOTES (use exact matching names in vault_links):\n{vault_links}\n"
        f"{caption_block}"
        f"{image_block}\n"
        f"{type_rules}\n"
        "Stick strictly to facts in the PDF/images."
    )


def _quiz_prompt(notes_text: str, num_questions: int) -> str:
    return (
        "You are an expert UPSC CSE Prelims question setter.\n"
        f"Based ONLY on the Current Affairs notes below, generate {num_questions} high-yield "
        "UPSC Prelims-style MCQs.\n\n"
        "RULES:\n"
        "- Include a strong mix of statement-based MCQs ('Consider the following statements: 1. ... 2. ... "
        "Which of the above is/are correct?' or 'How many of the above statements are correct?') "
        "and direct conceptual MCQs.\n"
        "- Each MCQ MUST have exactly 4 options and correct_index (0-3).\n"
        "- Keep each question <= 275 chars, each option <= 90 chars, and each explanation <= 185 chars.\n"
        "- Tag each MCQ with its gs_paper ('GS1', 'GS2', 'GS3', 'GS4', or 'Prelims').\n\n"
        f"NOTES:\n{notes_text[:60000]}"
    )


def _sanitize_mcqs(mcqs: list[PrelimsMCQ]) -> list[PrelimsMCQ]:
    cleaned: list[PrelimsMCQ] = []
    for mcq in mcqs:
        opts = [o.strip() for o in mcq.options if o.strip()]
        if len(opts) < 4:
            continue
        idx = mcq.correct_index if 0 <= mcq.correct_index < 4 else 0
        cleaned.append(
            PrelimsMCQ(
                question=mcq.question.strip(),
                options=opts[:4],
                correct_index=idx,
                explanation=mcq.explanation.strip(),
                gs_paper=normalize_gs_paper(mcq.gs_paper),  # type: ignore[arg-type]
                question_type=mcq.question_type,
            )
        )
    return cleaned


def _sanitize_topics(topics: list[TopicNote]) -> list[TopicNote]:
    cleaned: list[TopicNote] = []
    for t in topics:
        t.gs_paper = normalize_gs_paper(t.gs_paper)  # type: ignore[assignment]
        cleaned.append(t)
    return cleaned


def _gemini_keys() -> list[tuple[str, str]]:
    """Return configured Gemini keys as [(label, key), ...]."""
    keys: list[tuple[str, str]] = []
    if GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here":
        keys.append(("Key1", GEMINI_API_KEY))
    if GEMINI_API_KEY_2 and GEMINI_API_KEY_2 != "your_second_gemini_api_key_here":
        keys.append(("Key2", GEMINI_API_KEY_2))
    return keys


_DISCOVERED_MODELS_CACHE: list[str] | None = None
_GEMINI_COOLDOWN_UNTIL: float = 0.0
_GROQ_COOLDOWN_UNTIL: float = 0.0


def _rank_gemini_models(model_names: list[str], limit: int = 5) -> list[str]:
    """Rank live Gemini generateContent models newest-first (preferring flash/flash-lite) and return top `limit`."""
    candidates: list[tuple[tuple[int, int, int], str]] = []
    for raw_name in model_names:
        name = raw_name.removeprefix("models/").strip()
        low = name.lower()
        if not low.startswith("gemini-"):
            continue
        if any(skip in low for skip in ("image", "tts", "audio", "embedding", "aqa", "robotics", "computer-use")):
            continue
        ver_m = re.match(r"^gemini-(\d+)(?:\.(\d+))?-(.+)$", low)
        if not ver_m:
            continue
        major = int(ver_m.group(1))
        minor = int(ver_m.group(2) or 0)
        variant = ver_m.group(3)
        # Only include standard flash / pro models (skip internal/paid codenames like argon/carbon/hydrogen/neon with 0 free quota)
        if variant == "flash":
            tier = 3
        elif "flash-lite" in variant or "flash" in variant:
            tier = 2
        elif "pro" in variant:
            tier = 1
        else:
            continue
        candidates.append(((major, minor, tier), name))

    candidates.sort(key=lambda item: item[0], reverse=True)
    ranked: list[str] = []
    for _score, name in candidates:
        if name not in ranked:
            ranked.append(name)
        if len(ranked) >= limit:
            break
    return ranked


def _get_live_gemini_models(client: genai.Client) -> list[str]:
    """Auto-discover the newest 5 live Gemini models, falling back to GEMINI_MODELS."""
    global _DISCOVERED_MODELS_CACHE
    if _DISCOVERED_MODELS_CACHE is not None:
        return _DISCOVERED_MODELS_CACHE
    try:
        names = [
            m.name
            for m in client.models.list()
            if getattr(m, "name", None) and "generateContent" in (getattr(m, "supported_actions", None) or [])
        ]
        discovered = _rank_gemini_models(names, limit=5)
        if discovered:
            logger.info("Auto-discovered top 5 Gemini models: %s", discovered)
            _DISCOVERED_MODELS_CACHE = discovered
            return discovered
    except Exception as exc:
        logger.warning("Could not auto-discover Gemini models (%s); using configured list.", exc)
    return GEMINI_MODELS


def _format_gemini_recovery_hint(exc: Exception) -> str:
    """Estimate when Gemini will be back up based on the error type (503 spike vs 429 quota)."""
    msg = str(exc)
    ist = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(ist)

    if "503" in msg or "UNAVAILABLE" in msg:
        est = (now_ist + timedelta(minutes=5)).strftime("%H:%M IST")
        return f"Temporary Gemini high-demand spike (503). Usually recovers in ~2-5 mins (around {est})."

    if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
        delay_m = re.search(r"retry(?:Delay| in)\D+(\d+)\s*s", msg, flags=re.IGNORECASE)
        if delay_m:
            secs = int(delay_m.group(1))
            est = (now_ist + timedelta(seconds=secs)).strftime("%H:%M:%S IST")
            return f"Gemini rate limit (429). Retry after ~{secs}s (around {est})."
        # Daily free-tier quota resets at 00:00 UTC = 05:30 IST
        next_reset_utc = (datetime.now(timezone.utc) + timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        reset_ist = next_reset_utc.astimezone(ist).strftime("%d %b %H:%M IST")
        return f"Gemini daily quota exhausted (429). Daily quota resets at {reset_ist} (00:00 UTC)."

    est = (now_ist + timedelta(minutes=10)).strftime("%H:%M IST")
    return f"Gemini temporarily unavailable. Please retry after ~10 mins (around {est})."


def _call_gemini_with_cascade(contents: list[object] | str, schema: type, temperature: float) -> tuple[str, str]:
    """Try Key1 across top 5 live Gemini models, then Key2 across top 5 live Gemini models."""
    global _GEMINI_COOLDOWN_UNTIL
    if time.monotonic() < _GEMINI_COOLDOWN_UNTIL:
        raise RuntimeError("Gemini in 15-min cooldown after recent exhaustion; using fallback.")
    keys = _gemini_keys()
    if not keys:
        raise RuntimeError("No GEMINI_API_KEY configured.")

    last_exc: Exception | None = None
    for key_label, api_key in keys:
        client = genai.Client(api_key=api_key)
        models_to_try = _get_live_gemini_models(client)
        for model_name in models_to_try:
            for attempt in range(2):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=schema,
                            temperature=temperature,
                        ),
                    )
                    if response.text:
                        return response.text, f"Gemini {key_label} ({model_name})"
                    raise RuntimeError("Empty response from Gemini.")
                except Exception as exc:
                    logger.warning("Gemini %s / %s (try %d) failed: %s", key_label, model_name, attempt + 1, exc)
                    last_exc = exc
                    if "503" in str(exc) and attempt == 0:
                        time.sleep(5.0)
                        continue
                    break

    _GEMINI_COOLDOWN_UNTIL = time.monotonic() + 900.0
    raise RuntimeError(f"All Gemini keys and models failed: {last_exc}")


def _call_gemini_pdf(
    pdf_bytes: bytes,
    prompt: str,
    schema: type,
    image_blobs: list[tuple[int, str, bytes]] | None = None,
) -> tuple[str, str]:
    contents: list[object] = [
        types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
    ]
    if image_blobs:
        mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".png": "image/png"}
        for idx, ext, data in image_blobs:
            contents.append(f"IMAGE_{idx}:")
            contents.append(types.Part.from_bytes(data=data, mime_type=mime_map.get(ext, "image/png")))
    contents.append(prompt)
    return _call_gemini_with_cascade(
        contents=contents,
        schema=schema,
        temperature=0.25,
    )


def _call_gemini_text(prompt: str, schema: type) -> tuple[str, str]:
    return _call_gemini_with_cascade(contents=prompt, schema=schema, temperature=0.3)


def _call_groq_json(prompt: str, schema: type) -> str:
    global _GROQ_COOLDOWN_UNTIL
    if time.monotonic() < _GROQ_COOLDOWN_UNTIL:
        raise RuntimeError("Groq in 15-min cooldown after recent exhaustion; using OpenRouter.")
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        raise RuntimeError("GROQ_API_KEY is not configured for fallback.")
    client = Groq(api_key=GROQ_API_KEY)
    schema_json = json.dumps(schema.model_json_schema(), separators=(",", ":"))
    groq_models = list(dict.fromkeys([GROQ_MODEL, "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]))
    last_exc: Exception | None = None
    for g_model in groq_models:
        try:
            completion = client.chat.completions.create(
                model=g_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Respond ONLY with valid JSON matching this JSON Schema:\n"
                            f"{schema_json}"
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.25,
            )
            content = completion.choices[0].message.content
            if content:
                return content
        except Exception as exc:
            logger.warning("Groq model %s failed: %s", g_model, exc)
            last_exc = exc
    _GROQ_COOLDOWN_UNTIL = time.monotonic() + 900.0
    raise RuntimeError(f"All Groq fallback models failed: {last_exc}")


def _call_openrouter_json(
    prompt: str,
    schema: type,
    image_bytes: bytes | None = None,
    mime_type: str = "image/jpeg",
) -> str:
    """Call OpenRouter free-tier models (supports both text and vision) returning JSON matching `schema`."""
    if not OPENROUTER_API_KEY or OPENROUTER_API_KEY == "your_openrouter_api_key_here":
        raise RuntimeError("OPENROUTER_API_KEY is not configured for fallback.")

    schema_json = json.dumps(schema.model_json_schema(), separators=(",", ":"))
    system_msg = f"Respond ONLY with valid JSON matching this JSON Schema:\n{schema_json}"

    if image_bytes is not None:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        user_content: object = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
        ]
        models_to_try = list(dict.fromkeys([
            "nvidia/nemotron-nano-12b-v2-vl:free",
            "google/gemma-4-31b-it:free",
            OPENROUTER_MODEL,
        ]))
    else:
        user_content = prompt
        models_to_try = list(dict.fromkeys([
            OPENROUTER_MODEL,
            "nvidia/nemotron-3-ultra-550b-a55b:free",
            "google/gemma-4-31b-it:free",
        ]))

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    last_exc: Exception | None = None
    with httpx.Client(timeout=90.0) as client:
        for or_model in models_to_try:
            try:
                payload = {
                    "model": or_model,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_content},
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.25,
                }
                resp = client.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                if content:
                    return content
            except Exception as exc:
                logger.warning("OpenRouter model %s failed: %s", or_model, exc)
                last_exc = exc
    raise RuntimeError(f"All OpenRouter fallback models failed: {last_exc}")


def extract_caption_topics(caption: str) -> list[str]:
    """Extract bulleted topic names from a Telegram caption checklist."""
    topics: list[str] = []
    for line in (caption or "").splitlines():
        m = re.match(r"^\s*[-*•]\s*(.+)$", line)
        if m:
            item = m.group(1).strip()
            if item and len(item) >= 2:
                topics.append(item)
    return topics


def find_missing_caption_topics(caption_topics: list[str], extracted_topics: list[TopicNote]) -> list[str]:
    """Return caption topics that do not appear to be covered in extracted_topics."""
    if not caption_topics:
        return []
    corpus = " ".join(
        f"{t.title} {' '.join(t.prelims_pointers)} {' '.join(t.detailed_analysis)}".lower()
        for t in extracted_topics
    )
    missing: list[str] = []
    for item in caption_topics:
        tokens = [w for w in re.findall(r"[a-z0-9]+", item.lower()) if len(w) >= 3]
        if not tokens:
            if item.lower() not in corpus:
                missing.append(item)
            continue
        matched = sum(1 for tok in tokens if tok in corpus)
        # Require both tokens for 2-word items (avoids false positives like 'rate' matching 'repo rate')
        needed = 1 if len(tokens) <= 1 else max(2, (len(tokens) + 1) // 2)
        if matched < needed:
            missing.append(item)
    return missing


def deduplicate_topics(topics: list[TopicNote]) -> list[TopicNote]:
    """Merge almost-identical/most-similar TopicNote entries while retaining unique data and avoiding repetition."""
    from obsidian_writer import _is_near_duplicate_line, _title_similarity_score

    merged: list[TopicNote] = []
    for topic in topics:
        best_score = 0.0
        match: TopicNote | None = None
        for m in merged:
            score = 1.0 if m.title.lower() == topic.title.lower() else _title_similarity_score(m.title, topic.title)
            if score > best_score:
                best_score = score
                match = m
        if match is None:
            merged.append(topic)
            continue

        match.tags = list(dict.fromkeys(match.tags + topic.tags))
        match.vault_links = list(dict.fromkeys(match.vault_links + topic.vault_links))
        match.page_numbers = list(dict.fromkeys(match.page_numbers + topic.page_numbers))
        match.image_indices = list(dict.fromkeys(match.image_indices + topic.image_indices))
        for pt in topic.prelims_pointers:
            if not _is_near_duplicate_line(pt, match.prelims_pointers):
                match.prelims_pointers.append(pt)
        for pt in topic.detailed_analysis:
            if not _is_near_duplicate_line(pt, match.detailed_analysis):
                match.detailed_analysis.append(pt)
        if match.mains_question is None and topic.mains_question is not None:
            match.mains_question = topic.mains_question
        elif match.mains_question is not None and topic.mains_question is not None:
            if not _is_near_duplicate_line(topic.mains_question.question, [match.mains_question.question]):
                for pt in topic.mains_question.body_points + topic.mains_question.way_forward:
                    if not _is_near_duplicate_line(pt, match.detailed_analysis):
                        match.detailed_analysis.append(pt)
    return merged


def process_pdf_to_notes(
    pdf_path: Path,
    caption: str = "",
    image_blobs: list[tuple[int, str, bytes]] | None = None,
    image_blobs_with_pages: list[tuple[int, int, str, bytes]] | None = None,
) -> tuple[ProcessedDocument, str]:
    """
    Process a PDF using Smart Hybrid 5-page batching + Gemini (primary) with Groq fallback,
    plus a targeted follow-up pass for any caption checklist topics missed in the first pass.
    Returns (ProcessedDocument, provider_used).
    """
    toc_topics, _month_label = extract_pdf_toc_topics(pdf_path)
    pdf_type = detect_pdf_type(pdf_path.name, caption, toc_count=len(toc_topics))
    batches = split_pdf_batches(pdf_path)
    all_topics: list[TopicNote] = []
    all_mcqs: list[PrelimsMCQ] = []
    doc_title = pdf_path.stem
    provider_used = "Gemini"

    try:
        total = len(batches)
        for idx, (start_p, end_p, pdf_bytes) in enumerate(batches, start=1):
            if idx > 1:
                time.sleep(2.0)  # Gentle pacing between batches for free-tier RPM
            label = f"Pages {start_p}-{end_p}, Batch {idx}/{total}" if total > 1 else ""

            if image_blobs_with_pages is not None:
                blobs_for_call = [
                    (img_i, ext, data)
                    for img_i, page_n, ext, data in image_blobs_with_pages
                    if start_p <= page_n <= end_p
                ][:15]
            else:
                blobs_for_call = image_blobs if total == 1 else None

            prompt = _notes_prompt(
                pdf_path.name,
                batch_label=label,
                caption=caption,
                pdf_type=pdf_type,
                num_images=len(blobs_for_call) if blobs_for_call else 0,
            )
            raw, provider_used = _call_gemini_pdf(pdf_bytes, prompt, ProcessedDocument, image_blobs=blobs_for_call)
            parsed = ProcessedDocument.model_validate_json(raw)
            if idx == 1 and parsed.document_title:
                doc_title = parsed.document_title
            all_topics.extend(_sanitize_topics(parsed.topics))
            all_mcqs.extend(_sanitize_mcqs(parsed.mcqs))

        # Targeted follow-up pass for any TOC or caption checklist items missed due to output length
        master_checklist = list(dict.fromkeys(toc_topics + extract_caption_topics(caption)))
        missing = find_missing_caption_topics(master_checklist, all_topics)
        if missing:
            logger.info("Running follow-up pass for %d missed TOC/caption topic(s): %s", len(missing), missing[:15])
            raw_pdf = pdf_path.read_bytes()
            if len(raw_pdf) <= 18 * 1024 * 1024:
                for i in range(0, len(missing), 12):
                    chunk_missing = missing[i : i + 12]
                    followup_prompt = (
                        f"{_notes_prompt(pdf_path.name, batch_label='Missing Topics Pass', pdf_type=pdf_type)}\n\n"
                        "CRITICAL: Extract ONLY the following topics that were missed in the previous pass "
                        "(skip topics already covered):\n"
                        + "\n".join(f"- {m}" for m in chunk_missing)
                    )
                    try:
                        time.sleep(2.0)
                        raw_fu, _ = _call_gemini_pdf(raw_pdf, followup_prompt, ProcessedDocument)
                        parsed_fu = ProcessedDocument.model_validate_json(raw_fu)
                        all_topics.extend(_sanitize_topics(parsed_fu.topics))
                    except Exception as fu_exc:
                        logger.warning("Follow-up pass failed for %s: %s", chunk_missing, fu_exc)

    except Exception as gemini_exc:
        logger.warning("Gemini failed (%s); falling back to Groq.", gemini_exc)
        provider_used = "Groq (fallback)"
        text_chunks = extract_pdf_text_batches(pdf_path, max_chars=7_000)
        if not text_chunks:
            recovery_hint = _format_gemini_recovery_hint(gemini_exc)
            raise RuntimeError(
                "⚠️ Scanned/image-only PDF detected (no extractable text for Groq fallback), "
                f"and Gemini is currently unavailable.\n🕒 {recovery_hint}"
            ) from gemini_exc

        all_topics = []
        all_mcqs = []
        for idx, chunk in enumerate(text_chunks, start=1):
            if idx > 1:
                time.sleep(3.0)
            label = f"Text Chunk {idx}/{len(text_chunks)}"
            prompt = f"{_notes_prompt(pdf_path.name, batch_label=label, caption=caption, pdf_type=pdf_type)}\n\nDOCUMENT TEXT:\n{chunk}"
            try:
                raw = _call_groq_json(prompt, ProcessedDocument)
            except Exception as groq_exc:
                logger.warning("Groq failed (%s); falling back to OpenRouter.", groq_exc)
                provider_used = "OpenRouter (fallback)"
                raw = _call_openrouter_json(prompt, ProcessedDocument)
            parsed = ProcessedDocument.model_validate_json(raw)
            if idx == 1 and parsed.document_title:
                doc_title = parsed.document_title
            all_topics.extend(_sanitize_topics(parsed.topics))
            all_mcqs.extend(_sanitize_mcqs(parsed.mcqs))

    return ProcessedDocument(
        document_title=doc_title,
        topics=deduplicate_topics(all_topics),
        mcqs=all_mcqs,
    ), provider_used


def process_image_to_note(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    caption: str = "",
) -> tuple[ProcessedDocument, str]:
    """Process a Telegram photo/infographic using Gemini Vision into a full UPSC CSE note + MCQs."""
    syllabus_ref = get_syllabus_reference(OBSIDIAN_VAULT_PATH)
    vault_links = ", ".join(discover_vault_index_links(OBSIDIAN_VAULT_PATH))
    cap_info = f"\nUSER CAPTION / HASHTAGS (honor these tags & GS paper hints):\n{caption.strip()}\n" if caption.strip() else ""

    prompt = (
        "You are an expert UPSC CSE mentor. Read ALL text, diagrams, tables, and facts from the attached image "
        "and convert it into a comprehensive UPSC CSE study note.\n\n"
        f"{syllabus_ref}\n\n"
        f"EXISTING VAULT INDEX NOTES (use exact matching names in vault_links):\n{vault_links}\n"
        f"{cap_info}\n"
        "RULES:\n"
        "1. Create 1 (or more if multiple distinct news items) TopicNote with a clean title, gs_paper ('GS1'-'GS4' or 'Prelims'), "
        "syllabus_topic, tags, vault_links, prelims_pointers, detailed_analysis, and a mains_question (for GS1-GS4 topics).\n"
        "2. Set image_indices to [0] so this image is embedded in the note.\n"
        "3. Generate 2-4 UPSC Prelims-style MCQs (<= 275 char question, <= 90 char options, <= 185 char explanation).\n"
    )
    try:
        raw, provider_used = _call_gemini_with_cascade(
            contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime_type), prompt],
            schema=ProcessedDocument,
            temperature=0.25,
        )
    except Exception as gemini_exc:
        logger.warning("Gemini Vision failed (%s); trying OpenRouter Vision fallback.", gemini_exc)
        try:
            provider_used = "OpenRouter Vision (fallback)"
            raw = _call_openrouter_json(prompt, ProcessedDocument, image_bytes=image_bytes, mime_type=mime_type)
        except Exception as or_exc:
            if len(caption.strip()) >= 40:
                logger.warning("OpenRouter Vision failed (%s); falling back to Groq caption.", or_exc)
                provider_used = "Groq (caption fallback)"
                raw = _call_groq_json(prompt, ProcessedDocument)
            else:
                raise RuntimeError(
                    f"Gemini Vision & OpenRouter Vision unavailable ({gemini_exc} | {or_exc}).\n"
                    f"🕒 {_format_gemini_recovery_hint(gemini_exc)}"
                ) from gemini_exc
    parsed = ProcessedDocument.model_validate_json(raw)
    parsed.topics = _sanitize_topics(parsed.topics)
    parsed.mcqs = _sanitize_mcqs(parsed.mcqs)
    return parsed, provider_used


def generate_quiz_from_notes(
    notes_text: str,
    num_questions: int = QUIZ_NUM_QUESTIONS,
) -> tuple[list[PrelimsMCQ], str]:
    """Generate UPSC Prelims MCQs from recent Obsidian notes (Gemini primary, Groq fallback)."""
    prompt = _quiz_prompt(notes_text, num_questions)
    provider_used = "Gemini"
    try:
        raw, provider_used = _call_gemini_text(prompt, QuizPack)
        parsed = QuizPack.model_validate_json(raw)
    except Exception as gemini_exc:
        logger.warning("Gemini quiz generation failed (%s); falling back to Groq.", gemini_exc)
        provider_used = "Groq (fallback)"
        try:
            raw = _call_groq_json(prompt, QuizPack)
        except Exception as groq_exc:
            logger.warning("Groq quiz failed (%s); falling back to OpenRouter.", groq_exc)
            provider_used = "OpenRouter (fallback)"
            raw = _call_openrouter_json(prompt, QuizPack)
        parsed = QuizPack.model_validate_json(raw)

    return _sanitize_mcqs(parsed.mcqs), provider_used
