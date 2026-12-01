"""Obsidian Markdown writer for GS-wise UPSC CSE notes, Syllabus-indexed Daily Index, Prelims Pointers, Mains Questions, and Weekly Quizzes."""

import io
import re
from collections import Counter
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image

from config import CA_FOLDER_NAME, OBSIDIAN_VAULT_PATH
from models import PrelimsMCQ, ProcessedDocument, TopicNote
from syllabus import GS_FOLDERS

GS_ORDER = ("GS1", "GS2", "GS3", "GS4", "Prelims")
IST = ZoneInfo("Asia/Kolkata")


def _today_ist() -> date:
    """Return current date in IST (Asia/Kolkata) regardless of server UTC timezone."""
    return datetime.now(IST).date()


def _safe_title(title: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "", title).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:90] or "Untitled Topic"


def _format_topic_markdown(
    topic: TopicNote,
    note_date: date,
    source_name: str,
    image_files: list[str] | None = None,
) -> str:
    date_str = note_date.isoformat()
    tags_list = ["upsc", "current-affairs", topic.gs_paper.lower()] + [
        re.sub(r"[^a-zA-Z0-9_-]+", "-", t.strip().lower()).strip("-")
        for t in topic.tags
        if t.strip()
    ]
    dedup_tags = list(dict.fromkeys(t for t in tags_list if t))

    lines: list[str] = [
        "---",
        f"date: {date_str}",
        f"gs_paper: {topic.gs_paper}",
        f'syllabus_topic: "{topic.syllabus_topic.replace(chr(34), chr(39))}"',
        f"tags: [{', '.join(dedup_tags)}]",
        f'source: "{source_name.replace(chr(34), chr(39))}"',
        "---",
        "",
        f"# {topic.title}",
        "",
        f"> **Date:** {date_str} | **Paper:** `{topic.gs_paper}` | **Syllabus:** {topic.syllabus_topic}",
        "> **Indexes:** [[Prelims Pointers]] | [[Mains Practice Questions]]",
    ]

    if topic.vault_links:
        v_links = " ".join(f"[[{link.strip()}]]" for link in topic.vault_links if link.strip())
        if v_links:
            lines.append(f"> **Vault Links:** {v_links}")

    lines.append("")

    if image_files:
        lines.append("## Visuals & Diagrams")
        for img_name in image_files:
            lines.append(f"![[{img_name}]]")
        lines.append("")

    if topic.prelims_pointers:
        lines.append("## Prelims Pointers")
        for pt in topic.prelims_pointers:
            lines.append(f"- {pt}")
        lines.append("")

    if topic.detailed_analysis:
        lines.append("## Detailed Analysis")
        for pt in topic.detailed_analysis:
            lines.append(f"- {pt}")
        lines.append("")

    if topic.mains_question:
        mq = topic.mains_question
        lines.append("## Mains Practice Question")
        lines.append(f"**Q.** {mq.question}")
        lines.append("")
        lines.append("### Model Answer Structure")
        if mq.intro:
            lines.append(f"- **Introduction:** {mq.intro}")
        if mq.body_points:
            lines.append("- **Key Dimensions:**")
            for bp in mq.body_points:
                lines.append(f"  - {bp}")
        if mq.way_forward:
            lines.append("- **Way Forward / Conclusion:**")
            for wf in mq.way_forward:
                lines.append(f"  - {wf}")
        lines.append("")

    return "\n".join(lines)


_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "for", "to", "with", "by",
    "from", "as", "at", "into", "key", "new", "india", "indian", "2024", "2025", "2026",
}
_GENERIC_OVERLAP_WORDS = {
    "supreme", "court", "tamil", "nadu", "judicial", "scrutiny", "state",
    "government", "minister", "ministry", "policy", "report", "act", "scheme",
    "national", "international", "program", "programme", "reform", "reforms",
    "update", "issue", "issues", "regional", "cultural", "heritage", "global",
    "security", "exchange", "day", "power", "market", "markets", "institutional",
    "institution", "geopolitics", "structure", "preventive", "solar", "finances",
    "finance", "financial", "bilateral", "propos", "proposal", "proposed", "data",
    "health", "climate", "review", "india", "indian", "strategy", "strategic",
    "growth", "trade", "governance", "framework", "initiative", "constitutional",
    "parliament", "parliamentary", "economic", "economy", "energy", "digital",
    "technology", "education", "environment", "biodiversity", "development",
    "infrastructure", "management", "agriculture", "manufacturing", "cooperation",
    "commission", "committee", "sustainable", "indigenous", "artificial",
    "intelligence", "cybersecurity", "population", "electoral", "monetary",
    "pollution", "conservation", "transition", "resilience", "amendment",
    "challenge", "challenges", "protection", "regulation", "regulatory",
    "accountability", "transparency", "assessment", "participation",
    "representation", "container", "urban", "rural", "women", "woman",
}


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"^\s*[-*•]\s*", "", text.strip())
    cleaned = re.sub(r"\*\*|__|`|\[|\]", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", cleaned.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", _normalize_text(text))
    return {
        (w[:-1] if len(w) > 4 and w.endswith("s") else w)
        for w in words
        if len(w) >= 2 and w not in _STOPWORDS
    }


def _is_near_duplicate_line(candidate: str, existing_lines: list[str]) -> bool:
    """Return True if candidate is identical or near-identical in meaning/wording to any existing line."""
    norm_c = _normalize_text(candidate)
    if not norm_c:
        return True
    tok_c = _content_tokens(candidate)
    for line in existing_lines:
        norm_e = _normalize_text(line)
        if not norm_e:
            continue
        if norm_c == norm_e or (len(norm_c) >= 18 and (norm_c in norm_e or norm_e in norm_c)):
            return True
        if len(norm_c) >= 20 and len(norm_e) >= 20 and SequenceMatcher(None, norm_c, norm_e).ratio() >= 0.82:
            return True
        tok_e = _content_tokens(line)
        if tok_c and tok_e:
            min_len = min(len(tok_c), len(tok_e))
            if min_len >= 4 and (len(tok_c & tok_e) / min_len) >= 0.72:
                return True
    return False


def _stem_token(w: str) -> str:
    for suf in ("ation", "ition", "ization", "isation", "ing", "ment", "ness", "tion", "sion", "al", "ed", "ly", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def _title_tokens(title: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", title.lower())
    return {_stem_token(w) for w in words if len(w) >= 2 and w not in _STOPWORDS}


def _body_tokens(text: str) -> set[str]:
    body = text.split("---", 2)[-1] if text.startswith("---") else text
    words = re.findall(r"[a-z0-9]+", body.lower())
    return {
        _stem_token(w)
        for w in words
        if len(w) >= 4 and w not in _STOPWORDS and _stem_token(w) not in _GENERIC_OVERLAP_WORDS
    }


def _title_similarity_score(title_a: str, title_b: str) -> float:
    """Return similarity score in [0.0, 1.0] if two titles refer to the same/almost-identical topic, else 0.0."""
    na = _normalize_text(title_a)
    nb = _normalize_text(title_b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0

    seq_ratio = SequenceMatcher(None, na, nb).ratio()
    ta = _title_tokens(title_a)
    tb = _title_tokens(title_b)
    if not ta or not tb:
        return seq_ratio if seq_ratio >= 0.82 else 0.0

    inter = ta & tb
    distinctive = inter - _GENERIC_OVERLAP_WORDS
    if len(inter) < 2:
        if len(ta) == 1 and len(tb) == 1 and ta == tb:
            return 0.95
        return seq_ratio if seq_ratio >= 0.82 else 0.0

    jaccard = len(inter) / len(ta | tb)
    subset_ratio = len(inter) / min(len(ta), len(tb))
    if (
        jaccard >= 0.40
        or len(distinctive) >= 3
        or (len(distinctive) >= 2 and jaccard >= 0.32)
        or (len(inter) >= 2 and subset_ratio >= 0.65 and len(distinctive) >= 1)
        or seq_ratio >= 0.78
    ):
        return max(jaccard, 0.5 * subset_ratio + 0.3 * jaccard + 0.2 * seq_ratio, seq_ratio)
    return 0.0


def _titles_are_similar(title_a: str, title_b: str) -> bool:
    """Return True if two note titles refer to the same topic."""
    return _title_similarity_score(title_a, title_b) > 0.0


def _find_existing_note(vault: Path, safe_name: str) -> Path | None:
    """Find `<safe_name>.md` or the most similar near-duplicate topic note in 1 CURRENT AFFAIRS."""
    ca_dir = vault / CA_FOLDER_NAME
    # 1. Exact filename match
    for folder in GS_ORDER:
        candidate = ca_dir / folder / f"{safe_name}.md"
        if candidate.exists():
            return candidate
    # 2. Best-scoring fuzzy title match to merge into the most similar topic
    best_score = 0.0
    best_file: Path | None = None
    for folder in GS_ORDER:
        sub_dir = ca_dir / folder
        if not sub_dir.exists():
            continue
        for md_file in sub_dir.glob("*.md"):
            score = _title_similarity_score(safe_name, md_file.stem)
            if score > best_score:
                best_score = score
                best_file = md_file
    return best_file


def _merge_into_existing_note(
    note_path: Path,
    topic: TopicNote,
    note_date: date,
    image_files: list[str],
) -> None:
    """Merge new visuals, prelims pointers, analysis, and mains question into an existing note without repeating data."""
    existing = note_path.read_text(encoding="utf-8", errors="ignore")
    existing_lines = [ln.strip() for ln in existing.splitlines() if ln.strip()]
    additions: list[str] = []

    new_imgs = [img for img in image_files if f"![[{img}]]" not in existing]
    if new_imgs:
        additions.append(f"\n## Visuals & Diagrams ({note_date.isoformat()})")
        for img in new_imgs:
            additions.append(f"![[{img}]]")

    new_prelims: list[str] = []
    for pt in topic.prelims_pointers:
        if not _is_near_duplicate_line(pt, existing_lines + new_prelims):
            new_prelims.append(pt)
    if new_prelims:
        additions.append(f"\n## Additional Prelims Pointers ({note_date.isoformat()})")
        for pt in new_prelims:
            additions.append(f"- {pt}")

    new_analysis: list[str] = []
    for pt in topic.detailed_analysis:
        if not _is_near_duplicate_line(pt, existing_lines + new_analysis):
            new_analysis.append(pt)
    if new_analysis:
        additions.append(f"\n## Additional Analysis ({note_date.isoformat()})")
        for pt in new_analysis:
            additions.append(f"- {pt}")

    if topic.mains_question and not _is_near_duplicate_line(topic.mains_question.question, existing_lines):
        mq = topic.mains_question
        additions.append(f"\n## Mains Practice Question ({note_date.isoformat()})")
        additions.append(f"**Q.** {mq.question}")
        if mq.intro and not _is_near_duplicate_line(mq.intro, existing_lines):
            additions.append(f"- **Introduction:** {mq.intro}")
        for bp in mq.body_points:
            if not _is_near_duplicate_line(bp, existing_lines):
                additions.append(f"  - {bp}")
        for wf in mq.way_forward:
            if not _is_near_duplicate_line(wf, existing_lines):
                additions.append(f"  - {wf}")

    if additions:
        note_path.write_text(existing.rstrip() + "\n" + "\n".join(additions) + "\n", encoding="utf-8")


def save_topic_notes(
    doc: ProcessedDocument,
    source_name: str,
    note_date: date | None = None,
    vault_path: Path | None = None,
    page_images: dict[int, list[str]] | None = None,
    image_blobs: list[tuple[int, str, bytes]] | None = None,
    monthly_label: str | None = None,
) -> list[Path]:
    """
    Save each extracted topic to 1 CURRENT AFFAIRS/<GS_Folder>/<Title>.md
    (merging if a note with the same title already exists),
    save matched images into ZZ PICS/<topic_slug><ext> (no page numbers),
    and update Daily Index, Prelims Pointers.md, and Mains Practice Questions.md.
    """
    vault = vault_path or OBSIDIAN_VAULT_PATH
    today = note_date or _today_ist()
    zz_pics = vault / "ZZ PICS"

    blob_map = {idx: (ext, data) for idx, ext, data in (image_blobs or [])}
    saved_paths: list[Path] = []
    saved_topics: list[tuple[TopicNote, str]] = []

    for topic in doc.topics:
        folder_name = GS_FOLDERS.get(topic.gs_paper, "Prelims")
        target_dir = vault / CA_FOLDER_NAME / folder_name
        target_dir.mkdir(parents=True, exist_ok=True)

        safe_name = _safe_title(topic.title)
        topic_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", safe_name).strip("_").lower()[:50] or "topic"

        topic_imgs: list[str] = []
        if blob_map and topic.image_indices:
            zz_pics.mkdir(parents=True, exist_ok=True)
            for k, img_idx in enumerate(topic.image_indices):
                if img_idx not in blob_map:
                    continue
                ext, data = blob_map[img_idx]
                suffix = f"_{k + 1}" if len(topic.image_indices) > 1 else ""
                img_name = f"{topic_slug}{suffix}.png"
                out_img_path = zz_pics / img_name
                if ext.lower() == ".png":
                    out_img_path.write_bytes(data)
                else:
                    try:
                        with Image.open(io.BytesIO(data)) as im:
                            im.convert("RGBA" if im.mode in ("P", "RGBA") else "RGB").save(out_img_path, format="PNG")
                    except Exception:
                        img_name = f"{topic_slug}{suffix}{ext}"
                        (zz_pics / img_name).write_bytes(data)
                topic_imgs.append(img_name)
        elif page_images and topic.page_numbers:
            for p_num in topic.page_numbers:
                topic_imgs.extend(page_images.get(p_num, []))
            topic_imgs = list(dict.fromkeys(topic_imgs))

        existing_path = _find_existing_note(vault, safe_name)
        if existing_path is not None:
            _merge_into_existing_note(existing_path, topic, today, topic_imgs)
            note_path = existing_path
        else:
            note_path = target_dir / f"{safe_name}.md"
            content = _format_topic_markdown(topic, today, source_name, image_files=topic_imgs)
            note_path.write_text(content, encoding="utf-8")

        saved_paths.append(note_path)
        saved_topics.append((topic, note_path.stem))

    _update_daily_index(vault, today, saved_topics)
    if monthly_label:
        _update_monthly_index(vault, monthly_label, saved_topics)
    _update_prelims_pointers_index(vault, today, saved_topics)
    _update_mains_questions_index(vault, today, saved_topics)
    return saved_paths


def _update_monthly_index(
    vault: Path,
    monthly_label: str,
    saved_topics: list[tuple[TopicNote, str]],
) -> Path:
    """Update 1 CURRENT AFFAIRS/Monthly Index/<Month YYYY>.md grouped by GS Paper and syllabus topic."""
    index_dir = vault / CA_FOLDER_NAME / "Monthly Index"
    index_dir.mkdir(parents=True, exist_ok=True)
    safe_label = _safe_title(monthly_label)
    index_path = index_dir / f"{safe_label}.md"

    existing = (
        index_path.read_text(encoding="utf-8")
        if index_path.exists()
        else f"# Monthly Current Affairs Index — {monthly_label}\n"
    )
    grouped: dict[str, dict[str, list[str]]] = {}
    for topic, stem in saved_topics:
        if f"[[{stem}]]" in existing:
            continue
        grouped.setdefault(topic.gs_paper, {}).setdefault(topic.syllabus_topic, []).append(stem)

    if not grouped:
        return index_path

    lines: list[str] = [existing.rstrip(), ""]
    for paper in GS_ORDER:
        subtopics = grouped.get(paper)
        if not subtopics:
            continue
        if f"## {paper}" not in existing:
            lines.append(f"## {paper}")
        for syllabus_topic, stems in subtopics.items():
            lines.append(f"### {syllabus_topic}")
            for stem in stems:
                lines.append(f"- [[{stem}]]")
        lines.append("")

    index_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return index_path


def _update_daily_index(
    vault: Path,
    note_date: date,
    saved_topics: list[tuple[TopicNote, str]],
) -> Path:
    """Update 1 CURRENT AFFAIRS/Daily Index/YYYY-MM-DD.md grouped by GS Paper and syllabus topic."""
    index_dir = vault / CA_FOLDER_NAME / "Daily Index"
    index_dir.mkdir(parents=True, exist_ok=True)
    date_str = note_date.isoformat()
    index_path = index_dir / f"{date_str}.md"

    existing = (
        index_path.read_text(encoding="utf-8")
        if index_path.exists()
        else f"# Daily Current Affairs Index — {date_str}\n"
    )

    # Group by GS Paper -> Syllabus Topic -> note stems
    grouped: dict[str, dict[str, list[str]]] = {}
    for topic, stem in saved_topics:
        if f"[[{stem}]]" in existing:
            continue
        grouped.setdefault(topic.gs_paper, {}).setdefault(topic.syllabus_topic, []).append(stem)

    if not grouped:
        return index_path

    lines: list[str] = [existing.rstrip(), ""]
    for paper in GS_ORDER:
        subtopics = grouped.get(paper)
        if not subtopics:
            continue
        if f"## {paper}" not in existing:
            lines.append(f"## {paper}")
        for syllabus_topic, stems in subtopics.items():
            lines.append(f"### {syllabus_topic}")
            for stem in stems:
                lines.append(f"- [[{stem}]]")
        lines.append("")

    index_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return index_path


def _append_under_syllabus(
    existing_text: str,
    header_title: str,
    entries_by_paper: dict[str, dict[str, list[str]]],
) -> str:
    """Insert or append markdown blocks under `## <GS_Paper>` -> `### <Syllabus_Topic>`."""
    text = existing_text if existing_text.strip() else f"# {header_title}\n"
    blocks_to_add: list[str] = []

    for paper in GS_ORDER:
        subtopics = entries_by_paper.get(paper)
        if not subtopics:
            continue

        paper_heading = f"## {paper}"
        if paper_heading not in text:
            blocks_to_add.append(paper_heading)
            for syllabus_topic, item_blocks in subtopics.items():
                blocks_to_add.append(f"### {syllabus_topic}")
                blocks_to_add.extend(item_blocks)
            blocks_to_add.append("")
        else:
            # Insert new syllabus topic blocks right after the existing `## <GS_Paper>` heading
            insert_lines: list[str] = []
            for syllabus_topic, item_blocks in subtopics.items():
                topic_heading = f"### {syllabus_topic}"
                if topic_heading in text:
                    section_text = "\n".join(item_blocks)
                    text = text.replace(topic_heading, f"{topic_heading}\n{section_text}", 1)
                else:
                    insert_lines.append(topic_heading)
                    insert_lines.extend(item_blocks)
            if insert_lines:
                text = text.replace(paper_heading, f"{paper_heading}\n" + "\n".join(insert_lines), 1)

    if blocks_to_add:
        text = text.rstrip() + "\n\n" + "\n".join(blocks_to_add)
    return text.rstrip() + "\n"


def _update_prelims_pointers_index(
    vault: Path,
    note_date: date,
    saved_topics: list[tuple[TopicNote, str]],
) -> Path:
    """Maintain 1 CURRENT AFFAIRS/Prelims Pointers.md indexed by GS Paper & syllabus topic with backlinks."""
    ca_dir = vault / CA_FOLDER_NAME
    ca_dir.mkdir(parents=True, exist_ok=True)
    out_path = ca_dir / "Prelims Pointers.md"
    existing = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
    date_str = note_date.isoformat()

    entries: dict[str, dict[str, list[str]]] = {}
    for topic, stem in saved_topics:
        if not topic.prelims_pointers or f"[[{stem}]]" in existing:
            continue
        block_lines = [f"- **[[{stem}]]** *({date_str})*"]
        for pt in topic.prelims_pointers:
            block_lines.append(f"  - {pt}")
        entries.setdefault(topic.gs_paper, {}).setdefault(topic.syllabus_topic, []).append("\n".join(block_lines))

    if entries or not out_path.exists():
        updated = _append_under_syllabus(existing, "Prelims Pointers (Syllabus Index)", entries)
        out_path.write_text(updated, encoding="utf-8")
    return out_path


def _update_mains_questions_index(
    vault: Path,
    note_date: date,
    saved_topics: list[tuple[TopicNote, str]],
) -> Path:
    """Maintain 1 CURRENT AFFAIRS/Mains Practice Questions.md indexed by GS Paper & syllabus topic with backlinks."""
    ca_dir = vault / CA_FOLDER_NAME
    ca_dir.mkdir(parents=True, exist_ok=True)
    out_path = ca_dir / "Mains Practice Questions.md"
    existing = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
    date_str = note_date.isoformat()

    entries: dict[str, dict[str, list[str]]] = {}
    for topic, stem in saved_topics:
        if not topic.mains_question or f"[[{stem}]]" in existing:
            continue
        mq = topic.mains_question
        block_lines = [
            f"- **Q:** {mq.question} *(Note: [[{stem}]] · {date_str})*",
        ]
        if mq.intro:
            block_lines.append(f"  - **Intro:** {mq.intro}")
        if mq.body_points:
            block_lines.append("  - **Body:** " + " | ".join(mq.body_points))
        if mq.way_forward:
            block_lines.append("  - **Way Forward:** " + " | ".join(mq.way_forward))
        entries.setdefault(topic.gs_paper, {}).setdefault(topic.syllabus_topic, []).append("\n".join(block_lines))

    if entries or not out_path.exists():
        updated = _append_under_syllabus(existing, "Mains Practice Questions (Syllabus Index)", entries)
        out_path.write_text(updated, encoding="utf-8")
    return out_path


def _extract_note_date(md_file: Path, text: str) -> date:
    """Extract `date: YYYY-MM-DD` from YAML frontmatter, else filename or file mtime."""
    fm_match = re.search(r"^date:\s*(\d{4}-\d{2}-\d{2})\s*$", text, flags=re.MULTILINE)
    if fm_match:
        return date.fromisoformat(fm_match.group(1))
    name_match = re.match(r"^(\d{4}-\d{2}-\d{2})\s*-", md_file.name)
    if name_match:
        return date.fromisoformat(name_match.group(1))
    return datetime.fromtimestamp(md_file.stat().st_mtime).date()


def read_recent_notes(days: int = 7, vault_path: Path | None = None) -> str:
    """Read GS-wise Current Affairs topic notes from the last `days` days for quiz generation."""
    vault = vault_path or OBSIDIAN_VAULT_PATH
    ca_dir = vault / CA_FOLDER_NAME
    if not ca_dir.exists():
        return ""

    cutoff = _today_ist() - timedelta(days=days)
    collected: list[str] = []

    for folder in GS_ORDER:
        sub_dir = ca_dir / folder
        if not sub_dir.exists():
            continue
        for md_file in sorted(sub_dir.glob("*.md")):
            text = md_file.read_text(encoding="utf-8", errors="ignore")
            file_date = _extract_note_date(md_file, text)
            if file_date >= cutoff:
                collected.append(f"=== {folder}: {md_file.stem} ===\n{text}")

    return "\n\n".join(collected)


def save_weekly_quiz(
    mcqs: list[PrelimsMCQ],
    week_label: str | None = None,
    vault_path: Path | None = None,
) -> Path:
    """Save MCQs to Weekly Quizzes/YYYY-Www - Weekly Quiz.md."""
    vault = vault_path or OBSIDIAN_VAULT_PATH
    quiz_dir = vault / "Weekly Quizzes"
    quiz_dir.mkdir(parents=True, exist_ok=True)

    if not week_label:
        iso_year, iso_week, _ = _today_ist().isocalendar()
        week_label = f"{iso_year}-W{iso_week:02d}"

    out_path = quiz_dir / f"{week_label} - Weekly Quiz.md"
    labels = ["A", "B", "C", "D"]

    lines: list[str] = [
        "---",
        f"date: {_today_ist().isoformat()}",
        f"week: {week_label}",
        "tags: [upsc, prelims-quiz, current-affairs]",
        "---",
        "",
        f"# UPSC Prelims Weekly Quiz — {week_label}",
        "",
    ]

    for idx, mcq in enumerate(mcqs, start=1):
        lines.append(f"### Q{idx}. `[{mcq.gs_paper}]`")
        lines.append(mcq.question)
        lines.append("")
        for opt_i, opt in enumerate(mcq.options):
            lines.append(f"- **{labels[opt_i]})** {opt}")
        lines.append("")

    lines.append("## Answer Key & Explanations")
    lines.append("")
    for idx, mcq in enumerate(mcqs, start=1):
        ans_letter = labels[mcq.correct_index]
        ans_text = mcq.options[mcq.correct_index]
        lines.append(f"- **Q{idx}:** **{ans_letter}) {ans_text}** — {mcq.explanation}")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def deduplicate_vault_notes(vault_path: Path | None = None) -> list[tuple[str, str]]:
    """
    Scan all notes in 1 CURRENT AFFAIRS/GS1..GS4, Prelims for most-similar near-duplicates,
    merge unique content into the richer note while avoiding repetition of same data,
    update index wikilinks (including Daily Index & Monthly Index), and remove the duplicate.
    Returns list of (kept_filename, removed_filename).
    """
    vault = vault_path or OBSIDIAN_VAULT_PATH
    ca_dir = vault / CA_FOLDER_NAME
    if not ca_dir.exists():
        return []

    notes: list[Path] = []
    for folder in GS_ORDER:
        sub_dir = ca_dir / folder
        if sub_dir.exists():
            notes.extend(sorted(sub_dir.glob("*.md")))

    merged_pairs: list[tuple[str, str]] = []
    removed: set[Path] = set()
    index_files = (
        list(ca_dir.glob("*.md"))
        + list((ca_dir / "Daily Index").glob("*.md"))
        + list((ca_dir / "Monthly Index").glob("*.md"))
    )

    title_toks = {n: _title_tokens(n.stem) for n in notes}
    df = Counter(t for n in notes for t in title_toks[n])
    body_toks = {n: _body_tokens(n.read_text(encoding="utf-8", errors="ignore")) for n in notes}

    while True:
        best_score = 0.0
        best_pair: tuple[Path, Path] | None = None
        active = [n for n in notes if n not in removed]
        for i, f1 in enumerate(active):
            for f2 in active[i + 1 :]:
                score = _title_similarity_score(f1.stem, f2.stem)
                if score == 0.0:
                    distinctive = (title_toks[f1] & title_toks[f2]) - _GENERIC_OVERLAP_WORDS
                    rare = [t for t in distinctive if len(t) >= 5 and df[t] <= 4]
                    if rare:
                        b_jac = len(body_toks[f1] & body_toks[f2]) / max(1, len(body_toks[f1] | body_toks[f2]))
                        thresh = 0.20 if any(len(t) >= 8 for t in rare) else 0.25
                        if b_jac >= thresh:
                            score = 0.50 + b_jac
                if score > best_score:
                    best_score = score
                    best_pair = (f1, f2)
        if best_pair is None:
            break

        f1, f2 = best_pair
        t1 = f1.read_text(encoding="utf-8", errors="ignore")
        t2 = f2.read_text(encoding="utf-8", errors="ignore")
        # Keep the richer/longer note as target so minimal notes merge into fuller ones
        if len(t2) > len(t1):
            kept, rem, t_kept, t_rem = f2, f1, t2, t1
        else:
            kept, rem, t_kept, t_rem = f1, f2, t1, t2

        body_rem = t_rem.split("---", 2)[-1].strip() if t_rem.startswith("---") else t_rem.strip()
        kept_lines = [ln.strip() for ln in t_kept.splitlines() if ln.strip()]

        add_lines: list[str] = []
        pending_header: str | None = None
        for ln in body_rem.splitlines():
            s = ln.strip()
            if not s or s.startswith("# ") or s.startswith("> **"):
                continue
            if s.startswith("## "):
                pending_header = s
                continue
            if s.startswith("![["):
                if s not in t_kept and s not in add_lines:
                    if pending_header:
                        add_lines.append(pending_header)
                        pending_header = None
                    add_lines.append(ln)
                continue
            if not _is_near_duplicate_line(s, kept_lines + add_lines):
                if pending_header:
                    add_lines.append(pending_header)
                    pending_header = None
                add_lines.append(ln)

        if add_lines:
            kept.write_text(
                t_kept.rstrip() + f"\n\n## Merged from {rem.stem}\n" + "\n".join(add_lines) + "\n",
                encoding="utf-8",
            )
        for idx_file in index_files:
            if not idx_file.exists():
                continue
            txt = idx_file.read_text(encoding="utf-8", errors="ignore")
            if f"[[{rem.stem}]]" in txt:
                idx_file.write_text(
                    txt.replace(f"[[{rem.stem}]]", f"[[{kept.stem}]]"),
                    encoding="utf-8",
                )
        rem.unlink()
        removed.add(rem)
        merged_pairs.append((kept.name, rem.name))

    return merged_pairs
