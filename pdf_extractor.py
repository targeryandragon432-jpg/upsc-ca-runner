"""Smart Hybrid PDF extraction: native PDF bytes/batches for Gemini + text fallback for Groq."""

import io
import logging
import re
from pathlib import Path

import httpx
from pypdf import PdfReader, PdfWriter

from config import HYBRID_PAGE_THRESHOLD, PAGES_PER_BATCH

logger = logging.getLogger(__name__)


def get_pdf_page_count(pdf_path: Path) -> int:
    """Return total page count of a PDF file (0 if unreadable)."""
    try:
        reader = PdfReader(str(pdf_path))
        return len(reader.pages)
    except Exception as exc:
        logger.warning("Could not read page count for %s: %s", pdf_path.name, exc)
        return 0


def split_pdf_batches(
    pdf_path: Path,
    pages_per_batch: int | None = None,
) -> list[tuple[int, int, bytes]]:
    """
    Smart Hybrid PDF splitter:
    - If <= HYBRID_PAGE_THRESHOLD pages (and <= 18 MB), returns the original PDF bytes as 1 batch.
    - For 50+ page monthly PDFs, uses 10-page batches (faster, fewer API calls).
    - For 6-49 page PDFs, uses 5-page batches.
    Returns list of (start_page_1based, end_page_1based, pdf_bytes).
    """
    raw_bytes = pdf_path.read_bytes()
    reader = PdfReader(io.BytesIO(raw_bytes))
    total_pages = len(reader.pages)

    if total_pages == 0:
        raise ValueError(f"PDF '{pdf_path.name}' has 0 pages.")

    if total_pages <= HYBRID_PAGE_THRESHOLD and len(raw_bytes) <= 18 * 1024 * 1024:
        return [(1, total_pages, raw_bytes)]

    batch_size = pages_per_batch or (10 if total_pages >= 50 else PAGES_PER_BATCH)
    batches: list[tuple[int, int, bytes]] = []
    for start in range(0, total_pages, batch_size):
        end = min(start + batch_size, total_pages)
        writer = PdfWriter()
        for page_idx in range(start, end):
            writer.add_page(reader.pages[page_idx])
        buf = io.BytesIO()
        writer.write(buf)
        batches.append((start + 1, end, buf.getvalue()))

    logger.info("Split '%s' (%d pages) into %d hybrid batches (%d pages/batch).", pdf_path.name, total_pages, len(batches), batch_size)
    return batches


def extract_pdf_text_batches(pdf_path: Path, max_chars: int = 18_000) -> list[str]:
    """Extract plain text from a PDF and split into chunks <= max_chars for text-only fallback (Groq)."""
    reader = PdfReader(str(pdf_path))
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        block = f"\n--- Page {idx} ---\n{text}\n"
        if current_len + len(block) > max_chars and current:
            chunks.append("".join(current))
            current = []
            current_len = 0
        if len(block) > max_chars:
            for i in range(0, len(block), max_chars):
                chunks.append(block[i : i + max_chars])
        else:
            current.append(block)
            current_len += len(block)

    if current:
        chunks.append("".join(current))
    return chunks


_MONTH_RE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december)"
    r"(?:[\s\-_,]+|[\s\-_,]+[a-zA-Z0-9\-_]{1,20}[\s\-_,]+)(20\d{2})\b",
    flags=re.IGNORECASE,
)


def parse_toc_lines(text: str) -> list[str]:
    """Extract numbered Table of Contents topic titles from TOC page text."""
    topics: list[str] = []
    # Match patterns like `1) BAIL IN INDIA ....... 3` or `45) VULTURE SAFE ZONE .... 32`
    for m in re.finditer(r"(?:^|\s)\d{1,3}\)\s+([A-Za-z0-9][^\n\r.]{2,90}?)(?:\s*\.{2,}\s*\d+|\s+\d+\s*$|$)", text):
        title = re.sub(r"\s+", " ", m.group(1)).strip(" .:-")
        if len(title) >= 3 and title not in topics:
            topics.append(title)
    return topics


def detect_month_label(filename: str, head_text: str = "") -> str | None:
    """Detect a 'Month YYYY' label from filename or opening PDF pages (e.g. 'January 2026')."""
    for source in (head_text, filename):
        m = _MONTH_RE.search(source)
        if m:
            return f"{m.group(1).capitalize()} {m.group(2)}"
    return None


def extract_pdf_toc_topics(pdf_path: Path, max_toc_pages: int = 6) -> tuple[list[str], str | None]:
    """
    Inspect the first `max_toc_pages` of a PDF for a numbered Table of Contents and Month Year label.
    Returns (toc_topics, month_label).
    """
    toc_topics: list[str] = []
    head_chunks: list[str] = []
    try:
        reader = PdfReader(str(pdf_path))
        for page in reader.pages[:max_toc_pages]:
            txt = page.extract_text() or ""
            head_chunks.append(txt)
            if "contents" in txt.lower() or re.search(r"\b\d+\)\s+[A-Za-z].*\.{2,}", txt):
                for item in parse_toc_lines(txt):
                    if item not in toc_topics:
                        toc_topics.append(item)
    except Exception as exc:
        logger.warning("TOC extraction failed for %s: %s", pdf_path.name, exc)

    month_label = detect_month_label(pdf_path.name, "\n".join(head_chunks[:2]))
    return toc_topics, month_label


def cleanup_temp_pdf(pdf_path: Path) -> None:
    """Delete temporary PDF immediately after processing."""
    try:
        if pdf_path.exists():
            pdf_path.unlink()
            logger.info("Deleted temporary PDF: %s", pdf_path.name)
    except Exception as exc:
        logger.warning("Failed to delete temp PDF %s: %s", pdf_path, exc)


def extract_pdf_images(
    pdf_path: Path,
    attachments_dir: Path,
    min_bytes: int = 10_000,
) -> dict[int, list[str]]:
    """
    Extract embedded images (>= min_bytes) from each PDF page into `attachments_dir`.
    Returns mapping {1_based_page_number: [saved_filename, ...]}.
    """
    attachments_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", pdf_path.stem).strip("_")[:30] or "pdf"
    page_images: dict[int, list[str]] = {}

    try:
        reader = PdfReader(str(pdf_path))
        for page_num, page in enumerate(reader.pages, start=1):
            saved_for_page: list[str] = []
            try:
                images = list(page.images)
            except Exception:
                images = []
            for img_idx, img in enumerate(images, start=1):
                data = getattr(img, "data", b"")
                if not data or len(data) < min_bytes:
                    continue
                orig_name = getattr(img, "name", f"img_{img_idx}.png")
                ext = Path(orig_name).suffix.lower() or ".png"
                if ext not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
                    ext = ".png"
                out_name = f"{slug}_p{page_num}_{img_idx}{ext}"
                (attachments_dir / out_name).write_bytes(data)
                saved_for_page.append(out_name)
            if saved_for_page:
                page_images[page_num] = saved_for_page
    except Exception as exc:
        logger.warning("Image extraction failed for %s: %s", pdf_path.name, exc)

    return page_images


def extract_pdf_image_blobs_with_pages(
    pdf_path: Path,
    min_bytes: int = 15_000,
    max_images: int = 250,
) -> list[tuple[int, int, str, bytes]]:
    """
    Extract embedded article images (>= min_bytes) from a PDF into memory with 1-based page numbers.
    Automatically filters out:
    - Repeated logos/watermarks (same image bytes appearing on >= 2 pages)
    - Cover/promo pages ('our courses', first 2 pages of large 15+ page magazines)
    Returns list of (0_based_index, 1_based_page_num, ext, image_bytes) up to `max_images`.
    """
    import hashlib

    blobs: list[tuple[int, int, str, bytes]] = []
    try:
        reader = PdfReader(str(pdf_path))
        total_pages = len(reader.pages)

        # First pass: detect repeated logos/watermarks across pages
        hash_counts: dict[str, int] = {}
        raw_items: list[tuple[int, str, bytes, str]] = []
        for page_num, page in enumerate(reader.pages, start=1):
            page_txt = (page.extract_text() or "").lower()
            if total_pages >= 15 and page_num <= 2:
                continue
            if any(promo in page_txt for promo in ("our courses", "join our telegram", "subscribe now")):
                continue
            try:
                images = list(page.images)
            except Exception:
                images = []
            page_hashes: set[str] = set()
            for img in images:
                data = getattr(img, "data", b"")
                if not data or len(data) < min_bytes:
                    continue
                digest = hashlib.sha256(data).hexdigest()
                if digest not in page_hashes:
                    hash_counts[digest] = hash_counts.get(digest, 0) + 1
                    page_hashes.add(digest)
                orig_name = getattr(img, "name", "img.png")
                ext = Path(orig_name).suffix.lower() or ".png"
                if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
                    ext = ".png"
                raw_items.append((page_num, ext, data, digest))

        idx = 0
        for page_num, ext, data, digest in raw_items:
            if hash_counts.get(digest, 0) >= 2:
                continue  # Skip repeated brand logos / headers / footers
            blobs.append((idx, page_num, ext, data))
            idx += 1
            if idx >= max_images:
                break
    except Exception as exc:
        logger.warning("Failed to extract image blobs from %s: %s", pdf_path.name, exc)
    return blobs


def extract_pdf_image_blobs(
    pdf_path: Path,
    min_bytes: int = 10_000,
    max_images: int = 25,
) -> list[tuple[int, str, bytes]]:
    """Backward-compatible wrapper returning (0_based_index, ext, image_bytes)."""
    return [
        (idx, ext, data)
        for idx, _page, ext, data in extract_pdf_image_blobs_with_pages(
            pdf_path, min_bytes=min_bytes, max_images=max_images
        )
    ]


def normalize_pdf_download_url(url: str) -> str:
    """Convert Google Drive share links into direct download URLs."""
    gdrive_m = re.search(r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)", url)
    if gdrive_m:
        file_id = gdrive_m.group(1)
        return f"https://drive.google.com/uc?export=download&id={file_id}"
    gdrive_open = re.search(r"drive\.google\.com/open\?id=([a-zA-Z0-9_-]+)", url)
    if gdrive_open:
        file_id = gdrive_open.group(1)
        return f"https://drive.google.com/uc?export=download&id={file_id}"
    return url


def download_pdf_from_url(url: str, dest_dir: Path, filename: str = "monthly_ca.pdf") -> Path:
    """Download a PDF from a direct URL or Google Drive share link (bypasses Telegram's 20 MB limit)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dl_url = normalize_pdf_download_url(url.strip())
    out_path = dest_dir / filename
    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        resp = client.get(dl_url)
        resp.raise_for_status()
        if not resp.content.startswith(b"%PDF"):
            raise ValueError("URL did not return a valid PDF file (ensure Google Drive link is set to 'Anyone with the link').")
        out_path.write_bytes(resp.content)
    return out_path
