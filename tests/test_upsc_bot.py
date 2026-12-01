"""Unit tests for UPSC CSE Current Affairs Bot modules."""

import tempfile
from datetime import date
from pathlib import Path

from pypdf import PdfWriter

from ai_processor import (
    _format_gemini_recovery_hint,
    _rank_gemini_models,
    deduplicate_topics,
    detect_pdf_type,
    extract_caption_topics,
    find_missing_caption_topics,
)
from config import CA_FOLDER_NAME
from models import MainsQuestion, PrelimsMCQ, ProcessedDocument, TopicNote
from obsidian_writer import deduplicate_vault_notes, read_recent_notes, save_topic_notes, save_weekly_quiz
from pdf_extractor import (
    cleanup_temp_pdf,
    detect_month_label,
    extract_pdf_image_blobs_with_pages,
    get_pdf_page_count,
    normalize_pdf_download_url,
    parse_toc_lines,
    split_pdf_batches,
)
from syllabus import discover_vault_index_links, get_syllabus_reference, normalize_gs_paper


def _make_blank_pdf(path: Path, num_pages: int) -> None:
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)
    with path.open("wb") as f:
        writer.write(f)


def test_syllabus_normalization() -> None:
    assert normalize_gs_paper("GS1") == "GS1"
    assert normalize_gs_paper("GS-2 Polity") == "GS2"
    assert normalize_gs_paper("gs 3 economy") == "GS3"
    assert normalize_gs_paper("GS4 Ethics") == "GS4"
    assert normalize_gs_paper("Other") == "Prelims"


def test_hybrid_pdf_splitting_and_cleanup() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        small_pdf = tmp_dir / "small.pdf"
        large_pdf = tmp_dir / "large.pdf"

        _make_blank_pdf(small_pdf, 5)
        _make_blank_pdf(large_pdf, 45)

        assert get_pdf_page_count(small_pdf) == 5
        small_batches = split_pdf_batches(small_pdf)
        assert len(small_batches) == 1
        assert small_batches[0][0] == 1 and small_batches[0][1] == 5

        large_batches = split_pdf_batches(large_pdf, pages_per_batch=20)
        assert len(large_batches) == 3
        assert [(b[0], b[1]) for b in large_batches] == [(1, 20), (21, 40), (41, 45)]

        # Default batching: 45 pages -> 5-page batches (9), 60 pages -> 10-page batches (6)
        assert len(split_pdf_batches(large_pdf)) == 9
        monthly_pdf = tmp_dir / "monthly.pdf"
        _make_blank_pdf(monthly_pdf, 60)
        assert len(split_pdf_batches(monthly_pdf)) == 6

        cleanup_temp_pdf(small_pdf)
        assert not small_pdf.exists()


def test_obsidian_writer_and_quiz_export() -> None:
    doc = ProcessedDocument(
        document_title="Daily CA 17 Nov",
        topics=[
            TopicNote(
                title="Monetary Policy Framework",
                gs_paper="GS3",
                syllabus_topic="Indian Economy & Monetary Policy",
                tags=["rbi", "inflation"],
                vault_links=["GS 3-ECONOMY", "PRE-ECONOMY"],
                page_numbers=[1],
                prelims_pointers=["MPC has 6 members", "Flexible Inflation Targeting: 4% +/- 2%"],
                detailed_analysis=["RBI maintained repo rate at 6.5%."],
                mains_question=MainsQuestion(
                    question="Evaluate the effectiveness of India's flexible inflation targeting framework.",
                    intro="Adopted in 2016 under the amended RBI Act, 1934.",
                    body_points=["Anchored CPI expectations", "Food inflation volatility remains outside repo control"],
                    way_forward=["Improve supply-side agricultural storage"],
                ),
            ),
            TopicNote(
                title="Great Indian Bustard Conservation",
                gs_paper="Prelims",
                syllabus_topic="Species in News",
                tags=["wildlife", "iucn"],
                prelims_pointers=["Critically Endangered (IUCN)", "Found in Desert National Park, Rajasthan"],
                detailed_analysis=["Supreme Court committee on overhead power lines."],
            ),
        ],
        mcqs=[
            PrelimsMCQ(
                question="Consider the following statements:\n1. MPC has 6 members.\n2. RBI Governor is ex-officio Chairperson.\nWhich is/are correct?",
                options=["1 only", "2 only", "Both 1 and 2", "Neither 1 nor 2"],
                correct_index=2,
                explanation="MPC has 6 members with RBI Governor as ex-officio Chairperson.",
                gs_paper="GS3",
                question_type="statement",
            )
        ],
    )

    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp)
        today = date.today()
        saved = save_topic_notes(
            doc,
            "daily_ca.pdf",
            note_date=today,
            vault_path=vault,
            page_images={1: ["daily_ca_p1_1.png"]},
        )
        assert len(saved) == 2
        gs3_note = vault / CA_FOLDER_NAME / "GS3" / "Monetary Policy Framework.md"
        prelims_note = vault / CA_FOLDER_NAME / "Prelims" / "Great Indian Bustard Conservation.md"
        daily_idx = vault / CA_FOLDER_NAME / "Daily Index" / f"{today.isoformat()}.md"
        prelims_idx = vault / CA_FOLDER_NAME / "Prelims Pointers.md"
        mains_idx = vault / CA_FOLDER_NAME / "Mains Practice Questions.md"

        assert gs3_note.exists()
        gs3_text = gs3_note.read_text(encoding="utf-8")
        assert f"**Date:** {today.isoformat()}" in gs3_text
        assert "[[GS 3-ECONOMY]] [[PRE-ECONOMY]]" in gs3_text
        assert "![[daily_ca_p1_1.png]]" in gs3_text
        assert "PRE-POLITY" in discover_vault_index_links(None)
        assert prelims_note.exists()

        idx_text = daily_idx.read_text(encoding="utf-8")
        assert "## Source:" not in idx_text
        assert "## GS3" in idx_text and "### Indian Economy & Monetary Policy" in idx_text
        assert "[[Monetary Policy Framework]]" in idx_text

        pp_text = prelims_idx.read_text(encoding="utf-8")
        assert "## GS3" in pp_text and "### Indian Economy & Monetary Policy" in pp_text
        assert "[[Monetary Policy Framework]]" in pp_text

        mq_text = mains_idx.read_text(encoding="utf-8")
        assert "## GS3" in mq_text and "[[Monetary Policy Framework]]" in mq_text
        assert "Evaluate the effectiveness" in mq_text

        # Verify dynamic SYLLABUS.md loading with fallback
        assert "UPSC CSE SYLLABUS CLASSIFICATION GUIDE" in get_syllabus_reference(vault)
        (vault / "SYLLABUS.md").write_text("### GS Paper 1\n- Custom Topic", encoding="utf-8")
        assert "Custom Topic" in get_syllabus_reference(vault)

        recent = read_recent_notes(days=7, vault_path=vault)
        assert "Monetary Policy Framework" in recent
        assert "Great Indian Bustard Conservation" in recent

        quiz_path = save_weekly_quiz(doc.mcqs, week_label="2026-W47", vault_path=vault)
        assert quiz_path.exists()
        assert "Answer Key & Explanations" in quiz_path.read_text(encoding="utf-8")

        # Verify PDF type detection, topic-named image saving in ZZ PICS (no page numbers), and duplicate merge
        assert detect_pdf_type("Prelim Bits (CA) MCQs 18 Nov, 2026.pdf", "#PBCA_MCQs") == "prelims_mcq"
        assert detect_pdf_type("CURRENT AFFAIRS- 18 NOVEMBER, 2026.pdf", "THE HINDU") == "daily_ca"

        # Verify MainsQuestion tolerates missing `question` from fallback JSON
        mq_fallback = MainsQuestion.model_validate({"intro": "Discuss the impact of AI chips."})
        assert mq_fallback.question == "Discuss the impact of AI chips."

        # Verify Google Drive URL normalization for >20 MB monthly PDFs
        gd_url = "https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view?usp=sharing"
        assert normalize_pdf_download_url(gd_url) == "https://drive.google.com/uc?export=download&id=1AbCdEfGhIjKlMnOp"
        assert extract_pdf_image_blobs_with_pages(Path("nonexistent.pdf")) == []

        # Verify caption checklist extraction & missing-topic detection
        cap = "Today's CA\n- Unemployment rate\n- Cyclone Akvan\n- Monetary Policy Framework"
        cap_topics = extract_caption_topics(cap)
        assert cap_topics == ["Unemployment rate", "Cyclone Akvan", "Monetary Policy Framework"]
        missing = find_missing_caption_topics(cap_topics, doc.topics)
        assert missing == ["Unemployment rate", "Cyclone Akvan"]

        # Verify in-batch and cross-note fuzzy deduplication
        deduped = deduplicate_topics([
            TopicNote(title="Paradip Port and Key Infrastructure", gs_paper="GS3", syllabus_topic="Ports", prelims_pointers=["Fact A"]),
            TopicNote(title="Paradip Port & Major Ports on East Coast", gs_paper="GS1", syllabus_topic="Ports", prelims_pointers=["Fact B"]),
            TopicNote(title="Microsoft Outage: Centralised Internet Infrastructure Risks", gs_paper="GS3", syllabus_topic="Tech", prelims_pointers=["MS A"]),
            TopicNote(title="Microsoft IT Outage and Digital Infrastructure Resilience", gs_paper="GS3", syllabus_topic="Tech", prelims_pointers=["MS B"]),
        ])
        assert len(deduped) == 2
        assert deduped[0].prelims_pointers == ["Fact A", "Fact B"]
        assert deduped[1].prelims_pointers == ["MS A", "MS B"]

        # Fuzzy cross-note merge into existing Monetary Policy Framework.md
        near_dup = ProcessedDocument(
            document_title="Near Dup",
            topics=[TopicNote(title="RBI Monetary Policy Framework Update", gs_paper="GS2", syllabus_topic="Economy", prelims_pointers=["Fuzzy merged fact"])],
            mcqs=[],
        )
        save_topic_notes(near_dup, "daily_ca_3.pdf", note_date=today, vault_path=vault)
        assert "Fuzzy merged fact" in gs3_note.read_text(encoding="utf-8")

        # Verify scheduled vault-wide deduplication (deduplicate_vault_notes)
        dup_file = vault / CA_FOLDER_NAME / "GS3" / "RBI Monetary Policy Framework Analysis.md"
        dup_file.write_text("# RBI Monetary Policy\n- Extra repo point\n", encoding="utf-8")
        merged = deduplicate_vault_notes(vault_path=vault)
        assert len(merged) == 1
        assert not dup_file.exists()
        assert "Extra repo point" in gs3_note.read_text(encoding="utf-8")

        # Verify dynamic Gemini model ranking (auto-discovers newest 5) & recovery hint
        ranked = _rank_gemini_models([
            "models/gemini-2.5-flash",
            "models/gemini-3.5-flash-lite",
            "models/gemini-3.8-flash",
            "models/gemini-4.0-flash",
            "models/gemini-3.9-flash",
            "models/gemini-3.7-flash",
            "models/gemini-3.9-pro-image",
        ])
        assert ranked == [
            "gemini-4.0-flash",
            "gemini-3.9-flash",
            "gemini-3.8-flash",
            "gemini-3.7-flash",
            "gemini-3.5-flash-lite",
        ]
        assert "503" in _format_gemini_recovery_hint(RuntimeError("503 UNAVAILABLE"))
        assert "05:30 IST" in _format_gemini_recovery_hint(RuntimeError("429 RESOURCE_EXHAUSTED"))

        # Verify ProcessedDocument tolerates malformed stray strings from Groq fallback
        dirty = ProcessedDocument.model_validate({
            "document_title": "Test",
            "topics": [
                "",
                "mcqs",
                ":",
                '{"title": "Labour Codes One Year", "gs_paper": "GS 2", "syllabus_topic": "Labour"}',
            ],
            "mcqs": ["bad", {"question": "Q1?", "options": ["A", "B", "C", "D"], "correct_index": 0, "explanation": "Exp", "gs_paper": "GS-3"}],
        })
        assert len(dirty.topics) == 1 and dirty.topics[0].title == "Labour Codes One Year"
        assert dirty.topics[0].gs_paper == "GS2"
        assert len(dirty.mcqs) == 1 and dirty.mcqs[0].gs_paper == "GS3"

        # Verify Monthly Digest TOC parsing, month detection, and Monthly Index creation
        toc_sample = "1) BAIL IN INDIA ....... 3\n45) VULTURE SAFE ZONE ....... 32\n"
        assert parse_toc_lines(toc_sample) == ["BAIL IN INDIA", "VULTURE SAFE ZONE"]
        assert detect_month_label("January-Digest-2026-1-1.pdf", "") == "January 2026"
        assert detect_pdf_type("January-Digest-2026-1-1.pdf", "", toc_count=47) == "monthly_digest"

        save_topic_notes(doc, "January-Digest-2026-1-1.pdf", note_date=today, vault_path=vault, monthly_label="January 2026")
        monthly_idx = vault / CA_FOLDER_NAME / "Monthly Index" / "January 2026.md"
        assert monthly_idx.exists()
        assert "[[Monetary Policy Framework]]" in monthly_idx.read_text(encoding="utf-8")

        dup_doc = ProcessedDocument(
            document_title="Duplicate Merge Test",
            topics=[
                TopicNote(
                    title="Monetary Policy Framework",
                    gs_paper="GS3",
                    syllabus_topic="Indian Economy & Monetary Policy",
                    tags=["rbi"],
                    image_indices=[0],
                    prelims_pointers=["New pointer on CRR"],
                    detailed_analysis=["New analysis bullet."],
                )
            ],
            mcqs=[],
        )
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (10, 10), color="red").save(buf, format="JPEG")
        save_topic_notes(
            dup_doc,
            "daily_ca_2.pdf",
            note_date=today,
            vault_path=vault,
            image_blobs=[(0, ".jpg", buf.getvalue())],
        )
        merged_text = gs3_note.read_text(encoding="utf-8")
        assert "![[monetary_policy_framework.png]]" in merged_text
        assert (vault / "ZZ PICS" / "monetary_policy_framework.png").exists()
        assert "New pointer on CRR" in merged_text


def test_smart_dedup_and_most_similar_merge() -> None:
    from ai_processor import deduplicate_topics
    from obsidian_writer import deduplicate_vault_notes

    # 1. In-batch deduplication picks most similar topic and drops reworded duplicates
    t1 = TopicNote(
        title="RBI Monetary Policy Framework",
        gs_paper="GS3",
        syllabus_topic="Indian Economy & Monetary Policy",
        prelims_pointers=["MPC has 6 members headed by the RBI Governor."],
        detailed_analysis=["Inflation targeting band is 4% +/- 2% under the RBI Act."],
    )
    t2 = TopicNote(
        title="Monetary Policy Framework of RBI",
        gs_paper="GS3",
        syllabus_topic="Indian Economy & Monetary Policy",
        prelims_pointers=[
            "MPC has 6 members headed by RBI Governor",  # near-duplicate -> skipped
            "Flexible Inflation Targeting adopted in 2016",  # unique -> retained
        ],
        detailed_analysis=["Repo rate decisions require a majority vote."],
    )
    deduped = deduplicate_topics([t1, t2])
    assert len(deduped) == 1
    assert len(deduped[0].prelims_pointers) == 2
    assert "Flexible Inflation Targeting adopted in 2016" in deduped[0].prelims_pointers
    assert "Repo rate decisions require a majority vote." in deduped[0].detailed_analysis

    # 2. Vault deduplication merges most-similar notes, retains unique data, avoids repetition, updates Monthly Index
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp)
        gs3_dir = vault / CA_FOLDER_NAME / "GS3"
        monthly_dir = vault / CA_FOLDER_NAME / "Monthly Index"
        gs3_dir.mkdir(parents=True)
        monthly_dir.mkdir(parents=True)

        note_rich = gs3_dir / "BepiColombo Enters Mercury Orbit.md"
        note_short = gs3_dir / "BepiColombo Two Orbiters Mercury.md"
        note_rich.write_text(
            "---\ndate: 2026-11-26\n---\n\n# BepiColombo Enters Mercury Orbit\n\n"
            "## Prelims Pointers\n- Joint ESA and JAXA mission launched in 2018 to study Mercury.\n"
            "## Detailed Analysis\n- Uses solar-electric propulsion and nine planetary flybys before Mercury orbit insertion.\n",
            encoding="utf-8",
        )
        note_short.write_text(
            "---\ndate: 2026-11-26\n---\n\n# BepiColombo Two Orbiters Mercury\n\n"
            "## Prelims Pointers\n- Joint ESA-JAXA mission launched in 2018 to study Mercury\n"
            "- Carries two orbiters: MPO and Mio (MMO).\n",
            encoding="utf-8",
        )
        m_idx = monthly_dir / "November 2026.md"
        m_idx.write_text("- [[BepiColombo Two Orbiters Mercury]]\n", encoding="utf-8")

        merged = deduplicate_vault_notes(vault_path=vault)
        assert merged == [("BepiColombo Enters Mercury Orbit.md", "BepiColombo Two Orbiters Mercury.md")]
        assert note_rich.exists() and not note_short.exists()
        rich_text = note_rich.read_text(encoding="utf-8")
        assert "Carries two orbiters: MPO and Mio (MMO)." in rich_text
        # Repeated bullet should not be duplicated
        assert rich_text.count("2018") == 1
        assert "[[BepiColombo Enters Mercury Orbit]]" in m_idx.read_text(encoding="utf-8")

    # 3. Stemming ('Reviving' vs 'Revival') and rare-token + body-verified merging ('Thirupparankundram')
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp)
        gs2_dir = vault / CA_FOLDER_NAME / "GS2"
        gs2_dir.mkdir(parents=True)

        saarc_1 = gs2_dir / "Reviving South Asian Regionalism and SAARC.md"
        saarc_2 = gs2_dir / "SAARC Case for Revival.md"
        saarc_1.write_text(
            "# Reviving South Asian Regionalism and SAARC\n\n"
            "- SAARC summit has remained stalled since 2014 amid India-Pakistan tensions.\n"
            "- South Asia remains one of the least economically integrated regions.\n",
            encoding="utf-8",
        )
        saarc_2.write_text(
            "# SAARC Case for Revival\n\n- Sub-regional BBIN connectivity can complement SAARC revival.\n",
            encoding="utf-8",
        )

        thiru_1 = gs2_dir / "Thirupparankundram Hill Dispute and Judicial Orders.md"
        thiru_2 = gs2_dir / "Thirupparankundram Article 144.md"
        thiru_1.write_text(
            "# Thirupparankundram Hill Dispute and Judicial Orders\n\n"
            "- Madras High Court Madurai Bench heard the Karthigai Deepam lamp petition at Subramaniya Swamy temple.\n"
            "- Court examined law-and-order balance and customary worship rights.\n"
            "- State authorities filed a compliance report on perimeter security.\n",
            encoding="utf-8",
        )
        thiru_2.write_text(
            "# Thirupparankundram Article 144\n\n"
            "- District collector imposed Section 144 prohibitory orders around the hilltop for 15 days.\n"
            "- Madras High Court Madurai Bench heard the Karthigai Deepam lamp petition at Subramaniya Swamy temple.\n",
            encoding="utf-8",
        )

        merged = deduplicate_vault_notes(vault_path=vault)
        kept_names = {k for k, _ in merged}
        assert len(merged) == 2
        assert "Reviving South Asian Regionalism and SAARC.md" in kept_names
        assert "Thirupparankundram Hill Dispute and Judicial Orders.md" in kept_names
        assert "BBIN connectivity" in saarc_1.read_text(encoding="utf-8")
        assert "Section 144 prohibitory orders" in thiru_1.read_text(encoding="utf-8")


if __name__ == "__main__":
    test_syllabus_normalization()
    test_hybrid_pdf_splitting_and_cleanup()
    test_obsidian_writer_and_quiz_export()
    test_smart_dedup_and_most_similar_merge()
    print("All UPSC CA bot tests passed!")
