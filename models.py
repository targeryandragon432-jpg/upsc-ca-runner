"""Pydantic schemas for UPSC CSE Current Affairs notes, Mains questions, and Prelims MCQs."""

import json
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator, model_validator

from syllabus import normalize_gs_paper


GSPaper = Literal["GS1", "GS2", "GS3", "GS4", "Prelims"]


class MainsQuestion(BaseModel):
    """A UPSC Mains-style practice question with structured model answer points."""

    question: str = Field(default="", description="UPSC Mains-style analytical question (e.g., 150/250 words)")
    intro: str = Field(default="", description="Concise introduction (definition, context, or data point)")
    body_points: list[str] = Field(
        default_factory=list,
        description="Structured multi-dimensional points (constitutional, economic, social, challenges)",
    )
    way_forward: list[str] = Field(
        default_factory=list,
        description="Actionable recommendations / conclusion points",
    )

    @model_validator(mode="before")
    @classmethod
    def _ensure_question(cls, data: Any) -> Any:
        if isinstance(data, dict) and not (data.get("question") or "").strip():
            # Some fallback models put the prompt inside `intro` or `prompt`
            fallback = (data.get("prompt") or data.get("intro") or "").strip()
            if fallback:
                data["question"] = fallback
        return data


class TopicNote(BaseModel):
    """A single UPSC CSE Current Affairs topic note."""

    title: str = Field(description="Clear, concise topic title suitable for a filename")
    gs_paper: GSPaper = Field(description="Primary UPSC CSE paper: GS1, GS2, GS3, GS4, or Prelims")
    syllabus_topic: str = Field(description="Exact UPSC CSE syllabus sub-topic")
    tags: list[str] = Field(default_factory=list, description="Short lowercase Obsidian tags")
    vault_links: list[str] = Field(
        default_factory=list,
        description="Matching index note names from 3 MAINS INDEX / 4 PRELIMS INDEX (e.g., GS 2-POLITY, PRE-POLITY)",
    )
    page_numbers: list[int] = Field(
        default_factory=list,
        description="1-based PDF page numbers where this topic appears",
    )
    image_indices: list[int] = Field(
        default_factory=list,
        description="0-based indices of extracted PDF images (IMAGE_0, IMAGE_1, ...) that belong specifically to this topic",
    )
    prelims_pointers: list[str] = Field(
        default_factory=list,
        description="High-yield Prelims facts: dates, articles, bodies, locations, species, indices",
    )
    detailed_analysis: list[str] = Field(
        default_factory=list,
        description="Comprehensive bullet points covering context, provisions, significance, and challenges",
    )
    mains_question: MainsQuestion | None = Field(
        default=None,
        description="Mains practice question with model answer points (omit for pure Prelims trivia)",
    )

    @field_validator("gs_paper", mode="before")
    @classmethod
    def _norm_gs(cls, v: Any) -> str:
        return normalize_gs_paper(str(v or ""))


class PrelimsMCQ(BaseModel):
    """A UPSC Prelims-style MCQ (statement-based or conceptual)."""

    question: str = Field(
        description=(
            "UPSC Prelims-style question. Use numbered statements ('Consider the following statements: "
            "1. ... 2. ... Which of the above is/are correct?') where appropriate. "
            "Keep under 280 chars when possible for Telegram Quiz Polls."
        )
    )
    options: list[str] = Field(description="Exactly 4 options (each ideally under 95 chars)")
    correct_index: int = Field(ge=0, le=3, description="0-based index of the correct option (0-3)")
    explanation: str = Field(description="Concise explanation (ideally under 190 chars)")
    gs_paper: GSPaper = Field(default="Prelims", description="GS1, GS2, GS3, GS4, or Prelims")
    question_type: Literal["statement", "conceptual"] = Field(default="statement")

    @field_validator("gs_paper", mode="before")
    @classmethod
    def _norm_gs(cls, v: Any) -> str:
        return normalize_gs_paper(str(v or ""))


def _coerce_item_list(items: Any, required_key: str) -> list[Any]:
    """Coerce a raw list from Python or fallback LLMs: keep BaseModel/valid dicts, parse JSON strings, drop junk."""
    if not isinstance(items, list):
        return []
    cleaned: list[Any] = []
    for item in items:
        if isinstance(item, BaseModel):
            cleaned.append(item)
        elif isinstance(item, dict) and (item.get(required_key) or "").strip():
            cleaned.append(item)
        elif isinstance(item, str):
            s = item.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, dict) and (parsed.get(required_key) or "").strip():
                        cleaned.append(parsed)
                except Exception:
                    pass
    return cleaned


class ProcessedDocument(BaseModel):
    """Complete output extracted from a Current Affairs PDF."""

    document_title: str = Field(default="Current Affairs", description="Overall title of the PDF")
    topics: list[TopicNote] = Field(default_factory=list)
    mcqs: list[PrelimsMCQ] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _clean_lists(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "topics" in data:
                data["topics"] = _coerce_item_list(data["topics"], "title")
            if "mcqs" in data:
                valid_mcqs = []
                for m in _coerce_item_list(data["mcqs"], "question"):
                    if isinstance(m, BaseModel) or (isinstance(m.get("options"), list) and len(m["options"]) >= 4):
                        valid_mcqs.append(m)
                data["mcqs"] = valid_mcqs
        return data


class QuizPack(BaseModel):
    """Collection of Prelims MCQs generated from recent Obsidian notes."""

    mcqs: list[PrelimsMCQ] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _clean_mcqs(cls, data: Any) -> Any:
        if isinstance(data, dict) and "mcqs" in data:
            valid_mcqs = []
            for m in _coerce_item_list(data["mcqs"], "question"):
                if isinstance(m, BaseModel) or (isinstance(m.get("options"), list) and len(m["options"]) >= 4):
                    valid_mcqs.append(m)
            data["mcqs"] = valid_mcqs
        return data
