"""
paper_validator.py - AgentScholar
─────────────────────────────────────────────────────────────────────────────
Lightweight heuristic validator that checks whether an uploaded document
is a research paper before allowing agents to process it.

Uses keyword and structural signals from the first ~3000 chars of text.
No LLM call — instant, zero cost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# Strong signals that something IS a research paper
RESEARCH_SIGNALS = [
    r"\babstract\b",
    r"\bintroduction\b",
    r"\bmethodology\b",
    r"\bmethods\b",
    r"\bconclusion[s]?\b",
    r"\breferences\b",
    r"\bbibliography\b",
    r"\bdoi\b",
    r"\barxiv\b",
    r"\bjournal\b",
    r"\bproceedings\b",
    r"\bpeer[\s-]?review",
    r"\bexperiment[s]?\b",
    r"\bhypothesis\b",
    r"\bliterature review\b",
    r"\brelated work\b",
    r"\bfigure \d+\b",
    r"\btable \d+\b",
    r"\bet al\.",
    r"\bieee\b",
    r"\bacm\b",
    r"\bspringer\b",
    r"\belsevier\b",
]

# Strong signals that something is NOT a research paper
NON_RESEARCH_SIGNALS = [
    r"\binvoice\b",
    r"\breceipt\b",
    r"\bpurchase order\b",
    r"\bpayment\b",
    r"\bbank statement\b",
    r"\bresume\b",
    r"\bcurriculum vitae\b",
    r"\bjob description\b",
    r"\bcover letter\b",
    r"\bshopping list\b",
    r"\bmenu\b",
    r"\brecipe\b",
    r"\blog[s]? for\b",
    r"\bdear (sir|madam|hiring)\b",
    r"\bsincerely\b",
    r"\bto whom it may concern\b",
]

RESEARCH_THRESHOLD = 4   # need at least this many research signals
NON_RESEARCH_MAX = 2     # if this many non-research signals, reject


@dataclass
class ValidationResult:
    is_valid: bool
    confidence: int          # 0–100
    reason: str              # human-readable explanation
    signals_found: list[str] # which research keywords were detected
    doc_type_guess: str      # e.g. "Invoice", "Resume", "Research Paper"


def _extract_text_sample(file_path: str, max_chars: int = 4000) -> str:
    """Extract a text sample from the file for heuristic analysis."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    try:
        if suffix == ".txt":
            return path.read_text(errors="ignore")[:max_chars]

        elif suffix == ".pdf":
            try:
                import fitz  # PyMuPDF
                doc = fitz.open(file_path)
                text = ""
                for page_num in range(min(4, len(doc))):   # first 4 pages
                    text += doc[page_num].get_text()
                    if len(text) >= max_chars:
                        break
                doc.close()
                return text[:max_chars]
            except ImportError:
                # Fallback: pypdf
                from pypdf import PdfReader
                reader = PdfReader(file_path)
                text = ""
                for page in reader.pages[:4]:
                    text += page.extract_text() or ""
                    if len(text) >= max_chars:
                        break
                return text[:max_chars]

        elif suffix == ".docx":
            from docx import Document
            doc = Document(file_path)
            text = "\n".join(p.text for p in doc.paragraphs[:60])
            return text[:max_chars]

        else:
            return ""

    except Exception:
        return ""


def _guess_document_type(text: str, non_research_hits: list[str]) -> str:
    """Give a user-friendly name for what the document seems to be."""
    t = text.lower()
    if any(k in t for k in ["invoice", "receipt", "payment due", "purchase order"]):
        return "Invoice / Receipt"
    if any(k in t for k in ["resume", "curriculum vitae", "work experience", "linkedin"]):
        return "Resume / CV"
    if any(k in t for k in ["dear", "sincerely", "cover letter", "to whom it may concern"]):
        return "Letter / Email"
    if any(k in t for k in ["recipe", "ingredients", "instructions", "serves"]):
        return "Recipe / Instructions"
    if any(k in t for k in ["menu", "price", "available", "order online"]):
        return "Menu / Catalogue"
    if any(k in t for k in ["log", "report date", "status", "completed"]):
        return "Log / Status Report"
    if non_research_hits:
        return "General Document"
    return "Unknown Document Type"


def validate_research_paper(file_path: str) -> ValidationResult:
    """
    Check whether a document is a research paper.

    Returns a ValidationResult with is_valid=True if the document
    looks like a research paper, False otherwise.
    """
    text = _extract_text_sample(file_path)

    if not text.strip():
        return ValidationResult(
            is_valid=False,
            confidence=0,
            reason=(
                "The document appears to be empty or could not be read. "
                "Please upload a readable PDF, TXT, or DOCX file."
            ),
            signals_found=[],
            doc_type_guess="Unreadable File",
        )

    text_lower = text.lower()

    # Count research signals
    research_hits = [
        pat for pat in RESEARCH_SIGNALS
        if re.search(pat, text_lower)
    ]

    # Count non-research signals
    non_research_hits = [
        pat for pat in NON_RESEARCH_SIGNALS
        if re.search(pat, text_lower)
    ]

    hit_count = len(research_hits)
    non_hit_count = len(non_research_hits)

    # Decision logic
    if non_hit_count >= NON_RESEARCH_MAX and hit_count < RESEARCH_THRESHOLD:
        doc_type = _guess_document_type(text, non_research_hits)
        return ValidationResult(
            is_valid=False,
            confidence=max(0, 100 - hit_count * 10),
            reason=(
                f"This document appears to be a **{doc_type}**, not a research paper. "
                f"AgentScholar is designed to analyse academic and scientific papers. "
                f"Please upload a research paper (PDF with Abstract, Methods, References, etc.)."
            ),
            signals_found=research_hits,
            doc_type_guess=doc_type,
        )

    if hit_count < RESEARCH_THRESHOLD:
        doc_type = _guess_document_type(text, non_research_hits)
        confidence = int((hit_count / RESEARCH_THRESHOLD) * 100)
        return ValidationResult(
            is_valid=False,
            confidence=confidence,
            reason=(
                f"This document does not appear to be a research paper. "
                f"Only {hit_count} of {RESEARCH_THRESHOLD} required academic signals were found "
                f"(e.g. Abstract, Methods, References, DOI). "
                f"It looks more like a **{doc_type}**. "
                f"Please upload an academic research paper."
            ),
            signals_found=research_hits,
            doc_type_guess=doc_type,
        )

    # Passed — it looks like a research paper
    confidence = min(100, int((hit_count / len(RESEARCH_SIGNALS)) * 100) + 50)
    return ValidationResult(
        is_valid=True,
        confidence=min(100, confidence),
        reason=f"Document validated as a research paper ({hit_count} academic signals found).",
        signals_found=research_hits,
        doc_type_guess="Research Paper",
    )