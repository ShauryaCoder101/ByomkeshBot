"""
Byomkesh Bot -- Helpers
Small reusable utilities shared across modules.
"""

from __future__ import annotations

import re
import logging
from typing import List, Tuple

logger = logging.getLogger("byomkesh.helpers")


# ── Medical--specific regex patterns ─────────────────────────────

PATTERNS = {
    "EMAIL": re.compile(
        r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Z|a-z]{2,}\b"
    ),
    "PHONE": re.compile(
        r"(?:\+?\d{1,3}[\s\-]?)?\(?\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{3,4}"
    ),
    "SSN": re.compile(r"\b\d{3}[\-\s]?\d{2}[\-\s]?\d{4}\b"),
    "MRN": re.compile(
        r"\b(?:MRN|Medical\s*Record\s*(?:Number|No\.?|#))\s*[:=#]?\s*(\w{4,15})\b",
        re.IGNORECASE,
    ),
    "NPI": re.compile(r"\b(?:NPI)\s*[:=#]?\s*(\d{10})\b", re.IGNORECASE),
    "DEA": re.compile(
        r"\b(?:DEA)\s*[:=#]?\s*([A-Z]{2}\d{7})\b", re.IGNORECASE
    ),
    "DATE_OF_BIRTH": re.compile(
        r"\b(?:DOB|Date\s*of\s*Birth|Birth\s*Date)\s*[:=]?\s*"
        r"(\d{1,2}[\-/\.]\d{1,2}[\-/\.]\d{2,4})\b",
        re.IGNORECASE,
    ),
    "IP_ADDRESS": re.compile(
        r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
    ),
    # NOTE: Generic DATE regex removed -- too broad; flags every date on a
    # page (lab timestamps, screenshot dates, prescription dates).
    # DATE_OF_BIRTH (above) catches DOB with label context, and
    # ADMISSION_DATE in quasi_identifiers.py catches service dates.
    "ZIP_CODE": re.compile(r"\b\d{5}(?:\-\d{4})?\b"),
    "URL": re.compile(
        r"https?://[^\s<>\"']+|www\.[^\s<>\"']+"
    ),
    "AADHAAR": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
}


def regex_scan(text: str) -> List[Tuple[str, str, int, int]]:
    """
    Scan *text* with all regex patterns.

    Returns list of ``(entity_type, matched_value, start, end)``.
    """
    hits: List[Tuple[str, str, int, int]] = []
    for label, pat in PATTERNS.items():
        for m in pat.finditer(text):
            value = m.group(0).strip()
            if len(value) < 3:
                continue
            hits.append((label, value, m.start(), m.end()))
    return hits


def truncate(text: str, max_len: int = 120) -> str:
    """Truncate text for display in reports."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def extract_context(text: str, start: int, end: int, window: int = 50) -> str:
    """Return a snippet of text surrounding the match."""
    ctx_start = max(0, start - window)
    ctx_end = min(len(text), end + window)
    snippet = text[ctx_start:ctx_end]
    return f"...{snippet}..." if ctx_start > 0 or ctx_end < len(text) else snippet


def sanitize_for_html(text: str) -> str:
    """Escape HTML special characters."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
