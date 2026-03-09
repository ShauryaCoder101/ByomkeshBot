"""
Byomkesh Bot -- Data Models
Shared data--classes used across every module.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ── Enumerations ─────────────────────────────────────────────────

class FindingCategory(Enum):
    PII = "PII"
    QUASI_IDENTIFIER = "QUASI_IDENTIFIER"
    SENSITIVE = "SENSITIVE"
    WATERMARK = "WATERMARK"
    LINKAGE_RESULT = "LINKAGE_RESULT"


class DeidentAction(Enum):
    GENERALIZE = "GENERALIZE"
    REMOVE = "REMOVE"
    SPOOF = "SPOOF"
    BLACKOUT = "BLACKOUT"
    BEEP = "BEEP"


# ── Core data--classes ────────────────────────────────────────────

@dataclass
class Finding:
    """A single piece of potentially identifying information."""
    category: FindingCategory
    entity_type: str          # e.g. PERSON, EMAIL, PHONE, MRN ...
    value: str                # the raw text / content found
    source: str               # filename or identifier of the source
    source_type: str          # "text" | "image" | "audio"
    confidence: float         # 0.0 - 1.0
    location: str             # line number, timestamp, bounding--box ...
    iteration: int            # which pipeline iteration found it
    context: str = ""         # surrounding text for context

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dict (JSON-safe)."""
        start, end = self.parse_char_offsets()
        return {
            "category": self.category.value,
            "entity_type": self.entity_type,
            "value": self.value,
            "source": self.source,
            "source_type": self.source_type,
            "confidence": self.confidence,
            "location": self.location,
            "start": start,
            "end": end,
            "iteration": self.iteration,
            "context": self.context,
        }

    def parse_char_offsets(self) -> tuple[int, int]:
        """Extract (start, end) character offsets from ``self.location``.
        Returns (-1, -1) if the location string cannot be parsed."""
        m = re.match(r"chars?\s+(\d+)\s*[-–]\s*(\d+)", self.location)
        if m:
            return int(m.group(1)), int(m.group(2))
        return -1, -1


@dataclass
class WatermarkFinding:
    """A watermark detected in an image."""
    source: str
    watermark_text: str
    watermark_type: str       # "visible_text" | "logo" | "frequency"
    confidence: float
    details: str = ""


@dataclass
class LinkageResult:
    """Result of a record--linkage / re--identification attempt."""
    query: str
    source_db: str            # "pubmed" | "web" | "combined"
    matches: List[Dict[str, Any]] = field(default_factory=list)
    risk_score: float = 0.0
    deduction: str = ""


@dataclass
class DeidentifiedItem:
    """Describes how a single finding was de--identified."""
    original: Finding
    action: DeidentAction
    replacement: str


@dataclass
class IterationReport:
    """Summary of a single pipeline iteration."""
    iteration: int
    name: str
    findings: List[Finding] = field(default_factory=list)
    watermarks: List[WatermarkFinding] = field(default_factory=list)
    summary: str = ""


@dataclass
class FinalReport:
    """Aggregated result of the full de-identification pipeline."""
    iterations: List[IterationReport] = field(default_factory=list)
    linkage_results: List[LinkageResult] = field(default_factory=list)
    deidentified_items: List[DeidentifiedItem] = field(default_factory=list)
    risk_assessment: str = ""

    # ── PII classification (AI-categorised) ──
    pii_numbers: List[Finding] = field(default_factory=list)   # numeric IDs: phone, Aadhaar, MRN, PIN, emp ID
    pii_words: List[Finding] = field(default_factory=list)     # proper nouns: names, hospitals, labs, locations

    # ── Linked URL heading analysis ──
    linked_url_headings: List[Dict[str, Any]] = field(default_factory=list)

    # ── Annotated blog (original blog with PII/quasi-ID highlighted) ──
    annotated_blog_html: str = ""               # the original blog HTML with highlighted PIIs

    # ── AI layer outputs ──
    ai_findings_removed: int = 0                # false positives removed by AI filter
    ai_comprehensive_report: str = ""           # full-context analysis (timeline, IDs, location, diseases)
    ai_surgical_queries: List[Dict[str, Any]] = field(default_factory=list)   # AI-crafted search queries
    ai_surgical_results: List[Dict[str, Any]] = field(default_factory=list)   # search results
    ai_surgical_analysis: str = ""              # AI analysis of search results

    # ── Totals ──
    total_pii_found: int = 0
    total_quasi_ids_found: int = 0
    total_sensitive_found: int = 0
    total_watermarks_found: int = 0
