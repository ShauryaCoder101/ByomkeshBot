"""
Byomkesh Bot -- De--Identifier  (Iteration 7)
Applies de--identification actions to every finding:
  • GENERALIZE -- replace with a broader category (age -> range, date -> year)
  • REMOVE      -- strip the value entirely
  • SPOOF       -- replace with realistic fake data (via Faker)
  • BLACKOUT    -- replace with ████ / [REDACTED]
  • BEEP        -- for audio: mark as [BEEPED] with timestamp

Selection logic picks the most appropriate action per entity type.
"""

from __future__ import annotations

import logging
from typing import List

from models import (
    Finding, FindingCategory, DeidentAction,
    DeidentifiedItem, WatermarkFinding,
)

logger = logging.getLogger("byomkesh.deidentifier")

# ── Faker instance (lazy) ────────────────────────────────────────
_faker = None


def _get_faker():
    global _faker
    if _faker is None:
        from faker import Faker
        _faker = Faker()
    return _faker


# ── Action selection rules ───────────────────────────────────────
#  Maps entity_type -> preferred DeidentAction

_ACTION_MAP = {
    # Direct PII -- remove or spoof
    "PERSON":               DeidentAction.SPOOF,
    "EMAIL":                DeidentAction.SPOOF,
    "PHONE":                DeidentAction.SPOOF,
    "SSN":                  DeidentAction.BLACKOUT,
    "MRN":                  DeidentAction.BLACKOUT,
    "NPI":                  DeidentAction.BLACKOUT,
    "DEA":                  DeidentAction.BLACKOUT,
    "DATE_OF_BIRTH":        DeidentAction.GENERALIZE,
    "IP_ADDRESS":           DeidentAction.BLACKOUT,
    "AADHAAR":              DeidentAction.BLACKOUT,
    "URL":                  DeidentAction.REMOVE,
    "FACE":                 DeidentAction.BLACKOUT,
    "GPS_LOCATION":         DeidentAction.REMOVE,
    "CREDIT_CARD":          DeidentAction.BLACKOUT,
    "US_SSN":               DeidentAction.BLACKOUT,

    # EXIF
    "EXIF_MAKE":            DeidentAction.REMOVE,
    "EXIF_MODEL":           DeidentAction.REMOVE,
    "EXIF_ARTIST":          DeidentAction.REMOVE,
    "EXIF_COPYRIGHT":       DeidentAction.REMOVE,
    "EXIF_CAMERAOWNERNAME": DeidentAction.REMOVE,
    "EXIF_DATETIME":        DeidentAction.GENERALIZE,
    "EXIF_DATETIMEORIGINAL":DeidentAction.GENERALIZE,

    # Quasi--identifiers -- generalise or remove
    "AGE":                  DeidentAction.GENERALIZE,
    "ZIP_CODE":             DeidentAction.GENERALIZE,
    "DOCTOR_NAME":          DeidentAction.SPOOF,
    "HOSPITAL_NAME":        DeidentAction.SPOOF,
    "LOCATION":             DeidentAction.GENERALIZE,
    "ORGANIZATION":         DeidentAction.GENERALIZE,
    "SERVICE_DATE":         DeidentAction.GENERALIZE,
    "DATE":                 DeidentAction.GENERALIZE,
    "GPE":                  DeidentAction.GENERALIZE,
    "LOC":                  DeidentAction.GENERALIZE,
    "ORG":                  DeidentAction.GENERALIZE,

    # Sensitive
    "MEDICAL_CONDITION":    DeidentAction.GENERALIZE,
    "MEDICAL_SPECIALTY":    DeidentAction.GENERALIZE,
    "GENDER":               DeidentAction.REMOVE,
    "ETHNICITY":            DeidentAction.REMOVE,
}


# ── Public API ───────────────────────────────────────────────────

def deidentify_findings(findings: List[Finding]) -> List[DeidentifiedItem]:
    """
    For each finding, decide on a de--identification action and produce
    the replacement value.
    """
    items: List[DeidentifiedItem] = []
    for f in findings:
        action = _ACTION_MAP.get(f.entity_type, DeidentAction.BLACKOUT)

        # Audio findings default to BEEP
        if f.source_type == "audio":
            action = DeidentAction.BEEP

        replacement = _apply(action, f)
        items.append(DeidentifiedItem(
            original=f,
            action=action,
            replacement=replacement,
        ))
    return items


def deidentify_text(text: str, findings: List[Finding]) -> str:
    """
    Return a copy of *text* with all findings replaced in--place.
    Replacements are applied from right to left so positions stay valid.
    """
    items = deidentify_findings(findings)

    # Build (start, end, replacement) list -- only for findings with char positions
    edits = []
    for item in items:
        loc = item.original.location
        if "chars" in loc:
            try:
                parts = loc.replace("chars ", "").split("-")
                start, end = int(parts[0]), int(parts[1])
                edits.append((start, end, item.replacement))
            except (ValueError, IndexError):
                continue

    # Sort descending so we replace from end -> start
    edits.sort(key=lambda e: e[0], reverse=True)

    result = text
    for start, end, repl in edits:
        result = result[:start] + repl + result[end:]

    return result


# ── Replacement generators ───────────────────────────────────────

def _apply(action: DeidentAction, finding: Finding) -> str:
    """Generate the replacement string for a given action + finding."""
    if action == DeidentAction.BLACKOUT:
        return "█" * min(len(finding.value), 20)

    if action == DeidentAction.BEEP:
        return f"[BEEPED @ {finding.location}]"

    if action == DeidentAction.REMOVE:
        return "[REMOVED]"

    if action == DeidentAction.SPOOF:
        return _spoof(finding)

    if action == DeidentAction.GENERALIZE:
        return _generalize(finding)

    return "[REDACTED]"


def _spoof(finding: Finding) -> str:
    """Replace with realistic fake data."""
    fake = _get_faker()
    et = finding.entity_type
    if et in ("PERSON", "DOCTOR_NAME"):
        return f"Dr. {fake.last_name()}" if "DOCTOR" in et else fake.name()
    if et == "EMAIL":
        return fake.email()
    if et == "PHONE":
        return fake.phone_number()
    if et == "HOSPITAL_NAME":
        return f"{fake.city()} General Hospital"
    if et == "ORGANIZATION":
        return fake.company()
    return fake.word().title()


def _generalize(finding: Finding) -> str:
    """Replace with a more general / less specific value."""
    et = finding.entity_type
    val = finding.value

    if et == "AGE":
        return _generalize_age(val)
    if et in ("DATE_OF_BIRTH", "DATE", "SERVICE_DATE",
              "EXIF_DATETIME", "EXIF_DATETIMEORIGINAL"):
        return _generalize_date(val)
    if et == "ZIP_CODE":
        return val[:3] + "XX" if len(val) >= 5 else "[ZIP]"
    if et in ("LOCATION", "GPE", "LOC"):
        return "[REGION]"
    if et in ("ORGANIZATION", "ORG"):
        return "[ORGANIZATION]"
    if et == "MEDICAL_CONDITION":
        return "[MEDICAL CONDITION]"
    if et == "MEDICAL_SPECIALTY":
        return "[SPECIALTY]"

    return "[GENERALIZED]"


def _generalize_age(val: str) -> str:
    """e.g. '45 years old' -> '40--50 years'"""
    import re
    m = re.search(r"\d+", val)
    if m:
        age = int(m.group())
        decade = (age // 10) * 10
        return f"{decade}-{decade + 10} years"
    return "[AGE RANGE]"


def _generalize_date(val: str) -> str:
    """e.g. '03/15/1990' -> '1990'"""
    import re
    m = re.search(r"(\d{4})", val)
    if m:
        return m.group(1)
    # Try two--digit year
    m = re.search(r"(\d{2})$", val)
    if m:
        yr = int(m.group(1))
        full = 2000 + yr if yr < 50 else 1900 + yr
        return str(full)
    return "[DATE]"
