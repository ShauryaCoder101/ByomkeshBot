"""
Byomkesh Bot -- Image PII Detector  (Iterations 1 & 2)
Analyses images for PII via:
  * OCR text extraction  ->  text PII pipeline
  * Face detection        ->  flagged as visual PII
  * EXIF metadata         ->  GPS, device info, timestamps

OCR strategy:
  1. Try Tesseract (if installed)
  2. Fall back to Gemini Vision API (multimodal -- reads lab reports, prescriptions)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from models import Finding, FindingCategory
from config import Config

logger = logging.getLogger("byomkesh.image_pii")

# ── Module-level OCR text cache ──────────────────────────────────
# Stores {image_filename: extracted_text} so the pipeline can feed
# OCR results into the AI data exploiter and rare-disease detector.
_ocr_text_cache: Dict[str, str] = {}


def get_all_ocr_texts() -> Dict[str, str]:
    """Return all OCR-extracted text collected so far."""
    return dict(_ocr_text_cache)


# ── Public API ───────────────────────────────────────────────────

def scan_image(fpath: Path, iteration: int = 1) -> List[Finding]:
    """
    Full PII scan on a single image file.
    Returns combined findings from OCR, face detection, and EXIF.
    """
    findings: List[Finding] = []
    findings.extend(_ocr_scan(fpath, iteration))
    findings.extend(_face_scan(fpath, iteration))
    findings.extend(_exif_scan(fpath, iteration))
    logger.info("Image PII scan on '%s' found %d item(s).", fpath.name, len(findings))
    return findings


# ── OCR ──────────────────────────────────────────────────────────

def _ocr_scan(fpath: Path, iteration: int) -> List[Finding]:
    """
    Extract text from image and run PII detection.
    Strategy: try Tesseract first, fall back to Gemini Vision.
    """
    text = _tesseract_ocr(fpath)

    if not text:
        text = _gemini_vision_ocr(fpath)

    if not text or not text.strip():
        return []

    # Cache the OCR text for the AI data exploiter / rare disease step
    _ocr_text_cache[fpath.name] = text

    # Re-use the text PII scanner on the OCR output
    from modules.text_pii import scan_text
    findings = scan_text(
        text,
        source=fpath.name,
        source_type="image",
        iteration=iteration,
    )
    for f in findings:
        f.context = f"[OCR extracted] {f.context}"
    return findings


def _tesseract_ocr(fpath: Path) -> Optional[str]:
    """Try Tesseract OCR. Returns extracted text or None."""
    try:
        import pytesseract
        from PIL import Image

        pytesseract.pytesseract.tesseract_cmd = Config.TESSERACT_CMD
        img = Image.open(fpath)
        text = pytesseract.image_to_string(img)
        if text and text.strip():
            logger.debug("Tesseract OCR succeeded for %s (%d chars).", fpath.name, len(text))
            return text
    except ImportError:
        pass  # Tesseract not installed -- will fall back to Gemini
    except Exception:
        pass  # Tesseract failed -- will fall back to Gemini
    return None


def _gemini_vision_ocr(fpath: Path) -> Optional[str]:
    """
    Use Gemini's multimodal vision API to read text from an image.
    This is especially useful for:
      - Medical lab reports / prescriptions / discharge summaries
      - Screenshots with embedded text
      - Scanned documents
    """
    if not Config.GEMINI_API_KEY:
        return None

    try:
        from google import genai
        from PIL import Image
        import io
        import base64

        # Read image and encode as base64
        img = Image.open(fpath)

        # Skip small images (icons, buttons, social media) -- not medical content
        w, h = img.size
        if w < 150 or h < 150:
            return None
        # Skip images that are clearly icons/decorative based on filename
        name_lower = fpath.name.lower()
        skip_patterns = ("icon", "arrow", "button", "subscribe", "feed",
                         "logo", "avatar", "badge", "banner", "ad_",
                         "widget", "sidebar", "nav", "menu", "social")
        if any(p in name_lower for p in skip_patterns):
            return None

        # Convert to JPEG for smaller payload
        buf = io.BytesIO()
        rgb_img = img.convert("RGB") if img.mode != "RGB" else img
        rgb_img.save(buf, format="JPEG", quality=85)
        img_bytes = buf.getvalue()

        client = genai.Client(api_key=Config.GEMINI_API_KEY)

        response = client.models.generate_content(
            model=Config.GEMINI_MODEL,
            contents=[
                {
                    "parts": [
                        {
                            "inline_data": {
                                "mime_type": "image/jpeg",
                                "data": base64.b64encode(img_bytes).decode("ascii"),
                            }
                        },
                        {
                            "text": (
                                "Extract ALL text visible in this image. "
                                "This is a medical document (lab report, prescription, "
                                "discharge summary, or clinical image). "
                                "Preserve the layout as much as possible. "
                                "Include ALL names, numbers, dates, IDs, addresses, "
                                "hospital names, doctor names, patient names, "
                                "lab values, and any other text. "
                                "If no readable text is found, reply with just: NO_TEXT"
                            ),
                        },
                    ]
                }
            ],
            config={"max_output_tokens": 2048, "temperature": 0.0},
        )

        text = response.text.strip()
        if text and text != "NO_TEXT":
            logger.info("Gemini Vision OCR for %s: %d chars extracted.", fpath.name, len(text))
            return text

    except ImportError:
        logger.debug("google-genai not installed -- Gemini Vision OCR unavailable.")
    except Exception as exc:
        logger.debug("Gemini Vision OCR failed for %s: %s", fpath.name, exc)
    return None


# ── Face detection ───────────────────────────────────────────────

def _face_scan(fpath: Path, iteration: int) -> List[Finding]:
    """Detect human faces in an image using OpenCV Haar cascades."""
    try:
        import cv2

        img = cv2.imread(str(fpath))
        if img is None:
            return []

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        findings: List[Finding] = []
        for i, (x, y, w, h) in enumerate(faces):
            findings.append(Finding(
                category=FindingCategory.PII,
                entity_type="FACE",
                value=f"Human face #{i + 1}",
                source=fpath.name,
                source_type="image",
                confidence=0.80,
                location=f"bounding box ({x},{y},{w},{h})",
                iteration=iteration,
                context="Detected via Haar cascade face detector.",
            ))

        if findings:
            logger.info("Detected %d face(s) in %s.", len(findings), fpath.name)
        return findings

    except ImportError:
        logger.warning("OpenCV not installed -- skipping face detection.")
    except Exception as exc:
        logger.error("Face scan failed for %s: %s", fpath.name, exc)
    return []


# ── EXIF metadata ────────────────────────────────────────────────

def _exif_scan(fpath: Path, iteration: int) -> List[Finding]:
    """Extract EXIF metadata that may contain PII (GPS, device info)."""
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS, GPSTAGS

        img = Image.open(fpath)
        exif_data = img._getexif()
        if exif_data is None:
            return []

        findings: List[Finding] = []
        sensitive_tags = {
            "GPSInfo", "Make", "Model", "Software",
            "Artist", "Copyright", "CameraOwnerName",
            "BodySerialNumber", "LensSerialNumber",
            "ImageDescription", "UserComment",
            "DateTimeOriginal", "DateTime",
        }

        for tag_id, value in exif_data.items():
            tag_name = TAGS.get(tag_id, str(tag_id))
            if tag_name not in sensitive_tags:
                continue

            # Decode GPS info
            if tag_name == "GPSInfo" and isinstance(value, dict):
                gps_str = _decode_gps(value)
                if gps_str:
                    findings.append(Finding(
                        category=FindingCategory.PII,
                        entity_type="GPS_LOCATION",
                        value=gps_str,
                        source=fpath.name,
                        source_type="image",
                        confidence=0.95,
                        location="EXIF GPSInfo",
                        iteration=iteration,
                        context="GPS coordinates from image EXIF metadata.",
                    ))
                continue

            str_value = str(value).strip()
            if not str_value:
                continue

            findings.append(Finding(
                category=FindingCategory.PII,
                entity_type=f"EXIF_{tag_name.upper()}",
                value=str_value,
                source=fpath.name,
                source_type="image",
                confidence=0.75,
                location=f"EXIF tag: {tag_name}",
                iteration=iteration,
                context=f"Extracted from EXIF metadata field '{tag_name}'.",
            ))

        return findings

    except Exception as exc:
        logger.debug("EXIF scan skipped for %s: %s", fpath.name, exc)
    return []


def _decode_gps(gps_info: dict) -> str:
    """Convert EXIF GPSInfo dict to a human--readable lat/lon string."""
    try:
        from PIL.ExifTags import GPSTAGS

        gps = {}
        for key, val in gps_info.items():
            tag = GPSTAGS.get(key, key)
            gps[tag] = val

        def _to_degrees(vals):
            d, m, s = [float(v) for v in vals]
            return d + m / 60.0 + s / 3600.0

        lat = _to_degrees(gps["GPSLatitude"])
        if gps.get("GPSLatitudeRef", "N") == "S":
            lat = -lat

        lon = _to_degrees(gps["GPSLongitude"])
        if gps.get("GPSLongitudeRef", "E") == "W":
            lon = -lon

        return f"{lat:.6f}, {lon:.6f}"
    except Exception:
        return ""
