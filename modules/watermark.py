"""
Byomkesh Bot -- Watermark Detector  (Iteration 3)
Detects visible watermarks in images using:
  • Edge + morphological analysis for text--based watermarks
  • Frequency--domain (DFT) analysis for hidden patterns
  • Semi--transparent overlay detection
  • OCR on candidate watermark regions
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import numpy as np

from models import WatermarkFinding
from config import Config

logger = logging.getLogger("byomkesh.watermark")


# ── Public API ───────────────────────────────────────────────────

def scan_image_for_watermarks(fpath: Path) -> List[WatermarkFinding]:
    """
    Run all watermark detection strategies on one image.
    Returns a list of ``WatermarkFinding`` objects.
    """
    findings: List[WatermarkFinding] = []
    findings.extend(_visible_text_watermark(fpath))
    findings.extend(_frequency_watermark(fpath))
    findings.extend(_edge_overlay_watermark(fpath))

    if findings:
        logger.info("Watermark scan on '%s' found %d watermark(s).", fpath.name, len(findings))
    return findings


# ── Strategy 1: Visible text watermark via OCR on high--contrast regions ──

def _visible_text_watermark(fpath: Path) -> List[WatermarkFinding]:
    """
    Look for semi--transparent or light--coloured text overlaid on the image.
    Approach: boost contrast  ->  threshold  ->  OCR on the bright regions.
    """
    try:
        import cv2
        import pytesseract
        from PIL import Image

        pytesseract.pytesseract.tesseract_cmd = Config.TESSERACT_CMD

        img = cv2.imread(str(fpath))
        if img is None:
            return []

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Look for light / semi--transparent text overlays
        # Watermarks are usually faint -- threshold at high brightness
        _, bright_mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

        # Also look for very dark overlays (dark watermarks)
        _, dark_mask = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY_INV)

        findings: List[WatermarkFinding] = []

        for mask, label in [(bright_mask, "light"), (dark_mask, "dark")]:
            # Morphological close to connect characters
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
            closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                area_ratio = (cw * ch) / (w * h)

                # Watermark regions: not too small, not the whole image
                if area_ratio < 0.01 or area_ratio > 0.6:
                    continue

                # Aspect ratio check -- text regions are wider than tall
                if cw < ch * 1.5:
                    continue

                roi = gray[y: y + ch, x: x + cw]
                text = pytesseract.image_to_string(
                    roi, config="--psm 7 --oem 3"
                ).strip()

                if text and len(text) >= 3:
                    findings.append(WatermarkFinding(
                        source=fpath.name,
                        watermark_text=text,
                        watermark_type="visible_text",
                        confidence=0.70,
                        details=f"{label} overlay at ({x},{y},{cw},{ch}) -- OCR: '{text}'",
                    ))

        return findings

    except ImportError:
        logger.warning("OpenCV / pytesseract not available -- skipping visible watermark scan.")
    except Exception as exc:
        logger.error("Visible watermark scan failed for %s: %s", fpath.name, exc)
    return []


# ── Strategy 2: Frequency domain (DFT) watermark detection ──────

def _frequency_watermark(fpath: Path) -> List[WatermarkFinding]:
    """
    Detect periodic / structured watermarks via Discrete Fourier Transform.
    Unusual spectral peaks can indicate embedded watermark patterns.
    """
    try:
        import cv2

        img = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return []

        # Resize for speed
        h, w = img.shape
        scale = min(1.0, 512 / max(h, w))
        if scale < 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale)

        # DFT
        dft = np.fft.fft2(img.astype(np.float32))
        dft_shift = np.fft.fftshift(dft)
        magnitude = np.log1p(np.abs(dft_shift))

        # Normalise to 0--255
        mag_norm = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Threshold to find bright spectral peaks (excluding DC component)
        cy, cx = mag_norm.shape[0] // 2, mag_norm.shape[1] // 2
        mag_norm[cy - 5: cy + 5, cx - 5: cx + 5] = 0  # suppress DC

        _, thresh = cv2.threshold(mag_norm, 200, 255, cv2.THRESH_BINARY)
        peak_count = cv2.countNonZero(thresh)

        # If there are a notable number of peaks, suspect a watermark pattern
        if peak_count > 50:
            return [WatermarkFinding(
                source=fpath.name,
                watermark_text="[Structured frequency pattern detected]",
                watermark_type="frequency",
                confidence=0.55,
                details=f"DFT analysis found {peak_count} spectral peaks -- possible hidden watermark.",
            )]

    except ImportError:
        logger.debug("OpenCV not available for frequency analysis.")
    except Exception as exc:
        logger.debug("Frequency watermark scan failed for %s: %s", fpath.name, exc)
    return []


# ── Strategy 3: Edge + overlay analysis ──────────────────────────

def _edge_overlay_watermark(fpath: Path) -> List[WatermarkFinding]:
    """
    Detect repeated diagonal or tiled patterns typical of watermarks
    by analysing edge density in image quadrants.
    """
    try:
        import cv2

        img = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return []

        edges = cv2.Canny(img, 50, 150)
        h, w = edges.shape

        # Split into 4 quadrants and measure edge density
        quads = [
            edges[0: h // 2, 0: w // 2],
            edges[0: h // 2, w // 2: w],
            edges[h // 2: h, 0: w // 2],
            edges[h // 2: h, w // 2: w],
        ]
        densities = [np.count_nonzero(q) / q.size for q in quads]

        # A watermark often appears uniformly -- low variance in density
        mean_density = np.mean(densities)
        std_density = np.std(densities)

        # High edge density + low variance -> possible tiled watermark
        if mean_density > 0.15 and std_density < 0.03:
            return [WatermarkFinding(
                source=fpath.name,
                watermark_text="[Uniform tiled / diagonal pattern detected]",
                watermark_type="pattern_overlay",
                confidence=0.50,
                details=(
                    f"Edge density analysis: mean={mean_density:.3f}, "
                    f"std={std_density:.3f} -- suggests a repeating pattern overlay."
                ),
            )]

    except ImportError:
        pass
    except Exception as exc:
        logger.debug("Edge overlay scan failed for %s: %s", fpath.name, exc)
    return []
