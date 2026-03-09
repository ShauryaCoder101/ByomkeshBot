"""
Byomkesh Bot -- File Handler
Discovers and reads blog content from the input folder.
Supports text files, images, and audio files.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

from config import Config

logger = logging.getLogger("byomkesh.file_handler")


def discover_files(input_dir: Path | str | None = None) -> Dict[str, List[Path]]:
    """
    Walk the input directory and bucket files by type.

    Returns
    --------------
    dict with keys ``"text"``, ``"image"``, ``"audio"`` -- each a list of Paths.
    """
    input_dir = Path(input_dir) if input_dir else Config.INPUT_DIR
    if not input_dir.exists():
        logger.warning("Input directory %s does not exist -- creating it.", input_dir)
        input_dir.mkdir(parents=True, exist_ok=True)
        return {"text": [], "image": [], "audio": []}

    buckets: Dict[str, List[Path]] = {"text": [], "image": [], "audio": []}

    for fpath in sorted(input_dir.rglob("*")):
        if not fpath.is_file():
            continue
        ext = fpath.suffix.lower()
        if ext in Config.TEXT_EXTENSIONS:
            buckets["text"].append(fpath)
        elif ext in Config.IMAGE_EXTENSIONS:
            buckets["image"].append(fpath)
        elif ext in Config.AUDIO_EXTENSIONS:
            buckets["audio"].append(fpath)
        else:
            logger.debug("Skipping unsupported file: %s", fpath)

    logger.info(
        "Discovered %d text, %d image, %d audio file(s).",
        len(buckets["text"]),
        len(buckets["image"]),
        len(buckets["audio"]),
    )
    return buckets


def read_text_file(fpath: Path) -> str:
    """Read a text--based file and return its string content."""
    ext = fpath.suffix.lower()

    try:
        if ext in {".txt", ".md", ".html", ".htm"}:
            return fpath.read_text(encoding="utf-8", errors="replace")

        if ext == ".docx":
            return _read_docx(fpath)

        if ext == ".pdf":
            return _read_pdf(fpath)

    except Exception as exc:
        logger.error("Failed to read %s: %s", fpath, exc)
    return ""


# ── Private helpers ──────────────────────────────────────────────

def _read_docx(fpath: Path) -> str:
    try:
        from docx import Document
        doc = Document(str(fpath))
        return "\n".join(para.text for para in doc.paragraphs)
    except ImportError:
        logger.warning("python-docx not installed -- cannot read .docx files.")
        return ""


def _read_pdf(fpath: Path) -> str:
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(str(fpath))
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
        return "\n".join(pages)
    except ImportError:
        logger.warning("PyPDF2 not installed -- cannot read .pdf files.")
        return ""
