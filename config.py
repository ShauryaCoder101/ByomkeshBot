"""
Byomkesh Bot -- Configuration
Central configuration for all modules.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.resolve()


class Config:
    # ── Tesseract OCR ────────────────────────────────────────────
    TESSERACT_CMD = os.getenv(
        "TESSERACT_CMD",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    )

    # ── Whisper (audio transcription) ────────────────────────────
    WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")

    # ── PubMed / NCBI ───────────────────────────────────────────
    PUBMED_EMAIL = os.getenv("PUBMED_EMAIL", "your_email@example.com")

    # ── spaCy ────────────────────────────────────────────────────
    SPACY_MODEL = "en_core_web_sm"

    # ── File extensions ──────────────────────────────────────────
    TEXT_EXTENSIONS = {".txt", ".html", ".htm", ".md", ".docx", ".pdf"}
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif", ".webp"}
    AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".wma"}

    # ── Directories ──────────────────────────────────────────────
    INPUT_DIR = BASE_DIR / os.getenv("INPUT_DIR", "input")
    OUTPUT_DIR = BASE_DIR / os.getenv("OUTPUT_DIR", "output")

    # ── Confidence thresholds ────────────────────────────────────
    PII_CONFIDENCE_THRESHOLD = 0.6
    QUASI_ID_CONFIDENCE_THRESHOLD = 0.75

    # ── Search / linkage settings ────────────────────────────────
    MAX_SEARCH_RESULTS = 10
    SEARCH_TIMEOUT = 30  # seconds

    # ── AI layer (Google Gemini - free tier) ────────────────────
    # Gemini handles ALL AI tasks: text filtering, patient profile, audio
    # Get a free key at: https://aistudio.google.com/app/apikey
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    AI_ENABLED = bool(GEMINI_API_KEY)
    GEMINI_AUDIO_ENABLED = bool(GEMINI_API_KEY)

    MAX_TEXT_SIZE_FOR_NLP = 1_000_000
