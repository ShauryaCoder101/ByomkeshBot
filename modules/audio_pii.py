"""
Byomkesh Bot -- Audio PII Detector  (Iteration 2)

Two audio backends:
  1. **Gemini** (preferred when GEMINI_API_KEY is set) -- sends audio directly
     to Gemini for transcription + PII analysis in one shot.
  2. **Whisper** (fallback) -- local transcription via OpenAI Whisper,
     then rule-based PII detection on the transcript.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import List, Tuple

from models import Finding, FindingCategory
from config import Config

logger = logging.getLogger("byomkesh.audio_pii")


# ── Public API ───────────────────────────────────────────────────

def scan_audio(fpath: Path, iteration: int = 2) -> List[Finding]:
    """
    Transcribe an audio file and detect PII in the transcript.

    Uses Gemini if available, otherwise falls back to Whisper.
    """
    # Try Gemini first (sends raw audio, gets back transcript + PII in one shot)
    if Config.GEMINI_AUDIO_ENABLED:
        findings = _gemini_audio_scan(fpath, iteration)
        if findings is not None:  # None means Gemini failed, fall through
            return findings

    # Fallback: Whisper transcription + rule-based PII
    transcript, segments = _transcribe_whisper(fpath)
    if not transcript:
        return []

    from modules.text_pii import scan_text
    findings = scan_text(
        transcript,
        source=fpath.name,
        source_type="audio",
        iteration=iteration,
    )

    for f in findings:
        ts = _find_timestamp(f.value, segments)
        if ts:
            f.location = f"audio {ts[0]:.1f}s - {ts[1]:.1f}s"
            f.context = f"[Audio transcript] {f.context}"

    logger.info(
        "Audio PII scan on '%s' (Whisper): transcribed %d chars, found %d PII(s).",
        fpath.name, len(transcript), len(findings),
    )
    return findings


def get_transcript(fpath: Path) -> str:
    """Return just the transcript text (useful for quasi-ID analysis later)."""
    if Config.GEMINI_AUDIO_ENABLED:
        transcript = _gemini_transcribe(fpath)
        if transcript:
            return transcript
    text, _ = _transcribe_whisper(fpath)
    return text


# ── Gemini audio backend (google-genai SDK) ─────────────────────

_gemini_client = None


def _get_gemini_client():
    """Lazy-load the Gemini client for audio processing."""
    global _gemini_client
    if _gemini_client is not None:
        return _gemini_client

    if not Config.GEMINI_API_KEY:
        return None

    try:
        from google import genai
        _gemini_client = genai.Client(api_key=Config.GEMINI_API_KEY)
        logger.info("Gemini audio client initialised: %s", Config.GEMINI_MODEL)
        return _gemini_client
    except ImportError:
        logger.warning("google-genai not installed -- Gemini audio disabled.")
        return None
    except Exception as exc:
        logger.error("Failed to initialise Gemini for audio: %s", exc)
        return None


def _gemini_transcribe(fpath: Path) -> str:
    """Transcribe audio using Gemini and return plain text."""
    client = _get_gemini_client()
    if client is None:
        return ""

    try:
        audio_file = client.files.upload(file=str(fpath))
        response = client.models.generate_content(
            model=Config.GEMINI_MODEL,
            contents=[
                "Transcribe this audio file completely. Return ONLY the transcript, "
                "no commentary or labels.",
                audio_file,
            ],
            config={"max_output_tokens": 8192, "temperature": 0.0},
        )
        transcript = response.text.strip()
        logger.info("Gemini transcribed '%s': %d chars.", fpath.name, len(transcript))
        return transcript
    except Exception as exc:
        logger.error("Gemini transcription failed for '%s': %s", fpath.name, exc)
        return ""


def _gemini_audio_scan(fpath: Path, iteration: int) -> list | None:
    """
    Send audio to Gemini for combined transcription + PII extraction.
    Returns a list of Finding objects, or None if Gemini is unavailable.
    """
    client = _get_gemini_client()
    if client is None:
        return None

    try:
        audio_file = client.files.upload(file=str(fpath))
        response = client.models.generate_content(
            model=Config.GEMINI_MODEL,
            contents=[_GEMINI_AUDIO_PROMPT, audio_file],
            config={"max_output_tokens": 4096, "temperature": 0.0},
        )

        raw = response.text.strip()
        findings: List[Finding] = []

        # Parse the JSON response
        try:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                data = json.loads(match.group())
            else:
                data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(
                "Gemini audio response was not valid JSON for '%s', "
                "falling through to Whisper.", fpath.name,
            )
            return None

        transcript = data.get("transcript", "")
        pii_items = data.get("pii_findings", [])

        for item in pii_items:
            findings.append(Finding(
                category=FindingCategory.PII,
                entity_type=item.get("type", "UNKNOWN"),
                value=item.get("value", ""),
                source=fpath.name,
                source_type="audio",
                confidence=item.get("confidence", 0.8),
                location=item.get("timestamp", ""),
                iteration=iteration,
                context=f"[Gemini audio] {item.get('context', '')}",
            ))

        # Also run rule-based scan on the transcript for anything Gemini missed
        if transcript:
            from modules.text_pii import scan_text
            extra = scan_text(
                transcript,
                source=fpath.name,
                source_type="audio",
                iteration=iteration,
            )
            seen_values = {f.value for f in findings}
            for f in extra:
                if f.value not in seen_values:
                    f.context = f"[Gemini transcript] {f.context}"
                    findings.append(f)
                    seen_values.add(f.value)

        logger.info(
            "Audio PII scan on '%s' (Gemini): %d chars transcript, %d PII(s).",
            fpath.name, len(transcript), len(findings),
        )
        return findings

    except Exception as exc:
        logger.error("Gemini audio scan failed for '%s': %s", fpath.name, exc)
        return None


_GEMINI_AUDIO_PROMPT = """You are a medical privacy expert analysing an audio file from a medical blog for personally identifiable information (PII).

Listen to the audio carefully and:
1. Transcribe it completely.
2. Identify ALL PII and sensitive information mentioned.

Return your response as a JSON object with this exact structure:
{
  "transcript": "full transcript text here",
  "pii_findings": [
    {
      "type": "PERSON|PHONE|EMAIL|LOCATION|MRN|SSN|DATE_OF_BIRTH|DOCTOR_NAME|HOSPITAL_NAME|ADDRESS|OTHER",
      "value": "the exact PII text",
      "confidence": 0.9,
      "timestamp": "approx start-end time in seconds, e.g. '2.1s - 5.3s'",
      "context": "surrounding words for context"
    }
  ]
}

Be thorough - flag any names, phone numbers, addresses, dates of birth, medical record numbers, hospital names, doctor names, or any other identifying information."""


# ── Whisper backend (fallback) ──────────────────────────────────

_whisper_model = None


def _get_whisper_model():
    """Lazy-load the Whisper model."""
    global _whisper_model
    if _whisper_model is not None:
        return _whisper_model
    try:
        import whisper
        logger.info("Loading Whisper model '%s' ...", Config.WHISPER_MODEL)
        _whisper_model = whisper.load_model(Config.WHISPER_MODEL)
        return _whisper_model
    except ImportError:
        logger.warning("openai-whisper not installed -- Whisper audio disabled.")
        return None
    except Exception as exc:
        logger.error("Failed to load Whisper model: %s", exc)
        return None


def _transcribe_whisper(fpath: Path) -> Tuple[str, list]:
    """Transcribe audio via Whisper and return (full_text, segments_list)."""
    model = _get_whisper_model()
    if model is None:
        return "", []
    try:
        result = model.transcribe(str(fpath), fp16=False)
        return result.get("text", ""), result.get("segments", [])
    except Exception as exc:
        logger.error("Whisper transcription failed for %s: %s", fpath.name, exc)
        return "", []


def _find_timestamp(value: str, segments: list) -> Tuple[float, float] | None:
    """Find the segment that contains *value* and return (start, end)."""
    for seg in segments:
        if value.lower() in seg.get("text", "").lower():
            return (seg.get("start", 0.0), seg.get("end", 0.0))
    return None
