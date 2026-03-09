# 🔍 Byomkesh Bot — Medical Blog De-identification Pipeline

*Named after the legendary Bengali detective **Byomkesh Bakshi** — because finding hidden identifiers requires a detective's eye.*

---

## What It Does

Byomkesh Bot is an automated pipeline that analyses medical blog content (text, images, audio) and performs **7 iterative passes** to find, assess, and sanitise personally identifiable information (PII):

| Iteration | What Happens |
|-----------|-------------|
| **1** | Basic PII scan — regex + NER + Presidio on text; OCR + face detection + EXIF on images |
| **2** | Audio transcription (Whisper) → PII scan; deeper visual analysis |
| **3** | Watermark detection — visible text, frequency-domain, edge/overlay analysis |
| **4** | Quasi-identifier detection — locations, doctor names, hospitals, ages, conditions, dates |
| **5** | Record linkage attack — combines quasi-IDs, searches PubMed & web, scores re-identification risk |
| **6** | Generates a **raw findings report** (HTML) with every discovery |
| **7** | Generates a **de-identified report** (HTML) using generalisation, spoofing, removal & blacking out |

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. (Optional) Install System Dependencies

| Tool | Why | Install |
|------|-----|---------|
| [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) | Image text extraction | `choco install tesseract` (Windows) / `brew install tesseract` (macOS) |
| [FFmpeg](https://ffmpeg.org/) | Audio processing for Whisper | `choco install ffmpeg` / `brew install ffmpeg` |

### 3. Configure (Optional)

Copy `.env.example` to `.env` and adjust paths:

```env
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
WHISPER_MODEL=base
PUBMED_EMAIL=your_email@example.com
```

### 4. Provide Input (URL or local files)

**Option A — Give it a URL** (auto-scrapes text, images, and audio):

```bash
python main.py --url https://example.com/medical-blog-post
```

**Option B — Local files** — drop files into the `input/` folder:
- **Text**: `.txt`, `.html`, `.md`, `.docx`, `.pdf`
- **Images**: `.jpg`, `.png`, `.bmp`, `.tiff`, `.gif`, `.webp`
- **Audio**: `.mp3`, `.wav`, `.ogg`, `.flac`, `.m4a`

```bash
python main.py
```

### 5. Run (all options)

```bash
python main.py                                        # analyse files in ./input
python main.py --url https://example.com/blog         # scrape a blog URL
python main.py --input path/to/blog                   # custom local folder
python main.py --url https://... --output reports/     # URL + custom output
python main.py --verbose                               # debug logging
```

### 6. View Reports

Two HTML reports are generated in `output/`:
- `byomkesh_raw_report_*.html` — full findings with all detected PII, quasi-IDs, watermarks, and linkage results
- `byomkesh_deidentified_report_*.html` — sanitised version with all identifiers handled

---

## Project Structure

```
Byomkesh Bot/
├── main.py                         # CLI entry point
├── pipeline.py                     # 7-iteration orchestrator
├── config.py                       # Central configuration
├── models.py                       # Shared data models
├── requirements.txt                # Python dependencies
├── modules/
│   ├── text_pii.py                 # Text PII (Presidio + spaCy + regex)
│   ├── image_pii.py                # Image PII (OCR + faces + EXIF)
│   ├── audio_pii.py                # Audio PII (Whisper transcription)
│   ├── watermark.py                # Watermark detection (3 strategies)
│   ├── quasi_identifiers.py        # Quasi-ID & sensitive info
│   ├── record_linkage.py           # Re-identification attack simulator
│   ├── deidentifier.py             # De-identification engine
│   └── report_generator.py         # HTML report generation
├── utils/
│   ├── file_handler.py             # File discovery & reading
│   ├── url_scraper.py              # URL scraping (text + images + audio)
│   └── helpers.py                  # Regex patterns & utilities
├── input/                          # ← Place blog files here
│   └── sample_blog.txt             # Example medical case report
└── output/                         # ← Reports generated here
```

## De-identification Strategies

| Strategy | Description | Used For |
|----------|-------------|----------|
| **BLACKOUT** | Replace with `████████` | SSN, MRN, NPI, DEA, credit cards |
| **SPOOF** | Replace with realistic fake data | Names, emails, phones, hospitals |
| **GENERALIZE** | Replace with broader category | Ages (→ range), dates (→ year), ZIP (→ partial) |
| **REMOVE** | Strip entirely with `[REMOVED]` | URLs, GPS coordinates, gender, ethnicity |
| **BEEP** | Mark audio timestamps for redaction | Any PII found in audio transcripts |

---

## Supported PII Types

**Direct PII**: Names, emails, phone numbers, SSN, Aadhaar, MRN, NPI, DEA numbers, dates of birth, IP addresses, GPS coordinates, faces in images, EXIF metadata

**Quasi-identifiers**: Ages, ZIP codes, doctor names, hospital names, medical specialties, service dates, locations, organisations

**Sensitive attributes**: Medical conditions, gender, ethnicity/race

---

## Dependencies

The bot gracefully degrades when optional dependencies are missing:

| Package | Required? | What It Enables |
|---------|-----------|-----------------|
| `spacy` | ✅ Yes | Named Entity Recognition |
| `rich` | ✅ Yes | CLI output |
| `jinja2` | ✅ Yes | Report generation |
| `presidio-analyzer` | Optional | Enhanced PII detection |
| `pytesseract` | Optional | Image OCR |
| `opencv-python` | Optional | Face & watermark detection |
| `openai-whisper` | Optional | Audio transcription |
| `biopython` | Optional | PubMed search |
| `duckduckgo-search` | Optional | Web search |
| `faker` | Optional | Realistic fake data |

---

*Built with 🔍 detective precision.*
