#!/usr/bin/env python3
"""
Byomkesh Bot -- Medical Blog De-identification Pipeline
Named after the legendary Bengali detective Byomkesh Bakshi

Usage
-----
  python main.py                          # analyse files in ./input
  python main.py --input path/to/blog     # custom input folder
  python main.py --url https://example.com/blog  # scrape a blog URL
  python main.py --output path/to/reports # custom output folder

The bot works in 6 iterations + AI layers:
  1. Basic PII scan on text & images
  2. Audio & deeper visual PII analysis
  AI: Filter false positives (context-aware)
  3. Watermark detection
  4. Quasi-identifier & sensitive-info detection
  Linked URL heading analysis
  AI: Full-context comprehensive analysis
  AI: Surgical search crafting + execution
  5. Record-linkage attack (PubMed + web)
  6. Raw findings report generation
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Force UTF-8 on Windows to prevent encoding errors with Rich/emoji
if sys.platform == "win32":
    os.environ.setdefault("PYTHONUTF8", "1")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from rich.console import Console
from rich.logging import RichHandler


def setup_logging(verbose: bool = False):
    """Configure structured logging with Rich."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, markup=True)],
    )


def main():
    parser = argparse.ArgumentParser(
        description="Byomkesh Bot -- Medical Blog De-identification Pipeline",
    )
    parser.add_argument(
        "-i", "--input",
        default=None,
        help="Path to the input folder containing blog files (default: ./input)",
    )
    parser.add_argument(
        "-u", "--url",
        default=None,
        help="URL of a blog page to scrape (extracts text, images, and audio automatically).",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Path to the output folder for reports (default: ./output)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )
    args = parser.parse_args()

    setup_logging(args.verbose)

    # Patch output dir if specified
    if args.output:
        from config import Config
        Config.OUTPUT_DIR = Path(args.output).resolve()

    from pipeline import ByomkeshPipeline

    pipeline = ByomkeshPipeline(input_dir=args.input, url=args.url)
    report = pipeline.run()

    # Non-zero exit if HIGH risk found
    if "HIGH" in (report.risk_assessment or ""):
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
