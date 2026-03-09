"""
Byomkesh Bot -- PubMed Case Report Fetcher
Automatically fetches open-access Indian medical case reports from
PubMed Central and runs the Byomkesh Bot pipeline on each to generate
training data.

Usage
-----
    python -m training.fetch_pubmed --count 50
    python -m training.fetch_pubmed --count 100 --skip-bot   # just download, don't run bot
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.etree import ElementTree as ET

import requests

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("fetch_pubmed")

NCBI_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PMC_OA_BASE = "https://www.ncbi.nlm.nih.gov/pmc/oai/oai.cgi"
PUBMED_EMAIL = os.getenv("PUBMED_EMAIL", "byomkesh@example.com")

INDIAN_SEARCH_QUERIES = [
    '"case report" India hospital',
    '"case report" Kolkata West Bengal',
    '"case report" AIIMS India',
    '"case report" Delhi Mumbai Chennai India',
    '"case report" medical college India',
    '"rare case" India patient',
    '"clinical case" India hospital',
    '"case report" India diagnosis treatment',
]


def search_pmc(query: str, max_results: int = 50) -> List[str]:
    """Search PMC directly and return a list of PMC IDs."""
    params = {
        "db": "pmc",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
        "email": PUBMED_EMAIL,
    }
    try:
        resp = requests.get(f"{NCBI_BASE}/esearch.fcgi", params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        ids = data.get("esearchresult", {}).get("idlist", [])
        return ids
    except Exception as exc:
        logger.warning("PMC search failed for query: %s (%s)", query[:60], exc)
        return []


def fetch_pmc_fulltext(pmcid: str) -> Optional[str]:
    """Fetch full article text from PMC via efetch XML."""
    params = {
        "db": "pmc",
        "id": pmcid,
        "rettype": "xml",
        "retmode": "xml",
        "email": PUBMED_EMAIL,
    }
    try:
        resp = requests.get(f"{NCBI_BASE}/efetch.fcgi", params=params, timeout=30)
        resp.raise_for_status()
        return _extract_text_from_pmc_xml(resp.text)
    except Exception as exc:
        logger.debug("PMC fetch failed for %s: %s", pmcid, exc)
        return None


def _extract_text_from_pmc_xml(xml_str: str) -> Optional[str]:
    """Extract readable text from PMC XML article."""
    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        return None

    parts: List[str] = []

    # Title
    for title in root.iter("article-title"):
        if title.text:
            parts.append(f"TITLE: {_get_all_text(title)}\n")

    # Authors
    authors = []
    for contrib in root.iter("contrib"):
        if contrib.get("contrib-type") == "author":
            surname = contrib.findtext("name/surname", "")
            given = contrib.findtext("name/given-names", "")
            if surname:
                authors.append(f"{given} {surname}".strip())
    if authors:
        parts.append(f"AUTHORS: {', '.join(authors)}\n")

    # Affiliations
    for aff in root.iter("aff"):
        aff_text = _get_all_text(aff).strip()
        if aff_text:
            parts.append(f"AFFILIATION: {aff_text}\n")

    # Abstract
    for abstract in root.iter("abstract"):
        parts.append(f"\nABSTRACT:\n{_get_all_text(abstract)}\n")

    # Body sections
    for body in root.iter("body"):
        for sec in body.iter("sec"):
            sec_title = sec.findtext("title", "")
            if sec_title:
                parts.append(f"\n{sec_title.upper()}\n")
            for p in sec.findall("p"):
                text = _get_all_text(p).strip()
                if text:
                    parts.append(text + "\n")

    # Acknowledgements (may contain hospital/doctor names)
    for ack in root.iter("ack"):
        parts.append(f"\nACKNOWLEDGEMENTS:\n{_get_all_text(ack)}\n")

    full_text = "\n".join(parts).strip()
    return full_text if len(full_text) > 200 else None


def _get_all_text(elem) -> str:
    """Recursively extract all text from an XML element."""
    texts = []
    if elem.text:
        texts.append(elem.text)
    for child in elem:
        texts.append(_get_all_text(child))
        if child.tail:
            texts.append(child.tail)
    return " ".join(texts)


def fetch_articles(
    target_count: int = 50,
    output_dir: str = "training/pubmed_articles",
    delay: float = 0.4,
) -> List[Path]:
    """Fetch Indian case reports from PMC and save as text files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    collected_ids: set = set()
    saved_paths: List[Path] = []

    for query in INDIAN_SEARCH_QUERIES:
        if len(saved_paths) >= target_count:
            break

        logger.info("Searching PMC: %s", query[:80])
        pmc_ids = search_pmc(query, max_results=target_count * 3)
        logger.info("  Found %d PMC IDs", len(pmc_ids))
        time.sleep(delay)

        for pmcid in pmc_ids:
            if len(saved_paths) >= target_count:
                break
            if pmcid in collected_ids:
                continue
            collected_ids.add(pmcid)

            text = fetch_pmc_fulltext(pmcid)
            if not text:
                continue
            time.sleep(delay)

            fname = f"pmc_{pmcid}.txt"
            fpath = out_dir / fname
            fpath.write_text(text, encoding="utf-8")
            saved_paths.append(fpath)
            logger.info(
                "  [%d/%d] Saved PMC%s -- %d chars",
                len(saved_paths), target_count, pmcid, len(text),
            )

    logger.info("Fetched %d articles to %s", len(saved_paths), out_dir)
    return saved_paths


def run_bot_on_articles(article_dir: str = "training/pubmed_articles"):
    """Run Byomkesh Bot pipeline on each downloaded article to generate
    training data."""
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from pipeline import ByomkeshPipeline

    art_dir = Path(article_dir)
    if not art_dir.exists():
        logger.error("Article directory not found: %s", art_dir)
        return

    articles = sorted(art_dir.glob("*.txt"))
    logger.info("Running Byomkesh Bot on %d articles...", len(articles))

    for i, fpath in enumerate(articles):
        logger.info("[%d/%d] Processing %s", i + 1, len(articles), fpath.name)

        # Create a temp input dir with just this article
        tmp_input = art_dir / f"_tmp_input_{i}"
        tmp_input.mkdir(exist_ok=True)

        import shutil
        dest = tmp_input / fpath.name
        shutil.copy2(fpath, dest)

        try:
            pipe = ByomkeshPipeline(input_dir=str(tmp_input))
            pipe.run()
        except Exception as exc:
            logger.warning("Bot failed on %s: %s", fpath.name, exc)
        finally:
            shutil.rmtree(tmp_input, ignore_errors=True)

    logger.info("Done! Training data saved to output/training_data/")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch Indian case reports from PubMed Central for training."
    )
    parser.add_argument(
        "--count", "-n", type=int, default=50,
        help="Number of articles to fetch (default: 50)",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="training/pubmed_articles",
        help="Directory to save articles",
    )
    parser.add_argument(
        "--skip-bot", action="store_true",
        help="Only download articles, don't run Byomkesh Bot on them",
    )
    parser.add_argument(
        "--delay", type=float, default=0.4,
        help="Delay between API calls in seconds (default: 0.4)",
    )
    args = parser.parse_args()

    paths = fetch_articles(
        target_count=args.count,
        output_dir=args.output,
        delay=args.delay,
    )

    if not paths:
        logger.error("No articles fetched. Check your internet connection.")
        return

    if not args.skip_bot:
        run_bot_on_articles(args.output)
    else:
        logger.info(
            "Articles saved. Run the bot later with:\n"
            "  python -m training.fetch_pubmed --skip-bot"
        )


if __name__ == "__main__":
    main()
