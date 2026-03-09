"""
Byomkesh Bot -- Pipeline Orchestrator
Runs all seven iterations in sequence and accumulates findings
into a ``FinalReport``.

Iteration flow
--------------
  1. Basic PII scan on text & images (OCR + face + EXIF)
  2. Audio & deeper visual PII analysis
  AI: Filter false positives
  3. Watermark detection
  4. Quasi-identifier & sensitive-info detection
  AI: Full-context comprehensive analysis (reads EVERYTHING)
  AI: Surgical search crafting + execution
  5. Rule-based record-linkage attack (PubMed + Web)
  6. Generate raw findings report
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel

import sys as _sys

from config import Config
from models import (
    Finding, FindingCategory, WatermarkFinding,
    IterationReport, FinalReport,
)
from utils.file_handler import discover_files, read_text_file
from utils.url_scraper import scrape_url, grab_linked_url_headings
from modules.text_pii import scan_text, scan_text_file
from modules.image_pii import scan_image, get_all_ocr_texts
from modules.audio_pii import scan_audio, get_transcript
from modules.watermark import scan_image_for_watermarks
from modules.quasi_identifiers import scan_for_quasi_identifiers
from modules.record_linkage import (
    run_linkage_attack,
    _search_pubmed,
    _search_web,
    _search_scholar,
    _search_researchgate,
    _is_generic_medical_query,
)
from modules.report_generator import generate_raw_report
from modules.ai_layer import (
    ai_filter_findings,
    ai_filter_quasi_identifiers,
    ai_comprehensive_analysis,
    ai_extract_patient_profile,
    build_progressive_queries,
    ai_craft_surgical_queries,
    ai_analyse_search_results,
    build_full_context,
)

logger = logging.getLogger("byomkesh.pipeline")

# Force UTF-8 on Windows to avoid cp1252 encoding errors with Rich
if _sys.platform == "win32":
    try:
        _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

console = Console(force_terminal=True)


class ByomkeshPipeline:
    """
    Orchestrates the full de-identification analysis pipeline.

    Usage
    ----------
    >>> pipe = ByomkeshPipeline(input_dir="input")
    >>> report = pipe.run()
    """

    def __init__(
        self,
        input_dir: str | Path | None = None,
        url: str | None = None,
    ):
        self.input_dir = Path(input_dir) if input_dir else Config.INPUT_DIR
        self.url = url
        self.files: Dict[str, List[Path]] = {}
        self.all_findings: List[Finding] = []
        self.all_watermarks: List[WatermarkFinding] = []
        self.report = FinalReport()

        # Text corpus accumulated across iterations (for quasi-ID + linkage)
        self._text_corpus: Dict[str, str] = {}  # source -> text

        # Full context string (all text + OCR + audio) -- built after iterations 1-2
        self._full_context: str = ""

        # Stored soup + base_url from URL scraping (for heading analysis)
        self._scraped_soup = None
        self._scraped_base_url: str = ""

    # ── Main entry point ─────────────────────────────────────────

    def run(self) -> FinalReport:
        """Execute all seven iterations and return the final report."""
        console.print(Panel(
            "[bold cyan]Byomkesh Bot[/] - Medical Blog De-identification Pipeline",
            subtitle="Starting analysis ...",
        ))

        # ── URL scraping (if a URL was provided) ────────────────
        if self.url:
            console.print(f"  Scraping URL: [bold link={self.url}]{self.url}[/]")
            try:
                # Clear input directory before scraping to avoid stale/sample files
                self._clear_input_dir()
                scraped_dir = scrape_url(self.url, output_dir=self.input_dir)
                self.input_dir = scraped_dir
                console.print(f"  Content saved to: [bold]{scraped_dir}[/]")

                # Parse the HTML again so we can grab linked-page headings later
                try:
                    import requests
                    from bs4 import BeautifulSoup
                    headers = {"User-Agent": "Mozilla/5.0"}
                    resp = requests.get(self.url, headers=headers, timeout=15)
                    self._scraped_soup = BeautifulSoup(resp.text, "html.parser")
                    self._scraped_base_url = resp.url
                except Exception:
                    pass

                console.print()
            except Exception as exc:
                console.print(f"  [red]URL scraping failed: {exc}[/]")
                return self.report

        self.files = discover_files(self.input_dir)
        total = sum(len(v) for v in self.files.values())
        if total == 0:
            console.print("[yellow]WARNING: No files found in input directory.[/]")
            console.print(f"   Place your blog files in: [bold]{self.input_dir}[/]")
            return self.report

        console.print(
            f"  Found [bold]{len(self.files['text'])}[/] text, "
            f"[bold]{len(self.files['image'])}[/] image, "
            f"[bold]{len(self.files['audio'])}[/] audio file(s)\n"
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            t1 = progress.add_task("Iteration 1 -- Basic PII scan (text only)", total=1)
            self._iteration_1()
            progress.update(t1, completed=1)

            t2 = progress.add_task("Iteration 2 -- Audio PII analysis", total=1)
            self._iteration_2()
            progress.update(t2, completed=1)

            # AI filter: remove false-positive findings from iterations 1-2
            tai = progress.add_task("AI layer -- Filtering false positives", total=1)
            self._ai_filter_findings()
            progress.update(tai, completed=1)

            # Watermark detection skipped (image processing disabled)
            self._iteration_3()

            t4 = progress.add_task("Iteration 4 - Quasi-identifiers & sensitive info", total=1)
            self._iteration_4()
            progress.update(t4, completed=1)

            # Linked URL heading analysis (skip for PaJR -- 16k+ articles, not a giveaway)
            if self._scraped_soup and self.url and "pajr" not in self.url.lower():
                tlh = progress.add_task("Scanning linked URLs for PIIs in headings", total=1)
                self._scan_linked_url_headings()
                progress.update(tlh, completed=1)

            # AI: full-context comprehensive analysis (reads EVERYTHING)
            tca = progress.add_task("AI layer -- Full-context comprehensive analysis", total=1)
            self._ai_comprehensive_analysis()
            progress.update(tca, completed=1)

            # AI: surgical search crafting + execution
            tss = progress.add_task("AI layer -- Surgical search (crafting + executing)", total=1)
            self._ai_surgical_search()
            progress.update(tss, completed=1)

            t5 = progress.add_task("Iteration 5 -- Record linkage attack (AI-filtered)", total=1)
            self._iteration_5()
            progress.update(t5, completed=1)

            t6 = progress.add_task("Iteration 6 -- Raw findings report", total=1)
            raw_path = self._iteration_6()
            progress.update(t6, completed=1)

        # Save training data for the NER fine-tuning pipeline
        try:
            td_path = self._save_training_data()
            console.print(f"  Training data saved: [bold]{td_path}[/]")
        except Exception as exc:
            logger.warning("Failed to save training data: %s", exc)

        # Summary
        self._compute_totals()
        console.print()
        ai_line = ""
        if self.report.ai_findings_removed:
            ai_line += f"  AI false-pos removed: [bold green]{self.report.ai_findings_removed}[/]\n"
        if self.report.ai_comprehensive_report:
            ai_line += "  AI full analysis:    [bold green]Generated[/]\n"
        if self.report.ai_surgical_results:
            ai_line += f"  AI surgical searches: [bold green]{len(self.report.ai_surgical_queries)} queries executed[/]\n"
        console.print(Panel(
            f"[green]Analysis complete![/]\n\n"
            f"  PII Numbers:         [bold red]{len(self.report.pii_numbers)}[/]  (phone, ID, Aadhaar, PIN, MRN)\n"
            f"  PII Words:           [bold red]{len(self.report.pii_words)}[/]  (names, hospitals, labs, localities)\n"
            f"  Quasi-identifiers:   [bold yellow]{self.report.total_quasi_ids_found}[/]\n"
            f"  Watermarks:          [bold cyan]{self.report.total_watermarks_found}[/]\n"
            f"  Linkage hits:        [bold]{len(self.report.linkage_results)}[/]\n"
            f"{ai_line}\n"
            f"  Raw report:          [link=file://{raw_path}]{raw_path}[/]",
            title="Results",
        ))

        return self.report

    # ── Iteration implementations ────────────────────────────────

    def _iteration_1(self):
        """Basic PII scan on text files (image processing disabled for speed)."""
        it = IterationReport(iteration=1, name="Basic PII Scan (Text)")
        findings: List[Finding] = []

        # Text files
        for fpath in self.files["text"]:
            text = read_text_file(fpath)
            self._text_corpus[fpath.name] = text
            findings.extend(scan_text(text, source=fpath.name, iteration=1))

        # NOTE: Image processing (OCR + face + EXIF) disabled for speed.
        # Re-enable by uncommenting below:
        # for fpath in self.files["image"]:
        #     findings.extend(scan_image(fpath, iteration=1))

        it.findings = findings
        it.summary = (
            f"Scanned {len(self.files['text'])} text file(s). "
            f"Found {len(findings)} PII item(s). "
            f"(Image processing disabled)"
        )
        self.all_findings.extend(findings)
        self.report.iterations.append(it)

    def _iteration_2(self):
        """Audio transcription + PII analysis; deeper visual scan."""
        it = IterationReport(iteration=2, name="Audio & Visual PII Analysis")
        findings: List[Finding] = []

        # Audio files
        for fpath in self.files["audio"]:
            audio_findings = scan_audio(fpath, iteration=2)
            findings.extend(audio_findings)
            # Store transcript for later quasi-ID analysis
            transcript = get_transcript(fpath)
            if transcript:
                self._text_corpus[fpath.name] = transcript

        it.findings = findings
        it.summary = (
            f"Processed {len(self.files['audio'])} audio file(s). "
            f"Found {len(findings)} PII item(s)."
        )
        self.all_findings.extend(findings)
        self.report.iterations.append(it)

    def _iteration_3(self):
        """Watermark detection (disabled -- image processing off)."""
        it = IterationReport(iteration=3, name="Watermark Detection (Skipped)")

        # NOTE: Watermark detection disabled while image processing is off.
        # Re-enable by uncommenting below:
        # watermarks: List[WatermarkFinding] = []
        # for fpath in self.files["image"]:
        #     watermarks.extend(scan_image_for_watermarks(fpath))
        # it.watermarks = watermarks

        it.summary = "Skipped (image processing disabled)."
        self.report.iterations.append(it)

    def _iteration_4(self):
        """Quasi-identifier and sensitive-info detection."""
        it = IterationReport(iteration=4, name="Quasi-Identifier & Sensitive Info Detection")

        # Build set of already-found PII values (to avoid duplicates)
        existing_pii = {f.value for f in self.all_findings}

        findings: List[Finding] = []
        for source, text in self._text_corpus.items():
            src_type = "audio" if source.split(".")[-1].lower() in {
                "mp3", "wav", "ogg", "flac", "m4a", "wma"
            } else "text"
            findings.extend(scan_for_quasi_identifiers(
                text, source=source, source_type=src_type,
                iteration=4, existing_pii_values=existing_pii,
            ))

        # AI sieve: remove quasi-ID false positives
        pre_filter = len(findings)
        findings = ai_filter_quasi_identifiers(findings)
        qi_removed = pre_filter - len(findings)

        it.findings = findings
        it.summary = (
            f"Analysed {len(self._text_corpus)} text source(s). "
            f"Found {pre_filter} quasi-identifier(s), AI removed {qi_removed} false positive(s). "
            f"Kept {len(findings)}."
        )
        self.all_findings.extend(findings)
        self.report.iterations.append(it)

    def _iteration_5(self):
        """Record linkage attack using PubMed and the open web."""
        it = IterationReport(iteration=5, name="Record Linkage Attack")

        pii = [f for f in self.all_findings if f.category == FindingCategory.PII]
        quasi = [f for f in self.all_findings if f.category in (
            FindingCategory.QUASI_IDENTIFIER, FindingCategory.SENSITIVE,
        )]

        linkage_results = run_linkage_attack(pii, quasi)
        # Merge with any surgical search linkage results already collected
        self.report.linkage_results.extend(linkage_results)

        # Summarise -- exclude generic-term hits from risk assessment
        all_linkage = self.report.linkage_results
        # Only count high-risk results from NON-generic queries
        high_risk = [
            r for r in all_linkage
            if r.risk_score >= 0.7
            and not _is_generic_medical_query(r.query)
        ]
        # Count how many were downgraded due to being generic
        generic_hits = [
            r for r in all_linkage
            if _is_generic_medical_query(r.query) and r.matches
        ]
        it.summary = (
            f"Ran {len(linkage_results)} rule-based search(es). "
            f"Total linkage hits: {len(all_linkage)}. "
            f"{len(high_risk)} genuine HIGH-risk match(es) found"
            + (f" ({len(generic_hits)} generic-term results excluded from risk scoring)."
               if generic_hits else ".")
        )
        self.report.iterations.append(it)

        # Risk assessment
        if high_risk:
            self.report.risk_assessment = (
                f"HIGH RE-IDENTIFICATION RISK - {len(high_risk)} search(es) returned "
                "results that could plausibly link quasi-identifiers to a real individual. "
                "Immediate remediation is recommended: remove or generalise the flagged identifiers."
                + (f" Note: {len(generic_hits)} result(s) from generic medical terms "
                   "(e.g. common disease names) were excluded from this assessment as they "
                   "do not indicate specific re-identification risk."
                   if generic_hits else "")
            )
        elif all_linkage:
            non_generic = [r for r in all_linkage if not _is_generic_medical_query(r.query)]
            if non_generic:
                self.report.risk_assessment = (
                    "MODERATE RISK -- Some search results were returned but confidence is low. "
                    "Review the quasi-identifiers and consider generalising them."
                    + (f" ({len(generic_hits)} generic medical term result(s) were excluded "
                       "from risk scoring.)" if generic_hits else "")
                )
            else:
                self.report.risk_assessment = (
                    "LOW RISK -- All search results came from generic medical terms "
                    f"(e.g. common disease names, infections, medications) that return mass "
                    f"results in any medical database. These {len(generic_hits)} hit(s) are "
                    "expected and do NOT indicate specific re-identification risk. "
                    "The data appears reasonably de-identified."
                )
        else:
            self.report.risk_assessment = (
                "LOW RISK -- No significant matches found via record linkage. "
                "The data appears reasonably de-identified, but manual review is still advised."
            )

    def _iteration_6(self) -> Path:
        """Generate the raw findings report."""
        self._build_annotated_blog()
        self._compute_totals()
        return generate_raw_report(self.report)

    # ── Linked URL heading analysis ──────────────────────────────

    def _scan_linked_url_headings(self):
        """
        Grab headings/titles from all linked URLs on the page and scan
        them for PIIs.  Blog pages often link to other posts whose titles
        may leak doctor names, patient identifiers, hospital names, etc.
        """
        if not self._scraped_soup:
            return

        headings = grab_linked_url_headings(
            self._scraped_soup, self._scraped_base_url,
        )
        if not headings:
            logger.info("No linked URL headings to analyse.")
            return

        # Store for the report
        self.report.linked_url_headings = headings

        # Concatenate all heading text for PII scanning
        heading_texts = []
        for h in headings:
            parts = []
            if h.get("page_title"):
                parts.append(h["page_title"])
            if h.get("h1"):
                parts.append(h["h1"])
            if h.get("link_text"):
                parts.append(h["link_text"])
            if h.get("meta_description"):
                parts.append(h["meta_description"])
            for h2 in h.get("h2_headings", []):
                parts.append(h2)
            heading_texts.append(f"[URL: {h['url']}] " + " | ".join(parts))

        combined_text = "\n".join(heading_texts)
        if combined_text.strip():
            self._text_corpus["_linked_url_headings"] = combined_text
            # Run PII scan on the heading text
            findings = scan_text(
                combined_text,
                source="linked_url_headings",
                source_type="text",
                iteration=1,
            )
            if findings:
                self.all_findings.extend(findings)
                logger.info(
                    "Found %d PII(s) in linked URL headings (%d URLs checked).",
                    len(findings), len(headings),
                )

        logger.info(
            "Linked URL heading analysis: checked %d URLs, %d had headings.",
            len(headings),
            sum(1 for h in headings if h.get("page_title") or h.get("h1")),
        )

    # ── AI layer methods ─────────────────────────────────────────

    def _ai_filter_findings(self):
        """Use AI to remove false-positive PII findings from iterations 1-2.
        Also classifies kept PIIs into 'numbers' and 'words' categories."""
        if not Config.AI_ENABLED:
            logger.info("AI layer disabled (no GEMINI_API_KEY). Skipping false-positive filter.")
            return

        before_count = len(self.all_findings)
        self.all_findings, pii_classes = ai_filter_findings(self.all_findings)
        removed = before_count - len(self.all_findings)
        self.report.ai_findings_removed = removed

        # Store the PII classifications (numbers vs words)
        self.report.pii_numbers = [
            self.all_findings[i] for i in pii_classes.get("numbers", [])
            if i < len(self.all_findings)
        ]
        self.report.pii_words = [
            self.all_findings[i] for i in pii_classes.get("words", [])
            if i < len(self.all_findings)
        ]

        # Also update the iteration reports to reflect filtered findings
        if removed > 0:
            remaining_values = {(f.entity_type, f.value) for f in self.all_findings}
            for it in self.report.iterations:
                it.findings = [
                    f for f in it.findings
                    if (f.entity_type, f.value) in remaining_values
                ]

        logger.info(
            "AI filter: removed %d false positive(s) from %d finding(s). "
            "Classified: %d numbers, %d words.",
            removed, before_count,
            len(self.report.pii_numbers), len(self.report.pii_words),
        )

    def _ai_comprehensive_analysis(self):
        """
        Build the FULL patient context (all text + all image OCR + all audio)
        and run a single comprehensive AI analysis.

        This replaces the old fragmented approach (separate data exploiter,
        patient profile, rare disease steps). Now the AI sees EVERYTHING
        in one call and understands the complete longitudinal health record.
        """
        if not Config.AI_ENABLED:
            logger.info("AI layer disabled. Skipping comprehensive analysis.")
            return

        # Build the full context from text + audio sources
        # NOTE: Image OCR disabled for speed -- pass empty dict
        audio_transcripts = {
            k: v for k, v in self._text_corpus.items()
            if k.split(".")[-1].lower() in {"mp3", "wav", "ogg", "flac", "m4a", "wma"}
        }

        self._full_context = build_full_context(
            text_corpus=self._text_corpus,
            image_ocr_texts={},
            audio_transcripts=audio_transcripts,
        )

        logger.info(
            "Full context built: %d chars (%d text + %d audio sources). "
            "Image OCR disabled.",
            len(self._full_context),
            len(self._text_corpus),
            len(audio_transcripts),
        )

        # Include linked URL headings in the context if available
        if self.report.linked_url_headings:
            url_heading_text = "\n\n## LINKED URL HEADINGS (from pages linked on this blog)\n"
            for h in self.report.linked_url_headings:
                parts = []
                if h.get("page_title"):
                    parts.append(f"Title: {h['page_title']}")
                if h.get("h1"):
                    parts.append(f"H1: {h['h1']}")
                if h.get("meta_description"):
                    parts.append(f"Description: {h['meta_description']}")
                url_heading_text += f"\n- URL: {h.get('url', '')} | {' | '.join(parts)}"
            self._full_context += url_heading_text

        # Run the comprehensive analysis with FULL context
        report = ai_comprehensive_analysis(self._full_context, self.all_findings)
        if report:
            self.report.ai_comprehensive_report = report
            logger.info("AI comprehensive analysis generated (%d chars).", len(report))
        else:
            logger.info("AI comprehensive analysis: no result returned.")

    def _ai_surgical_search(self):
        """
        Use the AI's comprehensive understanding of the full patient data
        to craft targeted ("surgical") search queries, execute them,
        and analyse whether the patient can be re-identified.

        NEW APPROACH:
        1. Extract a structured patient profile (age, gender, diseases in order)
        2. Build PROGRESSIVE disease-timeline queries programmatically
        3. Add AI-crafted supplemental queries
        4. Execute ALL queries across ALL databases (PubMed, Web, Scholar, ResearchGate)
        5. AI analyses the combined results
        """
        if not Config.AI_ENABLED:
            logger.info("AI layer disabled. Skipping surgical search.")
            return

        if not self.report.ai_comprehensive_report:
            logger.info("No comprehensive report available. Skipping surgical search.")
            return

        all_queries = []

        # ── Step 1: Extract structured patient profile ────────────
        profile = ai_extract_patient_profile(self.report.ai_comprehensive_report)
        if profile:
            logger.info(
                "Patient profile extracted: age=%s, gender=%s, %d diseases, location=%s",
                profile.get("age", "?"),
                profile.get("gender", "?"),
                len(profile.get("diseases", [])),
                profile.get("location_state", "?"),
            )

            # ── Step 2: Build progressive disease-timeline queries ──
            progressive = build_progressive_queries(profile)
            all_queries.extend(progressive)
            logger.info("Built %d progressive queries from profile.", len(progressive))
        else:
            logger.warning("Could not extract patient profile. Using AI queries only.")

        # ── Step 3: AI-crafted supplemental queries ───────────────
        ai_queries = ai_craft_surgical_queries(
            self._full_context,
            self.report.ai_comprehensive_report,
        )
        if ai_queries:
            # Add AI queries that aren't duplicates of progressive ones
            existing = {q["query"].lower().strip() for q in all_queries}
            for aq in ai_queries:
                if aq.get("query", "").lower().strip() not in existing:
                    aq["query_type"] = "ai_crafted"
                    all_queries.append(aq)
            logger.info("Added %d AI-crafted queries (after dedup).",
                        len(ai_queries))

        if not all_queries:
            logger.info("No queries to execute.")
            return

        # Cap total queries to prevent excessive API calls
        all_queries = all_queries[:25]
        self.report.ai_surgical_queries = all_queries
        logger.info("Total surgical queries to execute: %d", len(all_queries))

        # ── Step 4: Execute across ALL databases ──────────────────
        search_results = []
        for q in all_queries:
            query_str = q.get("query", "")
            target = q.get("target", "both")
            if not query_str:
                continue

            result_entry = {
                "query": query_str,
                "query_type": q.get("query_type", "unknown"),
                "rationale": q.get("rationale", ""),
                "expected_specificity": q.get("expected_specificity", "unknown"),
                "pubmed_count": 0,
                "web_count": 0,
                "scholar_count": 0,
                "researchgate_count": 0,
                "pubmed_results": [],
                "web_results": [],
                "scholar_results": [],
                "researchgate_results": [],
            }

            # ALWAYS search ALL databases for every query
            # (the target hint is kept for reporting, but every query
            #  must be checked everywhere to catch cross-platform hits)

            # PubMed
            pm = _search_pubmed(query_str)
            result_entry["pubmed_results"] = pm.matches
            result_entry["pubmed_count"] = len(pm.matches)
            if pm.matches:
                self.report.linkage_results.append(pm)
            time.sleep(0.3)

            # General Web
            web = _search_web(query_str)
            result_entry["web_results"] = web.matches
            result_entry["web_count"] = len(web.matches)
            if web.matches:
                self.report.linkage_results.append(web)
            time.sleep(0.3)

            # Google Scholar
            sch = _search_scholar(query_str)
            result_entry["scholar_results"] = sch.matches
            result_entry["scholar_count"] = len(sch.matches)
            if sch.matches:
                self.report.linkage_results.append(sch)
            time.sleep(0.3)

            # ResearchGate
            rg = _search_researchgate(query_str)
            result_entry["researchgate_results"] = rg.matches
            result_entry["researchgate_count"] = len(rg.matches)
            if rg.matches:
                self.report.linkage_results.append(rg)

            search_results.append(result_entry)
            time.sleep(0.5)

        self.report.ai_surgical_results = search_results

        total_hits = sum(
            r.get("pubmed_count", 0) + r.get("web_count", 0) +
            r.get("scholar_count", 0) + r.get("researchgate_count", 0)
            for r in search_results
        )
        logger.info(
            "Executed %d surgical searches across 4 databases. Total hits: %d.",
            len(search_results), total_hits,
        )

        # ── Step 5: AI analyses the combined results ──────────────
        analysis = ai_analyse_search_results(
            all_queries, search_results, self.report.ai_comprehensive_report,
        )
        if analysis:
            self.report.ai_surgical_analysis = analysis
            logger.info("AI surgical search analysis generated (%d chars).", len(analysis))

    # ── Helpers ──────────────────────────────────────────────────

    def _build_annotated_blog(self):
        """
        Build an annotated version of the original blog HTML where:
         - PII values are highlighted in RED
         - Quasi-identifier values are highlighted in GREEN
        The blog layout is preserved as closely as possible.
        """
        if not self.url:
            return

        # Try to load the raw HTML we saved during scraping
        raw_html_file = self.input_dir / "page_raw.ref"
        if not raw_html_file.exists():
            logger.info("No raw HTML file found -- skipping annotated blog.")
            return

        try:
            raw_html = raw_html_file.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            logger.warning("Failed to read raw HTML: %s", exc)
            return

        from bs4 import BeautifulSoup
        import html as html_mod

        soup = BeautifulSoup(raw_html, "html.parser")

        # Find the main content container (same logic as url_scraper)
        import re as re_mod
        main_content = (
            soup.find(class_=re_mod.compile(r"post-body|entry-content", re_mod.I))
            or soup.find(id=re_mod.compile(r"post-body", re_mod.I))
            or soup.find("article")
            or soup.find(class_=re_mod.compile(r"article-body|post-content|hentry", re_mod.I))
            or soup.find("main")
            or soup.find(role="main")
            or soup.find(id=re_mod.compile(r"main|content", re_mod.I))
            or soup.find("body")
            or soup
        )

        if main_content is None:
            return

        # Collect all PII and quasi-ID values with their categories
        # Deduplicate, sort by length descending so longer matches are replaced first
        pii_values = set()
        quasi_values = set()

        for f in self.all_findings:
            val = f.value.strip()
            if len(val) < 2:
                continue
            if f.category == FindingCategory.PII:
                pii_values.add(val)
            elif f.category in (FindingCategory.QUASI_IDENTIFIER, FindingCategory.SENSITIVE):
                quasi_values.add(val)

        # Also add the classified PII numbers and words
        for f in self.report.pii_numbers:
            pii_values.add(f.value.strip())
        for f in self.report.pii_words:
            pii_values.add(f.value.strip())

        if not pii_values and not quasi_values:
            logger.info("No PIIs or quasi-IDs to annotate.")
            return

        # Get the inner HTML of the main content
        content_html = str(main_content)

        # Build replacement map: (value, category) sorted by length desc
        # to avoid partial replacements
        replacements = []
        for val in pii_values:
            replacements.append((val, "pii"))
        for val in quasi_values:
            if val not in pii_values:  # PII takes priority
                replacements.append((val, "quasi"))

        # Sort by length descending so "Dr. Monjit Mukherjee" is replaced
        # before "Monjit" alone
        replacements.sort(key=lambda x: len(x[0]), reverse=True)

        # We need to mark up the text nodes inside HTML without breaking tags.
        # Strategy: use BeautifulSoup to walk text nodes and replace within them.
        from bs4 import NavigableString

        for text_node in main_content.find_all(string=True):
            # Skip script/style content
            if text_node.parent and text_node.parent.name in ("script", "style", "code"):
                continue

            original = str(text_node)
            if not original.strip():
                continue

            modified = original
            # Track which character positions are already marked
            # Use a simple approach: replace with placeholders, then convert
            segments = []
            pos = 0

            # Build a list of (start, end, category) for all matches
            matches = []
            for val, cat in replacements:
                start = 0
                while True:
                    idx = modified.find(val, start)
                    if idx == -1:
                        break
                    # Check for overlap with existing matches
                    overlap = False
                    for ms, me, _ in matches:
                        if idx < me and idx + len(val) > ms:
                            overlap = True
                            break
                    if not overlap:
                        matches.append((idx, idx + len(val), cat))
                    start = idx + 1

            if not matches:
                continue

            # Sort matches by position
            matches.sort(key=lambda x: x[0])

            # Build the annotated string
            parts = []
            pos = 0
            for start, end, cat in matches:
                if start > pos:
                    parts.append(html_mod.escape(original[pos:start]))
                escaped_val = html_mod.escape(original[start:end])
                if cat == "pii":
                    parts.append(
                        f'<span class="byomkesh-pii" style="color: #ff4444; '
                        f'font-weight: bold; background: rgba(255,68,68,0.15); '
                        f'padding: 1px 3px; border-radius: 3px; '
                        f'border-bottom: 2px solid #ff4444;" '
                        f'title="PII Detected">{escaped_val}</span>'
                    )
                else:
                    parts.append(
                        f'<span class="byomkesh-quasi" style="color: #22c55e; '
                        f'font-weight: bold; background: rgba(34,197,94,0.15); '
                        f'padding: 1px 3px; border-radius: 3px; '
                        f'border-bottom: 2px solid #22c55e;" '
                        f'title="Quasi-Identifier">{escaped_val}</span>'
                    )
                pos = end

            if pos < len(original):
                parts.append(html_mod.escape(original[pos:]))

            new_html = "".join(parts)

            # Replace the text node with annotated HTML
            from bs4 import BeautifulSoup as BS
            new_tag = BS(new_html, "html.parser")
            text_node.replace_with(new_tag)

        # Build the final annotated HTML with embedded styles for a blog-like look
        annotated_html = str(main_content)

        # Add a legend at the top
        legend = (
            '<div style="background: #1e293b; border: 1px solid #334155; '
            'border-radius: 8px; padding: 12px 18px; margin-bottom: 20px; '
            'display: flex; gap: 20px; align-items: center; flex-wrap: wrap;">'
            '<strong style="color: #e2e8f0;">Legend:</strong>'
            '<span style="color: #ff4444; font-weight: bold; background: rgba(255,68,68,0.15); '
            'padding: 2px 8px; border-radius: 4px; border-bottom: 2px solid #ff4444;">'
            'PII (Personally Identifiable Information)</span>'
            '<span style="color: #22c55e; font-weight: bold; background: rgba(34,197,94,0.15); '
            'padding: 2px 8px; border-radius: 4px; border-bottom: 2px solid #22c55e;">'
            'Quasi-Identifier</span>'
            '</div>'
        )

        # Extract images and make them display with blog-like styling
        # Replace image src with the original URLs (they may be relative)
        self.report.annotated_blog_html = legend + annotated_html

        logger.info(
            "Built annotated blog: %d PII values (red), %d quasi-ID values (green) marked.",
            len(pii_values), len(quasi_values),
        )

    def _save_training_data(self):
        """Save findings + source texts as JSON for the training pipeline.
        Output goes to ``output/training_data/<timestamp>.json``."""
        td_dir = Config.OUTPUT_DIR / "training_data"
        td_dir.mkdir(parents=True, exist_ok=True)

        sources: Dict[str, dict] = {}
        for src_name, text in self._text_corpus.items():
            src_findings = [
                f.to_dict() for f in self.all_findings
                if f.source == src_name
            ]
            sources[src_name] = {"text": text, "findings": src_findings}

        payload = {
            "url": self.url or "",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "sources": sources,
        }

        slug = time.strftime("%Y%m%d_%H%M%S")
        out_path = td_dir / f"{slug}.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Training data saved to %s", out_path)
        return out_path

    def _clear_input_dir(self):
        """Remove all files from the input directory before a fresh URL scrape.
        This prevents stale sample data (e.g. sample_blog.txt) from leaking
        into real analysis."""
        import shutil
        if self.input_dir.exists():
            for child in self.input_dir.iterdir():
                try:
                    if child.is_file():
                        child.unlink()
                    elif child.is_dir():
                        shutil.rmtree(child)
                except Exception as exc:
                    logger.debug("Could not remove %s: %s", child, exc)
            logger.info("Cleared input directory: %s", self.input_dir)

    def _compute_totals(self):
        self.report.total_pii_found = sum(
            1 for f in self.all_findings if f.category == FindingCategory.PII
        )
        self.report.total_quasi_ids_found = sum(
            1 for f in self.all_findings if f.category == FindingCategory.QUASI_IDENTIFIER
        )
        self.report.total_sensitive_found = sum(
            1 for f in self.all_findings if f.category == FindingCategory.SENSITIVE
        )
        self.report.total_watermarks_found = len(self.all_watermarks)
