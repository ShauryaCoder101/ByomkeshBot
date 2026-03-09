"""
Byomkesh Bot -- Record Linkage Attack Simulator  (Iteration 5)

Redesigned scoring: a linkage hit is only HIGH risk if the search returns
a SMALL number of results that all point to the SAME person/case.
Searching "Rome II" returns millions of hits -- that's NOT a linkage risk.
Searching "Dr. Monjit Mukherjee emp id 10083" returning 1 result IS a risk.

Search targets:
  - PubMed (NCBI E-utilities)
  - Open Web (DuckDuckGo)
  - Google Scholar (DuckDuckGo with site: prefix)
  - ResearchGate (DuckDuckGo with site: prefix)
"""

from __future__ import annotations

import logging
import itertools
import time
import socket
from typing import Dict, List, Set

from models import Finding, FindingCategory, LinkageResult
from config import Config

logger = logging.getLogger("byomkesh.record_linkage")

# Global safety-net timeout for all socket operations (seconds)
_TIMEOUT = 10
socket.setdefaulttimeout(_TIMEOUT)


# -- Public API ---------------------------------------------------------------

def run_linkage_attack(
    pii_findings: List[Finding],
    quasi_findings: List[Finding],
) -> List[LinkageResult]:
    """
    Run a simulated record-linkage attack.

    Only searches for terms that could uniquely identify a patient.
    Scores results based on UNIQUENESS (fewer results = higher risk).
    """
    results: List[LinkageResult] = []

    terms = _build_search_terms(pii_findings, quasi_findings)
    if not terms:
        logger.info("No useful terms for linkage attack.")
        return results

    logger.info("Record-linkage attack with %d raw term(s): %s", len(terms), terms)

    # AI filter: keep only patient-identifying terms
    try:
        from modules.ai_layer import ai_filter_linkage_queries
        terms = ai_filter_linkage_queries(terms)
        logger.info("After AI filter: %d term(s): %s", len(terms), terms)
    except Exception as exc:
        logger.debug("AI query filter unavailable: %s", exc)

    if not terms:
        logger.info("AI filter removed all terms -- no linkage attack needed.")
        return results

    # Search each term individually
    for term in terms:
        results.append(_search_pubmed(term))
        results.append(_search_web(term))
        time.sleep(0.5)

    # Pair-wise combinations (only if 2+ terms)
    if len(terms) >= 2:
        for combo in itertools.combinations(terms, 2):
            query = " ".join(combo)
            results.append(_search_pubmed(query))
            results.append(_search_web(query))
            time.sleep(0.5)

    # Full combination
    if len(terms) > 2:
        full_query = " ".join(terms)
        results.append(_search_pubmed(full_query))
        results.append(_search_web(full_query))

    # Filter out empty results
    results = [r for r in results if r.matches]

    # Score with UNIQUENESS-based logic
    _score_results(results)

    logger.info("Linkage attack produced %d result(s) with matches.", len(results))
    return results


# -- Term extraction -----------------------------------------------------------

def _build_search_terms(pii: List[Finding], quasi: List[Finding]) -> List[str]:
    """
    Extract values that could actually identify a patient.
    Only include names, specific locations, hospitals, IDs.
    Exclude generic medical terms, food items, medications, dates.
    """
    # Only these entity types are useful for patient identification
    USEFUL_TYPES = {
        "PERSON", "DOCTOR_NAME", "HOSPITAL_NAME",
        "MRN", "NPI", "DEA", "AADHAAR", "SSN",
    }
    terms: List[str] = []
    seen: Set[str] = set()

    for f in pii + quasi:
        if f.entity_type in USEFUL_TYPES and f.value not in seen:
            # Skip very short values (noise)
            if len(f.value.strip()) < 3:
                continue
            terms.append(f.value)
            seen.add(f.value)

    return terms[:10]  # cap to avoid excessive API calls


# -- PubMed search via NCBI E-utilities (requests + certifi) ------------------

def _search_pubmed(query: str) -> LinkageResult:
    """Search PubMed for articles matching *query*."""
    result = LinkageResult(query=query, source_db="pubmed")
    try:
        import requests
        import certifi

        # Step 1: esearch -- also get total count
        search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        params = {
            "db": "pubmed",
            "term": query,
            "retmax": Config.MAX_SEARCH_RESULTS,
            "sort": "relevance",
            "retmode": "json",
            "tool": "byomkesh_bot",
            "email": Config.PUBMED_EMAIL,
        }

        resp = requests.get(
            search_url, params=params,
            timeout=_TIMEOUT, verify=certifi.where(),
        )
        resp.raise_for_status()
        data = resp.json()

        search_result = data.get("esearchresult", {})
        id_list = search_result.get("idlist", [])
        total_count = int(search_result.get("count", 0))

        if not id_list:
            return result

        # Step 2: esummary for details
        summary_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
        sum_params = {
            "db": "pubmed",
            "id": ",".join(id_list),
            "retmode": "json",
            "tool": "byomkesh_bot",
            "email": Config.PUBMED_EMAIL,
        }

        resp2 = requests.get(
            summary_url, params=sum_params,
            timeout=_TIMEOUT, verify=certifi.where(),
        )
        resp2.raise_for_status()
        summary_data = resp2.json()

        articles = summary_data.get("result", {})
        for pmid in id_list:
            article = articles.get(pmid, {})
            if isinstance(article, dict):
                authors = article.get("authors", [])
                author_names = [a.get("name", "") for a in authors] if isinstance(authors, list) else []
                result.matches.append({
                    "pmid": pmid,
                    "title": article.get("title", ""),
                    "authors": author_names,
                    "source": article.get("source", ""),
                    "pub_date": article.get("pubdate", ""),
                })

        # Store total count for uniqueness scoring
        result.deduction = (
            f"PubMed returned {total_count} total result(s) for '{query}' "
            f"(showing top {len(result.matches)}). "
        )

        if total_count <= 3:
            result.deduction += (
                "VERY FEW results -- high re-identification risk if these "
                "match the patient's case."
            )
        elif total_count <= 10:
            result.deduction += (
                "Few results -- moderate re-identification risk. "
                "These could narrow down the patient's identity."
            )
        else:
            result.deduction += (
                "Many results -- this query is too generic to uniquely "
                "identify a patient."
            )

        # Attach total count as metadata for scoring
        result._total_count = total_count  # type: ignore[attr-defined]

    except ImportError:
        logger.warning("requests/certifi not installed -- PubMed search skipped.")
        result.deduction = "PubMed search skipped (requests not installed)."
    except Exception as exc:
        logger.error("PubMed search failed for '%s': %s", query, exc)
        result.deduction = f"PubMed search failed: {exc}"
    return result


# -- Open web search via DuckDuckGo -------------------------------------------

def _search_web(query: str) -> LinkageResult:
    """Search the open web for pages matching *query*."""
    result = LinkageResult(query=query, source_db="web")
    try:
        from duckduckgo_search import DDGS

        with DDGS(timeout=_TIMEOUT) as ddg:
            hits = list(ddg.text(
                query,
                max_results=Config.MAX_SEARCH_RESULTS,
            ))

        for hit in hits:
            result.matches.append({
                "title": hit.get("title", ""),
                "url": hit.get("href", ""),
                "snippet": hit.get("body", ""),
            })

        n = len(result.matches)

        # Check if results all point to the same thing (uniqueness)
        if n > 0:
            titles = [m.get("title", "").lower() for m in result.matches]
            urls = [m.get("url", "").lower() for m in result.matches]
            # Check how many unique domains
            unique_domains = set()
            for url in urls:
                try:
                    domain = url.split("/")[2] if len(url.split("/")) > 2 else url
                    unique_domains.add(domain)
                except Exception:
                    pass

            if n <= 3 and len(unique_domains) <= 2:
                result.deduction = (
                    f"Web search returned only {n} result(s) from {len(unique_domains)} "
                    f"domain(s) for '{query}'. Results converge on the same source -- "
                    f"HIGH re-identification risk."
                )
            elif n <= 5:
                result.deduction = (
                    f"Web search returned {n} result(s) for '{query}'. "
                    f"Few enough results to potentially narrow down identity."
                )
            else:
                result.deduction = (
                    f"Web search returned {n}+ result(s) for '{query}'. "
                    f"Too many results -- query is too generic for unique identification."
                )
        else:
            result.deduction = f"No web results for '{query}'."

    except ImportError:
        logger.warning("duckduckgo-search not installed -- web search skipped.")
        result.deduction = "Web search skipped (duckduckgo-search not installed)."
    except Exception as exc:
        logger.error("Web search failed for '%s': %s", query, exc)
        result.deduction = f"Web search failed: {exc}"
    return result


# -- Google Scholar search (via DuckDuckGo with site: prefix) -----------------

def _search_scholar(query: str) -> LinkageResult:
    """Search for academic/scholarly papers matching *query*.

    DuckDuckGo doesn't index scholar.google.com pages well.
    Instead, search for academic content via:
      1. ``site:ncbi.nlm.nih.gov`` (PMC full-text articles)
      2. Fallback: ``[key terms] case report`` as a broad academic search
    """
    result = LinkageResult(query=query, source_db="scholar")
    try:
        from duckduckgo_search import DDGS

        # Use shortened query for academic search
        short_q = _shorten_for_site_search(query, max_len=100)

        # Try site:ncbi.nlm.nih.gov for PMC articles
        search_q = f"site:ncbi.nlm.nih.gov {short_q}"

        with DDGS(timeout=_TIMEOUT) as ddg:
            hits = list(ddg.text(
                search_q,
                max_results=Config.MAX_SEARCH_RESULTS,
            ))

        # Fallback: if no PMC hits, try a broader academic search
        if not hits:
            search_q = f"{short_q} case report"
            time.sleep(0.3)
            with DDGS(timeout=_TIMEOUT) as ddg:
                hits = list(ddg.text(
                    search_q,
                    max_results=Config.MAX_SEARCH_RESULTS,
                ))
            # Filter for academic sources only
            ACADEMIC_DOMAINS = {
                "ncbi.nlm.nih.gov", "pubmed", "pmc", "scholar.google",
                "researchgate.net", "academia.edu", "springer.com",
                "wiley.com", "elsevier.com", "sciencedirect.com",
                "mdpi.com", "bmj.com", "thelancet.com", "nature.com",
                "nejm.org", "jamanetwork.com", "hindawi.com",
                "frontiersin.org", "doi.org",
            }
            hits = [
                h for h in hits
                if any(d in h.get("href", "").lower() for d in ACADEMIC_DOMAINS)
            ]

        for hit in hits:
            result.matches.append({
                "title": hit.get("title", ""),
                "url": hit.get("href", ""),
                "snippet": hit.get("body", ""),
            })

        n = len(result.matches)
        if n == 0:
            result.deduction = f"No academic/scholarly results for '{query[:80]}...'."
        elif n <= 3:
            result.deduction = (
                f"Academic search returned only {n} result(s) for '{query[:80]}...'. "
                f"Very few results -- HIGH re-identification risk if these match."
            )
        elif n <= 10:
            result.deduction = (
                f"Academic search returned {n} result(s) for '{query[:80]}...'. "
                f"Moderate number of results."
            )
        else:
            result.deduction = (
                f"Academic search returned {n}+ result(s) for '{query[:80]}...'. "
                f"Too many results -- query is too generic."
            )

    except ImportError:
        logger.warning("duckduckgo-search not installed -- Scholar search skipped.")
        result.deduction = "Scholar search skipped (duckduckgo-search not installed)."
    except Exception as exc:
        logger.error("Scholar search failed for '%s': %s", query[:80], exc)
        result.deduction = f"Scholar search failed: {exc}"
    return result


# -- ResearchGate search (via DuckDuckGo with site: prefix) -------------------

def _search_researchgate(query: str) -> LinkageResult:
    """Search ResearchGate for papers matching *query*.

    DuckDuckGo's ``site:researchgate.net`` often returns 0 results because
    DuckDuckGo doesn't index ResearchGate well.

    Strategy (try multiple approaches):
      1. ``site:researchgate.net`` with shortened key terms
      2. Fallback: search for ``researchgate [key terms]`` as a keyword query
    """
    result = LinkageResult(query=query, source_db="researchgate")
    try:
        from duckduckgo_search import DDGS

        # Approach 1: site: prefix with shortened query
        short_q = _shorten_for_site_search(query, max_len=80)
        rg_query = f"site:researchgate.net {short_q}"

        with DDGS(timeout=_TIMEOUT) as ddg:
            hits = list(ddg.text(
                rg_query,
                max_results=Config.MAX_SEARCH_RESULTS,
            ))

        # Approach 2: If site: returned nothing, try keyword approach
        if not hits:
            rg_query_kw = f"researchgate {short_q}"
            time.sleep(0.3)
            with DDGS(timeout=_TIMEOUT) as ddg:
                hits = list(ddg.text(
                    rg_query_kw,
                    max_results=Config.MAX_SEARCH_RESULTS,
                ))
            # Only keep hits that actually point to researchgate.net
            hits = [
                h for h in hits
                if "researchgate.net" in h.get("href", "").lower()
            ]

        for hit in hits:
            result.matches.append({
                "title": hit.get("title", ""),
                "url": hit.get("href", ""),
                "snippet": hit.get("body", ""),
            })

        n = len(result.matches)
        if n == 0:
            result.deduction = f"No ResearchGate results for '{query[:80]}...'."
        elif n <= 3:
            result.deduction = (
                f"ResearchGate returned only {n} result(s) for '{query[:80]}...'. "
                f"Very few results -- HIGH re-identification risk if these match."
            )
        elif n <= 10:
            result.deduction = (
                f"ResearchGate returned {n} result(s) for '{query[:80]}...'. "
                f"Moderate number of results."
            )
        else:
            result.deduction = (
                f"ResearchGate returned {n}+ result(s) for '{query[:80]}...'. "
                f"Too many results -- query is too generic."
            )

    except ImportError:
        logger.warning("duckduckgo-search not installed -- ResearchGate search skipped.")
        result.deduction = "ResearchGate search skipped (duckduckgo-search not installed)."
    except Exception as exc:
        logger.error("ResearchGate search failed for '%s': %s", query[:80], exc)
        result.deduction = f"ResearchGate search failed: {exc}"
    return result


def _shorten_for_site_search(query: str, max_len: int = 100) -> str:
    """
    Shorten a long clinical summary query for use with ``site:`` prefix.

    Keeps the most distinctive medical terms (multi-word conditions,
    rare disease names) rather than generic words like 'patient', 'with',
    'from', 'and', 'the', etc.
    """
    import re

    # Remove common filler words from clinical summaries
    FILLER = {
        "year", "old", "patient", "from", "with", "and", "the", "a", "an",
        "including", "multiple", "chronic", "conditions", "post", "suspected",
        "known", "case", "of", "in", "for", "by", "to", "on", "at",
        "has", "had", "was", "were", "been", "being", "is", "are",
        "history", "presenting", "presented", "diagnosed", "diagnosis",
        "report", "male", "female",
    }

    # Try to extract age+gender first
    age_gender = ""
    m = re.match(r"(\d+)-?year-?old\s+(male|female)", query, re.IGNORECASE)
    if m:
        age_gender = f"{m.group(1)}-year-old {m.group(2)} "

    # Extract distinctive terms
    words = query.split()
    terms = []
    i = 0
    while i < len(words):
        w = words[i].strip(",.;:()")
        if w.lower() in FILLER or len(w) <= 2:
            i += 1
            continue
        # Keep numbers (ages, IDs)
        if w.isdigit():
            i += 1
            continue
        terms.append(w.strip(",.;:()"))
        i += 1

    shortened = age_gender + " ".join(terms)
    if len(shortened) > max_len:
        shortened = shortened[:max_len].rsplit(" ", 1)[0]

    return shortened


# -- Risk scoring (UNIQUENESS-based) ------------------------------------------

def _is_generic_medical_query(query: str) -> bool:
    """
    Return True if the query consists entirely of generic medical terms
    that will always return mass results on PubMed/web -- NOT a re-ID threat.

    Searching 'staph' on PubMed always gives results; that tells us nothing
    about whether a specific patient can be identified.
    """
    q = query.strip().lower()

    # Single-word generic medical terms
    _GENERIC_SINGLE = {
        # Common infections
        "staph", "staphylococcus", "strep", "streptococcus", "mrsa",
        "pseudomonas", "klebsiella", "candida", "aspergillus", "e. coli",
        "enterococcus", "acinetobacter", "clostridium",
        # Common diseases
        "diabetes", "hypertension", "pneumonia", "sepsis", "anemia",
        "asthma", "copd", "tuberculosis", "malaria", "dengue",
        "epilepsy", "arthritis", "cancer", "stroke", "obesity",
        "diarrhea", "diarrhoea", "constipation", "jaundice", "hepatitis",
        "cirrhosis", "pancreatitis", "cholecystitis", "appendicitis",
        "meningitis", "encephalitis", "cellulitis", "abscess",
        "fracture", "hernia", "ulcer", "gastritis",
        # Common abbreviations
        "dm", "htn", "ckd", "cad", "copd", "uti", "aki", "dvt", "pe",
        "mi", "cva", "tia", "gerd", "ibs", "ards", "bph", "ccf",
        "nud", "sle", "tb", "hiv", "nafld", "nash", "ra", "oa",
        # Body parts
        "liver", "kidney", "heart", "lung", "brain", "pancreas",
        "spleen", "colon", "stomach", "thyroid", "cornea", "retina",
        # Tests / imaging
        "ct", "mri", "ecg", "eeg", "xray", "echo", "biopsy",
        "cbc", "lft", "kft", "rft", "hba1c",
        # Medications (common)
        "metformin", "insulin", "aspirin", "paracetamol", "amoxicillin",
        "ciprofloxacin", "omeprazole", "amlodipine", "atorvastatin",
        "meropenem", "vancomycin", "ceftriaxone", "azithromycin",
    }

    # Check single-word queries
    if q in _GENERIC_SINGLE:
        return True

    # Check if query is a 2-word generic combo (e.g. "staph aureus", "type 2")
    words = q.split()
    if len(words) <= 2 and all(w in _GENERIC_SINGLE or len(w) <= 3 for w in words):
        return True

    # Check if ALL words in query are generic medical terms
    if len(words) >= 2 and all(w in _GENERIC_SINGLE for w in words):
        return True

    return False


def _score_results(results: List[LinkageResult]):
    """
    Score re-identification risk based on UNIQUENESS, not match count.

    Key insight: "12 mo" returning 10 PubMed results = 0 risk (generic).
    "Dr. Monjit Mukherjee emp 10083" returning 1 result = HIGH risk (unique).

    Scoring logic:
      - 1 result  -> 1.0 (unique match = maximum risk)
      - 2-3 results -> 0.8 (very few matches, high risk)
      - 4-5 results -> 0.5 (moderate)
      - 6-10 results -> 0.3 (many, but still worth noting)
      - 10+ total in DB -> 0.1 (too generic)

    Boosted for:
      - Multi-term queries (combined identifiers)
      - PubMed (structured data, more reliable)

    PENALISED for:
      - Generic medical terms that always return mass results (NOT a re-ID threat)
    """
    for r in results:
        n_matches = len(r.matches)
        total_in_db = getattr(r, "_total_count", n_matches)

        # ── Generic medical term penalty ────────────────────────
        # Searching "staph" on PubMed always gives results. That's
        # expected medical literature, NOT a re-identification threat.
        if _is_generic_medical_query(r.query):
            r.risk_score = 0.05
            r.deduction = (
                f"Query '{r.query}' is a common medical term that returns "
                f"mass results in any medical database. This is expected "
                f"and does NOT indicate re-identification risk."
            )
            continue

        # Uniqueness score: fewer results = higher risk
        if total_in_db == 0:
            uniqueness = 0.0
        elif total_in_db == 1:
            uniqueness = 1.0
        elif total_in_db <= 3:
            uniqueness = 0.8
        elif total_in_db <= 5:
            uniqueness = 0.5
        elif total_in_db <= 10:
            uniqueness = 0.3
        else:
            # More than 10 results = generic query = low risk
            uniqueness = max(0.05, 0.2 - (total_in_db / 500))

        # Boost for multi-term queries
        term_count = len(r.query.split())
        if term_count >= 3:
            uniqueness = min(uniqueness + 0.15, 1.0)
        elif term_count >= 2:
            uniqueness = min(uniqueness + 0.1, 1.0)

        # Slight boost for structured/academic databases
        if r.source_db in ("pubmed", "scholar", "researchgate"):
            uniqueness = min(uniqueness + 0.05, 1.0)

        r.risk_score = uniqueness
