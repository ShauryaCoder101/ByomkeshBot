"""
Byomkesh Bot -- Report Generator
Produces a single Raw Findings HTML report with PIIs split into:
  - **Numbers**: phone, employee ID, PNR, Aadhaar, ZIP, MRN, etc.
  - **Words**: person names, hospital names, lab names, localities
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import List

from jinja2 import Template

from models import (
    FinalReport, IterationReport, Finding, FindingCategory,
    WatermarkFinding, LinkageResult,
)
from config import Config
from utils.helpers import sanitize_for_html

logger = logging.getLogger("byomkesh.report_generator")


# -- Public API ---------------------------------------------------------------

def generate_raw_report(report: FinalReport, output_dir: Path | None = None) -> Path:
    """Render the full findings report as HTML."""
    output_dir = output_dir or Config.OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fpath = output_dir / f"byomkesh_raw_report_{ts}.html"
    html = _RAW_TEMPLATE.render(report=report, h=sanitize_for_html, now=datetime.now())
    fpath.write_text(html, encoding="utf-8")
    logger.info("Raw report written to %s", fpath)
    return fpath



# -- HTML templates (inline Jinja2) -------------------------------------------

_STYLE = """
<style>
  :root { --bg: #0f172a; --card: #1e293b; --accent: #38bdf8;
          --red: #f87171; --green: #4ade80; --yellow: #fbbf24;
          --text: #e2e8f0; --muted: #94a3b8; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', system-ui, sans-serif;
         background: var(--bg); color: var(--text); padding: 2rem; }
  h1 { color: var(--accent); margin-bottom: .5rem; }
  h2 { color: var(--accent); margin: 1.5rem 0 .75rem; border-bottom: 1px solid #334155; padding-bottom: .25rem; }
  h3 { color: var(--yellow); margin: 1rem 0 .5rem; }
  .meta { color: var(--muted); font-size: .85rem; margin-bottom: 1.5rem; }
  .card { background: var(--card); border-radius: .5rem; padding: 1rem 1.25rem; margin-bottom: 1rem; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: .75rem; font-weight: 600; margin-right: .5rem; }
  .badge-pii { background: var(--red); color: #fff; }
  .badge-quasi { background: var(--yellow); color: #000; }
  .badge-sensitive { background: #c084fc; color: #000; }
  .badge-watermark { background: #22d3ee; color: #000; }
  .badge-linkage { background: #fb923c; color: #000; }
  table { width: 100%; border-collapse: collapse; margin: .5rem 0; }
  th, td { text-align: left; padding: .5rem .75rem; border-bottom: 1px solid #334155; font-size: .9rem; }
  th { color: var(--accent); }
  .risk-high { color: var(--red); font-weight: bold; }
  .risk-medium { color: var(--yellow); font-weight: bold; }
  .risk-low { color: var(--green); font-weight: bold; }
  .blackout { background: #000; color: #000; padding: 0 4px; border-radius: 2px; user-select: none; }
  .spoofed { color: var(--green); font-style: italic; }
  .removed { color: var(--muted); text-decoration: line-through; }
  .generalized { color: var(--yellow); }
  .beeped { color: var(--red); }
  .summary-box { display: flex; gap: 1rem; flex-wrap: wrap; margin: 1rem 0; }
  .summary-stat { background: var(--card); border-radius: .5rem; padding: 1rem; min-width: 140px; text-align: center; }
  .summary-stat .num { font-size: 2rem; font-weight: 700; color: var(--accent); }
  .summary-stat .label { font-size: .8rem; color: var(--muted); }
  .footer { margin-top: 3rem; color: var(--muted); font-size: .8rem; text-align: center; }
</style>
"""

_RAW_TEMPLATE = Template("""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Byomkesh Bot - Raw Findings Report</title>
""" + _STYLE + """
</head><body>
<h1>Byomkesh Bot - Raw Findings Report</h1>
<p class="meta">Generated {{ now.strftime('%Y-%m-%d %H:%M:%S') }}</p>

<div class="summary-box">
  <div class="summary-stat"><div class="num">{{ report.pii_numbers|length }}</div><div class="label">PII Numbers</div></div>
  <div class="summary-stat"><div class="num">{{ report.pii_words|length }}</div><div class="label">PII Words</div></div>
  <div class="summary-stat"><div class="num">{{ report.total_quasi_ids_found }}</div><div class="label">Quasi-IDs</div></div>
  <div class="summary-stat"><div class="num">{{ report.total_watermarks_found }}</div><div class="label">Watermarks</div></div>
  <div class="summary-stat"><div class="num">{{ report.linkage_results | selectattr('risk_score', 'ge', 0.6) | list | length }}</div><div class="label">Linkage Hits (&ge;60%)</div></div>
</div>

{% if report.pii_numbers %}
<h2>PII - Numbers (Phone / Employee ID / PNR / Aadhaar / ZIP / MRN)</h2>
<div class="card">
  <p>Numeric identifiers that could directly or indirectly identify the patient:</p>
  <table>
    <tr><th>Type</th><th>Value</th><th>Source</th><th>Confidence</th><th>Location</th></tr>
    {% for f in report.pii_numbers %}
    <tr>
      <td><span class="badge badge-pii">{{ f.entity_type }}</span></td>
      <td><strong>{{ h(f.value) }}</strong></td>
      <td>{{ h(f.source) }} ({{ f.source_type }})</td>
      <td>{{ "%.0f"|format(f.confidence * 100) }}%</td>
      <td>{{ h(f.location) }}</td>
    </tr>
    {% endfor %}
  </table>
</div>
{% endif %}

{% if report.pii_words %}
<h2>PII - Words (Names / Hospitals / Labs / Localities)</h2>
<div class="card">
  <p>Proper nouns and named entities that could identify the patient, doctor, or facility:</p>
  <table>
    <tr><th>Type</th><th>Value</th><th>Source</th><th>Confidence</th><th>Location</th></tr>
    {% for f in report.pii_words %}
    <tr>
      <td><span class="badge badge-pii">{{ f.entity_type }}</span></td>
      <td><strong>{{ h(f.value) }}</strong></td>
      <td>{{ h(f.source) }} ({{ f.source_type }})</td>
      <td>{{ "%.0f"|format(f.confidence * 100) }}%</td>
      <td>{{ h(f.location) }}</td>
    </tr>
    {% endfor %}
  </table>
</div>
{% endif %}

{% if report.total_quasi_ids_found > 0 %}
<h2>What Are Quasi-Identifiers?</h2>
<div class="card">
  <p style="margin-bottom: .75rem;">
    <strong>Quasi-identifiers</strong> (also called <em>indirect identifiers</em>) are data attributes that, on their own,
    do <strong>not</strong> uniquely identify a person — but when <strong>combined together</strong>, they can narrow down
    the pool of candidates so dramatically that a specific individual can be singled out. This is the
    foundation of <strong>re-identification attacks</strong> in data privacy.
  </p>

  <h3 style="color: var(--yellow); margin-top: 1rem;">Why Do They Matter in Medical Blogs?</h3>
  <p style="margin-bottom: .75rem;">
    Medical case reports often strip the patient's name but leave behind a rich tapestry of quasi-identifiers
    — age, gender, geographic region, treating doctor, hospital name, rare diagnoses, and dates of
    service. Research by <strong>Latanya Sweeney (Carnegie Mellon)</strong> famously demonstrated that
    <strong>87% of the U.S. population</strong> can be uniquely identified using just three quasi-identifiers:
    <em>ZIP code + date of birth + gender</em>. In medical blogs, even fewer attributes may suffice
    because rare disease combinations are inherently unique.
  </p>

  <h3 style="color: var(--yellow); margin-top: 1rem;">Types Detected by Byomkesh Bot</h3>
  <table>
    <tr><th>Quasi-Identifier Type</th><th>Risk Level</th><th>Why It Matters</th></tr>
    <tr>
      <td><span class="badge badge-quasi">AGE</span></td>
      <td><span class="risk-high">HIGH</span></td>
      <td>Patient age narrows the population pool significantly; combined with gender and location, it can isolate an individual.</td>
    </tr>
    <tr>
      <td><span class="badge badge-quasi">ZIP_CODE</span></td>
      <td><span class="risk-high">HIGH</span></td>
      <td>ZIP/postal codes can pinpoint a geographic area with as few as a handful of residents. Even partial codes are risky.</td>
    </tr>
    <tr>
      <td><span class="badge badge-quasi">DOCTOR_NAME</span></td>
      <td><span class="risk-high">HIGH</span></td>
      <td>A specific doctor's name links the patient to a finite patient roster — especially specialists with small practices.</td>
    </tr>
    <tr>
      <td><span class="badge badge-quasi">HOSPITAL_NAME</span></td>
      <td><span class="risk-high">HIGH</span></td>
      <td>Hospital names narrow down geography and provide a linkage point to admission records, discharge summaries, and news coverage.</td>
    </tr>
    <tr>
      <td><span class="badge badge-quasi">LOCATION</span></td>
      <td><span class="risk-high">HIGH</span></td>
      <td>City, state, district, or locality names reduce anonymity by anchoring the patient to a specific region.</td>
    </tr>
    <tr>
      <td><span class="badge badge-quasi">SERVICE_DATE</span></td>
      <td><span class="risk-high">HIGH</span></td>
      <td>Admission/discharge dates are extremely identifying — cross-referencing with hospital records can pinpoint a patient.</td>
    </tr>
    <tr>
      <td><span class="badge badge-quasi">MEDICAL_CONDITION</span></td>
      <td><span class="risk-medium">MEDIUM-HIGH</span></td>
      <td>Rare or unusual diagnoses dramatically shrink the candidate pool. A unique combination of common diseases can also be identifying.</td>
    </tr>
    <tr>
      <td><span class="badge badge-quasi">GENDER</span></td>
      <td><span class="risk-medium">MEDIUM</span></td>
      <td>Halves the population; critical when combined with age, location, or rare conditions.</td>
    </tr>
    <tr>
      <td><span class="badge badge-quasi">ETHNICITY</span></td>
      <td><span class="risk-medium">MEDIUM-HIGH</span></td>
      <td>In regions with low ethnic diversity, ethnicity can be as identifying as a ZIP code.</td>
    </tr>
    <tr>
      <td><span class="badge badge-quasi">ORGANIZATION</span></td>
      <td><span class="risk-medium">MEDIUM</span></td>
      <td>Insurance companies, employers, or labs mentioned in the text can serve as linkage keys to external databases.</td>
    </tr>
    <tr>
      <td><span class="badge badge-quasi">MEDICAL_SPECIALTY</span></td>
      <td><span class="risk-medium">MEDIUM</span></td>
      <td>Knowing the treating specialty (e.g., pediatric cardiology) narrows down both the patient population and the treating facility.</td>
    </tr>
  </table>

  <h3 style="color: var(--yellow); margin-top: 1rem;">How Re-identification Works</h3>
  <p style="margin-bottom: .5rem;">
    An attacker combines quasi-identifiers from the blog with <strong>publicly available datasets</strong> — voter rolls,
    census data, hospital discharge databases, news articles, social media, or even other case reports. The process:
  </p>
  <ol style="margin-left: 1.5rem; margin-bottom: .75rem;">
    <li><strong>Extract</strong> quasi-identifiers from the blog (age, gender, location, diseases, dates).</li>
    <li><strong>Query</strong> external databases with progressively specific combinations.</li>
    <li><strong>Intersect</strong> results — each additional attribute eliminates candidates exponentially.</li>
    <li><strong>Identify</strong> — when the intersection yields 1–5 individuals, re-identification is likely.</li>
  </ol>

  <h3 style="color: var(--yellow); margin-top: 1rem;">Confidence Threshold</h3>
  <p>
    Byomkesh Bot flags quasi-identifiers with a confidence of <strong>≥75%</strong>. The confidence score reflects
    how reliably the pattern was detected — higher confidence means the detected value is very likely to be
    a true quasi-identifier rather than a false positive (e.g., a medication name or a generic medical term
    misidentified as a location).
  </p>
</div>
{% endif %}

{% for it in report.iterations %}
<h2>Iteration {{ it.iteration }}: {{ it.name }}</h2>
{% if it.summary %}<p>{{ it.summary }}</p>{% endif %}

{% if it.findings %}
<table>
  <tr><th>Type</th><th>Category</th><th>Value</th><th>Source</th><th>Confidence</th><th>Location</th></tr>
  {% for f in it.findings %}
  <tr>
    <td><span class="badge badge-{{ f.category.value|lower|replace('_','') }}">{{ f.entity_type }}</span></td>
    <td>{{ f.category.value }}</td>
    <td><strong>{{ h(f.value) }}</strong></td>
    <td>{{ h(f.source) }} ({{ f.source_type }})</td>
    <td>{{ "%.0f"|format(f.confidence * 100) }}%</td>
    <td>{{ h(f.location) }}</td>
  </tr>
  {% endfor %}
</table>
{% endif %}

{% if it.watermarks %}
<h3>Watermarks Detected</h3>
<table>
  <tr><th>Source</th><th>Type</th><th>Watermark Content</th><th>Confidence</th><th>Details</th></tr>
  {% for w in it.watermarks %}
  <tr>
    <td>{{ h(w.source) }}</td>
    <td><span class="badge badge-watermark">{{ w.watermark_type }}</span></td>
    <td><strong>{{ h(w.watermark_text) }}</strong></td>
    <td>{{ "%.0f"|format(w.confidence * 100) }}%</td>
    <td>{{ h(w.details) }}</td>
  </tr>
  {% endfor %}
</table>
{% endif %}
{% endfor %}

{% set high_risk_linkage = report.linkage_results | selectattr('risk_score', 'ge', 0.6) | list %}
{% if high_risk_linkage %}
<h2>Record Linkage Attack Results</h2>
<p class="card" style="color: var(--muted); font-size: .85rem;">Showing only results with risk &ge; 60%. {{ report.linkage_results|length - high_risk_linkage|length }} low-risk result(s) hidden.</p>
{% for lr in high_risk_linkage %}
<div class="card">
  <p><strong>Query:</strong> {{ h(lr.query) }} | <strong>Source:</strong> {{ lr.source_db }}
  | <strong>Risk:</strong>
  {% if lr.risk_score >= 0.7 %}<span class="risk-high">HIGH ({{ "%.0f"|format(lr.risk_score * 100) }}%)</span>
  {% elif lr.risk_score >= 0.6 %}<span class="risk-medium">MEDIUM ({{ "%.0f"|format(lr.risk_score * 100) }}%)</span>
  {% else %}<span class="risk-low">LOW ({{ "%.0f"|format(lr.risk_score * 100) }}%)</span>{% endif %}
  </p>
  <p>{{ h(lr.deduction) }}</p>
  {% if lr.matches %}
  <table>
    <tr>{% for key in lr.matches[0].keys() %}<th>{{ key }}</th>{% endfor %}</tr>
    {% for m in lr.matches[:5] %}
    <tr>{% for v in m.values() %}<td>{{ h(v|string) }}</td>{% endfor %}</tr>
    {% endfor %}
  </table>
  {% endif %}
</div>
{% endfor %}
{% endif %}

{% if report.linked_url_headings %}
<h2>Linked URL Heading Analysis</h2>
<div class="card">
  <p>Scanned <strong>{{ report.linked_url_headings|length }}</strong> linked URLs for potential PIIs in their titles and headings:</p>
  <table>
    <tr><th>#</th><th>Link Text</th><th>Page Title</th><th>H1 Heading</th><th>URL</th></tr>
    {% for lh in report.linked_url_headings %}
    <tr>
      <td>{{ loop.index }}</td>
      <td>{{ h(lh.get('link_text', '')) }}</td>
      <td><strong>{{ h(lh.get('page_title', '')) }}</strong></td>
      <td>{{ h(lh.get('h1', '')) }}</td>
      <td style="font-size: .8rem; word-break: break-all;"><a href="{{ lh.get('url', '') }}" target="_blank">{{ h(lh.get('url', '')[:80]) }}</a></td>
    </tr>
    {% endfor %}
  </table>
</div>
{% endif %}

{% if report.ai_comprehensive_report %}
<h2>AI Full-Context Analysis (Patient Timeline, Identifiers, Disease Rarity, Location)</h2>
<div class="card">
  {{ report.ai_comprehensive_report | safe }}
</div>
{% endif %}

{% if report.ai_surgical_queries %}
<h2>Surgical Search Queries (Progressive + AI-Crafted)</h2>
<div class="card">
  <p>Generated <strong>{{ report.ai_surgical_queries|length }}</strong> targeted search queries using the <strong>disease-timeline strategy</strong> (age + gender + diseases in chronological order) plus AI-crafted supplemental queries:</p>
  <table>
    <tr><th>#</th><th>Query</th><th>Type</th><th>Target DBs</th><th>Expected Specificity</th><th>Rationale</th></tr>
    {% for q in report.ai_surgical_queries %}
    <tr>
      <td>{{ loop.index }}</td>
      <td><strong>{{ h(q.get('query', '')) }}</strong></td>
      <td>{{ h(q.get('query_type', 'unknown')) }}</td>
      <td>{{ h(q.get('target', 'both')) }}</td>
      <td>{% if q.get('expected_specificity') == 'high' %}<span class="risk-high">HIGH</span>
          {% elif q.get('expected_specificity') == 'medium' %}<span class="risk-medium">MEDIUM</span>
          {% else %}<span class="risk-low">LOW</span>{% endif %}</td>
      <td>{{ h(q.get('rationale', '')) }}</td>
    </tr>
    {% endfor %}
  </table>
</div>
{% endif %}

{% if report.ai_surgical_results %}
<h2>Surgical Search Results (PubMed + Web + Scholar + ResearchGate)</h2>
<div class="card">
  {% for sr in report.ai_surgical_results %}
  <div style="margin-bottom: 1rem; padding: .75rem; border-left: 3px solid
    {% if sr.get('pubmed_count', 0) + sr.get('scholar_count', 0) + sr.get('researchgate_count', 0) > 0 and sr.get('pubmed_count', 0) + sr.get('scholar_count', 0) + sr.get('researchgate_count', 0) <= 5 %}var(--red){% elif sr.get('pubmed_count', 0) + sr.get('web_count', 0) + sr.get('scholar_count', 0) + sr.get('researchgate_count', 0) > 0 %}var(--yellow){% else %}var(--accent){% endif %};">
    <p><strong>Query:</strong> {{ h(sr.get('query', '')) }}
       <span style="color: var(--muted); font-size: .8rem;">[{{ h(sr.get('query_type', '')) }}]</span></p>
    <p>
      <strong>PubMed:</strong> {{ sr.get('pubmed_count', 0) }} |
      <strong>Web:</strong> {{ sr.get('web_count', 0) }} |
      <strong>Scholar:</strong> {{ sr.get('scholar_count', 0) }} |
      <strong>ResearchGate:</strong> {{ sr.get('researchgate_count', 0) }}
    </p>
    {% set total_hits = sr.get('pubmed_count', 0) + sr.get('web_count', 0) + sr.get('scholar_count', 0) + sr.get('researchgate_count', 0) %}
    {% if total_hits > 0 and total_hits <= 5 %}
    <p><span class="risk-high">POTENTIAL HIT - Few results found ({{ total_hits }} total) -- review for re-identification risk</span></p>
    {% elif total_hits > 5 %}
    <p><span class="risk-medium">{{ total_hits }} results -- may be too generic or contains relevant matches</span></p>
    {% else %}
    <p style="color: var(--muted);">No results across any database.</p>
    {% endif %}
    <p style="color: var(--muted); font-size: .85rem;">{{ h(sr.get('rationale', '')) }}</p>
  </div>
  {% endfor %}
</div>
{% endif %}

{% if report.ai_surgical_analysis %}
<h2>AI Surgical Search Analysis &amp; Re-identification Verdict</h2>
<div class="card">
  {{ report.ai_surgical_analysis }}
</div>
{% endif %}

{% if report.ai_findings_removed %}
<div class="card">
  <p><strong>AI False-Positive Filter:</strong> Removed <strong>{{ report.ai_findings_removed }}</strong> false-positive finding(s) that were incorrectly flagged by the rule-based scanner.</p>
</div>
{% endif %}

{% if report.risk_assessment %}
<h2>Overall Risk Assessment</h2>
<div class="card"><p>{{ report.risk_assessment }}</p></div>
{% endif %}

{% if report.annotated_blog_html %}
<h2>Annotated Blog View</h2>
<p style="color: var(--muted); margin-bottom: 1rem;">
  Original blog content with identified PIIs and quasi-identifiers highlighted.
  <span style="color: #ff4444; font-weight: bold;">Red = PII</span> &nbsp;|&nbsp;
  <span style="color: #22c55e; font-weight: bold;">Green = Quasi-Identifier</span>
</p>
<div class="annotated-blog" style="
  background: #ffffff;
  color: #1a1a1a;
  border-radius: 8px;
  padding: 2rem;
  margin-bottom: 2rem;
  font-family: 'Georgia', 'Times New Roman', serif;
  font-size: 1rem;
  line-height: 1.8;
  max-width: 100%;
  overflow-x: auto;
  border: 1px solid #334155;
">
<style>
  .annotated-blog img {
    max-width: 100%;
    height: auto;
    border-radius: 4px;
    margin: 8px 0;
  }
  .annotated-blog h1, .annotated-blog h2, .annotated-blog h3,
  .annotated-blog h4, .annotated-blog h5, .annotated-blog h6 {
    color: #1a1a1a;
    margin: 1rem 0 0.5rem;
  }
  .annotated-blog p { margin: 0.5rem 0; }
  .annotated-blog a { color: #2563eb; }
  .annotated-blog table { border-collapse: collapse; margin: 0.5rem 0; }
  .annotated-blog table th, .annotated-blog table td {
    border: 1px solid #d1d5db;
    padding: 6px 10px;
    text-align: left;
    color: #1a1a1a;
  }
  .annotated-blog table th { background: #f3f4f6; }
  .annotated-blog ul, .annotated-blog ol { margin: 0.5rem 0 0.5rem 1.5rem; }
  .annotated-blog li { margin: 0.25rem 0; }
  .annotated-blog blockquote {
    border-left: 4px solid #d1d5db;
    padding-left: 1rem;
    margin: 0.5rem 0;
    color: #4b5563;
  }
  .annotated-blog .byomkesh-pii {
    color: #ff4444 !important;
    font-weight: bold !important;
    background: rgba(255,68,68,0.15) !important;
    padding: 1px 3px !important;
    border-radius: 3px !important;
    border-bottom: 2px solid #ff4444 !important;
  }
  .annotated-blog .byomkesh-quasi {
    color: #22c55e !important;
    font-weight: bold !important;
    background: rgba(34,197,94,0.15) !important;
    padding: 1px 3px !important;
    border-radius: 3px !important;
    border-bottom: 2px solid #22c55e !important;
  }
</style>
  {{ report.annotated_blog_html }}
</div>
{% endif %}

<div class="footer">Byomkesh Bot - Medical Blog De-identification Pipeline - {{ now.strftime('%Y') }}</div>
</body></html>
""")

