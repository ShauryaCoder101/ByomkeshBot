"""
Byomkesh Bot -- AI Layer (Full-Context Architecture)
Uses Google Gemini (free tier, google-genai SDK) for:
  1. Filter false-positive PII / quasi-ID findings
  2. Full-context comprehensive analysis (patient timeline, identifiers,
     rare diseases, location inference -- all in ONE call with ALL data)
  3. Craft surgical web search queries from the comprehensive analysis
  4. Analyse search results to determine if patient was de-identified
  5. Filter linkage queries for the rule-based linkage step
"""

from __future__ import annotations

import json
import logging
import re
from typing import Dict, List, Optional, Tuple

from config import Config
from models import Finding, FindingCategory

logger = logging.getLogger("byomkesh.ai_layer")

# ── Gemini client (lazy-loaded) ──────────────────────────────────

_client = None


def _get_client():
    """Lazy-initialise the google-genai client."""
    global _client
    if _client is not None:
        return _client

    if not Config.GEMINI_API_KEY:
        logger.warning(
            "GEMINI_API_KEY not set -- AI layer disabled. "
            "Get a free key at https://aistudio.google.com/app/apikey"
        )
        return None

    try:
        from google import genai
        _client = genai.Client(api_key=Config.GEMINI_API_KEY)
        logger.info("AI layer initialised with model: %s", Config.GEMINI_MODEL)
        return _client
    except ImportError:
        logger.warning(
            "google-genai not installed -- AI layer disabled. "
            "Run: pip install google-genai"
        )
        return None
    except Exception as exc:
        logger.error("Failed to initialise Gemini client: %s", exc)
        return None


def _ask(prompt: str, max_tokens: int = 2048, retries: int = 3) -> Optional[str]:
    """Send a prompt to Gemini and return the text response (with retries)."""
    import time
    client = _get_client()
    if client is None:
        return None
    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=Config.GEMINI_MODEL,
                contents=prompt,
                config={"max_output_tokens": max_tokens, "temperature": 0.1},
            )
            return response.text.strip()
        except Exception as exc:
            logger.error("Gemini API call failed (attempt %d/%d): %s",
                         attempt, retries, exc)
            if attempt < retries:
                time.sleep(2 ** attempt)
    return None


# =====================================================================
# CONTEXT BUILDER -- assemble the full patient record for the AI
# =====================================================================

def build_full_context(
    text_corpus: Dict[str, str],
    image_ocr_texts: Dict[str, str] | None = None,
    audio_transcripts: Dict[str, str] | None = None,
) -> str:
    """
    Combine ALL available data into a single context string.
    Gemini 2.5 Flash handles ~1M tokens (~4M chars), so we can be generous.
    We cap at 100K chars which is still only ~25K tokens.
    """
    MAX_TOTAL = 100_000
    parts = []

    # Main text sources (blog content, extracted text)
    for source, text in text_corpus.items():
        parts.append(f"\n{'='*60}\nSOURCE: {source} (text, {len(text)} chars)\n{'='*60}\n{text}")

    # OCR text from images (lab reports, prescriptions, discharge summaries)
    if image_ocr_texts:
        parts.append(f"\n\n{'#'*60}\nIMAGE OCR EXTRACTIONS\n{'#'*60}")
        for source, text in image_ocr_texts.items():
            parts.append(f"\n--- IMAGE: {source} ({len(text)} chars) ---\n{text}")

    # Audio transcripts
    if audio_transcripts:
        parts.append(f"\n\n{'#'*60}\nAUDIO TRANSCRIPTIONS\n{'#'*60}")
        for source, text in audio_transcripts.items():
            parts.append(f"\n--- AUDIO: {source} ({len(text)} chars) ---\n{text}")

    full = "\n".join(parts)

    if len(full) > MAX_TOTAL:
        logger.warning(
            "Full context is %d chars, truncating to %d.",
            len(full), MAX_TOTAL,
        )
        full = full[:MAX_TOTAL] + "\n\n[...TRUNCATED...]"

    logger.info("Full context assembled: %d chars from %d source(s).",
                len(full),
                len(text_corpus) + len(image_ocr_texts or {}) + len(audio_transcripts or {}))
    return full


# =====================================================================
# 1. FILTER FALSE-POSITIVE FINDINGS
# =====================================================================

def ai_filter_findings(findings: List[Finding]) -> Tuple[List[Finding], Dict[str, List[int]]]:
    """
    Use AI to review all findings and remove obvious false positives.
    Also strips ALL date/time findings -- dates are never PII.

    Returns:
      (filtered_findings, pii_classification)
      where pii_classification = {"numbers": [indices], "words": [indices]}
      mapping to indices in the RETURNED (filtered) list.
    """
    pii_classes: Dict[str, List[int]] = {"numbers": [], "words": []}

    if not findings:
        return findings, pii_classes

    # Hard-filter: remove ALL date/time entities regardless of AI
    DATE_TYPES = {
        "DATE_TIME", "DATE", "TIME", "DATE_OF_BIRTH", "ADMISSION_DATE",
        "SERVICE_DATE",
    }
    findings = [f for f in findings if f.entity_type not in DATE_TYPES]

    if not Config.AI_ENABLED:
        return findings, pii_classes

    client = _get_client()
    if client is None:
        return findings, pii_classes

    # Build compact representation
    items = []
    for i, f in enumerate(findings):
        items.append({
            "idx": i,
            "type": f.entity_type,
            "category": f.category.value,
            "value": f.value[:200],
            "source": f.source,
            "context": f.context[:200] if f.context else "",
        })

    BATCH = 60
    # Track which original indices are kept and their classification
    number_indices: set = set()
    word_indices: set = set()

    for batch_start in range(0, len(items), BATCH):
        batch = items[batch_start:batch_start + BATCH]
        prompt = _FILTER_FINDINGS_PROMPT.format(findings_json=json.dumps(batch, indent=1))

        answer = _ask(prompt, max_tokens=1024)
        if answer is None:
            # Fallback: keep all in this batch as "words"
            word_indices.update(item["idx"] for item in batch)
            continue

        try:
            parsed = _parse_classified_indices(answer)
            if parsed is not None:
                number_indices.update(parsed.get("numbers", []))
                word_indices.update(parsed.get("words", []))
            else:
                # Try old-style flat list as fallback
                flat = _parse_index_list(answer)
                if flat is not None:
                    word_indices.update(flat)
                else:
                    word_indices.update(item["idx"] for item in batch)
        except Exception:
            word_indices.update(item["idx"] for item in batch)

    keep_indices = number_indices | word_indices
    filtered = [f for i, f in enumerate(findings) if i in keep_indices]

    # Remap original indices to new (filtered) indices
    old_to_new = {}
    new_idx = 0
    for i in range(len(findings)):
        if i in keep_indices:
            old_to_new[i] = new_idx
            new_idx += 1

    pii_classes["numbers"] = sorted(old_to_new[i] for i in number_indices if i in old_to_new)
    pii_classes["words"] = sorted(old_to_new[i] for i in word_indices if i in old_to_new)

    removed = len(findings) - len(filtered)
    if removed:
        logger.info(
            "AI filter removed %d false-positive finding(s) out of %d. "
            "Kept: %d numbers, %d words.",
            removed, len(findings),
            len(pii_classes["numbers"]), len(pii_classes["words"]),
        )
    return filtered, pii_classes


_FILTER_FINDINGS_PROMPT = """You are a medical privacy expert reviewing PII/identifier findings from a medical blog de-identification bot. The blog is an Indian medical case report. Patients speak Bengali and English. Doctors write in English with Bengali food/diet terms.

Below is a JSON list of findings. Each has an index (idx), entity type, category, detected value, source file, and surrounding context.

== YOUR TASK ==
For EACH finding, ask yourself these THREE questions before deciding to keep or remove:

  Q1: "Could this value, ALONE or combined with a quasi-identifier, actually help someone identify the patient?"
      - "Google" → NO (everyone uses Google, it doesn't narrow down a patient)
      - "Dr. Monjit Mukherjee" → YES (a specific doctor name narrows the patient)
      - "9876543210" → YES (a phone number directly identifies someone)
      - "dal" → NO (millions of people eat dal)
      - "SSKM Hospital" → YES (a specific hospital narrows location/patient)

  Q2: "Is this a word in Bengali or an Indian language that means a common/generic thing?"
      Bengali is the patient's native language. The blog may contain Bengali words for:
      - FOOD: ভাত (bhaat/rice), ডাল (dal/lentils), রুটি (roti), মাছের ঝোল (machher jhol), শুক্তো (shukto), পোস্ত (posto), লুচি (luchi), খিচুড়ি (khichuri), পায়েস (payesh), মিষ্টি (mishti), সজিনা ফুল (sajina phool), ডালিয়া (dalia), চিড়া (chira), মুড়ি (muri), etc.
      - MEDICAL: ব্যথা (byatha/pain), জ্বর (jor/fever), কাশি (kashi/cough), পেটব্যথা (pet byatha/stomach ache)
      - GREETINGS/COMMON WORDS: নমস্কার (namaskar), ধন্যবাদ (dhonyobad), হ্যাঁ (hya), না (na)
      These are NEVER PIIs. REMOVE them.

  Q3: "Is this a medical term, medicine name, disease, test, sign, food, search engine, tech company, or generic descriptor?"
      If YES → REMOVE. Specifically:
      - Medicine names (generic/brand): Metformin, Glimiperide, Dompan, Augmentin, Ecosprin, Crocin, etc.
      - Medical signs (eponyms): Murphy, Kernig, Babinski, Romberg, Rome II, Glasgow, etc.
      - Diseases/conditions: diabetes, hypertension, corneal dystrophy, NUD, CCF, etc.
      - Lab tests/imaging: Echo, Doppler, CT, MRI, USG, ECG, HbA1c, etc.
      - Anatomy: liver, kidney, heart, cornea, etc.
      - Lab values/vitals/dosages: "120/80", "5.5 mmol", "200 mg", etc.
      - Dates & times: ANY date or time → NEVER PII
      - Search engines/tech: Google, Bing, Yahoo, Blogger, WordPress, Samsung, Apple, etc.
      - Descriptors: Elderly, Adult, Male, Female, Patient, Child, etc.
      - Colours: Brown, Hazel, Amber, Ivory
      - Blog/website terms: PaJR, PAJR, subscribe, comment, share, etc.
      - CSS/HTML artefacts, font names, web template words
      - Short strings ≤3 chars with no digits
      ALL of these → REMOVE

== WHAT TO KEEP (genuine PIIs only) ==
Only keep findings that pass ALL three questions above:
  ✓ Person names (patient/doctor): "Dr. Mukherjee", "Ravi Kumar" (look at context!)
  ✓ Hospital/clinic names: "SSKM Hospital", "Apollo Hospital", "AIIMS"
  ✓ Lab/diagnostic centre names: "SRL Diagnostics", "Thyrocare"
  ✓ Phone numbers, emails, Aadhaar numbers, MRNs, employee IDs, PNR numbers
  ✓ ZIP/PIN codes (6-digit Indian PIN codes)
  ✓ Specific addresses, localities (not just "India" or "West Bengal")

For each finding you keep, classify it as EITHER:
  - "number" → if the value is primarily a numeric string (phone, ID, Aadhaar, PIN code, employee ID, MRN, PNR)
  - "word" → if the value is primarily a name/proper noun (person name, hospital, lab, specific locality)

Reply with ONLY a JSON object with two arrays:
{{"numbers": [list of idx values that are numeric PIIs], "words": [list of idx values that are word/name PIIs]}}

Example: {{"numbers": [3, 7, 12], "words": [0, 5, 9]}}
If none should be kept: {{"numbers": [], "words": []}}
No explanation, just the JSON object.

Findings:
{findings_json}"""


# =====================================================================
# 1b. AI FILTER FOR QUASI-IDENTIFIERS
# =====================================================================

def ai_filter_quasi_identifiers(findings: List[Finding]) -> List[Finding]:
    """
    Use AI to review quasi-identifier findings and remove false positives.
    Similar to ai_filter_findings but tailored to quasi-identifiers.
    """
    if not findings or not Config.AI_ENABLED:
        return findings

    client = _get_client()
    if client is None:
        return findings

    items = []
    for i, f in enumerate(findings):
        items.append({
            "idx": i,
            "type": f.entity_type,
            "value": f.value[:200],
            "source": f.source,
            "confidence": f.confidence,
            "context": f.context[:200] if f.context else "",
        })

    BATCH = 60
    keep_indices: set = set()

    for batch_start in range(0, len(items), BATCH):
        batch = items[batch_start:batch_start + BATCH]
        prompt = _FILTER_QUASI_PROMPT.format(findings_json=json.dumps(batch, indent=1))

        answer = _ask(prompt, max_tokens=1024)
        if answer is None:
            keep_indices.update(item["idx"] for item in batch)
            continue

        parsed = _parse_index_list(answer)
        if parsed is not None:
            keep_indices.update(parsed)
        else:
            keep_indices.update(item["idx"] for item in batch)

    filtered = [f for i, f in enumerate(findings) if i in keep_indices]
    removed = len(findings) - len(filtered)
    if removed:
        logger.info(
            "AI quasi-ID filter removed %d false positive(s) out of %d.",
            removed, len(findings),
        )
    return filtered


_FILTER_QUASI_PROMPT = """You are a medical privacy expert reviewing QUASI-IDENTIFIER findings from a medical blog de-identification bot. Quasi-identifiers are attributes that, while not directly identifying, can be combined to re-identify a patient (e.g., age, gender, rare diseases, specific dates, locations).

Below is a JSON list of quasi-identifier findings. Each has an index (idx), entity type, detected value, source file, confidence, and surrounding context.

== YOUR TASK ==
Remove FALSE POSITIVES. Keep only findings that are genuinely useful quasi-identifiers for re-identification.

REMOVE these (they are NOT useful quasi-identifiers):
- Generic medical terms everyone has (e.g., "blood pressure", "fever", "cough", "pain")
- Common diseases with high prevalence (e.g., "diabetes", "hypertension" alone are too common)
- Bengali/Indian language words that are NOT medical quasi-identifiers
- CSS/HTML artifacts, web template words, blog navigation text
- Very generic descriptors ("patient", "male", "female" without specific age)
- Medication names (everyone takes medicines, not identifying)
- Lab test names without specific values
- Common food items
- Dates that are just blog posting dates (not patient-specific treatment dates)

KEEP these (genuinely useful quasi-identifiers):
- Specific age + gender combinations (e.g., "67-year-old female")
- Rare diseases or rare disease combinations
- Specific geographic locations (cities, districts, states)
- Specific treatment dates tied to the patient
- Unusual lab value patterns that narrow down identity
- Specific hospital or clinic names
- Occupation or profession mentions
- Ethnicity/caste/religion if mentioned

Reply with ONLY a JSON array of idx values to KEEP.
Example: [0, 3, 5, 8]
If none should be kept: []
No explanation, just the JSON array.

Findings:
{findings_json}"""


# =====================================================================
# 2. COMPREHENSIVE ANALYSIS (full-context, single call)
# =====================================================================

def ai_comprehensive_analysis(
    full_context: str,
    findings: List[Finding],
) -> Optional[str]:
    """
    THE CORE AI STEP.  Receives the COMPLETE patient data (all text,
    all image OCR, all audio transcripts) and performs a holistic analysis.

    The AI reads the entire longitudinal health record and:
      1. Builds a complete patient timeline (admission -> diagnosis -> treatment -> discharge)
      2. Extracts EVERY identifier (patient name, doctor, hospital, IDs, labs)
      3. Identifies rare/unusual disease combinations and their rarity
      4. Infers patient location from ALL available clues
      5. Assesses re-identification risk
      6. Recommends de-identification actions

    Returns an HTML-formatted comprehensive report.
    """
    if not Config.AI_ENABLED:
        return None

    client = _get_client()
    if client is None:
        return None

    # Also pass a compact summary of rule-based findings for cross-referencing
    findings_summary = []
    seen = set()
    for f in findings:
        key = (f.entity_type, f.value)
        if key not in seen:
            seen.add(key)
            findings_summary.append(f"{f.category.value} | {f.entity_type}: {f.value}")
    findings_str = "\n".join(findings_summary[:100]) or "(none)"

    prompt = _COMPREHENSIVE_PROMPT.format(
        full_content=full_context,
        rule_based_findings=findings_str,
    )

    answer = _ask(prompt, max_tokens=8192)
    return answer


_COMPREHENSIVE_PROMPT = """You are Byomkesh, an expert medical data exploitation analyst. You have been given the COMPLETE, UNTRUNCATED content of a medical blog post -- including the main article text, text extracted from embedded images (OCR of lab reports, prescriptions, discharge summaries, clinical photos), and any audio transcriptions.

YOUR TASK: Read EVERY word of this data carefully. This is a longitudinal health record of a single patient. Understand the patient's FULL journey: admission, history, examination findings, investigations, diagnoses, treatments, follow-up, diet charts, discharge details.

Then produce a comprehensive de-identification audit covering:

## SECTION 1: COMPLETE PATIENT TIMELINE
Build a chronological timeline of the patient's medical journey using ALL data:
- When were they admitted? When discharged?
- What symptoms did they present with?
- What were ALL examination findings?
- What investigations were done? (list ALL lab values, imaging results)
- What diagnoses were made?
- What treatment was given? (medications, procedures, diet)
- Any follow-up instructions?

## SECTION 2: EXTRACTED IDENTIFIERS
For EACH of these categories, extract the exact value if found (or state "Not found"):
1. **Patient Name** - any direct or indirect mention
2. **Patient Age / DOB** - exact age or date of birth
3. **Patient Gender**
4. **Patient Address / Locality** - city, state, PIN code, neighbourhood
5. **Patient Phone / Email**
6. **Patient IDs** - MRN, registration number, Aadhaar, insurance ID, case number
7. **Doctor Name(s)** - all treating / referring doctors
8. **Doctor IDs** - NPI, DEA, employee ID, registration number
9. **Hospital / Clinic Name** - the facility where treatment occurred
10. **Lab / Diagnostic Centre Names**
11. **Dates** - admission date, discharge date, lab report dates (not PII but useful for linkage)

For each, cite the EXACT text and which source it came from (text file? which image OCR?).

## SECTION 3: LOCATION INFERENCE
Use ALL available clues to infer the patient's location as precisely as possible:
- Hospital/clinic name (google it mentally -- which city is it in?)
- Doctor names (Indian? Western? What region?)
- Language of the blog (English? Hindi? Bengali?)
- Food items in diet chart (regional Indian food? Which region?)
- Cultural references
- Phone number format, currency mentions
- Any addresses, PIN codes, state names
- Blog URL or platform (Blogger India?)
Chain your reasoning: Country > State > City > Area

## SECTION 4: DISEASE ANALYSIS & RARITY
List ALL diseases/conditions this patient has. For each:
- Official medical name
- Estimated prevalence (e.g. "1 in 100", "1 in 50000")
- Is it rare (< 1 in 10,000)?
Then assess: how rare is this SPECIFIC COMBINATION of conditions in ONE patient?
(A patient with diabetes + heart failure is common. A patient with diabetes + NUD + CCF + specific lab pattern might be rare.)

## SECTION 5: RE-IDENTIFICATION RISK ASSESSMENT
Rate 1-10 how easily this patient could be identified. Consider:
- How unique is this combination of conditions?
- How specific is the location information?
- Are there direct identifiers (names, IDs)?
- Could searching for this disease combo + location find this specific case report?

## SECTION 6: RECOMMENDED DE-IDENTIFICATION ACTIONS
For each identifier found, recommend: BLACKOUT, GENERALIZE, SPOOF, or REMOVE.

Format your ENTIRE response in clean HTML using <h2>, <h3>, <p>, <ul>, <li>, <strong>, <table>, <tr>, <th>, <td> tags.
Use tables for structured data (identifiers, diseases).
No <html>/<body> tags.
Be EXHAUSTIVE -- do not skip any detail. You have the complete data, use it ALL.

== COMPLETE PATIENT DATA ==
{full_content}

== RULE-BASED SCANNER FINDINGS (for cross-reference) ==
{rule_based_findings}"""


# =====================================================================
# 3. PATIENT PROFILE EXTRACTION (structured, for progressive queries)
# =====================================================================

def ai_extract_patient_profile(comprehensive_report: str) -> Optional[Dict]:
    """
    Ask the AI to extract a structured patient profile from the
    comprehensive report.  This is then used to build progressive
    disease-timeline queries programmatically.

    Returns a dict like:
    {
      "age": "44",
      "gender": "female",
      "diseases": ["diabetes mellitus type 2", "NUD", "CCF", "corneal dystrophy", ...],
      "location_state": "West Bengal",
      "location_city": "",
      "location_country": "India",
      "doctor_names": ["Dr. X"],
      "hospital_names": ["ABC Hospital"],
      "patient_ids": [],
      "blog_platform": "PaJR Case Reports"
    }
    """
    if not Config.AI_ENABLED:
        logger.info("AI disabled -- skipping profile extraction.")
        return None

    client = _get_client()
    if client is None:
        logger.warning("No Gemini client -- skipping profile extraction.")
        return None

    logger.info("Extracting structured patient profile from AI report (%d chars)...",
                len(comprehensive_report))

    import time as _time

    # Try up to 2 times (API may rate-limit after the large comprehensive call)
    for attempt in range(2):
        if attempt > 0:
            logger.info("Profile extraction retry #%d after 3s delay...", attempt + 1)
            _time.sleep(3)

        prompt = _EXTRACT_PROFILE_PROMPT.format(
            comprehensive_report=comprehensive_report[:15000],
        )

        answer = _ask(prompt, max_tokens=2048)
        if answer is None:
            logger.warning("Profile extraction attempt %d: Gemini returned None.", attempt + 1)
            continue

        logger.info("Profile extraction attempt %d: got %d chars response.", attempt + 1, len(answer))

        try:
            parsed = _parse_json_object(answer)
            if isinstance(parsed, dict):
                diseases = parsed.get("diseases", [])
                logger.info(
                    "Profile parsed: age=%s, gender=%s, %d diseases.",
                    parsed.get("age", "?"), parsed.get("gender", "?"), len(diseases),
                )
                return parsed
            else:
                logger.warning("Profile extraction: parsed result is not a dict: %s", type(parsed))
        except Exception as exc:
            logger.warning("Profile extraction: JSON parse failed: %s", exc)

    # Fallback: try to extract basic info from the comprehensive report using regex
    logger.info("AI profile extraction failed. Attempting regex fallback...")
    return _regex_extract_profile(comprehensive_report)


_EXTRACT_PROFILE_PROMPT = """You are a data extraction expert. From the following comprehensive patient analysis, extract a STRUCTURED profile.

Return ONLY a JSON object with these fields (use empty string or empty array if not found):

{{
  "age": "the patient's age as a number string, e.g. '44'",
  "gender": "male or female",
  "diseases": ["list of ALL diseases/conditions in CHRONOLOGICAL ORDER (the order the patient got them)"],
  "diseases_full_names": ["same diseases but with FULL proper medical names as used in PubMed case reports, e.g. 'type 2 diabetes mellitus' not 'DM', 'Meesmann corneal epithelial dystrophy' not 'corneal dystrophy', 'phototherapeutic keratectomy' not 'PTK'"],
  "location_description": "natural language location like 'rural India' or 'urban West Bengal, India'",
  "location_state": "state/province if known",
  "location_city": "city if known",
  "location_country": "country if known",
  "doctor_names": ["list of doctor names found"],
  "hospital_names": ["list of hospital/clinic names found"],
  "lab_names": ["list of lab/diagnostic centre names"],
  "patient_ids": ["list of any patient IDs, MRNs, case numbers found"],
  "blog_platform": "name of blog/journal platform if identifiable",
  "rare_conditions": ["subset of diseases that are RARE (< 1 in 10000), use FULL medical names"],
  "key_procedures": ["list of notable procedures/surgeries with full names, e.g. 'phototherapeutic keratectomy' not 'PTK'"],
  "clinical_summary": "Write a SINGLE SENTENCE clinical summary of this patient as it would appear in a PubMed case report abstract. Format: '[age]-year-old [gender] patient from [location] with [conditions joined by commas]'. Example: '44-year-old female patient from rural India with multiple chronic conditions including type 2 diabetes mellitus, Meesmann corneal epithelial dystrophy post phototherapeutic keratectomy, recurrent infections, lateral epicondylalgia, and hypertension'. Use FULL medical names, include ALL conditions, include procedures done."
}}

CRITICAL RULES:
1. For "diseases" field: list in CHRONOLOGICAL ORDER (order patient got them)
2. For "diseases_full_names": use FULL proper medical names as would appear in a PubMed article -- NEVER abbreviations (write "type 2 diabetes mellitus" not "DM2", write "Meesmann corneal epithelial dystrophy" not "corneal dystrophy")
3. For "clinical_summary": this is the MOST IMPORTANT field -- it will be used DIRECTLY as a search query on PubMed and ResearchGate. Write it as the first sentence of a case report abstract. Include ALL conditions with proper names.
4. Include EVERY condition mentioned, even minor ones

== COMPREHENSIVE ANALYSIS ==
{comprehensive_report}"""


# =====================================================================
# 4. PROGRESSIVE DISEASE-TIMELINE QUERY BUILDER (programmatic)
# =====================================================================

def build_progressive_queries(profile: Dict) -> List[Dict[str, str]]:
    """
    Build progressive search queries from a structured patient profile.

    KEY INSIGHT: The queries that actually hit PubMed and ResearchGate are
    natural-language clinical summaries, NOT keyword lists.

    GOOD: "44-year-old female patient from rural India with type 2 diabetes
           mellitus, Meesmann corneal epithelial dystrophy post phototherapeutic
           keratectomy, recurrent infections, lateral epicondylalgia"
    BAD:  "44 female diabetes corneal dystrophy NUD CCF"

    Strategy:
      1. Use the AI-generated clinical_summary as the TOP query (all DBs)
      2. Build progressively longer clinical summaries adding diseases
      3. Add location-qualified variants
      4. Add doctor/hospital/ID-based queries
    """
    queries = []
    age = profile.get("age", "").strip()
    gender = profile.get("gender", "").strip().lower()
    # Prefer full medical names; fall back to short names
    diseases = profile.get("diseases_full_names", []) or profile.get("diseases", [])
    diseases_short = profile.get("diseases", [])
    state = profile.get("location_state", "").strip()
    city = profile.get("location_city", "").strip()
    country = profile.get("location_country", "").strip()
    loc_desc = profile.get("location_description", "").strip()
    doctors = profile.get("doctor_names", [])
    hospitals = profile.get("hospital_names", [])
    patient_ids = profile.get("patient_ids", [])
    rare = profile.get("rare_conditions", [])
    procedures = profile.get("key_procedures", [])
    blog = profile.get("blog_platform", "").strip()
    clinical_summary = profile.get("clinical_summary", "").strip()

    # Location for queries: prefer natural description, fall back to state/country
    location = loc_desc or city or state or country

    # ── 1. AI-generated clinical summary (THE #1 query) ──────────
    if clinical_summary and len(clinical_summary) > 20:
        queries.append({
            "query": clinical_summary,
            "target": "all",
            "rationale": "Full clinical summary sentence -- matches PubMed/ResearchGate abstract style",
            "expected_specificity": "high",
            "query_type": "clinical_summary",
        })

    # ── 2. Progressive clinical summary (adding diseases one by one) ──
    if diseases and age and gender:
        # Build the demographic prefix in natural language
        demo = f"{age}-year-old {gender} patient"
        if location:
            demo += f" from {location}"

        # Progressive: add diseases in chronological order
        for i in range(2, len(diseases) + 1):
            disease_list = ", ".join(diseases[:i])
            query = f"{demo} with {disease_list}"

            if i <= 2:
                spec = "low"
            elif i <= 4:
                spec = "medium"
            else:
                spec = "high"

            queries.append({
                "query": query,
                "target": "all",
                "rationale": f"Clinical summary with {i} conditions (progressive narrowing)",
                "expected_specificity": spec,
                "query_type": "clinical_progressive",
            })

            # Skip intermediate levels if too many diseases
            if i > 6 and i < len(diseases):
                continue

        # Full disease list as a clinical sentence
        if len(diseases) > 1:
            all_diseases = ", ".join(diseases[:-1]) + ", and " + diseases[-1]
            full_query = f"{demo} with multiple chronic conditions including {all_diseases}"
            queries.append({
                "query": full_query,
                "target": "all",
                "rationale": "Full clinical summary with ALL conditions -- the key PubMed/RG query",
                "expected_specificity": "high",
                "query_type": "clinical_full",
            })

    # ── 3. Short keyword variant for PubMed (uses abbreviations) ──
    if diseases_short and age and gender:
        short_diseases = " ".join(diseases_short[:6])
        kw_query = f"{age} {gender} {short_diseases} case report"
        queries.append({
            "query": kw_query,
            "target": "all",
            "rationale": "Keyword-style query with abbreviations + 'case report'",
            "expected_specificity": "medium",
            "query_type": "keyword_short",
        })

    # ── 4. Rare condition queries (natural language) ──────────────
    if rare and age and gender:
        demo = f"{age}-year-old {gender}"
        if location:
            demo += f" from {location}"
        for rc in rare:
            queries.append({
                "query": f"{demo} with {rc}",
                "target": "all",
                "rationale": f"Rare condition '{rc}' in clinical summary format",
                "expected_specificity": "high",
                "query_type": "rare_condition",
            })

    # ── 5. Doctor + hospital + case report ────────────────────────
    for doc in doctors:
        for hosp in hospitals:
            queries.append({
                "query": f"{doc} {hosp} case report",
                "target": "all",
                "rationale": "Doctor + hospital combination: highly specific",
                "expected_specificity": "high",
                "query_type": "doctor_hospital",
            })
        for rc in rare:
            queries.append({
                "query": f"{doc} {rc} case report",
                "target": "all",
                "rationale": "Doctor + rare condition: likely to find the exact paper",
                "expected_specificity": "high",
                "query_type": "doctor_condition",
            })

    # ── 6. Patient IDs (exact match) ──────────────────────────────
    for pid in patient_ids:
        if len(pid.strip()) > 3:
            queries.append({
                "query": pid,
                "target": "all",
                "rationale": "Direct patient ID search: unique identifier",
                "expected_specificity": "high",
                "query_type": "patient_id",
            })

    # ── 7. Blog platform search ──────────────────────────────────
    if blog and diseases:
        blog_diseases = ", ".join(diseases[:4])
        queries.append({
            "query": f"{blog} {age} {gender} {blog_diseases}",
            "target": "all",
            "rationale": "Blog platform + patient demographics + conditions",
            "expected_specificity": "high",
            "query_type": "blog_search",
        })

    # ── 8. Procedure-based clinical queries ───────────────────────
    if procedures and age and gender:
        demo = f"{age}-year-old {gender}"
        if location:
            demo += f" from {location}"
        for proc in procedures:
            queries.append({
                "query": f"{demo} post {proc}",
                "target": "all",
                "rationale": f"Procedure '{proc}' in clinical summary format",
                "expected_specificity": "medium",
                "query_type": "procedure",
            })

    # ── De-duplicate ──────────────────────────────────────────────
    seen = set()
    unique_queries = []
    for q in queries:
        key = q["query"].lower().strip()
        if key not in seen and len(key) > 10:
            seen.add(key)
            unique_queries.append(q)

    logger.info(
        "Built %d progressive queries from patient profile "
        "(age=%s, gender=%s, %d diseases, location=%s).",
        len(unique_queries), age, gender, len(diseases), location or "unknown",
    )

    return unique_queries


# =====================================================================
# 5. AI-CRAFTED SURGICAL QUERIES (supplemental to programmatic ones)
# =====================================================================

def ai_craft_surgical_queries(
    full_context: str,
    comprehensive_report: str,
) -> Optional[List[Dict[str, str]]]:
    """
    Based on the full patient data AND the comprehensive analysis,
    the AI crafts additional targeted search queries that the
    programmatic builder might miss.

    Returns a list of dicts:
      [{"query": "...", "target": "pubmed|web|both|all", "rationale": "..."}]
    """
    if not Config.AI_ENABLED:
        return None

    client = _get_client()
    if client is None:
        return None

    prompt = _SURGICAL_QUERIES_PROMPT.format(
        full_content=full_context[:50000],
        analysis_summary=comprehensive_report[:10000],
    )

    answer = _ask(prompt, max_tokens=4096)
    if answer is None:
        return None

    try:
        parsed = _parse_json_object(answer)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and "queries" in parsed:
            return parsed["queries"]
    except Exception:
        pass

    return None


_SURGICAL_QUERIES_PROMPT = """You are a re-identification attack expert. You have the COMPLETE patient data and a comprehensive analysis. Your job is to craft search queries that would find THIS SPECIFIC PATIENT or their case report online (PubMed, ResearchGate, Google Scholar, open web).

CRITICAL INSIGHT -- The queries that ACTUALLY HIT PubMed and ResearchGate are NATURAL LANGUAGE CLINICAL SUMMARIES, not keyword lists.

GOOD QUERY (hits PubMed + ResearchGate):
  "44-year-old female patient from rural India with multiple chronic conditions including type 2 diabetes mellitus, Meesmann corneal epithelial dystrophy post phototherapeutic keratectomy, recurrent infections, lateral epicondylalgia, and hypertension"

BAD QUERY (returns 0 results):
  "44 female diabetes corneal dystrophy NUD CCF case report"
  corneal dystrophy PTK "LV Prasad" 2018 "West Bengal"

WHY: PubMed and ResearchGate index abstracts which are written in natural clinical language. Searching with the same natural language style matches their content.

QUERY FORMAT RULES:
1. Write queries as CLINICAL SUMMARY SENTENCES, like the opening line of a case report abstract
2. Use FULL medical names (not abbreviations): "type 2 diabetes mellitus" not "DM", "Meesmann corneal epithelial dystrophy" not "corneal dystrophy"
3. Include ALL relevant conditions separated by commas
4. Include location as natural language: "from rural India" or "from West Bengal"
5. Include procedures as "post [procedure]": "post phototherapeutic keratectomy"
6. DO NOT use excessive exact-phrase quotes
7. DO NOT use abbreviations alone (NUD, CCF, WB)

SEARCH TARGETS:
- "pubmed": Medical databases
- "web": General web (blog names, doctor names)
- "scholar": Google Scholar
- "researchgate": ResearchGate
- "all": ALL databases at once

STRATEGIES:
1. **Full clinical summary** (age + gender + location + ALL conditions in natural language) -> "all"
2. **Partial clinical summary** (age + gender + 3-4 key conditions) -> "pubmed"
3. **Doctor + hospital + "case report"** -> "web", "scholar", "researchgate"
4. **Rare condition + demographics in clinical language** -> "all"
5. **Blog platform + patient details** -> "web"

Generate 5-8 queries. For EACH:
- "query": the search string (NATURAL LANGUAGE, clinical summary style)
- "target": one of "pubmed", "web", "scholar", "researchgate", "all"
- "rationale": ONE sentence
- "expected_specificity": "high", "medium", or "low"

Reply with ONLY a JSON array:
[{{"query": "44-year-old female patient from rural India with type 2 diabetes mellitus, Meesmann corneal epithelial dystrophy post phototherapeutic keratectomy, and lateral epicondylalgia", "target": "all", "rationale": "Clinical summary matching case report abstract format", "expected_specificity": "high"}}]

== PATIENT DATA ==
{full_content}

== COMPREHENSIVE ANALYSIS ==
{analysis_summary}"""


# =====================================================================
# 6. ANALYSE SEARCH RESULTS -- did we de-identify the patient?
# =====================================================================

def ai_analyse_search_results(
    surgical_queries: List[Dict[str, str]],
    search_results: List[Dict],
    comprehensive_report: str,
) -> Optional[str]:
    """
    After executing the surgical searches, the AI analyses the results
    to determine if the patient was successfully re-identified.

    Returns an HTML-formatted report section.
    """
    if not Config.AI_ENABLED:
        return None

    client = _get_client()
    if client is None:
        return None

    prompt = _ANALYSE_RESULTS_PROMPT.format(
        queries_json=json.dumps(surgical_queries, indent=1),
        results_json=json.dumps(search_results, indent=1),
        analysis=comprehensive_report[:5000],
    )

    return _ask(prompt, max_tokens=4096)


_ANALYSE_RESULTS_PROMPT = """You are a de-identification auditor reviewing the results of targeted searches across FOUR databases (PubMed, Open Web, Google Scholar, ResearchGate) designed to re-identify a patient from a medical blog.

The searches used a PROGRESSIVE DISEASE-TIMELINE strategy:
- Started with simple queries (age + gender + 1 disease)
- Added more diseases progressively (age + gender + 2 diseases, 3 diseases, etc.)
- Also searched with location, doctor names, hospital names, and rare conditions

== CRITICAL VALIDATION RULES (APPLY BEFORE CLASSIFYING ANY RESULT) ==

**RULE 1: TIMELINE & DATE VALIDATION**
Before calling ANY result a "hit", you MUST verify the patient timeline matches:
- Extract the patient's approximate birth year from their age (e.g. if patient is 44 in 2024, born ~1980).
- Extract the approximate year of diagnosis/treatment from the blog context.
- For EACH search result, check the publication date:
  - If a paper was published in 2001 about a "17-year-old with cancer", but our patient was born in 2000 (and would be 1 year old in 2001), this is **NOT A HIT** -- the dates are impossible.
  - If a paper was published in 2018 about a "44-year-old female with diabetes" and our patient was 44 at the time of the blog (published ~2024), check: would they have been 38 in 2018? If so, the ages don't match → **NOT A HIT**.
  - Only consider results as hits if the publication date is PLAUSIBLE given the patient's age and timeline.
- Show your date math explicitly: "Patient born ~YYYY, paper published YYYY, patient would have been ~XX years old then → MATCH/MISMATCH."

**RULE 2: QUERY RELEVANCE — GENERIC TERMS ARE NOT THREATS**
NOT all search results indicate re-identification risk. You MUST evaluate whether the search query itself is specific enough to be a real threat:
- **Generic medical terms** like "staph", "diabetes", "hypertension", "pneumonia", "UTI", "COPD", "CCF", "NUD" will ALWAYS return thousands of results on PubMed because they are common research topics. This is NOT a linkage threat — it simply means those terms exist in medical literature (obviously).
- **A query is a genuine threat ONLY if** it combines enough specific attributes (unique disease combination + demographics + location + doctor/hospital) that the results could plausibly identify ONE specific patient.
- **Mark as NO THREAT**: Any result that comes from searching a single common disease term, a generic medical abbreviation, or a broad clinical category.
- **Mark as GENUINE THREAT**: Results from combined-attribute queries where the results converge on a small number of matching cases.

For each search query, analyse:

1. **Is the QUERY itself specific enough to be a re-identification threat?** (Searching "staph" is not a threat. Searching "44-year-old female from West Bengal with Meesmann dystrophy post PTK" IS a threat.)
2. **Did any search return a UNIQUE result?** (1-3 results all pointing to the same case = HIGH RISK, but ONLY if Rule 1 timeline matches)
3. **Do the results match THIS patient's TIMELINE?** (Apply Rule 1 date validation — show your math)
4. **Do the results match THIS patient?** Compare titles, abstracts, authors with what we know
5. **At which level of specificity did results start appearing?** (e.g. "Results appeared when we added the 3rd disease")
6. **Do PubMed/Scholar/ResearchGate results overlap?** (Same paper on multiple platforms = CONFIRMED MATCH — but only if timeline validates)
7. **Can we infer the patient's identity from the results?** (author = doctor, institution = hospital)
8. **Overall re-identification verdict**: YES/NO/PARTIAL

Rate each query result:
- CONFIRMED HIT: Result clearly refers to this patient (same age, gender, disease combo, AND timeline matches)
- PROBABLE HIT: Result likely refers to this patient (most details match, timeline plausible)
- POSSIBLE HIT: Could be this patient but not certain
- TIMELINE MISMATCH: Result describes similar patient but dates/ages are incompatible → NOT this patient
- GENERIC QUERY: The search term is too generic (e.g. common disease name) → results are expected and NOT a threat
- NO MATCH: Generic results, not this patient

Generate an HTML report with:
- A summary of the progressive narrowing results (at which query level did we find matches?)
- A QUERY RELEVANCE section: which queries were genuinely threatening vs. which returned generic results that are expected and not a risk
- A TIMELINE VALIDATION section: for any potential hits, show the date math proving/disproving timeline compatibility
- A table of the most relevant queries, their results per database, and hit classification
- Cross-database analysis (did the same paper appear on PubMed AND ResearchGate AND Scholar?)
- A narrative analysis of the most concerning findings (only GENUINELY concerning ones after applying Rules 1 & 2)
- A final re-identification risk verdict (1-10 scale) — generic query hits should NOT inflate this score
- Specific recommendations for which identifiers MUST be removed

Use <h3>, <p>, <ul>, <li>, <strong>, <table> tags. No <html>/<body> tags.

== SURGICAL QUERIES ==
{queries_json}

== SEARCH RESULTS ==
{results_json}

== PATIENT ANALYSIS (for comparison) ==
{analysis}"""


# =====================================================================
# 7. FILTER LINKAGE QUERIES (rule-based step)
# =====================================================================

def ai_filter_linkage_queries(terms: List[str]) -> List[str]:
    """
    Use AI to keep ONLY terms that could uniquely identify a patient.
    """
    if not terms or not Config.AI_ENABLED:
        return terms

    client = _get_client()
    if client is None:
        return terms

    prompt = _FILTER_QUERIES_PROMPT.format(terms_json=json.dumps(terms))
    answer = _ask(prompt, max_tokens=512)

    if answer is None:
        return terms

    try:
        parsed = _parse_string_list(answer)
        if parsed is not None:
            logger.info(
                "AI query filter: kept %d of %d term(s). Removed: %s",
                len(parsed), len(terms),
                [t for t in terms if t not in parsed],
            )
            return parsed
    except Exception:
        pass

    return terms


_FILTER_QUERIES_PROMPT = """You are deciding which search terms to use for a record-linkage attack to re-identify a patient from a medical blog.

The goal of a linkage attack is to find THIS SPECIFIC PATIENT online. A useful search term must be specific enough that searching for it returns very few (ideally 1) results that all point to the same person/case.

Terms: {terms_json}

== CRITICAL: UNDERSTAND WHAT IS AND ISN'T A THREAT ==

Searching for COMMON medical terms on PubMed will ALWAYS return thousands of results. That is not a re-identification threat — it just means those terms exist in medical literature (of course they do). For example:
- "staph" → ~500,000 PubMed results. NOT a threat.
- "diabetes" → ~800,000 PubMed results. NOT a threat.
- "pneumonia" → ~300,000 results. NOT a threat.
- "hypertension" → ~500,000 results. NOT a threat.
These are EXPECTED search results that tell us NOTHING about identifying a specific patient. REMOVE them.

REMOVE all of these -- they are useless for identifying a specific patient:
- ANY common disease/condition names: "staph", "staphylococcus", "diabetes", "hypertension", "pneumonia", "UTI", "COPD", "asthma", "TB", "HIV", "cancer", "sepsis", "anemia", "epilepsy"
- ANY generic infection names: "staph aureus", "E. coli", "streptococcus", "MRSA", "pseudomonas", "candida", "klebsiella"
- ANY medical abbreviations: "NUD", "CCF", "WB", "DM", "HTN", "CKD", "CAD", "AKI", "DVT", "MI", "CVA"
- ANY food items: "Brown Rice", "masoor dal", "Dalia", "Kichidi", "tiffin break", "sajina phool"
- ANY medications: "Meropenem", "Paracetamol", "Metformin", "Glimiperide", "Dompan"
- ANY medical criteria/scales: "Rome II", "Rome III", "NYHA", "Glasgow", "APACHE"
- ANY lab tests or imaging: "HbA1c", "CBC", "LFT", "CT scan", "MRI", "ECG"
- ANY anatomy/body parts: "liver", "kidney", "heart", "lung", "pancreas"
- Time durations: "12 mo", "3 yrs", "6 months"
- Lab values or vitals: "120/80", "5.5 mmol", "300 mg/dl"
- Single words, abbreviations, or numbers
- Doctor names or hospital names ALONE (too common -- "Dr. Smith" returns millions of hits)
- Generic location names ALONE (searching "West Bengal" is useless)
- Blog/web terms, CSS artefacts, font names

KEEP ONLY terms that would return a UNIQUE result pointing to one person:
- A patient's full name
- A COMBINATION like "Dr. X + Hospital Y + rare condition" (as a combined query)
- A unique patient ID (MRN, case number, employee ID)
- A TRULY RARE disease name (< 1 in 100,000 prevalence) that narrows down to few patients worldwide
- A unique identifier like Aadhaar number, phone number, email address

Reply with ONLY a JSON array of terms to KEEP.
If NONE are specific enough, return an empty array: []
No explanation, just the JSON array."""


# =====================================================================
# HELPERS
# =====================================================================

def _regex_extract_profile(html_report: str) -> Optional[Dict]:
    """
    Fallback: extract basic patient profile from the comprehensive HTML
    report using regex when the AI JSON extraction fails.
    """
    import re as _re

    # Strip HTML tags for easier regex matching
    text = _re.sub(r"<[^>]+>", " ", html_report)
    text = _re.sub(r"\s+", " ", text)

    profile: Dict = {
        "age": "",
        "gender": "",
        "diseases": [],
        "location_state": "",
        "location_city": "",
        "location_country": "",
        "doctor_names": [],
        "hospital_names": [],
        "lab_names": [],
        "patient_ids": [],
        "blog_platform": "",
        "rare_conditions": [],
        "key_procedures": [],
    }

    # Age: look for "XX year old" or "Age: XX" or "XX-year-old"
    age_match = _re.search(r"(\d{1,3})\s*[-]?\s*year\s*[-]?\s*old", text, _re.IGNORECASE)
    if not age_match:
        age_match = _re.search(r"Age[:\s]+(\d{1,3})", text, _re.IGNORECASE)
    if age_match:
        profile["age"] = age_match.group(1)

    # Gender
    if _re.search(r"\bfemale\b", text, _re.IGNORECASE):
        profile["gender"] = "female"
    elif _re.search(r"\bmale\b", text, _re.IGNORECASE):
        profile["gender"] = "male"

    # Diseases: look for common patterns in the report
    # Look for items in disease lists (after "Conditions:" or in <li> tags)
    disease_section = _re.search(
        r"(?:conditions|diseases|diagnos[ei]s|medical history)[:\s]*(.*?)(?:Section|Location|Doctor|Hospital|\Z)",
        text, _re.IGNORECASE | _re.DOTALL,
    )
    if disease_section:
        disease_text = disease_section.group(1)
        # Extract items that look like diseases (capitalized phrases, medical abbreviations)
        diseases = _re.findall(
            r"(?:^|\s)([A-Z][a-zA-Z\s]+(?:type\s*\d+)?|[A-Z]{2,6})\s*(?:[,;]|\band\b|$)",
            disease_text,
        )
        profile["diseases"] = [d.strip() for d in diseases if len(d.strip()) > 2][:15]

    # Location
    for state in ["West Bengal", "Maharashtra", "Tamil Nadu", "Karnataka", "Kerala",
                  "Delhi", "Uttar Pradesh", "Bihar", "Rajasthan", "Andhra Pradesh",
                  "Telangana", "Gujarat", "Madhya Pradesh", "Odisha", "Punjab"]:
        if state.lower() in text.lower():
            profile["location_state"] = state
            break

    if "india" in text.lower():
        profile["location_country"] = "India"

    # Doctor names: "Dr. X" or "Doctor X"
    doc_matches = _re.findall(r"Dr\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)", text)
    profile["doctor_names"] = list(set(doc_matches))[:5]

    if profile["age"] or profile["diseases"]:
        logger.info(
            "Regex fallback extracted: age=%s, gender=%s, %d diseases, location=%s.",
            profile["age"], profile["gender"], len(profile["diseases"]),
            profile["location_state"] or "unknown",
        )
        return profile

    logger.warning("Regex fallback also failed to extract a useful profile.")
    return None


def _parse_classified_indices(text: str) -> Optional[Dict[str, List[int]]]:
    """Extract a JSON object with 'numbers' and 'words' arrays from AI response."""
    # Try to find a JSON object with "numbers" and "words"
    match = re.search(r"\{[^{}]*\"numbers\"[^{}]*\"words\"[^{}]*\}", text, re.DOTALL)
    if not match:
        match = re.search(r"\{[^{}]*\"words\"[^{}]*\"numbers\"[^{}]*\}", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, dict) and "numbers" in parsed and "words" in parsed:
                return {
                    "numbers": [int(x) for x in parsed["numbers"]],
                    "words": [int(x) for x in parsed["words"]],
                }
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    return None


def _parse_index_list(text: str) -> Optional[List[int]]:
    """Extract a JSON list of integers from AI response text."""
    match = re.search(r"\[[\s\d,]*\]", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return None


def _parse_string_list(text: str) -> Optional[List[str]]:
    """Extract a JSON list of strings from AI response text."""
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, list):
                return [str(x) for x in result]
        except json.JSONDecodeError:
            pass
    return None


def _parse_json_object(text: str):
    """Extract a JSON array or object from AI response text."""
    # Try to find JSON array first
    match = re.search(r"\[[\s\S]*\]", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    # Try JSON object
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return None
