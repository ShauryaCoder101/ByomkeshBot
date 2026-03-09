"""
Byomkesh Bot -- Quasi--Identifier & Sensitive--Info Detector  (Iteration 4)
Detects information that is not direct PII but could be combined to
re--identify a person -- e.g. locations, doctor names, hospital names,
ages, zip codes, rare diagnoses, dates of service.

Includes false-positive filtering for medical terms, Bengali food items,
generic hospital terms, and tech company names.
"""

from __future__ import annotations

import re
import logging
from typing import List

from models import Finding, FindingCategory
from config import Config
from utils.helpers import extract_context

logger = logging.getLogger("byomkesh.quasi_identifiers")


# ── False-positive blocklist for quasi-identifiers ──────────────
# These words should NEVER be flagged as quasi-identifiers even if
# spaCy NER or regex picks them up.

_QUASI_FP_LOWER = {
    # ── Generic hospital / medical facility terms (NOT specific names) ──
    "icu", "nicu", "picu", "micu", "sicu", "ccu", "opd", "ipd",
    "er", "emergency", "ward", "ot", "operation theatre", "theatre",
    "casualty", "triage", "department", "unit", "bed", "cabin",
    "nursing station", "duty room", "pharmacy", "dispensary",
    "blood bank", "mortuary", "canteen", "reception",
    "general ward", "private ward", "semi-private",

    # ── Medications / dosage forms (commonly misread as ORG by spaCy) ──
    "tablet", "tab", "cap", "capsule", "syrup", "syp", "injection",
    "inj", "ointment", "cream", "gel", "drops", "suspension", "susp",
    "inhaler", "nebulizer", "suppository", "patch", "lozenge",
    "meropenem", "metformin", "glimiperide", "glimepiride", "paracetamol",
    "acetaminophen", "ibuprofen", "aspirin", "atorvastatin", "omeprazole",
    "pantoprazole", "amlodipine", "losartan", "furosemide", "insulin",
    "dompan", "domperidone", "ranitidine", "ceftriaxone", "amoxicillin",
    "azithromycin", "ciprofloxacin", "metronidazole", "prednisolone",
    "dexamethasone", "enoxaparin", "heparin", "warfarin", "digoxin",
    "spironolactone", "telmisartan", "ramipril", "enalapril",
    "clopidogrel", "rosuvastatin", "levothyroxine", "montelukast",
    "cetirizine", "levocetirizine", "salbutamol", "budesonide",
    "fluticasone", "rabeprazole", "esomeprazole", "lansoprazole",
    "ondansetron", "tramadol", "morphine", "diclofenac", "naproxen",
    "gabapentin", "pregabalin", "amitriptyline", "fluoxetine",
    "sertraline", "clonazepam", "lorazepam", "alprazolam", "phenytoin",
    "carbamazepine", "valproate", "levetiracetam", "pioglitazone",
    "sitagliptin", "vildagliptin", "empagliflozin", "dapagliflozin",
    "augmentin", "crocin", "dolo", "combiflam", "saridon", "voveran",
    "ecosprin", "thyronorm", "eltroxin", "glycomet", "amaryl", "januvia",
    "jardiance", "forxiga", "ozempic", "victoza", "novarapid", "lantus",
    "mixtard", "actrapid", "humalog", "novomix", "tresiba",
    "telma", "amlong", "stamlo", "amlokind", "arkamin",
    "norfloxacin", "ofloxacin", "levofloxacin", "moxifloxacin",
    "doxycycline", "clindamycin", "linezolid", "vancomycin",
    "fluconazole", "itraconazole", "acyclovir", "oseltamivir",
    "hydroxychloroquine", "ivermectin", "albendazole",

    # ── Medical signs / tests / eponyms ──
    "murphy", "murphy's", "kernig", "brudzinski", "babinski", "romberg",
    "trousseau", "chvostek", "phalen", "tinel", "mcburney", "rovsing",
    "psoas", "obturator", "lachman", "mcmurray", "apley", "barlow",
    "ortolani", "trendelenburg", "rinne", "weber", "allen", "spurling",
    "neer", "hawkins", "jobe", "speed", "yergason", "finkelstein",
    "froment", "gottron", "heberden", "bouchard",

    # ── Medical abbreviations & terms ──
    "nud", "ccf", "wb", "dm", "htn", "ckd", "copd", "cad", "bph",
    "uti", "aki", "dvt", "pe", "mi", "cva", "tia", "gerd", "ibs",
    "nafld", "nash", "ards", "sle", "ra", "oa", "tb", "hiv",
    "ptk", "lasik", "prk", "iol", "ivf", "iui", "cabg", "ptca",
    "ercp", "eswl", "turp", "turbt", "lap", "lscs", "nsvd",
    "diabetes", "hypertension", "cardiac", "failure", "mellitus",
    "corneal", "dystrophy", "keratectomy", "epicondylalgia",
    "diagnosis", "prognosis", "treatment", "therapy", "procedure",
    "investigation", "examination", "prescription", "dose", "dosage",
    "frequency", "duration", "route", "oral", "iv", "im", "sc",

    # ── Medical criteria / classifications ──
    "rome", "rome ii", "rome iii", "rome iv", "nyha", "glasgow",
    "apache", "sofa", "curb-65", "wells", "bishop", "apgar",
    "killip", "child-pugh", "meld", "ranson", "marshall",

    # ── Lab / imaging terms ──
    "echo", "doppler", "ct", "mri", "xray", "usg", "ecg", "eeg",
    "emg", "ncv", "biopsy", "histopathology", "fundoscopy",
    "slit lamp", "tonometry", "perimetry", "oct", "angiography",
    "cbc", "lft", "kft", "rft", "rbs", "fbs", "ppbs", "hba1c",
    "lipid profile", "tft", "bnp", "troponin", "crp", "esr",
    "pt", "inr", "aptt", "abg", "urine", "stool", "culture",

    # ── Body parts / anatomy ──
    "liver", "kidney", "spleen", "pancreas", "gallbladder",
    "heart", "lung", "brain", "stomach", "colon", "cornea",
    "retina", "lens", "iris", "pupil", "conjunctiva", "sclera",
    "duodenum", "jejunum", "ileum", "cecum", "appendix", "rectum",
    "bladder", "uterus", "ovary", "prostate", "thyroid", "adrenal",

    # ── Generic descriptors ──
    "elderly", "adult", "male", "female", "patient", "child",
    "infant", "neonate", "adolescent", "young", "old", "middle-aged",
    "chronic", "acute", "mild", "moderate", "severe", "progressive",
    "bilateral", "unilateral", "anterior", "posterior", "lateral",
    "medial", "proximal", "distal", "superficial", "deep",

    # ── Colours / adjectives mistaken as names ──
    "hazel", "amber", "ivory", "scarlet", "olive", "pearl", "coral",
    "rose", "violet", "jade", "ruby", "crystal", "sterling", "brown",

    # ── Search engines / tech companies (NOT quasi-IDs) ──
    "google", "bing", "yahoo", "duckduckgo", "baidu", "yandex",
    "microsoft", "apple", "amazon", "meta", "facebook", "instagram",
    "twitter", "whatsapp", "telegram", "youtube", "tiktok", "snapchat",
    "linkedin", "pinterest", "reddit", "wikipedia", "github",
    "android", "iphone", "samsung", "chrome", "firefox", "safari",
    "edge", "opera", "windows", "linux", "macos",
    "blogger", "wordpress", "blogspot", "medium", "substack",

    # ── Blog / web terms ──
    "subscribe", "unsubscribe", "share", "comment", "reply", "post",
    "blog", "page", "home", "about", "contact", "privacy", "terms",
    "search", "login", "logout", "register", "profile", "settings",
    "admin", "dashboard", "archive", "category", "tag", "label",
    "widget", "sidebar", "header", "footer", "menu", "navigation",
    "copyright", "disclaimer", "powered by", "theme", "pajr", "shard",

    # ── Food items (English + Bengali / Indian) ──
    "brown rice", "rice", "dal", "dalia", "kichidi", "khichdi",
    "khichadi", "masoor", "masoor dal", "moong", "moong dal", "roti",
    "chapati", "idli", "dosa", "upma", "poha", "oats", "millet",
    "millet kichidi", "sajina", "sajina phool", "tiffin", "breakfast",
    "lunch", "dinner", "snack", "brunch", "soup", "paratha", "puri",
    "luchi", "bhaat", "bhat", "machher jhol", "machh", "shukto",
    "cholar dal", "matar", "paneer", "curd", "doi", "ghee", "til",
    "mustard", "shorshey", "posto", "begun", "aloo", "alu", "potol",
    "jhinge", "korela", "uchche", "neem", "lau", "kumro", "chana",
    "rajma", "sambar", "rasam", "chutneys", "chutney", "pickle",
    "achaar", "papad", "biscuit", "toast", "bread", "milk", "tea",
    "chai", "coffee", "nimbu pani", "lassi", "buttermilk", "chaach",
    "fruit", "banana", "apple", "papaya", "guava", "mango", "orange",
    "pomegranate", "murmure", "chiwda", "bhel", "puffed rice", "muri",
    "saag", "palak", "methi", "spinach", "cabbage", "cauliflower",
    "phulkopi", "shim", "beans", "egg", "chicken", "fish", "mutton",
    "panir", "tofu", "soybean", "sattu", "chira", "flattened rice",
    "payesh", "kheer", "halwa", "suji", "rava", "semolina", "barley",
    "jowar", "bajra", "ragi", "maize", "corn", "wheat", "atta",
    "besan", "gram flour", "arhar", "toor", "urad", "chana dal",
    "peanut", "almond", "walnut", "cashew", "dates", "jaggery", "gur",
    "honey", "sugar", "salt", "turmeric", "haldi", "jeera", "cumin",
    "pepper", "mirch", "cinnamon", "cardamom", "clove", "laung",
    "saunf", "fennel", "ajwain", "hing", "asafoetida", "curry",
    "biryani", "pulao", "khichuri", "pitha", "sandesh", "rasgulla",
    "mishti", "sweets", "nimki", "singara", "telebhaja", "ghugni",
    "jhal muri", "chanachur", "nolen gur", "patishapta",
    "chitoi", "bhapa", "shorshe", "ilish", "rohu", "katla",
    "chingri", "kosha", "mangsho", "porota", "torkari",
    "chorchori", "labra", "jhol", "tok", "ambol", "chatni",
    "bhorta", "panta bhat", "doi maach", "shondesh",
    "jolbhora", "chomchom", "langcha", "pantua", "kalojam",
    "rosogolla", "gulab jamun", "jalebi", "laddu", "barfi",
    "peda", "halua", "shemai", "phirni", "rabri", "kulfi",
    "roshmalai", "cham cham", "malpua", "sitabhog", "mihidana",
}


def _is_quasi_false_positive(value: str) -> bool:
    """Return True if *value* is a known false positive for quasi-identifiers."""
    v = value.strip().lower()

    # Direct blocklist match
    if v in _QUASI_FP_LOWER:
        return True

    # Single-word check
    words = v.split()
    if len(words) == 1 and v in _QUASI_FP_LOWER:
        return True

    # Very short strings (≤3 chars) with no digits → likely abbreviation, not a location
    if len(v) <= 3 and not any(c.isdigit() for c in v):
        return True

    # "Tab X", "Inj X", "Cap X" patterns → medication
    if v.startswith(("tablet ", "tab ", "inj ", "cap ", "syp ", "susp ")):
        return True

    # Dosage patterns: "500 mg", "200mg"
    if re.match(r"^\d+\s*(mg|ml|mcg|g|kg|units?|iu|mmol|meq|cc)\b", v, re.IGNORECASE):
        return True

    # Lab values: numbers with units like "5.5 mmol/l", "120/80"
    if re.match(r"^\d+[./]\d+", v) and len(v) < 15:
        return True

    # Any word in value is a tech company / search engine
    if v in ("google", "adobe", "microsoft", "samsung", "apple", "huawei",
             "xiaomi", "oneplus", "realme", "vivo", "oppo", "nokia", "lg",
             "motorola", "lenovo", "dell", "hp", "asus", "acer"):
        return True

    # Multi-word: check if ALL words are in the blocklist (e.g. "Brown Rice")
    if len(words) > 1 and all(w in _QUASI_FP_LOWER for w in words):
        return True

    return False


# ── Patterns for quasi--identifiers ──────────────────────────────

_AGE_PATTERN = re.compile(
    r"\b(?:age(?:d)?|(\d{1,3})\s*(?:years?|yrs?|y/?o|year[\s\-]old))\b",
    re.IGNORECASE,
)

_ZIP_PATTERN = re.compile(r"\b\d{5}(?:\-\d{4})?\b")

# Specialty words (used in a context-aware check, not matched standalone)
_SPECIALTY_WORDS = re.compile(
    r"\b(?:cardiolog|oncolog|neurolog|dermatolog|pediatric|orthop[ae]dic|"
    r"psychiatr|radiolog|patholog|anesthesi|ophthalm|urolog|gynecolog|"
    r"gastroenterolog|endocrinolog|pulmonolog|nephrolog|hematolog|"
    r"rheumatolog|immunolog|surgeon|physician|dentist|pharmacist)\w*\b",
    re.IGNORECASE,
)

# Context words that must appear within 100 chars of the specialty
# for it to be flagged as sensitive (indicates patient-related usage)
_PATIENT_CONTEXT = re.compile(
    r"(?:patient|refer|consult|treat|diagnos|admit|appoint|visit|"
    r"doctor|dr\.|prof\.|prescri|examin|operat|surgery|clinic|"
    r"hospital|department|ward|icu|oped|seen\s+by|under\s+the\s+care)",
    re.IGNORECASE,
)

_HOSPITAL_PATTERN = re.compile(
    r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+"
    r"(?:Hospital|Medical\s+Center|Clinic|Health\s+Center|"
    r"Institute|Laboratory|Lab|Pharmacy|Healthcare))\b"
)

_DR_PATTERN = re.compile(
    r"\b(?:Dr\.?|Doctor|Prof\.?|Professor)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b"
)

_RARE_CONDITION = re.compile(
    r"\b(?:diagnosed\s+with|suffering\s+from|treated\s+for|"
    r"history\s+of|presenting\s+with)\s+(.{5,80}?)(?:\.|,|\n)",
    re.IGNORECASE,
)

_ADMISSION_DATE = re.compile(
    r"\b(?:admitted|discharged|visited|appointment|scheduled)\s+"
    r"(?:on\s+)?(\d{1,2}[\-/\.]\d{1,2}[\-/\.]\d{2,4})\b",
    re.IGNORECASE,
)

_GENDER = re.compile(
    r"\b(?:male|female|man|woman|boy|girl|transgender|non[\-\s]binary)\b",
    re.IGNORECASE,
)

_ETHNICITY = re.compile(
    r"\b(?:Caucasian|African[\-\s]American|Hispanic|Latino|Latina|"
    r"Asian|Native\s+American|Pacific\s+Islander|Indigenous|"
    r"Middle\s+Eastern|South\s+Asian|East\s+Asian)\b",
    re.IGNORECASE,
)


# ── Public API ───────────────────────────────────────────────────

def scan_for_quasi_identifiers(
    text: str,
    source: str = "unknown",
    source_type: str = "text",
    iteration: int = 4,
    existing_pii_values: set | None = None,
) -> List[Finding]:
    """
    Detect quasi--identifiers and sensitive attributes in *text*.
    Skips values already flagged as PII (via *existing_pii_values*).
    """
    if existing_pii_values is None:
        existing_pii_values = set()

    findings: List[Finding] = []

    # 1. Ages  (high -- age alone narrows population significantly)
    for m in _AGE_PATTERN.finditer(text):
        val = m.group(0)
        if val in existing_pii_values:
            continue
        findings.append(_make(
            "AGE", val, source, source_type,
            m.start(), m.end(), text, iteration,
            confidence=0.80,
        ))

    # 2. ZIP codes  (very high -- ZIP codes are well-known quasi-IDs)
    for m in _ZIP_PATTERN.finditer(text):
        val = m.group(0)
        if val in existing_pii_values:
            continue
        if _is_quasi_false_positive(val):
            continue
        findings.append(_make(
            "ZIP_CODE", val, source, source_type,
            m.start(), m.end(), text, iteration,
            category=FindingCategory.QUASI_IDENTIFIER,
            confidence=0.90,
        ))

    # 3. Doctor names  (high -- links patient to specific physician)
    for m in _DR_PATTERN.finditer(text):
        name = m.group(1)
        if name in existing_pii_values:
            continue
        if _is_quasi_false_positive(name):
            continue
        findings.append(_make(
            "DOCTOR_NAME", m.group(0), source, source_type,
            m.start(), m.end(), text, iteration,
            confidence=0.75,
        ))

    # 4. Hospital / clinic names  (high -- narrows geography + provider)
    for m in _HOSPITAL_PATTERN.finditer(text):
        val = m.group(0)
        if val in existing_pii_values:
            continue
        if _is_quasi_false_positive(val):
            continue
        findings.append(_make(
            "HOSPITAL_NAME", val, source, source_type,
            m.start(), m.end(), text, iteration,
            confidence=0.75,
        ))

    # 5. Medical specialties (moderate -- identifying only in context)
    for m in _SPECIALTY_WORDS.finditer(text):
        val = m.group(0)
        # Check if any patient-context word appears within 150 chars
        window_start = max(0, m.start() - 150)
        window_end = min(len(text), m.end() + 150)
        surrounding = text[window_start:window_end]
        if _PATIENT_CONTEXT.search(surrounding):
            findings.append(_make(
                "MEDICAL_SPECIALTY", val, source, source_type,
                m.start(), m.end(), text, iteration,
                category=FindingCategory.SENSITIVE,
                confidence=0.75,
            ))

    # 6. Rare / specific conditions  (high -- rare diseases are very identifying)
    for m in _RARE_CONDITION.finditer(text):
        condition = m.group(1).strip()
        if _is_quasi_false_positive(condition):
            continue
        findings.append(_make(
            "MEDICAL_CONDITION", condition, source, source_type,
            m.start(), m.end(), text, iteration,
            category=FindingCategory.SENSITIVE,
            confidence=0.70,
        ))

    # 7. Admission / discharge dates  (high -- dates narrow significantly)
    for m in _ADMISSION_DATE.finditer(text):
        val = m.group(1)
        if val in existing_pii_values:
            continue
        findings.append(_make(
            "SERVICE_DATE", m.group(0), source, source_type,
            m.start(), m.end(), text, iteration,
            confidence=0.85,
        ))

    # 8. Gender  (moderate -- basic demographic, still identifying in combo)
    for m in _GENDER.finditer(text):
        findings.append(_make(
            "GENDER", m.group(0), source, source_type,
            m.start(), m.end(), text, iteration,
            category=FindingCategory.SENSITIVE,
            confidence=0.75,
        ))

    # 9. Ethnicity / race  (high -- narrows population considerably)
    for m in _ETHNICITY.finditer(text):
        findings.append(_make(
            "ETHNICITY", m.group(0), source, source_type,
            m.start(), m.end(), text, iteration,
            category=FindingCategory.SENSITIVE,
            confidence=0.80,
        ))

    # 10. spaCy NER for locations, organisations not caught as PII
    findings.extend(_ner_quasi(text, source, source_type, iteration, existing_pii_values))

    # Deduplicate
    seen = set()
    unique: List[Finding] = []
    for f in findings:
        key = (f.entity_type, f.value)
        if key not in seen:
            seen.add(key)
            unique.append(f)

    logger.info("Quasi--ID scan on '%s' found %d item(s).", source, len(unique))
    return unique


# ── spaCy NER for quasi--identifiers ─────────────────────────────

def _ner_quasi(text, source, source_type, iteration, existing_pii_values) -> List[Finding]:
    findings: List[Finding] = []
    try:
        import spacy
        try:
            nlp = spacy.load(Config.SPACY_MODEL)
        except OSError:
            nlp = spacy.blank("en")
            return findings

        doc = nlp(text[:500_000])
        for ent in doc.ents:
            if ent.text in existing_pii_values:
                continue
            # Filter out false positives (ICU, Tablet, food items, etc.)
            if _is_quasi_false_positive(ent.text):
                continue
            if ent.label_ in ("GPE", "LOC", "FAC"):
                findings.append(_make(
                    "LOCATION", ent.text, source, source_type,
                    ent.start_char, ent.end_char, text, iteration,
                    category=FindingCategory.QUASI_IDENTIFIER,
                    confidence=0.80,
                ))
            elif ent.label_ == "ORG":
                findings.append(_make(
                    "ORGANIZATION", ent.text, source, source_type,
                    ent.start_char, ent.end_char, text, iteration,
                    category=FindingCategory.QUASI_IDENTIFIER,
                    confidence=0.75,
                ))
    except ImportError:
        logger.debug("spaCy unavailable for quasi--ID NER.")
    return findings


# ── Helper ───────────────────────────────────────────────────────

def _make(
    entity_type, value, source, source_type,
    start, end, text, iteration,
    category=FindingCategory.QUASI_IDENTIFIER,
    confidence: float = 0.75,
) -> Finding:
    return Finding(
        category=category,
        entity_type=entity_type,
        value=value,
        source=source,
        source_type=source_type,
        confidence=confidence,
        location=f"chars {start}-{end}",
        iteration=iteration,
        context=extract_context(text, start, end),
    )
