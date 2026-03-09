"""
Byomkesh Bot -- Text PII Detector  (Iteration 1)
Scans plain text for personally--identifiable information using:
  • Microsoft Presidio (spaCy NER + built--in recognizers)
  • Custom regex patterns for medical identifiers (MRN, NPI, DEA, ...)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from models import Finding, FindingCategory
from config import Config
from utils.helpers import regex_scan, extract_context

logger = logging.getLogger("byomkesh.text_pii")

# ── Lazy singletons ─────────────────────────────────────────────
_analyzer = None
_nlp = None


def _get_analyzer():
    """Return a Presidio AnalyzerEngine (created once)."""
    global _analyzer
    if _analyzer is not None:
        return _analyzer
    try:
        from presidio_analyzer import AnalyzerEngine
        _analyzer = AnalyzerEngine()
        logger.info("Presidio AnalyzerEngine initialised.")
        return _analyzer
    except Exception as exc:
        logger.warning("Presidio unavailable (%s) -- falling back to spaCy + regex.", exc)
        return None


def _get_nlp():
    """Return a spaCy Language model (created once)."""
    global _nlp
    if _nlp is not None:
        return _nlp
    try:
        import spacy
        _nlp = spacy.load(Config.SPACY_MODEL)
        logger.info("spaCy model '%s' loaded.", Config.SPACY_MODEL)
    except OSError:
        logger.warning(
            "spaCy model '%s' not found. Run: python -m spacy download %s",
            Config.SPACY_MODEL, Config.SPACY_MODEL,
        )
        import spacy
        _nlp = spacy.blank("en")
    return _nlp


# ── Public API ───────────────────────────────────────────────────

_MAX_CHUNK = 100_000  # process text in 100K-char chunks for safety


def scan_text(
    text: str,
    source: str = "unknown",
    source_type: str = "text",
    iteration: int = 1,
) -> List[Finding]:
    """
    Run PII detection on *text*.  Returns a list of ``Finding`` objects.
    Large texts are processed in chunks to avoid memory/time issues.
    """
    findings: List[Finding] = []
    if not text.strip():
        return findings

    # Split into manageable chunks if text is very large
    if len(text) > _MAX_CHUNK:
        logger.info("Text is %d chars, processing in %d-char chunks", len(text), _MAX_CHUNK)
        chunks = [text[i:i + _MAX_CHUNK] for i in range(0, len(text), _MAX_CHUNK)]
    else:
        chunks = [text]

    for idx, chunk in enumerate(chunks):
        chunk_source = f"{source}[chunk {idx+1}/{len(chunks)}]" if len(chunks) > 1 else source

        # 1. Presidio scan (if available)
        findings.extend(_presidio_scan(chunk, chunk_source, source_type, iteration))

        # 2. Custom regex scan (always runs -- catches medical IDs etc.)
        findings.extend(_regex_scan(chunk, chunk_source, source_type, iteration))

        # 3. spaCy NER fallback (adds PERSON / ORG / GPE not caught above)
        findings.extend(_spacy_scan(chunk, chunk_source, source_type, iteration))

    # Deduplicate by (entity_type, value)
    findings = _deduplicate(findings)

    logger.info("Text PII scan on '%s' found %d item(s).", source, len(findings))
    return findings


def scan_text_file(fpath: Path, iteration: int = 1) -> List[Finding]:
    """Convenience wrapper: read a file, then scan its text."""
    from utils.file_handler import read_text_file
    text = read_text_file(fpath)
    return scan_text(text, source=fpath.name, source_type="text", iteration=iteration)


# ── Private helpers ──────────────────────────────────────────────

    # Presidio entity types to SKIP (dates/times are NEVER PII)
_PRESIDIO_SKIP = {"DATE_TIME", "NRP", "DATE"}

# spaCy / generic entity types that are dates/times -- always skip
_DATE_ENTITY_TYPES = {
    "DATE_TIME", "DATE", "TIME", "DATE_OF_BIRTH", "ADMISSION_DATE",
    "SERVICE_DATE",
}


def _presidio_scan(text, source, source_type, iteration) -> List[Finding]:
    analyzer = _get_analyzer()
    if analyzer is None:
        return []

    findings: List[Finding] = []
    try:
        results = analyzer.analyze(
            text=text,
            language="en",
            score_threshold=Config.PII_CONFIDENCE_THRESHOLD,
        )
        for r in results:
            # Skip date/time entities -- they are not PII
            if r.entity_type in _PRESIDIO_SKIP:
                continue
            value = text[r.start: r.end]
            findings.append(Finding(
                category=FindingCategory.PII,
                entity_type=r.entity_type,
                value=value,
                source=source,
                source_type=source_type,
                confidence=r.score,
                location=f"chars {r.start}-{r.end}",
                iteration=iteration,
                context=extract_context(text, r.start, r.end),
            ))
    except Exception as exc:
        logger.error("Presidio scan failed: %s", exc)
    return findings


def _regex_scan(text, source, source_type, iteration) -> List[Finding]:
    findings: List[Finding] = []
    for entity_type, value, start, end in regex_scan(text):
        # Skip any date/time entities
        if entity_type in _DATE_ENTITY_TYPES:
            continue
        findings.append(Finding(
            category=FindingCategory.PII,
            entity_type=entity_type,
            value=value,
            source=source,
            source_type=source_type,
            confidence=0.85,
            location=f"chars {start}-{end}",
            iteration=iteration,
            context=extract_context(text, start, end),
        ))
    return findings


def _spacy_scan(text, source, source_type, iteration) -> List[Finding]:
    nlp = _get_nlp()
    findings: List[Finding] = []

    # spaCy entity labels that may indicate PII
    # NOTE: DATE/TIME always excluded -- they are never PII
    PII_LABELS = {"PERSON", "ORG", "GPE", "FAC", "LOC"}

    doc = nlp(text[:1_000_000])  # cap to avoid memory blowup
    for ent in doc.ents:
        if ent.label_ not in PII_LABELS:
            continue
        # ── Context-aware blocklist: skip medical false positives ──
        if _is_medical_false_positive(ent.text, ent.label_):
            continue
        findings.append(Finding(
            category=FindingCategory.PII,
            entity_type=ent.label_,
            value=ent.text,
            source=source,
            source_type=source_type,
            confidence=0.70,
            location=f"chars {ent.start_char}-{ent.end_char}",
            iteration=iteration,
            context=extract_context(text, ent.start_char, ent.end_char),
        ))
    return findings


# ── Medical-context false-positive blocklist ──────────────────

# These words frequently appear in medical blogs and are wrongly
# identified as PERSON / GPE / ORG by spaCy.  They are NOT PII.
_MEDICAL_FP_LOWER = {
    # ── Food / diet items (English + Bengali / Indian) ──
    "brown rice", "rice", "brown", "dal", "dalia", "kichidi", "khichdi",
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
    "jhal muri", "chanachur", "gur", "nolen gur", "patishapta",
    "chitoi", "bhapa", "shorshe", "ilish", "rohu", "katla",
    "chingri", "kosha", "mangsho", "luchi", "porota", "torkari",
    "chorchori", "labra", "jhol", "tok", "ambol", "chatni",
    "bhorta", "panta bhat", "doi maach", "shondesh",
    "jolbhora", "chomchom", "langcha", "pantua", "kalojam",
    "rosogolla", "gulab jamun", "jalebi", "laddu", "barfi",
    "peda", "halua", "shemai", "phirni", "rabri", "kulfi",
    "roshmalai", "cham cham", "malpua", "sitabhog", "mihidana",

    # ── Medications (generic + common Indian brands) ──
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
    "canagliflozin", "liraglutide", "semaglutide", "teneligliptin",
    "voglibose", "acarbose", "nitroglycerin", "isosorbide",
    "hydrochlorothiazide", "chlorthalidone", "indapamide", "prazosin",
    "tamsulosin", "silodosin", "finasteride", "dutasteride",
    "norfloxacin", "ofloxacin", "levofloxacin", "moxifloxacin",
    "doxycycline", "clindamycin", "linezolid", "vancomycin",
    "fluconazole", "itraconazole", "acyclovir", "oseltamivir",
    "hydroxychloroquine", "ivermectin", "albendazole",
    # Brand names that spaCy mistakes for person/org names
    "augmentin", "crocin", "dolo", "combiflam", "saridon", "voveran",
    "ecosprin", "thyronorm", "eltroxin", "glycomet", "amaryl", "januvia",
    "jardiance", "forxiga", "ozempic", "victoza", "novarapid", "lantus",
    "mixtard", "actrapid", "humalog", "novomix", "tresiba",
    "telma", "amlong", "stamlo", "amlokind", "arkamin",

    # ── Medical signs / tests / eponyms ──
    "murphy", "murphy's", "kernig", "brudzinski", "babinski", "romberg",
    "trousseau", "chvostek", "phalen", "tinel", "mcburney", "rovsing",
    "psoas", "obturator", "lachman", "mcmurray", "apley", "barlow",
    "ortolani", "trendelenburg", "rinne", "weber", "allen", "spurling",
    "neer", "hawkins", "jobe", "speed", "yergason", "finkelstein",
    "froment", "gottron", "heberden", "bouchard", "swan neck",
    "boutonniere", "mallet finger", "trigger finger",

    # ── Medical abbreviations & terms ──
    "nud", "ccf", "wb", "dm", "htn", "ckd", "copd", "cad", "bph",
    "uti", "aki", "dvt", "pe", "mi", "cva", "tia", "gerd", "ibs",
    "nafld", "nash", "ards", "sle", "ra", "oa", "tb", "hiv",
    "ptk", "lasik", "prk", "iol", "ivf", "iui", "cabg", "ptca",
    "ercp", "eswl", "turp", "turbt", "lap", "lscs", "nsvd",
    "diabetes", "hypertension", "cardiac", "failure", "mellitus",
    "corneal", "dystrophy", "keratectomy", "epicondylalgia",

    # ── Generic descriptors ──
    "elderly", "adult", "male", "female", "patient", "child",
    "infant", "neonate", "adolescent", "young", "old", "middle-aged",

    # ── Colours / adjectives mistaken as names ──
    "hazel", "amber", "ivory", "scarlet", "olive", "pearl", "coral",
    "rose", "violet", "jade", "ruby", "crystal", "sterling",

    # ── Medical criteria / classifications ──
    "rome", "rome ii", "rome iii", "rome iv", "nyha", "glasgow",
    "apache", "sofa", "curb-65", "wells", "bishop", "apgar",
    "killip", "child-pugh", "meld", "ranson", "marshall",

    # ── Lab / imaging terms ──
    "echo", "doppler", "ct", "mri", "xray", "usg", "ecg", "eeg",
    "emg", "ncv", "biopsy", "histopathology", "fundoscopy",
    "slit lamp", "tonometry", "perimetry", "oct", "angiography",

    # ── Body parts / anatomy ──
    "liver", "kidney", "spleen", "pancreas", "gallbladder",
    "heart", "lung", "brain", "stomach", "colon", "cornea",
    "retina", "lens", "iris", "pupil", "conjunctiva", "sclera",
    "duodenum", "jejunum", "ileum", "cecum", "appendix", "rectum",
    "bladder", "uterus", "ovary", "prostate", "thyroid", "adrenal",

    # ── Search engines / tech companies (NOT PIIs) ──
    "google", "bing", "yahoo", "duckduckgo", "baidu", "yandex",
    "microsoft", "apple", "amazon", "meta", "facebook", "instagram",
    "twitter", "whatsapp", "telegram", "youtube", "tiktok", "snapchat",
    "linkedin", "pinterest", "reddit", "wikipedia", "github",
    "android", "iphone", "samsung", "chrome", "firefox", "safari",
    "edge", "opera", "windows", "linux", "macos",
    "blogger", "wordpress", "blogspot", "medium", "substack",

    # ── Common software / web terms that appear in medical blogs ──
    "subscribe", "unsubscribe", "share", "comment", "reply", "post",
    "blog", "page", "home", "about", "contact", "privacy", "terms",
    "search", "login", "logout", "register", "profile", "settings",
    "admin", "dashboard", "archive", "category", "tag", "label",
    "widget", "sidebar", "header", "footer", "menu", "navigation",
    "copyright", "disclaimer", "powered by", "theme",

    # ── Medical symptoms / conditions / terms that spaCy misflags ──
    "dyspnea", "dyspnoea", "tachycardia", "bradycardia", "hypoxia",
    "cyanosis", "edema", "oedema", "ascites", "jaundice", "icterus",
    "anemia", "anaemia", "sepsis", "shock", "syncope", "vertigo",
    "nausea", "emesis", "pyrexia", "rigors", "malaise", "fatigue",
    "lethargy", "anorexia", "cachexia", "diplopia", "aphasia",
    "dysuria", "oliguria", "anuria", "polyuria", "hematuria",
    "hemoptysis", "hematemesis", "melena", "epistaxis", "petechiae",
    "ecchymosis", "purpura", "urticaria", "pruritus", "erythema",
    "spo2", "spo2 ta", "bp", "hr", "rr", "grbs", "fbs", "ppbs",
    "hba1c", "crp", "esr", "cbc", "lfts", "rfts", "abg", "rbs",
    "bmi", "bsa", "gcs", "nihss", "nyha", "lvef", "ef",
    "interstitial lung disease", "ild", "heart failure",
    "pulmonary", "pleural", "pericardial", "peritoneal",
    "echocardiography", "echocardiogram", "hrct", "ctpa",
    "bubble contrast",

    # ── Transliterated Bengali / Bangla common words ──
    # (frequently appear in PaJR blogs and are NOT PIIs)
    "hain", "tai", "tao", "aar", "aer", "ar", "ebong", "ba", "o",
    "kintu", "jodio", "jodi", "tahole", "nahole", "karon", "keno",
    "ki", "kii", "ke", "kake", "kothay", "kotha", "kobe", "kokhon",
    "kemne", "kemon", "emon", "onek", "beshi", "kom", "shob", "sob",
    "shobai", "sobai", "amra", "amader", "tumi", "tomra", "apni",
    "apnara", "tini", "uni", "ora", "tara", "ini", "eta", "ota",
    "sheta", "jeta", "konta", "ei", "oi", "shei", "je", "ja",
    "hoy", "hocche", "hoyeche", "hobe", "hoito", "hoyto", "hoye",
    "ache", "achhe", "chhilo", "chilo", "thake", "thakbe", "thakle",
    "kora", "kore", "korte", "korle", "korben", "korbo", "korchi",
    "bola", "bole", "bolte", "bolle", "boleche", "bolchi", "bolbo",
    "dekhte", "dekhe", "dekhen", "dekhben", "dekhchi", "dekha",
    "jete", "jacche", "jabe", "jawa", "jacchi", "jay", "gelo",
    "ashe", "ashche", "ashbe", "eshechhe", "ashen", "aay", "elo",
    "newa", "nicche", "nite", "neben", "nebo", "niye", "nao",
    "dewa", "dicche", "dite", "deben", "debo", "diye", "dao",
    "khawa", "khacche", "khete", "khaben", "khabo", "kheye",
    "mone", "moner", "bujhi", "bujhte", "bujhchi", "bujhben",
    "jani", "jante", "janben", "janchi", "jana",
    "pare", "paren", "parben", "pari", "parbo", "parle", "parchi",
    "uchit", "ucchit", "dorkar", "lagbe", "lagche", "lage",
    "otai", "etai", "sheta", "jeta", "konta", "shob", "shobkichu",
    "grohon", "grohon joggo", "joggo", "sombhoboto", "sombhob",
    "prodhan", "shothik", "bortoman", "ekhane", "okhane", "shekhane",
    "ekhon", "tokhon", "aajke", "kalke", "gotokal", "pore", "aage",
    "upore", "niche", "bhitore", "baire", "kachhe", "dure",
    "nischit", "nischoy", "hoye", "gechhe", "jemon", "temon",
    "obosshoi", "oboshyoi", "naki", "nah", "haan", "hmm",
    "kacha", "kachi", "kacha kachi", "kacha kachi ebong",
    "aro", "ebong aro", "shohit", "sohit",
    "beshi grohon", "mone hocche kintu", "ta dekhen ni",
    "jodio jeta", "sheta hoito kacha kachi ebong", "jodio",
    "ebong aro", "jini teleconsult",

    # ── Bengali script common words (NOT names) ──
    "নতুন", "ডাক্তারবাবু", "নতুন ডাক্তারবাবু", "ডাক্তার",
    "ওষুধ", "হার্ট", "ফুসফুস", "রোগী", "রোগ", "চিকিৎসা",
    "হাসপাতাল", "রিপোর্ট", "পরীক্ষা", "রক্ত", "প্রেসার",
    "সুগার", "ইনসুলিন", "ট্যাবলেট", "ক্যাপসুল", "সিরাপ",
    "ইকো", "কার্ডিওগ্রাফি", "ইকো কার্ডিওগ্রাফি",
    "এক্সরে", "সিটি", "এমআরআই", "আল্ট্রাসাউন্ড",
    "অক্সিজেন", "শ্বাসকষ্ট", "জ্বর", "ব্যথা", "মাথা",
    "পেট", "বুক", "পিঠ", "হাত", "পা", "চোখ", "কান", "নাক",
    "মুখ", "গলা", "দাঁত", "জিভ", "ত্বক", "হাড়", "মাংস",
    "কিডনি", "লিভার", "ফুসফুস", "পাকস্থলী", "অন্ত্র",
    "ঠিকই", "বলেছেন", "আলাদা", "কোন", "নেই", "তাই",
    "সম্ভবত", "লিখেছেন", "কিন্তু", "এখন", "আমার",
    "করা", "উচিত", "গুলো", "যদি", "খাওয়াই",
    "চালিয়ে", "যাওয়াই", "নাকি", "নিয়মিত", "ব্যবস্থা",
    "ক্ষেত্রে", "পরে", "রিপোর্টটা", "গ্রহণযোগ্য",
    "ধরাটা", "ঠিক", "হবে", "কারণ", "পরের",
    "ছিলেন", "অনেক", "বেশি", "অভিজ্ঞ", "তিনি", "আগের",
    "রিপোর্টটি", "বাতিল", "করার", "আগে", "বারবার",
    "নিশ্চিত", "হয়েই", "দিয়েছিলেন",
}

def _is_medical_false_positive(value: str, label: str) -> bool:
    """Return True if *value* is a known medical false positive."""
    v = value.strip().lower()

    # Direct blocklist match
    if v in _MEDICAL_FP_LOWER:
        return True

    # Check if any word in the value matches a blocklist entry
    words = v.split()
    if len(words) == 1 and v in _MEDICAL_FP_LOWER:
        return True

    # Single-word, all-caps or title-case, <= 3 chars -> likely abbreviation
    if len(v) <= 3 and not any(c.isdigit() for c in v):
        return True

    # Multi-word: if every word individually is in the blocklist, skip
    words = v.split()
    if len(words) >= 2 and all(w in _MEDICAL_FP_LOWER for w in words):
        return True

    # "Tablet X", "Tab X", "Inj X" patterns -> medication
    if v.startswith(("tablet ", "tab ", "inj ", "cap ", "syp ", "susp ",
                      "dr. ", "dr ")):
        # "Dr." is a prefix -- keep the name but skip if followed by a blocklist word
        if v.startswith(("dr. ", "dr ")):
            after_dr = v.split(maxsplit=1)[1] if len(v.split()) > 1 else ""
            if after_dr in _MEDICAL_FP_LOWER:
                return True
            return False  # actual doctor name -- keep
        return True

    # Dosage patterns: "500 mg", "200mg", "5 ml", "10 units"
    import re
    if re.match(r"^\d+\s*(mg|ml|mcg|g|kg|units?|iu|mmol|meq|cc)\b", v, re.IGNORECASE):
        return True

    # Lab values: numbers with units like "5.5 mmol/l", "120/80"
    if re.match(r"^\d+[./]\d+", v) and len(v) < 15:
        return True

    # "Google" as part of a value (e.g. "Google Search", "Google Inc")
    if "google" in v or "bing" in v or "yahoo" in v:
        return True

    # Software / EXIF metadata: "Google" in image EXIF
    if v in ("google", "adobe", "microsoft", "samsung", "apple", "huawei",
             "xiaomi", "oneplus", "realme", "vivo", "oppo", "nokia", "lg",
             "motorola", "lenovo", "dell", "hp", "asus", "acer"):
        return True

    return False


def _deduplicate(findings: List[Finding]) -> List[Finding]:
    """Remove duplicates keeping the highest--confidence instance."""
    seen: dict = {}
    for f in findings:
        key = (f.entity_type, f.value)
        if key not in seen or f.confidence > seen[key].confidence:
            seen[key] = f
    return list(seen.values())
