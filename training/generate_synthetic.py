"""
Byomkesh Bot -- Synthetic Training Data Generator
Generates realistic Indian medical clinical notes with known PHI embedded,
producing perfectly-labeled training data without any external dataset.

Strategy:
  1. Sample random PHI values (Indian names, hospitals, locations, phones, etc.)
  2. Ask Gemini to write a realistic clinical note using those exact values
  3. Locate each PHI value in the generated text → exact char offsets
  4. Save in the same JSON format as Byomkesh Bot's training data output

Usage
-----
    python -m training.generate_synthetic --count 100
    python -m training.generate_synthetic --count 50 --output training/synthetic_data/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("generate_synthetic")

# ── PHI value pools (Indian context) ────────────────────────────

PATIENT_NAMES = [
    "Rajesh Kumar", "Anita Devi", "Suresh Mondal", "Priya Ghosh",
    "Arun Sharma", "Meena Patel", "Sanjay Mukherjee", "Lakshmi Das",
    "Bikash Roy", "Rekha Banerjee", "Dilip Saha", "Sunita Chakraborty",
    "Manoj Yadav", "Kavita Singh", "Ramesh Prasad", "Geeta Kumari",
    "Ashok Nath", "Purnima Bose", "Tapan Dutta", "Sharmila Sen",
    "Debashis Kar", "Mamata Halder", "Kamal Jha", "Rina Debnath",
    "Subrata Mitra", "Anjali Biswas", "Partha Sarkar", "Dipika Rani",
    "Nirmal Adhikari", "Babita Thakur", "Gopal Mandal", "Ruma Khatun",
    "Pranab Banik", "Jharna Paul", "Utpal Barman", "Suchitra Majumdar",
    "Amit Hazra", "Poulami Bhattacharya", "Soumya Chatterjee", "Tanushree Dey",
    "Ravi Verma", "Pooja Mishra", "Vikram Tiwari", "Nandini Basu",
    "Sandeep Gupta", "Monika Agarwal", "Rohit Srivastava", "Deepa Nair",
]

DOCTOR_NAMES = [
    "Dr. Monjit Mukherjee", "Dr. Anil Kumar Sharma", "Dr. Satabdi Ghosh",
    "Dr. Rajiv Kapoor", "Dr. Priyanka Das", "Dr. Suman Banerjee",
    "Dr. Arvind Joshi", "Dr. Nandita Roy", "Dr. Debasis Mitra",
    "Dr. Swati Chakraborty", "Dr. Ramesh Iyer", "Dr. Anjali Mehta",
    "Dr. Subhash Bose", "Dr. Kavitha Nair", "Dr. Prasenjit Sen",
    "Dr. Rina Bhattacharya", "Dr. Manoj Pandey", "Dr. Shilpa Reddy",
    "Dr. Tapas Dutta", "Dr. Meera Krishnan", "Dr. Amitava Sarkar",
    "Dr. Pallavi Sinha", "Dr. Somnath Halder", "Dr. Ritu Agarwal",
]

HOSPITAL_NAMES = [
    "SSKM Hospital", "Apollo Multispeciality Hospital", "AIIMS Delhi",
    "Calcutta Medical College", "NRS Medical College", "RG Kar Medical College",
    "Bangur Institute of Neurosciences", "Institute of Neurosciences Kolkata",
    "Medica Superspeciality Hospital", "Fortis Hospital Kolkata",
    "AMRI Hospital Salt Lake", "Woodlands Multispeciality Hospital",
    "Desun Hospital", "Belle Vue Clinic", "Ruby General Hospital",
    "Command Hospital Kolkata", "Peerless Hospital", "Chittaranjan Cancer Hospital",
    "Tata Medical Center", "Narayana Multispeciality Hospital",
    "Max Super Speciality Hospital", "Manipal Hospital", "CMC Vellore",
    "JIPMER Puducherry", "PGIMER Chandigarh", "Safdarjung Hospital",
    "Sir Ganga Ram Hospital", "Hinduja Hospital Mumbai",
]

LAB_NAMES = [
    "SRL Diagnostics", "Thyrocare Technologies", "Dr. Lal PathLabs",
    "Metropolis Healthcare", "Quest Diagnostics", "Suburban Diagnostics",
    "Pathcare Labs", "Suraksha Diagnostics", "Medall Healthcare",
    "Niramaya Pathology", "Apollo Diagnostics", "Tata 1mg Labs",
    "Agilus Diagnostics", "Vijaya Diagnostic Centre",
]

LOCATIONS = [
    ("Kolkata", "West Bengal", "700001"), ("Howrah", "West Bengal", "711101"),
    ("Siliguri", "West Bengal", "734001"), ("Durgapur", "West Bengal", "713201"),
    ("Asansol", "West Bengal", "713301"), ("Burdwan", "West Bengal", "713101"),
    ("Kharagpur", "West Bengal", "721301"), ("Malda", "West Bengal", "732101"),
    ("Barasat", "West Bengal", "700124"), ("Kalyani", "West Bengal", "741235"),
    ("Delhi", "Delhi", "110001"), ("Mumbai", "Maharashtra", "400001"),
    ("Chennai", "Tamil Nadu", "600001"), ("Bangalore", "Karnataka", "560001"),
    ("Hyderabad", "Telangana", "500001"), ("Pune", "Maharashtra", "411001"),
    ("Patna", "Bihar", "800001"), ("Lucknow", "Uttar Pradesh", "226001"),
    ("Jaipur", "Rajasthan", "302001"), ("Bhubaneswar", "Odisha", "751001"),
    ("Ranchi", "Jharkhand", "834001"), ("Guwahati", "Assam", "781001"),
]

DISEASES_RARE = [
    "Meesmann corneal epithelial dystrophy",
    "Sphincter of Oddi dysfunction Type 2",
    "Pompe disease",
    "Fabry disease",
    "Wilson's disease",
    "Addison's disease",
    "Behçet's disease",
    "Takayasu arteritis",
    "Granulomatosis with polyangiitis",
    "Systemic mastocytosis",
    "Hereditary angioedema",
    "Familial Mediterranean fever",
    "McCune-Albright syndrome",
    "Maple syrup urine disease",
    "Gaucher disease Type 1",
    "Erdheim-Chester disease",
    "Langerhans cell histiocytosis",
    "Primary hyperaldosteronism",
    "Autoimmune hepatitis",
    "Primary biliary cholangitis",
]

DISEASES_COMMON = [
    "type 2 diabetes mellitus", "hypertension", "hypothyroidism",
    "chronic kidney disease", "coronary artery disease", "COPD",
    "asthma", "osteoarthritis", "rheumatoid arthritis",
    "urinary tract infection", "pneumonia", "dengue fever",
    "tuberculosis", "hepatitis B", "peptic ulcer disease",
    "gastroesophageal reflux disease", "iron deficiency anemia",
    "chronic liver disease", "congestive heart failure",
    "deep vein thrombosis", "stroke", "epilepsy",
    "migraine", "depression", "anxiety disorder",
    "benign prostatic hyperplasia", "cholelithiasis",
    "acute pancreatitis", "cellulitis", "diabetic ketoacidosis",
]

SPECIALTIES = [
    "Internal Medicine", "General Surgery", "Orthopedics",
    "Ophthalmology", "Cardiology", "Neurology", "Nephrology",
    "Gastroenterology", "Pulmonology", "Endocrinology",
    "Dermatology", "Psychiatry", "Pediatrics", "Gynecology",
    "Oncology", "Urology", "ENT", "Rheumatology",
]


def _random_phone() -> str:
    return f"+91 {random.randint(70000,99999)}{random.randint(10000,99999)}"


def _random_aadhaar() -> str:
    return f"{random.randint(2000,9999)} {random.randint(1000,9999)} {random.randint(1000,9999)}"


def _random_mrn() -> str:
    return f"MRN-{random.randint(100000, 999999)}"


def _random_emp_id() -> str:
    return f"EMP{random.randint(10000, 99999)}"


def _random_age() -> Tuple[int, str]:
    age = random.choice(list(range(18, 85)))
    gender = random.choice(["male", "female"])
    return age, gender


def _random_email(name: str) -> str:
    first = name.split()[0].lower()
    domains = ["gmail.com", "yahoo.co.in", "rediffmail.com", "hotmail.com"]
    return f"{first}{random.randint(10,99)}@{random.choice(domains)}"


# ── Note generation via Gemini ──────────────────────────────────

_GENERATION_PROMPT = """\
You are a medical records generator for training an AI de-identification system.

Write a REALISTIC Indian medical blog post / clinical case note using ALL of the
following PHI values EXACTLY as provided (do not alter spelling or formatting).
The note should read like an actual medical blog or case report -- include
clinical history, examination findings, investigations, diagnosis, and management.

## PHI VALUES TO EMBED (use these EXACTLY):
- Patient name: {patient_name}
- Age: {age} years
- Gender: {gender}
- Doctor name: {doctor_name}
- Doctor Employee ID: {emp_id}
- Hospital: {hospital}
- Lab: {lab}
- City: {city}, {state} (PIN: {pin})
- Phone: {phone}
- MRN: {mrn}
- Diseases: {diseases}
- Specialty: {specialty}

## RULES:
1. Use EVERY PHI value at least once in natural context
2. Write 300-600 words, in English with occasional Bengali/Hindi terms for food/greetings
3. Include realistic lab values, medications, dosages
4. Make it read like a genuine Indian medical blog post
5. Do NOT add disclaimers, do NOT explain what you're doing
6. Output ONLY the clinical note text, nothing else
"""


def _generate_note_gemini(phi: Dict[str, str]) -> str:
    """Use Gemini to generate a realistic clinical note."""
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set. Add it to .env")

    client = genai.Client(api_key=api_key)
    prompt = _GENERATION_PROMPT.format(**phi)

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=prompt,
    )
    return response.text.strip()


def _generate_note_template(phi: Dict[str, str]) -> str:
    """Fallback: generate a note from templates when Gemini is unavailable."""
    templates = [
        # Template 1: Blog-style case report
        """{patient_name}, a {age}-year-old {gender} from {city}, {state} (PIN: {pin}), \
presented to the outpatient department of {hospital} with complaints of progressive \
weakness and fatigue for the past 3 months.

The patient was seen by {doctor_name} (Employee ID: {emp_id}), Department of {specialty}. \
On detailed history taking, the patient revealed a history of {diseases}. \
The patient's contact number on file is {phone}, and the medical record number \
assigned was {mrn}.

On examination, the patient was conscious, oriented, and cooperative. \
Vital signs showed BP 140/90 mmHg, pulse 88/min regular, temperature 98.6°F. \
Systemic examination revealed no significant abnormality.

Investigations were sent to {lab}:
- Complete blood count: Hb 10.2 g/dL, TLC 8,400/cu.mm, Platelet 2.1 lakh
- Fasting blood sugar: 186 mg/dL
- HbA1c: 8.4%
- Serum creatinine: 1.4 mg/dL
- Liver function test: Within normal limits

Diagnosis: {diseases}

Management:
- Tab. Metformin 500mg BD
- Tab. Amlodipine 5mg OD
- Advised diet modification (bhaat-dal-sabji, avoid mishti and fried food)
- Follow-up after 2 weeks at {hospital}, {city}

The patient was counselled by {doctor_name} regarding lifestyle modifications \
and medication compliance. Contact {hospital} at {phone} for follow-up appointments.
""",
        # Template 2: Discharge summary style
        """DISCHARGE SUMMARY
{hospital}, {city}, {state} - {pin}
Department of {specialty}

Patient Name: {patient_name}
Age/Gender: {age} years / {gender}
MRN: {mrn}
Attending Physician: {doctor_name} (ID: {emp_id})
Contact: {phone}

ADMISSION DIAGNOSIS: {diseases}

HISTORY OF PRESENT ILLNESS:
{patient_name}, a {age}-year-old {gender} resident of {city}, {state}, was admitted \
via the emergency department with acute exacerbation of {diseases}. The patient \
had been under the care of {doctor_name} for the past 2 years.

INVESTIGATIONS:
All laboratory investigations were processed at {lab}, {city}.
- CBC: Hb 9.8 g/dL, WBC 12,000/cu.mm
- RBS: 234 mg/dL
- Serum electrolytes: Na+ 138, K+ 4.2 mEq/L
- ECG: Normal sinus rhythm
- Chest X-ray: Bilateral infiltrates

HOSPITAL COURSE:
The patient was started on IV antibiotics (Inj. Meropenem 1g TDS) and \
supportive care. {doctor_name} reviewed daily. Gradual improvement noted \
over 5 days. Shifted to oral medications on Day 4.

DISCHARGE MEDICATIONS:
1. Tab. Augmentin 625mg TDS x 7 days
2. Tab. Pantoprazole 40mg OD
3. Tab. Paracetamol 500mg SOS
4. Continue previous medications for {diseases}

FOLLOW-UP:
Review in OPD of {hospital} after 1 week. Bring all reports from {lab}. \
For emergencies, contact {phone}.

{doctor_name}
{emp_id}
{hospital}
""",
        # Template 3: Referral letter (patient name in many positions)
        """REFERRAL LETTER

From: {doctor_name} ({emp_id})
      Department of {specialty}, {hospital}
      {city}, {state} - {pin}
      Phone: {phone}

To: The Head of Department, {specialty}

Dear Sir/Madam,

I am referring my patient {patient_name} ({age}/{gender}) for further evaluation \
and management of {diseases}.

{patient_name} first presented to my clinic on 15/03/2024 with complaints related \
to {diseases}. After initial workup at {lab}, I have been managing the patient \
conservatively. However, {patient_name} is not responding adequately to current \
treatment and requires specialist opinion.

Enclosed: Investigation reports of {patient_name} from {lab}. \
Patient MRN at our facility: {mrn}.

Kindly evaluate and advise.

Regards,
{doctor_name}
{hospital}, {city}
""",
        # Template 4: Medical blog / case discussion
        """Case Discussion: A Challenging Presentation

Posted by {doctor_name}, {specialty}, {hospital}

Today I want to discuss the case of {patient_name}, a {age}-year-old {gender} \
who walked into our OPD at {hospital}, {city} with an unusual combination of \
symptoms that initially had us puzzled.

{patient_name} is a resident of {city}, {state} ({pin}) and had been suffering \
from {diseases} for several years. What made this case interesting was the \
atypical presentation -- {patient_name} did not show the classic signs we would \
expect.

We ordered a comprehensive workup through {lab}:
- CBC, LFT, KFT, Lipid profile: All within normal limits
- HbA1c: 7.8%
- Special investigations for {diseases}

The patient's Aadhaar on file is {aadhaar} and can be reached at {phone}. \
Medical Record: {mrn}.

After discussing with the patient and family, we decided on a conservative \
approach. {patient_name} was counselled about diet (suggested roti-sabji, \
avoid heavy meals), exercise, and medication compliance.

Follow-up was scheduled at {hospital}. I will update this blog with the \
outcome.

-- {doctor_name} (Employee ID: {emp_id})
""",
        # Template 5: OPD encounter note (brief)
        """OPD ENCOUNTER NOTE
Date: 22/11/2024
Facility: {hospital}, {city}, {state} ({pin})

Patient: {patient_name}
Age/Sex: {age} yrs / {gender}
MRN: {mrn}
Phone: {phone}
Aadhaar: {aadhaar}
Consulting Doctor: {doctor_name} (ID: {emp_id})

Chief Complaint: {patient_name} complains of worsening symptoms related to \
{diseases} over the past 4 weeks.

History: Known case of {diseases}. {patient_name} reports poor compliance \
with medications. No new allergies. Family history unremarkable.

Examination: Vitals stable. BMI 28.3. Rest of examination -- NAD.

Assessment: Uncontrolled {diseases}.

Plan:
1. Investigations at {lab}
2. Medication adjustment
3. Dietary counselling -- {patient_name} was advised to eat more sabji, \
dal, and reduce rice intake
4. Review after 2 weeks
5. If no improvement, refer to higher centre

Seen by {doctor_name}, {specialty}
{hospital}
""",
        # Template 6: Emergency room note
        """EMERGENCY DEPARTMENT NOTE
{hospital} -- {city}, {state}

Triage Time: 03:45 AM
Patient: {patient_name} ({gender}, {age} years)
MRN: {mrn} | Phone: {phone}

Brought by family members. {patient_name} was found unresponsive at home.

On Arrival: GCS 12/15. BP 90/60 mmHg. Pulse 110/min thready. SpO2 88% on RA.

{doctor_name} (Emergency Medicine, ID: {emp_id}) attended immediately.

History (from attendants): {patient_name} has {diseases}. Has been under \
treatment at {hospital}. Reports from {lab} showed deteriorating parameters.

Management:
- IV access secured, NS bolus started
- O2 via face mask 6L/min
- Urgent labs sent to {lab}
- Catheterised, urine output monitoring started
- {doctor_name} called {specialty} team for co-management

Disposition: {patient_name} admitted to ICU under {doctor_name}'s care. \
Family updated. Next of kin contact: {phone}.

Address on file: {city}, {state} - {pin}
Aadhaar: {aadhaar}
""",
        # Template 7: Telemedicine consultation
        """TELEMEDICINE CONSULTATION RECORD

Platform: Hospital Teleconsultation Portal
Doctor: {doctor_name} | EMP ID: {emp_id}
Department: {specialty}, {hospital}

Patient Details:
  Name: {patient_name}
  Age: {age} years | Gender: {gender}
  Location: {city}, {state} - {pin}
  Contact: {phone}
  MRN: {mrn}

Consultation Summary:
{patient_name} connected via video call from {city}. The patient reports \
ongoing issues with {diseases}. {patient_name} mentioned difficulty in \
travelling to {hospital} for regular follow-ups.

{doctor_name} reviewed the recent lab reports uploaded by {patient_name} \
from {lab}. All parameters show gradual improvement.

Advice given to {patient_name}:
1. Continue current medications
2. Repeat investigations at {lab} after 4 weeks
3. Upload reports on portal for review
4. Next teleconsultation in 6 weeks
5. Visit {hospital} ER if emergency arises -- call {phone}

E-prescription sent to {patient_name}'s registered email.

Consultation completed by {doctor_name}
{hospital}, {city}
""",
    ]
    return random.choice(templates).format(**phi)


# ── Annotation extraction ───────────────────────────────────────

def _find_all_occurrences(text: str, value: str) -> List[Tuple[int, int]]:
    """Find all exact occurrences of value in text."""
    hits = []
    start = 0
    while True:
        idx = text.find(value, start)
        if idx == -1:
            break
        hits.append((idx, idx + len(value)))
        start = idx + 1
    return hits


def _extract_annotations(
    text: str,
    phi: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Locate all PHI values in the generated text and return annotations."""
    annotations: List[Dict[str, Any]] = []

    phi_searches = [
        (phi["patient_name"], "PERSON"),
        (phi["doctor_name"], "DOCTOR_NAME"),
        (phi["hospital"], "HOSPITAL_NAME"),
        (phi["lab"], "HOSPITAL_NAME"),
        (phi["city"], "GPE"),
        (phi["state"], "GPE"),
        (phi["pin"], "ZIP_CODE"),
        (phi["phone"], "PHONE"),
        (phi["mrn"], "MRN"),
        (phi["emp_id"], "ID"),
        (phi["email"], "EMAIL"),
        (phi["aadhaar"], "AADHAAR"),
    ]

    seen_spans = set()
    for value, entity_type in phi_searches:
        if not value:
            continue
        for start, end in _find_all_occurrences(text, value):
            span_key = (start, end)
            if span_key in seen_spans:
                continue
            seen_spans.add(span_key)
            annotations.append({
                "category": "PII",
                "entity_type": entity_type,
                "value": text[start:end],
                "start": start,
                "end": end,
                "confidence": 1.0,
            })

    annotations.sort(key=lambda a: a["start"])
    return annotations


# ── Main generation loop ────────────────────────────────────────

def generate_dataset(
    count: int = 100,
    output_dir: str = "output/training_data",
    use_gemini: bool = True,
    delay: float = 1.0,
) -> Path:
    """Generate *count* synthetic clinical notes with annotations."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_sources: Dict[str, Dict] = {}
    success = 0
    errors = 0

    for i in range(count):
        age, gender = _random_age()
        city, state, pin = random.choice(LOCATIONS)
        patient_name = random.choice(PATIENT_NAMES)
        doctor_name = random.choice(DOCTOR_NAMES)

        num_diseases = random.randint(1, 4)
        diseases = random.sample(DISEASES_COMMON, min(num_diseases - 1, len(DISEASES_COMMON)))
        if random.random() < 0.3:
            diseases.append(random.choice(DISEASES_RARE))
        random.shuffle(diseases)

        phi = {
            "patient_name": patient_name,
            "age": str(age),
            "gender": gender,
            "doctor_name": doctor_name,
            "emp_id": _random_emp_id(),
            "hospital": random.choice(HOSPITAL_NAMES),
            "lab": random.choice(LAB_NAMES),
            "city": city,
            "state": state,
            "pin": pin,
            "phone": _random_phone(),
            "mrn": _random_mrn(),
            "email": _random_email(patient_name),
            "aadhaar": _random_aadhaar(),
            "diseases": ", ".join(diseases),
            "specialty": random.choice(SPECIALTIES),
        }

        try:
            if use_gemini:
                text = _generate_note_gemini(phi)
            else:
                text = _generate_note_template(phi)
        except Exception as exc:
            logger.warning("Note %d failed (Gemini): %s. Using template.", i + 1, exc)
            text = _generate_note_template(phi)

        annotations = _extract_annotations(text, phi)

        source_name = f"synthetic_{i+1:04d}.txt"
        all_sources[source_name] = {
            "text": text,
            "findings": annotations,
        }
        success += 1

        if annotations:
            logger.info(
                "  [%d/%d] Generated %d chars, %d PHI annotations",
                i + 1, count, len(text), len(annotations),
            )
        else:
            logger.warning(
                "  [%d/%d] Generated %d chars but 0 annotations found!",
                i + 1, count, len(text),
            )
            errors += 1

        if use_gemini and i < count - 1:
            time.sleep(delay)

    # Save as a single JSON (same format as Byomkesh Bot training data)
    payload = {
        "url": "synthetic",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "generator": "byomkesh_synthetic",
        "sources": all_sources,
    }

    slug = time.strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"synthetic_{slug}.json"
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    total_annotations = sum(
        len(s["findings"]) for s in all_sources.values()
    )
    logger.info(
        "\nDone! Generated %d notes (%d failed), %d total PHI annotations.",
        success, errors, total_annotations,
    )
    logger.info("Saved to: %s", out_path)
    logger.info(
        "\nNext steps:\n"
        "  1. python -m training.prepare_data\n"
        "  2. python -m training.train\n"
    )
    return out_path


# ── CLI ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic Indian medical notes with labeled PHI."
    )
    parser.add_argument(
        "--count", "-n", type=int, default=100,
        help="Number of synthetic notes to generate (default: 100)",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="output/training_data",
        help="Output directory (default: output/training_data)",
    )
    parser.add_argument(
        "--no-gemini", action="store_true",
        help="Use templates only (no Gemini API calls, faster but less varied)",
    )
    parser.add_argument(
        "--delay", type=float, default=1.0,
        help="Delay in seconds between Gemini API calls (default: 1.0)",
    )
    args = parser.parse_args()

    generate_dataset(
        count=args.count,
        output_dir=args.output,
        use_gemini=not args.no_gemini,
        delay=args.delay,
    )


if __name__ == "__main__":
    main()
