"""
Byomkesh Bot -- Training Data Preparation
Converts Byomkesh Bot findings JSON into BIO-tagged token-classification
datasets suitable for fine-tuning BiomedBERT / Bio_ClinicalBERT.

Usage
-----
    python -m training.prepare_data                       # all JSONs in output/training_data/
    python -m training.prepare_data --input data.json     # single file
    python -m training.prepare_data --i2b2 path/to/i2b2/  # gold-standard i2b2

The output is saved to ``training/prepared/`` as HuggingFace-compatible
JSON-lines files (train.jsonl, val.jsonl, test.jsonl).
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("prepare_data")

# ── Label schema ────────────────────────────────────────────────
# Maps Byomkesh Bot entity_type → unified NER label.
# BIO prefixes (B-/I-) are added automatically.

ENTITY_MAP: Dict[str, str] = {
    # Direct PII (Byomkesh Bot entity types)
    "PERSON":          "PERSON",
    "EMAIL":           "EMAIL",
    "EMAIL_ADDRESS":   "EMAIL",
    "PHONE_NUMBER":    "PHONE",
    "PHONE":           "PHONE",
    "AADHAAR":         "ID",
    "MRN":             "ID",
    "NPI":             "ID",
    "DEA":             "ID",
    "SSN":             "ID",
    "IP_ADDRESS":      "ID",
    "CREDIT_CARD":     "ID",
    "URL":             "URL",
    # Quasi-identifiers (Byomkesh Bot)
    "AGE":             "AGE",
    "ZIP_CODE":        "LOCATION",
    "GPE":             "LOCATION",
    "LOC":             "LOCATION",
    "FAC":             "LOCATION",
    "DOCTOR_NAME":     "DOCTOR",
    "HOSPITAL_NAME":   "HOSPITAL",
    "ORG":             "ORGANIZATION",
    "MEDICAL_CONDITION": "CONDITION",
    "RARE_CONDITION":  "CONDITION",
    "GENDER":          "GENDER",
    "SERVICE_DATE":    "DATE",
    "DATE_TIME":       "DATE",
    "DATE":            "DATE",
    "DATE_OF_BIRTH":   "DATE",
    "ADMISSION_DATE":  "DATE",
    # Physionet / i2b2-2014 entity types
    "NAME":            "PERSON",
    "CITY":            "LOCATION",
    "STATE":           "LOCATION",
    "COUNTRY":         "LOCATION",
    "LOCATION":        "LOCATION",
    "HOSPITAL":        "HOSPITAL",
    "ORGANIZATION":    "ORGANIZATION",
    "ID":              "ID",
    "PROFESSION":      "ORGANIZATION",
}

ALL_LABELS: List[str] = sorted({v for v in ENTITY_MAP.values()})
BIO_LABELS: List[str] = ["O"]
for lbl in ALL_LABELS:
    BIO_LABELS.append(f"B-{lbl}")
    BIO_LABELS.append(f"I-{lbl}")
LABEL2ID: Dict[str, int] = {l: i for i, l in enumerate(BIO_LABELS)}
ID2LABEL: Dict[int, str] = {i: l for l, i in LABEL2ID.items()}

DEFAULT_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
MAX_SEQ_LEN = 512
STRIDE = 128


def _load_tokenizer(model_name: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_name)


# ── Annotation alignment ────────────────────────────────────────

def _parse_annotations(findings: List[Dict[str, Any]]) -> List[Tuple[int, int, str]]:
    """Return sorted, non-overlapping (start, end, label) spans."""
    spans: List[Tuple[int, int, str]] = []
    for f in findings:
        start = f.get("start", -1)
        end = f.get("end", -1)
        if start < 0 or end <= start:
            continue
        raw_type = f.get("entity_type", "")
        label = ENTITY_MAP.get(raw_type)
        if not label:
            continue
        spans.append((start, end, label))

    spans.sort(key=lambda s: (s[0], -s[1]))

    # Remove overlaps (keep the longer/first span)
    clean: List[Tuple[int, int, str]] = []
    for s in spans:
        if clean and s[0] < clean[-1][1]:
            continue
        clean.append(s)
    return clean


def _align_labels(
    text: str,
    spans: List[Tuple[int, int, str]],
    tokenizer,
    max_len: int = MAX_SEQ_LEN,
    stride: int = STRIDE,
) -> List[Dict[str, Any]]:
    """
    Tokenize *text* with a sliding window and assign BIO labels
    based on character-level *spans*.

    Returns a list of training examples, each with:
      - ``tokens``: list of token strings
      - ``labels``: list of BIO label strings
      - ``input_ids``, ``attention_mask``, ``label_ids``
    """
    enc = tokenizer(
        text,
        return_offsets_mapping=True,
        add_special_tokens=False,
        truncation=False,
    )
    all_input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]

    usable = max_len - 2  # reserve [CLS] + [SEP]
    examples = []

    for win_start in range(0, max(1, len(all_input_ids)), usable - stride):
        win_end = min(win_start + usable, len(all_input_ids))
        win_ids = all_input_ids[win_start:win_end]
        win_offsets = offsets[win_start:win_end]

        labels: List[str] = []
        for tok_start, tok_end in win_offsets:
            if tok_start == tok_end:
                labels.append("O")
                continue

            matched_label = None
            for sp_start, sp_end, sp_label in spans:
                if tok_start >= sp_start and tok_end <= sp_end:
                    matched_label = sp_label
                    is_begin = tok_start == sp_start
                    break

            if matched_label:
                labels.append(f"B-{matched_label}" if is_begin else f"I-{matched_label}")
            else:
                labels.append("O")

        # Add [CLS] and [SEP]
        cls_id = tokenizer.cls_token_id or tokenizer.convert_tokens_to_ids("[CLS]")
        sep_id = tokenizer.sep_token_id or tokenizer.convert_tokens_to_ids("[SEP]")

        final_ids = [cls_id] + win_ids + [sep_id]
        final_labels = ["O"] + labels + ["O"]
        attn_mask = [1] * len(final_ids)

        # Pad
        pad_len = max_len - len(final_ids)
        if pad_len > 0:
            final_ids += [tokenizer.pad_token_id or 0] * pad_len
            final_labels += ["O"] * pad_len
            attn_mask += [0] * pad_len

        label_ids = [LABEL2ID.get(l, 0) for l in final_labels]

        examples.append({
            "input_ids": final_ids,
            "attention_mask": attn_mask,
            "labels": label_ids,
            "label_names": final_labels,
            "tokens": tokenizer.convert_ids_to_tokens(final_ids),
        })

        if win_end >= len(all_input_ids):
            break

    return examples


# ── Fallback: find value in text when offsets are missing ────────

def _find_value_offsets(text: str, value: str) -> List[Tuple[int, int]]:
    """Find all occurrences of *value* in *text* (case-sensitive first,
    then case-insensitive)."""
    if not value or len(value) < 2:
        return []
    hits = [(m.start(), m.end()) for m in re.finditer(re.escape(value), text)]
    if not hits:
        hits = [(m.start(), m.end()) for m in re.finditer(re.escape(value), text, re.IGNORECASE)]
    return hits


def _fix_missing_offsets(text: str, findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """For findings without valid char offsets, try to locate them via
    string matching."""
    fixed = []
    for f in findings:
        if f.get("start", -1) >= 0 and f.get("end", -1) > f.get("start", -1):
            fixed.append(f)
            continue
        hits = _find_value_offsets(text, f.get("value", ""))
        for s, e in hits:
            entry = dict(f)
            entry["start"] = s
            entry["end"] = e
            fixed.append(entry)
    return fixed


# ── i2b2 format loader ──────────────────────────────────────────

def load_i2b2_annotations(i2b2_dir: Path) -> List[Dict[str, Any]]:
    """
    Load i2b2 de-identification XML annotations.

    Expected structure::

        i2b2_dir/
          ├── training-PHI-Gold-Set1/
          │   ├── 100-01.xml
          │   ├── 100-02.xml
          │   ...

    Each XML file has ``<TAGS>`` containing PHI annotations with
    ``start``, ``end``, ``TYPE``, and ``text`` attributes.

    Returns a list of dicts with keys: text, findings.
    """
    import xml.etree.ElementTree as ET

    records = []
    for xml_path in sorted(i2b2_dir.rglob("*.xml")):
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except ET.ParseError:
            logger.warning("Failed to parse XML: %s", xml_path)
            continue

        text_elem = root.find(".//TEXT")
        if text_elem is None or not text_elem.text:
            continue
        text = text_elem.text

        findings = []
        tags = root.find(".//TAGS")
        if tags is None:
            continue
        for tag in tags:
            attrib = tag.attrib
            phi_type = attrib.get("TYPE", tag.tag)
            start = int(attrib.get("start", -1))
            end = int(attrib.get("end", -1))
            value = attrib.get("text", "")

            label = ENTITY_MAP.get(phi_type, phi_type)
            findings.append({
                "entity_type": phi_type,
                "value": value,
                "start": start,
                "end": end,
                "category": "PII",
            })

        records.append({"text": text, "findings": findings, "source": xml_path.name})

    logger.info("Loaded %d i2b2 records from %s", len(records), i2b2_dir)
    return records


# ── Physionet Gold Corpus + i2b2-2014 CSV loader ────────────────

def _parse_physionet_corpus(corpus_path: Path) -> Dict[str, str]:
    """
    Parse the Physionet Gold Corpus text file into a dict of
    {record_id: record_text}.

    The corpus uses ``START_OF_RECORD=<id>`` / ``||||END_OF_RECORD``
    delimiters.
    """
    text = corpus_path.read_text(encoding="utf-8", errors="replace")

    records: Dict[str, str] = {}
    pattern = re.compile(
        r"START_OF_RECORD=(.+?)\n(.*?)(?:\|\|\|\|END_OF_RECORD|\Z)",
        re.DOTALL,
    )
    for m in pattern.finditer(text):
        rid = m.group(1).strip()
        body = m.group(2)
        records[rid] = body

    logger.info("Parsed %d records from Physionet corpus: %s", len(records), corpus_path)
    return records


def load_physionet_csv(
    csv_path: Path,
    corpus_path: Path,
) -> List[Dict[str, Any]]:
    """
    Load the I2B2-2014-Relabeled-PhysionetGoldCorpus CSV together with
    the Physionet Gold Corpus text.

    CSV columns: record_id, begin, length, type

    Returns a list of dicts ``{text, findings, source}`` ready for
    BIO-tag alignment.
    """
    import csv

    corpus = _parse_physionet_corpus(corpus_path)
    if not corpus:
        logger.error("No records found in corpus file: %s", corpus_path)
        return []

    # Group CSV annotations by record_id
    annotations: Dict[str, List[Dict]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = row.get("record_id", "").strip()
            if not rid:
                continue
            begin = int(row.get("begin", -1))
            length = int(row.get("length", 0))
            phi_type = row.get("type", "").strip()
            if begin < 0 or length <= 0 or not phi_type:
                continue
            annotations.setdefault(rid, []).append({
                "begin": begin,
                "length": length,
                "type": phi_type,
            })

    logger.info(
        "CSV: %d annotations across %d records",
        sum(len(v) for v in annotations.values()),
        len(annotations),
    )

    results: List[Dict[str, Any]] = []
    matched = 0
    for rid, text in corpus.items():
        anns = annotations.get(rid, [])
        findings = []
        for a in anns:
            start = a["begin"]
            end = start + a["length"]
            value = text[start:end] if end <= len(text) else ""
            label = ENTITY_MAP.get(a["type"], a["type"])
            findings.append({
                "entity_type": a["type"],
                "value": value,
                "start": start,
                "end": end,
                "category": "PII",
            })
        results.append({"text": text, "findings": findings, "source": rid})
        if anns:
            matched += 1

    logger.info(
        "Physionet: %d total records, %d with annotations, %d without.",
        len(results), matched, len(results) - matched,
    )
    return results


# ── Main data-preparation logic ─────────────────────────────────

def prepare_from_byomkesh(
    json_paths: List[Path],
    tokenizer,
) -> List[Dict[str, Any]]:
    """Convert Byomkesh Bot output JSONs into BIO-tagged examples."""
    all_examples: List[Dict[str, Any]] = []

    for jp in json_paths:
        data = json.loads(jp.read_text(encoding="utf-8"))
        sources = data.get("sources", {})

        for src_name, src_data in sources.items():
            text = src_data.get("text", "")
            if not text.strip():
                continue

            findings = src_data.get("findings", [])
            if not findings:
                logger.info("No findings for %s -- generating all-O example.", src_name)

            findings = _fix_missing_offsets(text, findings)
            spans = _parse_annotations(findings)
            examples = _align_labels(text, spans, tokenizer)
            all_examples.extend(examples)
            logger.info(
                "  %s: %d spans → %d training windows",
                src_name, len(spans), len(examples),
            )

    return all_examples


def prepare_from_i2b2(
    i2b2_dir: Path,
    tokenizer,
) -> List[Dict[str, Any]]:
    """Convert i2b2 gold-standard data into BIO-tagged examples."""
    records = load_i2b2_annotations(i2b2_dir)
    all_examples: List[Dict[str, Any]] = []

    for rec in records:
        text = rec["text"]
        findings = rec["findings"]
        spans = _parse_annotations(findings)
        examples = _align_labels(text, spans, tokenizer)
        all_examples.extend(examples)

    return all_examples


def prepare_from_physionet(
    csv_path: Path,
    corpus_path: Path,
    tokenizer,
) -> List[Dict[str, Any]]:
    """Convert Physionet Gold Corpus + i2b2-2014 CSV annotations into
    BIO-tagged examples."""
    records = load_physionet_csv(csv_path, corpus_path)
    all_examples: List[Dict[str, Any]] = []

    for rec in records:
        text = rec["text"]
        if not text.strip():
            continue
        findings = rec["findings"]
        spans = _parse_annotations(findings)
        examples = _align_labels(text, spans, tokenizer)
        all_examples.extend(examples)

    logger.info("Physionet: %d total training windows generated.", len(all_examples))
    return all_examples


def split_and_save(
    examples: List[Dict[str, Any]],
    output_dir: Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
):
    """Shuffle, split into train/val/test, and save as JSONL."""
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    random.shuffle(examples)

    n = len(examples)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": examples[:n_train],
        "val": examples[n_train:n_train + n_val],
        "test": examples[n_train + n_val:],
    }

    for split_name, split_data in splits.items():
        out_path = output_dir / f"{split_name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for ex in split_data:
                row = {
                    "input_ids": ex["input_ids"],
                    "attention_mask": ex["attention_mask"],
                    "labels": ex["labels"],
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        logger.info("  %s: %d examples → %s", split_name, len(split_data), out_path)

    # Save label mapping
    meta = {
        "label2id": LABEL2ID,
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
        "bio_labels": BIO_LABELS,
        "max_seq_len": MAX_SEQ_LEN,
    }
    meta_path = output_dir / "label_map.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("  Label map (%d labels) → %s", len(BIO_LABELS), meta_path)

    return splits


# ── CLI ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Prepare BIO-tagged training data for medical de-identification NER."
    )
    parser.add_argument(
        "--input", "-i", nargs="*",
        help="Path(s) to Byomkesh Bot findings JSON file(s). "
             "If omitted, reads all JSONs from output/training_data/",
    )
    parser.add_argument(
        "--i2b2", type=str, default=None,
        help="Path to i2b2 de-identification dataset directory (XML format).",
    )
    parser.add_argument(
        "--physionet-csv", type=str, default=None,
        help="Path to I2B2-2014-Relabeled-PhysionetGoldCorpus.csv",
    )
    parser.add_argument(
        "--physionet-corpus", type=str, default=None,
        help="Path to the Physionet Gold Corpus text file "
             "(from physionet.org/content/deidentifiedmedicaltext/1.0/)",
    )
    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL,
        help=f"HuggingFace tokenizer to use (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="training/prepared",
        help="Output directory for prepared data (default: training/prepared)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logger.info("Loading tokenizer: %s", args.model)
    tokenizer = _load_tokenizer(args.model)

    all_examples: List[Dict[str, Any]] = []

    # Byomkesh Bot data
    if args.input:
        json_paths = [Path(p) for p in args.input]
    else:
        td_dir = Path("output/training_data")
        json_paths = sorted(td_dir.glob("*.json")) if td_dir.exists() else []

    if json_paths:
        logger.info("Processing %d Byomkesh Bot JSON(s)...", len(json_paths))
        all_examples.extend(prepare_from_byomkesh(json_paths, tokenizer))
    else:
        logger.info("No Byomkesh Bot JSONs found.")

    # i2b2 XML gold-standard data
    if args.i2b2:
        i2b2_path = Path(args.i2b2)
        if i2b2_path.exists():
            logger.info("Processing i2b2 XML data from %s...", i2b2_path)
            all_examples.extend(prepare_from_i2b2(i2b2_path, tokenizer))
        else:
            logger.warning("i2b2 directory not found: %s", i2b2_path)

    # Physionet Gold Corpus + i2b2-2014 CSV annotations
    if args.physionet_csv and args.physionet_corpus:
        csv_p = Path(args.physionet_csv)
        corpus_p = Path(args.physionet_corpus)
        if csv_p.exists() and corpus_p.exists():
            logger.info("Processing Physionet data: CSV=%s, Corpus=%s", csv_p, corpus_p)
            all_examples.extend(prepare_from_physionet(csv_p, corpus_p, tokenizer))
        else:
            if not csv_p.exists():
                logger.warning("Physionet CSV not found: %s", csv_p)
            if not corpus_p.exists():
                logger.warning("Physionet corpus not found: %s", corpus_p)
    elif args.physionet_csv or args.physionet_corpus:
        logger.error(
            "Both --physionet-csv and --physionet-corpus are required together."
        )

    if not all_examples:
        logger.error(
            "No training examples generated. Run the Byomkesh Bot on some blogs "
            "first, or provide --i2b2 data."
        )
        return

    logger.info("Total examples: %d", len(all_examples))
    logger.info("Splitting and saving...")
    split_and_save(all_examples, Path(args.output), seed=args.seed)
    logger.info("Done! Data ready at: %s", args.output)


if __name__ == "__main__":
    main()
