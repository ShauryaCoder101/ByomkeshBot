"""
Byomkesh Bot -- Model Evaluation & Error Analysis
Evaluates a trained de-identification NER model on a test set and
produces detailed per-entity metrics plus an error analysis report.

Usage
-----
    python -m training.evaluate                                    # defaults
    python -m training.evaluate --model training/model_output/final
    python -m training.evaluate --data training/prepared --split test
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("evaluate")

DEFAULT_MODEL_DIR = "training/model_output/final"
DEFAULT_DATA_DIR = "training/prepared"


def _load_model_and_tokenizer(model_dir: str):
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    model.eval()
    return model, tokenizer


def _load_test_data(data_dir: str, split: str = "test") -> List[Dict]:
    path = Path(data_dir) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Test data not found: {path}")
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    return examples


def evaluate(
    model_dir: str = DEFAULT_MODEL_DIR,
    data_dir: str = DEFAULT_DATA_DIR,
    split: str = "test",
    batch_size: int = 32,
    output_report: str = "training/evaluation_report.json",
):
    from seqeval.metrics import classification_report, f1_score

    model, tokenizer = _load_model_and_tokenizer(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    label_map_path = Path(model_dir) / "label_map.json"
    if not label_map_path.exists():
        label_map_path = Path(data_dir) / "label_map.json"
    label_meta = json.loads(label_map_path.read_text(encoding="utf-8"))
    id2label: Dict[int, str] = {int(k): v for k, v in label_meta["id2label"].items()}

    examples = _load_test_data(data_dir, split)
    logger.info("Evaluating on %d examples from %s/%s.jsonl", len(examples), data_dir, split)

    all_true: List[List[str]] = []
    all_pred: List[List[str]] = []
    error_examples: List[Dict] = []

    for i in range(0, len(examples), batch_size):
        batch = examples[i:i + batch_size]

        input_ids = torch.tensor([ex["input_ids"] for ex in batch], dtype=torch.long).to(device)
        attn_mask = torch.tensor([ex["attention_mask"] for ex in batch], dtype=torch.long).to(device)
        labels = [ex["labels"] for ex in batch]

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attn_mask)
        preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()

        for j, (pred_seq, label_seq) in enumerate(zip(preds, labels)):
            true_seq: List[str] = []
            pred_seq_str: List[str] = []
            for p, l in zip(pred_seq, label_seq):
                if l == -100:
                    continue
                true_lbl = id2label.get(int(l), "O")
                pred_lbl = id2label.get(int(p), "O")
                true_seq.append(true_lbl)
                pred_seq_str.append(pred_lbl)

            all_true.append(true_seq)
            all_pred.append(pred_seq_str)

            # Collect errors for analysis
            tokens = tokenizer.convert_ids_to_tokens(batch[j]["input_ids"])
            for k, (t, p_lbl) in enumerate(zip(true_seq, pred_seq_str)):
                if t != p_lbl and t != "O":
                    tok_idx = k + 1  # +1 for [CLS]
                    tok_str = tokens[tok_idx] if tok_idx < len(tokens) else "?"
                    error_examples.append({
                        "token": tok_str,
                        "true": t,
                        "predicted": p_lbl,
                        "example_idx": i + j,
                    })

    # Compute metrics
    report_str = classification_report(all_true, all_pred, digits=4)
    f1 = f1_score(all_true, all_pred, average="weighted")

    logger.info("\n%s", report_str)
    logger.info("Weighted F1: %.4f", f1)

    # Error analysis
    error_counts: Dict[str, Counter] = defaultdict(Counter)
    for err in error_examples:
        error_counts[err["true"]][err["predicted"]] += 1

    error_summary = {}
    for true_lbl, pred_counts in sorted(error_counts.items()):
        error_summary[true_lbl] = {
            "total_errors": sum(pred_counts.values()),
            "confused_with": dict(pred_counts.most_common(5)),
        }

    # Entity-level analysis
    entity_stats = _entity_level_analysis(all_true, all_pred)

    report = {
        "split": split,
        "num_examples": len(examples),
        "weighted_f1": round(f1, 4),
        "classification_report": report_str,
        "error_analysis": error_summary,
        "entity_level": entity_stats,
        "total_errors": len(error_examples),
        "sample_errors": error_examples[:50],
    }

    out_path = Path(output_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Evaluation report saved to %s", out_path)

    return report


def _entity_level_analysis(
    all_true: List[List[str]],
    all_pred: List[List[str]],
) -> Dict[str, Dict]:
    """Compute per-entity-type precision/recall/F1 at the span level."""

    def _extract_spans(labels: List[str]) -> List[Tuple[str, int, int]]:
        spans = []
        current_label = None
        start = -1
        for i, l in enumerate(labels):
            if l.startswith("B-"):
                if current_label:
                    spans.append((current_label, start, i))
                current_label = l[2:]
                start = i
            elif l.startswith("I-") and current_label == l[2:]:
                pass  # continue span
            else:
                if current_label:
                    spans.append((current_label, start, i))
                current_label = None
                start = -1
        if current_label:
            spans.append((current_label, start, len(labels)))
        return spans

    entity_tp: Counter = Counter()
    entity_fp: Counter = Counter()
    entity_fn: Counter = Counter()

    for true_seq, pred_seq in zip(all_true, all_pred):
        true_spans = set(_extract_spans(true_seq))
        pred_spans = set(_extract_spans(pred_seq))

        for span in pred_spans:
            if span in true_spans:
                entity_tp[span[0]] += 1
            else:
                entity_fp[span[0]] += 1

        for span in true_spans:
            if span not in pred_spans:
                entity_fn[span[0]] += 1

    all_types = sorted(set(entity_tp) | set(entity_fp) | set(entity_fn))
    stats = {}
    for t in all_types:
        tp = entity_tp[t]
        fp = entity_fp[t]
        fn = entity_fn[t]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        stats[t] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }

    return stats


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained NER model.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=str, default="training/evaluation_report.json")
    args = parser.parse_args()

    evaluate(
        model_dir=args.model,
        data_dir=args.data,
        split=args.split,
        batch_size=args.batch_size,
        output_report=args.output,
    )


if __name__ == "__main__":
    main()
