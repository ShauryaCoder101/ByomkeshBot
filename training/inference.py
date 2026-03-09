"""
Byomkesh Bot -- NER Inference
Run a trained de-identification NER model on new raw text and return
structured entity predictions.

Can be used standalone or integrated into the Byomkesh Bot pipeline
as a local model alternative to the Gemini AI layer.

Usage
-----
    # CLI
    python -m training.inference --text "Dr. Mukherjee treated a 44yo female..."
    python -m training.inference --file blog.txt
    python -m training.inference --file blog.txt --output results.json

    # Python API
    from training.inference import NERPredictor
    predictor = NERPredictor("training/model_output/final")
    entities = predictor.predict("Dr. Mukherjee from SSKM Hospital ...")
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("inference")

DEFAULT_MODEL_DIR = "training/model_output/final"


@dataclass
class Entity:
    """A single predicted entity span."""
    text: str
    label: str
    start: int
    end: int
    confidence: float

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "confidence": round(self.confidence, 4),
        }


class NERPredictor:
    """Loads a trained model and runs inference on arbitrary text."""

    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR, device: Optional[str] = None):
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.model_dir = Path(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForTokenClassification.from_pretrained(str(self.model_dir))
        self.model.eval()

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model.to(self.device)

        label_map_path = self.model_dir / "label_map.json"
        if label_map_path.exists():
            meta = json.loads(label_map_path.read_text(encoding="utf-8"))
            self.id2label = {int(k): v for k, v in meta["id2label"].items()}
            self.max_seq_len = meta.get("max_seq_len", 512)
        else:
            self.id2label = dict(self.model.config.id2label)
            self.max_seq_len = 512

        logger.info(
            "Model loaded from %s (%d labels, device=%s)",
            model_dir, len(self.id2label), self.device,
        )

    def predict(self, text: str, merge_subwords: bool = True) -> List[Entity]:
        """
        Run NER on *text* and return a list of Entity objects.

        Long texts are processed in overlapping windows and merged.
        """
        if not text.strip():
            return []

        enc = self.tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=False,
            truncation=False,
        )
        all_ids = enc["input_ids"]
        offsets = enc["offset_mapping"]

        usable = self.max_seq_len - 2
        stride = usable // 4  # 25% overlap

        token_preds: List[Optional[str]] = [None] * len(all_ids)
        token_confs: List[float] = [0.0] * len(all_ids)

        cls_id = self.tokenizer.cls_token_id or 0
        sep_id = self.tokenizer.sep_token_id or 0
        pad_id = self.tokenizer.pad_token_id or 0

        for win_start in range(0, max(1, len(all_ids)), usable - stride):
            win_end = min(win_start + usable, len(all_ids))
            win_ids = all_ids[win_start:win_end]

            input_ids = [cls_id] + win_ids + [sep_id]
            attn = [1] * len(input_ids)
            pad_len = self.max_seq_len - len(input_ids)
            if pad_len > 0:
                input_ids += [pad_id] * pad_len
                attn += [0] * pad_len

            input_t = torch.tensor([input_ids], dtype=torch.long, device=self.device)
            attn_t = torch.tensor([attn], dtype=torch.long, device=self.device)

            with torch.no_grad():
                logits = self.model(input_ids=input_t, attention_mask=attn_t).logits

            probs = torch.softmax(logits[0], dim=-1)
            pred_ids = torch.argmax(probs, dim=-1).cpu().numpy()
            max_probs = probs.max(dim=-1).values.cpu().numpy()

            # Map back (skip [CLS]=0 and [SEP]=len+1)
            for local_i in range(len(win_ids)):
                global_i = win_start + local_i
                logit_i = local_i + 1  # +1 for [CLS]
                conf = float(max_probs[logit_i])
                if token_confs[global_i] < conf:
                    token_preds[global_i] = self.id2label.get(int(pred_ids[logit_i]), "O")
                    token_confs[global_i] = conf

            if win_end >= len(all_ids):
                break

        # Merge into entity spans using char offsets
        entities: List[Entity] = []
        current_label: Optional[str] = None
        span_start = -1
        span_conf: List[float] = []

        for i, (pred, (ch_start, ch_end)) in enumerate(zip(token_preds, offsets)):
            if pred is None:
                pred = "O"

            if pred.startswith("B-"):
                if current_label is not None:
                    entities.append(Entity(
                        text=text[span_start:offsets[i - 1][1]],
                        label=current_label,
                        start=span_start,
                        end=offsets[i - 1][1],
                        confidence=sum(span_conf) / len(span_conf) if span_conf else 0.0,
                    ))
                current_label = pred[2:]
                span_start = ch_start
                span_conf = [token_confs[i]]
            elif pred.startswith("I-") and current_label == pred[2:]:
                span_conf.append(token_confs[i])
            else:
                if current_label is not None:
                    entities.append(Entity(
                        text=text[span_start:offsets[i - 1][1]],
                        label=current_label,
                        start=span_start,
                        end=offsets[i - 1][1],
                        confidence=sum(span_conf) / len(span_conf) if span_conf else 0.0,
                    ))
                current_label = None
                span_start = -1
                span_conf = []

        # Flush last entity
        if current_label is not None and offsets:
            entities.append(Entity(
                text=text[span_start:offsets[-1][1]],
                label=current_label,
                start=span_start,
                end=offsets[-1][1],
                confidence=sum(span_conf) / len(span_conf) if span_conf else 0.0,
            ))

        # Filter low-confidence predictions
        entities = [e for e in entities if e.confidence > 0.5]

        return entities

    def predict_batch(self, texts: List[str]) -> List[List[Entity]]:
        """Run prediction on multiple texts."""
        return [self.predict(t) for t in texts]


def _format_entities(entities: List[Entity], text: str) -> str:
    """Pretty-print entities with context."""
    if not entities:
        return "  (no entities found)"
    lines = []
    for e in entities:
        ctx_start = max(0, e.start - 20)
        ctx_end = min(len(text), e.end + 20)
        ctx = text[ctx_start:ctx_end].replace("\n", " ")
        lines.append(
            f"  [{e.label:12s}] \"{e.text}\"  (conf={e.confidence:.2f}, "
            f"chars {e.start}-{e.end})  ...{ctx}..."
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run NER inference on text.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_DIR,
                        help="Path to trained model directory")
    parser.add_argument("--text", type=str, default=None,
                        help="Inline text to analyse")
    parser.add_argument("--file", type=str, default=None,
                        help="Path to a text file to analyse")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results as JSON to this path")
    args = parser.parse_args()

    if not args.text and not args.file:
        parser.error("Provide --text or --file")

    predictor = NERPredictor(args.model)

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8", errors="replace")
    else:
        text = args.text

    entities = predictor.predict(text)
    print(f"\nFound {len(entities)} entities:\n")
    print(_format_entities(entities, text))

    if args.output:
        out = [e.to_dict() for e in entities]
        Path(args.output).write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
