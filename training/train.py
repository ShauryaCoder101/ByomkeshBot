"""
Byomkesh Bot -- Model Training
Fine-tunes a pre-trained biomedical language model for token-classification
(BIO-tagged medical de-identification NER).

Supported base models
---------------------
- microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract  (default)
- emilyalsentzer/Bio_ClinicalBERT
- ai4bharat/indic-bert  (for Bengali-heavy text)
- google/gemma-2b        (experimental -- needs LoRA)

Usage
-----
    python -m training.train                              # defaults
    python -m training.train --model Bio_ClinicalBERT ... # override model
    python -m training.train --lora                       # LoRA fine-tuning
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("train")

DEFAULT_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
PREPARED_DIR = "training/prepared"


# ── Dataset ──────────────────────────────────────────────────────

class NERDataset(Dataset):
    """Loads pre-tokenized JSONL produced by ``prepare_data.py``."""

    def __init__(self, jsonl_path: Path):
        self.examples: List[Dict] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))
        logger.info("Loaded %d examples from %s", len(self.examples), jsonl_path)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        return {
            "input_ids": torch.tensor(ex["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(ex["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(ex["labels"], dtype=torch.long),
        }


# ── Metrics ──────────────────────────────────────────────────────

def build_compute_metrics(id2label: Dict[int, str]):
    """Return a ``compute_metrics`` function for the HF Trainer."""
    from seqeval.metrics import (
        classification_report,
        f1_score,
        precision_score,
        recall_score,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)

        true_labels: List[List[str]] = []
        pred_labels: List[List[str]] = []

        for pred_seq, label_seq in zip(preds, labels):
            true_seq: List[str] = []
            pred_seq_str: List[str] = []
            for p, l in zip(pred_seq, label_seq):
                if l == -100:
                    continue
                true_seq.append(id2label.get(int(l), "O"))
                pred_seq_str.append(id2label.get(int(p), "O"))
            true_labels.append(true_seq)
            pred_labels.append(pred_seq_str)

        f1 = f1_score(true_labels, pred_labels, average="weighted")
        precision = precision_score(true_labels, pred_labels, average="weighted")
        recall = recall_score(true_labels, pred_labels, average="weighted")

        report = classification_report(true_labels, pred_labels, digits=4)
        logger.info("\n%s", report)

        return {
            "f1": f1,
            "precision": precision,
            "recall": recall,
        }

    return compute_metrics


# ── Training ─────────────────────────────────────────────────────

def train(
    model_name: str = DEFAULT_MODEL,
    data_dir: str = PREPARED_DIR,
    output_dir: str = "training/model_output",
    epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 3e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    use_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    fp16: bool = True,
    seed: int = 42,
):
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        TrainingArguments,
        Trainer,
        DataCollatorForTokenClassification,
    )

    data_path = Path(data_dir)
    label_map_path = data_path / "label_map.json"
    if not label_map_path.exists():
        raise FileNotFoundError(
            f"Label map not found at {label_map_path}. "
            "Run prepare_data.py first."
        )

    label_meta = json.loads(label_map_path.read_text(encoding="utf-8"))
    label2id: Dict[str, int] = label_meta["label2id"]
    id2label: Dict[int, str] = {int(k): v for k, v in label_meta["id2label"].items()}
    num_labels = len(label2id)
    logger.info("Labels: %d classes", num_labels)

    # Load datasets
    train_ds = NERDataset(data_path / "train.jsonl")
    val_ds = NERDataset(data_path / "val.jsonl")

    # Load tokenizer + model
    logger.info("Loading model: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # Optional LoRA (for large models like Gemma)
    if use_lora:
        try:
            from peft import LoraConfig, get_peft_model, TaskType
            lora_config = LoraConfig(
                task_type=TaskType.TOKEN_CLS,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.1,
                target_modules=["query", "value"],
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()
            logger.info("LoRA applied (r=%d, alpha=%d).", lora_r, lora_alpha)
        except ImportError:
            logger.error("peft not installed. Run: pip install peft")
            raise

    # Detect GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = fp16 and device == "cuda"
    logger.info("Device: %s | FP16: %s", device, use_fp16)

    training_args_kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=use_fp16,
        logging_steps=50,
        seed=seed,
        report_to="none",
    )
    # overwrite_output_dir was removed in transformers >=5.x
    import inspect
    if "overwrite_output_dir" in inspect.signature(TrainingArguments).parameters:
        training_args_kwargs["overwrite_output_dir"] = True
    training_args = TrainingArguments(**training_args_kwargs)

    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding="max_length",
        max_length=label_meta.get("max_seq_len", 512),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=build_compute_metrics(id2label),
    )

    logger.info("Starting training (%d epochs, batch=%d, lr=%s)...",
                epochs, batch_size, learning_rate)

    resume_ckpt = None
    output_p = Path(output_dir)
    if output_p.exists():
        ckpts = sorted(output_p.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime)
        if ckpts:
            resume_ckpt = str(ckpts[-1])
            logger.info("Resuming from checkpoint: %s", resume_ckpt)

    trainer.train(resume_from_checkpoint=resume_ckpt)

    # Save final model
    final_dir = Path(output_dir) / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    # Copy label map alongside the model
    import shutil
    shutil.copy2(label_map_path, final_dir / "label_map.json")

    logger.info("Model saved to %s", final_dir)

    # Evaluate on test set if available
    test_path = data_path / "test.jsonl"
    if test_path.exists():
        test_ds = NERDataset(test_path)
        logger.info("Evaluating on test set (%d examples)...", len(test_ds))
        results = trainer.evaluate(test_ds)
        logger.info("Test results: %s", results)

        results_path = final_dir / "test_results.json"
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return trainer


# ── CLI ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fine-tune a biomedical NER model.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"Base model (default: {DEFAULT_MODEL})")
    parser.add_argument("--data", type=str, default=PREPARED_DIR,
                        help="Prepared data directory")
    parser.add_argument("--output", type=str, default="training/model_output",
                        help="Where to save model checkpoints")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--lora", action="store_true",
                        help="Use LoRA for parameter-efficient fine-tuning")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--no-fp16", action="store_true",
                        help="Disable mixed-precision training")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        model_name=args.model,
        data_dir=args.data,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        use_lora=args.lora,
        lora_r=args.lora_r,
        fp16=not args.no_fp16,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
