"""
data/prepare_dataset.py
OLFET — Stage 1: Data Preparation

Downloads the Bitext Customer Support dataset from Hugging Face,
formats examples into ChatML instruction-tuning format,
and saves train / val / test splits as JSONL files.

Usage:
    python data/prepare_dataset.py --config configs/training_config.yaml
"""

import json
import logging
import os
import re
from pathlib import Path

import yaml
import pandas as pd
from datasets import load_dataset, DatasetDict
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ChatML formatter
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a helpful, empathetic customer support agent. "
    "Respond concisely, accurately, and professionally."
)

CHATML_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{user}<|im_end|>\n"
    "<|im_start|>assistant\n{assistant}<|im_end|>"
)


def format_example(row: dict) -> dict:
    """Convert a raw dataset row into a ChatML-formatted training example."""
    instruction = row.get("instruction", "").strip()
    response = row.get("response", "").strip()

    if not instruction or not response:
        return None

    text = CHATML_TEMPLATE.format(
        system=SYSTEM_PROMPT,
        user=instruction,
        assistant=response,
    )

    return {
        "text": text,
        "instruction": instruction,
        "response": response,
        "intent": row.get("intent", "unknown"),
        "category": _map_intent_to_category(row.get("intent", "")),
    }


def _map_intent_to_category(intent: str) -> str:
    """Coarse-grain the 27 Bitext intents into 6 eval categories."""
    intent_lower = intent.lower()
    if any(k in intent_lower for k in ["bill", "payment", "charge", "invoice", "refund"]):
        return "billing"
    if any(k in intent_lower for k in ["return", "cancel", "exchange"]):
        return "returns_refunds"
    if any(k in intent_lower for k in ["account", "login", "password", "profile"]):
        return "account_management"
    if any(k in intent_lower for k in ["ship", "deliver", "track", "order"]):
        return "shipping"
    if any(k in intent_lower for k in ["tech", "error", "bug", "problem", "issue", "fix"]):
        return "technical_support"
    return "general_inquiry"


# ---------------------------------------------------------------------------
# Token length filter
# ---------------------------------------------------------------------------

def filter_by_length(
    examples: list[dict],
    tokenizer,
    max_tokens: int,
) -> list[dict]:
    """Drop examples that exceed max_tokens to avoid truncation artefacts."""
    kept = []
    dropped = 0
    for ex in examples:
        ids = tokenizer(ex["text"], add_special_tokens=False)["input_ids"]
        if len(ids) <= max_tokens:
            kept.append(ex)
        else:
            dropped += 1
    logger.info("Length filter: kept %d / dropped %d examples", len(kept), dropped)
    return kept


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_jsonl(data: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
    logger.info("Saved %d examples → %s", len(data), path)


def main(config_path: str = "configs/training_config.yaml") -> None:
    config = load_config(config_path)
    ds_cfg = config["dataset"]
    train_cfg = config["training"]

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Download dataset
    # ------------------------------------------------------------------
    logger.info("Loading dataset: %s", ds_cfg["hf_dataset_id"])
    raw_ds = load_dataset(ds_cfg["hf_dataset_id"], split="train")
    logger.info("Raw dataset size: %d examples", len(raw_ds))

    # ------------------------------------------------------------------
    # 2. Format into ChatML
    # ------------------------------------------------------------------
    logger.info("Formatting examples into ChatML ...")
    formatted = []
    for row in raw_ds:
        ex = format_example(dict(row))
        if ex is not None:
            formatted.append(ex)
    logger.info("Formatted: %d valid examples", len(formatted))

    # ------------------------------------------------------------------
    # 3. Filter by token length
    # ------------------------------------------------------------------
    logger.info("Loading tokenizer for length filtering ...")
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["base_model_id"],
        trust_remote_code=config["model"].get("trust_remote_code", False),
    )
    filtered = filter_by_length(
        formatted,
        tokenizer,
        max_tokens=ds_cfg["max_seq_length"],
    )

    # ------------------------------------------------------------------
    # 4. Train / val / test splits
    # ------------------------------------------------------------------
    seed = ds_cfg.get("seed", 42)
    test_size = ds_cfg["test_size"]
    val_size = ds_cfg["val_size"]

    train_val, test = train_test_split(
        filtered, test_size=test_size, random_state=seed
    )
    relative_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=relative_val, random_state=seed
    )

    logger.info(
        "Split sizes — train: %d | val: %d | test: %d",
        len(train), len(val), len(test),
    )

    # ------------------------------------------------------------------
    # 5. Save splits
    # ------------------------------------------------------------------
    save_jsonl(train, out_dir / "train.jsonl")
    save_jsonl(val, out_dir / "val.jsonl")
    save_jsonl(test, out_dir / "test.jsonl")

    # ------------------------------------------------------------------
    # 6. EDA summary
    # ------------------------------------------------------------------
    df = pd.DataFrame(filtered)
    logger.info("\nCategory distribution:\n%s", df["category"].value_counts().to_string())

    summary = {
        "total_examples": len(filtered),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "category_counts": df["category"].value_counts().to_dict(),
        "avg_instruction_len": int(df["instruction"].str.len().mean()),
        "avg_response_len": int(df["response"].str.len().mean()),
    }
    with open(out_dir / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Dataset summary → %s", out_dir / "dataset_summary.json")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OLFET data preparation")
    parser.add_argument(
        "--config",
        default="configs/training_config.yaml",
        help="Path to training config YAML",
    )
    args = parser.parse_args()
    main(args.config)
