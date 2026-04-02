"""
train/train.py
OLFET — Stage 2: LoRA / QLoRA Fine-Tuning

Loads Mistral-7B (or Llama-3.1-8B), applies QLoRA 4-bit quantisation,
attaches a LoRA adapter, and runs SFTTrainer with W&B logging.

Usage:
    python train/train.py \
        --training-config configs/training_config.yaml \
        --lora-config configs/lora_config.yaml
"""

import logging
import os
from pathlib import Path
from typing import Optional

import torch
import yaml
import wandb
from datasets import load_dataset
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
    TrainerCallback,
)
from trl import SFTConfig, SFTTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Model + tokenizer loading
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(
    model_cfg: dict,
    quant_cfg: dict,
):
    """Load quantised base model and matching tokenizer."""
    model_id = model_cfg["base_model_id"]
    logger.info("Loading tokenizer: %s", model_id)

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=model_cfg.get("trust_remote_code", False),
        padding_side="right",   # Required for SFTTrainer
    )
    # Many instruct models lack a pad token — use eos as fallback
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    logger.info("Loading model: %s (4-bit QLoRA)", model_id)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_cfg["load_in_4bit"],
        bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, quant_cfg["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", False),
        torch_dtype=getattr(torch, model_cfg.get("torch_dtype", "bfloat16")),
    )

    # Enable gradient checkpointing + prepare for k-bit training
    model.config.use_cache = False  # Incompatible with gradient checkpointing
    model.config.pretraining_tp = 1
    model = prepare_model_for_kbit_training(model)

    return model, tokenizer


# ---------------------------------------------------------------------------
# LoRA adapter
# ---------------------------------------------------------------------------

def attach_lora(model, lora_cfg: dict):
    """Attach LoRA adapter to quantised base model."""
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        bias=lora_cfg.get("bias", "none"),
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model, peft_config


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_splits(ds_cfg: dict):
    """Load pre-processed JSONL splits from data/processed/."""
    data_dir = Path("data/processed")
    train_ds = load_dataset(
        "json", data_files=str(data_dir / "train.jsonl"), split="train"
    )
    val_ds = load_dataset(
        "json", data_files=str(data_dir / "val.jsonl"), split="train"
    )
    logger.info("Train: %d | Val: %d", len(train_ds), len(val_ds))
    return train_ds, val_ds


# ---------------------------------------------------------------------------
# Custom callback: log GPU memory
# ---------------------------------------------------------------------------

class GPUMemoryCallback(TrainerCallback):
    """Log peak GPU memory at the end of each epoch."""

    def on_epoch_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            logger.info("Peak GPU memory: %.2f GB", peak_gb)
            torch.cuda.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def train(
    training_config_path: str = "configs/training_config.yaml",
    lora_config_path: str = "configs/lora_config.yaml",
) -> None:
    train_cfg = load_yaml(training_config_path)
    lora_cfg_file = load_yaml(lora_config_path)

    model_cfg = train_cfg["model"]
    ds_cfg = train_cfg["dataset"]
    t_cfg = train_cfg["training"]
    quant_cfg = lora_cfg_file["quantization"]
    lora_params = lora_cfg_file["lora"]
    wb_cfg = train_cfg.get("wandb", {})
    hf_cfg = train_cfg.get("huggingface", {})

    # ------------------------------------------------------------------
    # W&B init
    # ------------------------------------------------------------------
    if t_cfg.get("report_to") == "wandb":
        wandb.init(
            project=wb_cfg.get("project", "olfet"),
            entity=wb_cfg.get("entity"),
            name=wb_cfg.get("run_name"),
            tags=wb_cfg.get("tags", []),
            config={**lora_params, **t_cfg},
        )

    # ------------------------------------------------------------------
    # Load model + tokenizer
    # ------------------------------------------------------------------
    model, tokenizer = load_model_and_tokenizer(model_cfg, quant_cfg)
    model, peft_config = attach_lora(model, lora_params)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    train_ds, val_ds = load_splits(ds_cfg)

    # ------------------------------------------------------------------
    # SFTConfig
    # ------------------------------------------------------------------
    sft_config = SFTConfig(
        output_dir=t_cfg["output_dir"],
        num_train_epochs=t_cfg["num_train_epochs"],
        per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=t_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
        learning_rate=t_cfg["learning_rate"],
        lr_scheduler_type=t_cfg["lr_scheduler_type"],
        warmup_ratio=t_cfg["warmup_ratio"],
        weight_decay=t_cfg["weight_decay"],
        max_grad_norm=t_cfg["max_grad_norm"],
        fp16=t_cfg.get("fp16", False),
        bf16=t_cfg.get("bf16", True),
        optim=t_cfg.get("optim", "paged_adamw_32bit"),
        dataloader_num_workers=t_cfg.get("dataloader_num_workers", 4),
        save_strategy=t_cfg.get("save_strategy", "steps"),
        save_steps=t_cfg.get("save_steps", 100),
        save_total_limit=t_cfg.get("save_total_limit", 3),
        load_best_model_at_end=t_cfg.get("load_best_model_at_end", True),
        evaluation_strategy=t_cfg.get("evaluation_strategy", "steps"),
        eval_steps=t_cfg.get("eval_steps", 100),
        metric_for_best_model=t_cfg.get("metric_for_best_model", "eval_loss"),
        greater_is_better=t_cfg.get("greater_is_better", False),
        logging_strategy=t_cfg.get("logging_strategy", "steps"),
        logging_steps=t_cfg.get("logging_steps", 10),
        report_to=t_cfg.get("report_to", "wandb"),
        # SFT-specific
        max_seq_length=ds_cfg.get("max_seq_length", 1024),
        dataset_text_field=ds_cfg.get("dataset_text_field", "text"),
        packing=train_cfg.get("packing", False),
        neftune_noise_alpha=train_cfg.get("neftune_noise_alpha", None),
        # Hub
        push_to_hub=hf_cfg.get("push_to_hub", False),
        hub_model_id=hf_cfg.get("hub_model_id"),
        hub_strategy=hf_cfg.get("hub_strategy", "end"),
    )

    # ------------------------------------------------------------------
    # Trainer
    # ------------------------------------------------------------------
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        peft_config=peft_config,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=3),
            GPUMemoryCallback(),
        ],
    )

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    logger.info("Starting training ...")
    trainer.train()

    # ------------------------------------------------------------------
    # Save final adapter
    # ------------------------------------------------------------------
    adapter_path = Path(t_cfg["output_dir"]) / "final_adapter"
    trainer.model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    logger.info("Final adapter saved → %s", adapter_path)

    if hf_cfg.get("push_to_hub") and hf_cfg.get("hub_model_id"):
        trainer.push_to_hub()
        logger.info("Adapter pushed to Hugging Face Hub: %s", hf_cfg["hub_model_id"])

    if wandb.run:
        wandb.finish()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OLFET training")
    parser.add_argument("--training-config", default="configs/training_config.yaml")
    parser.add_argument("--lora-config", default="configs/lora_config.yaml")
    args = parser.parse_args()

    train(args.training_config, args.lora_config)
