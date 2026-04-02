"""
eval/run_eval.py
OLFET — Stage 3: Evaluation Harness

Loads the base model and fine-tuned model side-by-side,
runs the full metric suite on the held-out test set,
and generates eval/report.html + eval/metrics.csv.

Usage:
    python eval/run_eval.py --config configs/eval_config.yaml
"""

import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from eval.metrics import (
    AggregateMetrics,
    SampleResult,
    check_format_compliance,
    compute_bertscore,
    compute_llm_judge,
    compute_perplexity,
    compute_rouge,
)
from eval.report_generator import generate_html_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_base_model(cfg: dict):
    model_id = cfg["models"]["base_model_id"]
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg["models"].get("load_in_4bit", True),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map=cfg["models"].get("device", "auto"),
    )
    return model, tokenizer


def load_finetuned_model(base_model, tokenizer, adapter_path: str):
    """Load LoRA adapter on top of already-loaded base model."""
    ft_model = PeftModel.from_pretrained(base_model, adapter_path)
    ft_model.eval()
    return ft_model


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    gen_cfg: dict,
    device: str = "cuda",
) -> list[str]:
    """Generate responses for a batch of prompts."""
    outputs = []
    for prompt in tqdm(prompts, desc="Generating"):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=gen_cfg.get("max_new_tokens", 256),
                temperature=gen_cfg.get("temperature", 0.1),
                do_sample=gen_cfg.get("do_sample", False),
                repetition_penalty=gen_cfg.get("repetition_penalty", 1.1),
                pad_token_id=tokenizer.pad_token_id,
            )

        # Decode only the newly generated tokens
        new_tokens = out_ids[0, inputs["input_ids"].shape[1]:]
        decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
        outputs.append(decoded.strip())

    return outputs


def build_prompt(instruction: str) -> str:
    """Build ChatML prompt for inference (no assistant turn)."""
    return (
        "<|im_start|>system\n"
        "You are a helpful, empathetic customer support agent. "
        "Respond concisely, accurately, and professionally.<|im_end|>\n"
        "<|im_start|>user\n"
        f"{instruction}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate(results: list[SampleResult], categories: list[str]) -> AggregateMetrics:
    agg = AggregateMetrics(n_samples=len(results))

    agg.rouge_l_base = np.mean([r.rouge_l_base for r in results])
    agg.rouge_l_ft = np.mean([r.rouge_l_ft for r in results])
    agg.bertscore_base = np.mean([r.bertscore_base for r in results])
    agg.bertscore_ft = np.mean([r.bertscore_ft for r in results])
    agg.judge_overall_base = np.mean([r.judge_overall_base for r in results])
    agg.judge_overall_ft = np.mean([r.judge_overall_ft for r in results])
    agg.format_compliance_base = np.mean([float(r.format_ok_base) for r in results])
    agg.format_compliance_ft = np.mean([float(r.format_ok_ft) for r in results])
    agg.perplexity_base = np.mean([r.perplexity_base for r in results])
    agg.perplexity_ft = np.mean([r.perplexity_ft for r in results])

    # Per-category
    for cat in categories:
        cat_results = [r for r in results if r.category == cat]
        if not cat_results:
            continue
        agg.category_scores[cat] = {
            "n": len(cat_results),
            "rouge_l_base": np.mean([r.rouge_l_base for r in cat_results]),
            "rouge_l_ft": np.mean([r.rouge_l_ft for r in cat_results]),
            "bertscore_base": np.mean([r.bertscore_base for r in cat_results]),
            "bertscore_ft": np.mean([r.bertscore_ft for r in cat_results]),
            "judge_base": np.mean([r.judge_overall_base for r in cat_results]),
            "judge_ft": np.mean([r.judge_overall_ft for r in cat_results]),
        }

    return agg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(config_path: str = "configs/eval_config.yaml") -> None:
    cfg = load_config(config_path)
    gen_cfg = cfg["generation"]
    metric_cfg = cfg["metrics"]
    out_cfg = cfg["output"]

    out_dir = Path(out_cfg["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load test set
    # ------------------------------------------------------------------
    test_data = []
    with open(cfg["dataset"]["test_jsonl"]) as f:
        for line in f:
            test_data.append(json.loads(line))

    seed = cfg["dataset"].get("seed", 42)
    random.seed(seed)
    max_samples = cfg["dataset"].get("max_samples")
    if max_samples and len(test_data) > max_samples:
        test_data = random.sample(test_data, max_samples)

    logger.info("Evaluating on %d test examples", len(test_data))

    instructions = [d["instruction"] for d in test_data]
    references = [d["response"] for d in test_data]
    categories = [d.get("category", "general_inquiry") for d in test_data]
    prompts = [build_prompt(instr) for instr in instructions]

    # ------------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------------
    logger.info("Loading base model ...")
    base_model, tokenizer = load_base_model(cfg)

    logger.info("Generating base model responses ...")
    base_outputs = generate_batch(base_model, tokenizer, prompts, gen_cfg)

    logger.info("Loading fine-tuned adapter ...")
    ft_model = load_finetuned_model(base_model, tokenizer, cfg["models"]["adapter_path"])

    logger.info("Generating fine-tuned model responses ...")
    ft_outputs = generate_batch(ft_model, tokenizer, prompts, gen_cfg)

    # ------------------------------------------------------------------
    # Run metrics
    # ------------------------------------------------------------------

    # ROUGE
    logger.info("Computing ROUGE ...")
    rouge_base = compute_rouge(base_outputs, references)
    rouge_ft = compute_rouge(ft_outputs, references)

    # BERTScore
    logger.info("Computing BERTScore ...")
    bs_cfg = metric_cfg["bertscore"]
    bert_base = compute_bertscore(base_outputs, references, bs_cfg["model_type"], bs_cfg["batch_size"])
    bert_ft = compute_bertscore(ft_outputs, references, bs_cfg["model_type"], bs_cfg["batch_size"])

    # LLM-as-Judge
    judge_base_scores, judge_ft_scores = [], []
    if metric_cfg["llm_judge"]["enabled"]:
        logger.info("Running LLM-as-Judge (base) ...")
        judge_base_scores = compute_llm_judge(
            instructions, base_outputs,
            model=metric_cfg["llm_judge"]["model"],
            max_concurrent=metric_cfg["llm_judge"]["max_concurrent"],
        )
        logger.info("Running LLM-as-Judge (fine-tuned) ...")
        judge_ft_scores = compute_llm_judge(
            instructions, ft_outputs,
            model=metric_cfg["llm_judge"]["model"],
            max_concurrent=metric_cfg["llm_judge"]["max_concurrent"],
        )
    else:
        judge_base_scores = [{"accuracy": 3, "tone": 3, "completeness": 3, "overall": 3}] * len(instructions)
        judge_ft_scores = judge_base_scores[:]

    # Format compliance
    format_checks = metric_cfg["format_compliance"]["checks"]
    fmt_base = check_format_compliance(base_outputs, format_checks)
    fmt_ft = check_format_compliance(ft_outputs, format_checks)

    # Perplexity
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_texts = [d["text"] for d in test_data]
    logger.info("Computing perplexity (base) ...")
    ppl_base = compute_perplexity(base_model, tokenizer, test_texts, device=device)
    logger.info("Computing perplexity (fine-tuned) ...")
    ppl_ft = compute_perplexity(ft_model, tokenizer, test_texts, device=device)

    # ------------------------------------------------------------------
    # Assemble per-sample results
    # ------------------------------------------------------------------
    results = []
    for i in range(len(instructions)):
        r = SampleResult(
            idx=i,
            category=categories[i],
            instruction=instructions[i],
            reference=references[i],
            base_output=base_outputs[i],
            ft_output=ft_outputs[i],
            rouge_l_base=rouge_base["rougeL"][i],
            rouge_l_ft=rouge_ft["rougeL"][i],
            bertscore_base=bert_base[i],
            bertscore_ft=bert_ft[i],
            judge_accuracy_base=judge_base_scores[i]["accuracy"],
            judge_accuracy_ft=judge_ft_scores[i]["accuracy"],
            judge_tone_base=judge_base_scores[i]["tone"],
            judge_tone_ft=judge_ft_scores[i]["tone"],
            judge_completeness_base=judge_base_scores[i]["completeness"],
            judge_completeness_ft=judge_ft_scores[i]["completeness"],
            judge_overall_base=judge_base_scores[i]["overall"],
            judge_overall_ft=judge_ft_scores[i]["overall"],
            format_ok_base=fmt_base[i],
            format_ok_ft=fmt_ft[i],
            perplexity_base=ppl_base[i],
            perplexity_ft=ppl_ft[i],
        )
        results.append(r)

    # ------------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------------
    agg = aggregate(results, cfg.get("categories", []))

    logger.info("\n=== AGGREGATE RESULTS ===")
    logger.info("ROUGE-L    base=%.4f  ft=%.4f  Δ=+%.2f%%", agg.rouge_l_base, agg.rouge_l_ft, (agg.rouge_l_ft - agg.rouge_l_base) / max(agg.rouge_l_base, 1e-6) * 100)
    logger.info("BERTScore  base=%.4f  ft=%.4f  Δ=+%.2f%%", agg.bertscore_base, agg.bertscore_ft, (agg.bertscore_ft - agg.bertscore_base) / max(agg.bertscore_base, 1e-6) * 100)
    logger.info("Judge      base=%.2f   ft=%.2f   Δ=+%.2f", agg.judge_overall_base, agg.judge_overall_ft, agg.judge_overall_ft - agg.judge_overall_base)
    logger.info("Format%%   base=%.1f%%  ft=%.1f%%", agg.format_compliance_base * 100, agg.format_compliance_ft * 100)
    logger.info("Perplexity base=%.1f   ft=%.1f", agg.perplexity_base, agg.perplexity_ft)

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    # CSV
    rows = []
    for r in results:
        rows.append({
            "idx": r.idx, "category": r.category,
            "rouge_l_base": r.rouge_l_base, "rouge_l_ft": r.rouge_l_ft,
            "bertscore_base": r.bertscore_base, "bertscore_ft": r.bertscore_ft,
            "judge_overall_base": r.judge_overall_base, "judge_overall_ft": r.judge_overall_ft,
            "format_ok_base": r.format_ok_base, "format_ok_ft": r.format_ok_ft,
            "perplexity_base": r.perplexity_base, "perplexity_ft": r.perplexity_ft,
        })
    df = pd.DataFrame(rows)
    csv_path = Path(out_cfg["metrics_csv"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    logger.info("Metrics CSV → %s", csv_path)

    # Sample outputs JSON
    sample_idxs = random.sample(range(len(results)), min(out_cfg.get("num_sample_outputs", 10), len(results)))
    samples = []
    for idx in sample_idxs:
        r = results[idx]
        samples.append({
            "instruction": r.instruction,
            "reference": r.reference,
            "base_output": r.base_output,
            "ft_output": r.ft_output,
            "category": r.category,
        })
    with open(out_cfg["samples_json"], "w") as f:
        json.dump(samples, f, indent=2)

    # HTML report
    generate_html_report(agg, results, samples, out_cfg["report_html"])
    logger.info("HTML report → %s", out_cfg["report_html"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OLFET eval harness")
    parser.add_argument("--config", default="configs/eval_config.yaml")
    args = parser.parse_args()
    main(args.config)
