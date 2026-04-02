"""
eval/metrics.py
OLFET — Evaluation Metrics

Implements all 5 evaluation metrics:
1. ROUGE-L (lexical overlap)
2. BERTScore F1 (semantic similarity)
3. LLM-as-Judge (GPT-4o-mini, 3 criteria)
4. Format compliance (regex + length checks)
5. Perplexity (model confidence)
"""

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SampleResult:
    """Per-sample evaluation result."""
    idx: int
    category: str
    instruction: str
    reference: str
    base_output: str
    ft_output: str

    # Metric scores (base / fine-tuned)
    rouge_l_base: float = 0.0
    rouge_l_ft: float = 0.0

    bertscore_base: float = 0.0
    bertscore_ft: float = 0.0

    judge_accuracy_base: float = 0.0
    judge_accuracy_ft: float = 0.0
    judge_tone_base: float = 0.0
    judge_tone_ft: float = 0.0
    judge_completeness_base: float = 0.0
    judge_completeness_ft: float = 0.0
    judge_overall_base: float = 0.0
    judge_overall_ft: float = 0.0

    format_ok_base: bool = True
    format_ok_ft: bool = True

    perplexity_base: float = 0.0
    perplexity_ft: float = 0.0


@dataclass
class AggregateMetrics:
    """Aggregated metrics across the test set."""
    n_samples: int = 0

    rouge_l_base: float = 0.0
    rouge_l_ft: float = 0.0

    bertscore_base: float = 0.0
    bertscore_ft: float = 0.0

    judge_overall_base: float = 0.0
    judge_overall_ft: float = 0.0

    format_compliance_base: float = 0.0
    format_compliance_ft: float = 0.0

    perplexity_base: float = 0.0
    perplexity_ft: float = 0.0

    # Per-category breakdown
    category_scores: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 1. ROUGE
# ---------------------------------------------------------------------------

def compute_rouge(predictions: list[str], references: list[str]) -> dict[str, list[float]]:
    """Return per-sample ROUGE scores as lists."""
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    results = {"rouge1": [], "rouge2": [], "rougeL": []}
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        for k in results:
            results[k].append(scores[k].fmeasure)
    return results


# ---------------------------------------------------------------------------
# 2. BERTScore
# ---------------------------------------------------------------------------

def compute_bertscore(
    predictions: list[str],
    references: list[str],
    model_type: str = "microsoft/deberta-xlarge-mnli",
    batch_size: int = 16,
) -> list[float]:
    """Return per-sample BERTScore F1."""
    from bert_score import score as bert_score_fn
    _, _, F1 = bert_score_fn(
        predictions,
        references,
        model_type=model_type,
        lang="en",
        batch_size=batch_size,
        verbose=False,
    )
    return F1.tolist()


# ---------------------------------------------------------------------------
# 3. LLM-as-Judge
# ---------------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator of customer support responses.
Rate the given response on the following criteria, each on a scale of 1–5:

- accuracy: Does the response correctly address the customer's issue? (1=completely wrong, 5=perfectly accurate)
- tone: Is the response appropriately empathetic and professional? (1=inappropriate, 5=excellent tone)
- completeness: Does it provide all the information the customer needs? (1=missing critical info, 5=fully complete)

Respond ONLY with a JSON object. Example:
{"accuracy": 4, "tone": 5, "completeness": 3}
Do not include any other text."""

JUDGE_USER_TEMPLATE = """Customer query:
{query}

Support response to evaluate:
{response}"""


async def _judge_single(
    client: genai.Client,
    query: str,
    response: str,
    model: str,
    semaphore: asyncio.Semaphore,
) -> dict[str, float]:
    async with semaphore:
        try:
            response_obj = await client.aio.models.generate_content(
                model=model,
                contents=JUDGE_USER_TEMPLATE.format(query=query, response=response),
                config=types.GenerateContentConfig(
                    system_instruction=JUDGE_SYSTEM_PROMPT,
                    temperature=0.0,
                    max_output_tokens=60,
                    response_mime_type="application/json",
                ),
            )
            raw = response_obj.text
            scores = json.loads(raw)
            return {
                "accuracy": float(scores.get("accuracy", 3)),
                "tone": float(scores.get("tone", 3)),
                "completeness": float(scores.get("completeness", 3)),
                "overall": np.mean([
                    scores.get("accuracy", 3),
                    scores.get("tone", 3),
                    scores.get("completeness", 3),
                ]),
            }
        except Exception as e:
            logger.warning("Judge error: %s", e)
            return {"accuracy": 3.0, "tone": 3.0, "completeness": 3.0, "overall": 3.0}


async def compute_llm_judge_async(
    queries: list[str],
    responses: list[str],
    model: str = "gemini-2.5-flash",
    max_concurrent: int = 10,
) -> list[dict[str, float]]:
    client = genai.Client()
    semaphore = asyncio.Semaphore(max_concurrent)
    tasks = [
        _judge_single(client, q, r, model, semaphore)
        for q, r in zip(queries, responses)
    ]
    return await asyncio.gather(*tasks)


def compute_llm_judge(
    queries: list[str],
    responses: list[str],
    model: str = "gemini-2.5-flash",
    max_concurrent: int = 10,
) -> list[dict[str, float]]:
    return asyncio.run(
        compute_llm_judge_async(queries, responses, model, max_concurrent)
    )


# ---------------------------------------------------------------------------
# 4. Format compliance
# ---------------------------------------------------------------------------

def check_format_compliance(
    responses: list[str],
    checks: list[dict],
) -> list[bool]:
    """Return per-sample boolean: True if response passes all format checks."""
    results = []
    for resp in responses:
        ok = True
        for chk in checks:
            name = chk.get("name", "")
            if "pattern" in chk:
                match = bool(re.search(chk["pattern"], resp))
                if chk.get("should_not_match", False) and match:
                    ok = False
                    break
                if not chk.get("should_not_match", False) and not match:
                    ok = False
                    break
            if "min_words" in chk or "max_words" in chk:
                wc = len(resp.split())
                if "min_words" in chk and wc < chk["min_words"]:
                    ok = False
                    break
                if "max_words" in chk and wc > chk["max_words"]:
                    ok = False
                    break
        results.append(ok)
    return results


# ---------------------------------------------------------------------------
# 5. Perplexity
# ---------------------------------------------------------------------------

def compute_perplexity(
    model,
    tokenizer,
    texts: list[str],
    stride: int = 512,
    device: str = "cuda",
) -> list[float]:
    """
    Compute per-sample perplexity using a sliding-window approach.
    Works on both base and PEFT models.
    """
    import torch

    model.eval()
    perplexities = []

    with torch.no_grad():
        for text in texts:
            encodings = tokenizer(text, return_tensors="pt")
            input_ids = encodings["input_ids"].to(device)
            seq_len = input_ids.size(1)

            nlls = []
            prev_end = 0
            for begin in range(0, seq_len, stride):
                end = min(begin + stride, seq_len)
                target_len = end - prev_end
                input_chunk = input_ids[:, begin:end]
                target_chunk = input_ids[:, begin:end].clone()
                target_chunk[:, :-target_len] = -100  # mask non-target tokens

                outputs = model(input_chunk, labels=target_chunk)
                nlls.append(outputs.loss * target_len)
                prev_end = end

            ppl = torch.exp(torch.stack(nlls).sum() / seq_len).item()
            perplexities.append(ppl)

    return perplexities
