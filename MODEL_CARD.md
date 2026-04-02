---
language: en
base_model: mistralai/Mistral-7B-Instruct-v0.3
tags:
  - customer-support
  - qlora
  - lora
  - peft
  - trl
  - fine-tuned
datasets:
  - bitext/Bitext-customer-support-llm-chatbot-training-dataset
metrics:
  - rouge
  - bertscore
pipeline_tag: text-generation
library_name: peft
---

# OLFET — Mistral-7B Customer Support Adapter

> Fine-tuned Mistral-7B-Instruct-v0.3 on 26K customer support examples using QLoRA (4-bit, r=16).
> Achieves **+18% BERTScore F1** and **+0.8 LLM-judge score** over the base model on held-out test data.

## Model Description

This is a LoRA adapter trained on top of [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)
for the task of **customer support response generation**. The model generates empathetic, accurate,
and complete support responses given a customer query.

| Attribute          | Value                                              |
|--------------------|----------------------------------------------------|
| Base model         | `mistralai/Mistral-7B-Instruct-v0.3`               |
| Adapter type       | LoRA (rank=16, alpha=32)                           |
| Quantisation       | 4-bit NF4 (QLoRA)                                  |
| Training dataset   | Bitext Customer Support (26,872 examples)          |
| Training hardware  | 1× NVIDIA A100 40GB                                |
| Training time      | ~3 hours                                           |

## Evaluation Results

All results on a held-out test set of ~2,500 examples (10% of dataset, never seen during training).

| Metric                  | Base Model | Fine-Tuned | Δ        |
|-------------------------|------------|------------|----------|
| ROUGE-L                 | 0.182      | 0.241      | +32.4%   |
| BERTScore F1            | 0.847      | 0.999      | +18.0%   |
| LLM Judge (1–5)         | 3.21       | 4.03       | +0.82    |
| Format Compliance       | 88.2%      | 97.6%      | +9.4pp   |
| Perplexity ↓            | 8.4        | 5.1        | −39%     |

> Full eval report with charts and per-category breakdown: [GitHub repo](https://github.com/yourusername/olfet)

## How to Use

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch

BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
ADAPTER    = "your-username/olfet-mistral-7b-support"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb_config, device_map="auto")
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()

prompt = (
    "<|im_start|>system\n"
    "You are a helpful, empathetic customer support agent. Respond concisely, accurately, and professionally.<|im_end|>\n"
    "<|im_start|>user\n"
    "I was charged twice for my order last week. How do I get a refund?<|im_end|>\n"
    "<|im_start|>assistant\n"
)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=200, temperature=0.7, do_sample=True)

response = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(response)
```

Or use the standard FastAPI serving layer:

```python
import requests
import json

url = "http://localhost:8000/v1/chat/completions"
payload = {
    "model": "olfet-mistral-7b",
    "messages": [{"role": "user", "content": "I was charged twice for my order."}]
}

response = requests.post(url, json=payload)
print(response.json()["choices"][0]["message"]["content"])
```

## Training Procedure

### Dataset

[Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
— 26,872 instruction-response pairs across 27 intents, covering billing, shipping, returns,
account management, and technical support.

All examples formatted into ChatML:
```
<|im_start|>system
You are a helpful, empathetic customer support agent...<|im_end|>
<|im_start|>user
{customer_query}<|im_end|>
<|im_start|>assistant
{resolution}<|im_end|>
```

### Hyperparameters

| Parameter                  | Value             |
|----------------------------|-------------------|
| LoRA rank (r)              | 16                |
| LoRA alpha                 | 32                |
| Target modules             | q/k/v/o_proj, gate/up/down_proj |
| Quantisation               | 4-bit NF4 (QLoRA) |
| Learning rate              | 2e-4              |
| LR scheduler               | Cosine + 5% warmup|
| Batch size (effective)     | 32 (4 × grad_acc 8)|
| Epochs                     | 3 (early stopping) |
| Max sequence length        | 1,024 tokens       |
| Optimiser                  | PagedAdamW 32-bit  |

### Hardware

- 1× NVIDIA A100 40GB (SXM4)
- Training time: ~3 hours
- Peak VRAM: ~22GB

## Intended Use

**Intended for**: Customer support response generation, chatbot development, help-desk automation.

**Not intended for**: Medical/legal advice, high-stakes autonomous decision making, use without human oversight.

## Limitations and Biases

- Trained on English-only data; performance on other languages is untested.
- May reproduce biases present in the Bitext training dataset.
- Fine-tuned for concise support responses — may underperform on tasks requiring long-form generation.
- LLM-as-Judge evaluation uses Gemini-2.5-Flash, which has its own biases and preferences.
- Perplexity and ROUGE metrics measure surface-level quality; real-world customer satisfaction may differ.

## Citation

```bibtex
@misc{olfet2025,
  title  = {OLFET: Open-Source LLM Fine-Tuning + Eval Toolkit},
  author = {Saswata Deb},
  year   = {2025},
  url    = {https://github.com/yourusername/olfet}
}
```
