"""
serve/app.py
OLFET — Stage 4: FastAPI Serving Layer

API endpoints for the fine-tuned model.
Loads LoRA adapter via PEFT on top of quantised base model.

Endpoints:
  POST /v1/chat/completions   — Standard inference chat (streaming supported)
  POST /v1/completions        — Raw completion
  GET  /v1/models             — List loaded adapters

Usage:
    uvicorn serve.app:app --host 0.0.0.0 --port 8000

Or via the launcher:
    python serve/launch.py
"""

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

import torch
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from peft import PeftModel
from pydantic import BaseModel, Field
from starlette.responses import Response
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer
from threading import Thread

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global model state
# ---------------------------------------------------------------------------
_model = None
_tokenizer = None
_config = None
_model_info = {}


def load_config(path: str = "configs/eval_config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _load_models(cfg: dict):
    global _model, _tokenizer, _model_info

    model_id = cfg["models"]["base_model_id"]
    adapter_path = cfg["models"].get("adapter_path", "./checkpoints/final_adapter")

    logger.info("Loading tokenizer: %s", model_id)
    _tokenizer = AutoTokenizer.from_pretrained(model_id)
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    logger.info("Loading base model: %s", model_id)
    base = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb_config, device_map="auto"
    )

    if os.path.exists(adapter_path):
        logger.info("Loading LoRA adapter: %s", adapter_path)
        _model = PeftModel.from_pretrained(base, adapter_path)
    else:
        logger.warning("Adapter path %s not found — serving base model only", adapter_path)
        _model = base

    _model.eval()

    _model_info = {
        "base_model": model_id,
        "adapter": adapter_path if os.path.exists(adapter_path) else None,
        "device": str(next(_model.parameters()).device),
    }
    logger.info("Model ready: %s", _model_info)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _config
    _config = load_config(os.getenv("OLFET_CONFIG", "configs/eval_config.yaml"))
    _load_models(_config)
    yield
    logger.info("Shutting down ...")


app = FastAPI(
    title="OLFET Inference API",
    description="OpenAI-compatible API for OLFET fine-tuned model",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas (OpenAI-compatible)
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "olfet-mistral-7b"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=256, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stream: bool = False
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=2.0)


class CompletionRequest(BaseModel):
    model: str = "olfet-mistral-7b"
    prompt: str
    max_tokens: int = Field(default=256, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stream: bool = False


# ---------------------------------------------------------------------------
# ChatML formatter
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a helpful, empathetic customer support agent. "
    "Respond concisely, accurately, and professionally."
)


def messages_to_chatml(messages: list[ChatMessage]) -> str:
    parts = []
    has_system = any(m.role == "system" for m in messages)
    if not has_system:
        parts.append(f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>")

    for msg in messages:
        parts.append(f"<|im_start|>{msg.role}\n{msg.content}<|im_end|>")

    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Generation helpers
# ---------------------------------------------------------------------------

def _generate(
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
) -> str:
    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    input_ids = inputs["input_ids"].to(next(_model.parameters()).device)

    start = time.time()
    with torch.no_grad():
        output_ids = _model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 0 else None,
            top_p=top_p,
            do_sample=temperature > 0,
            repetition_penalty=repetition_penalty,
            pad_token_id=_tokenizer.pad_token_id,
        )

    latency = time.time() - start
    new_tokens = output_ids[0, input_ids.shape[1]:]

    return _tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), latency, len(new_tokens)


async def _stream_generate(
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
) -> AsyncGenerator[str, None]:
    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    input_ids = inputs["input_ids"].to(next(_model.parameters()).device)

    streamer = TextIteratorStreamer(
        _tokenizer, skip_prompt=True, skip_special_tokens=True
    )

    gen_kwargs = dict(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature if temperature > 0 else None,
        top_p=top_p,
        do_sample=temperature > 0,
        repetition_penalty=repetition_penalty,
        pad_token_id=_tokenizer.pad_token_id,
        streamer=streamer,
    )

    thread = Thread(target=_model.generate, kwargs=gen_kwargs)
    thread.start()

    for text in streamer:
        yield text

    thread.join()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "model": _model_info}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{
            "id": "olfet-mistral-7b",
            "object": "model",
            "created": int(time.time()),
            "owned_by": "olfet",
            **_model_info,
        }]
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    prompt = messages_to_chatml(request.messages)

    if request.stream:
        async def event_stream():
            async for token in _stream_generate(
                prompt, request.max_tokens, request.temperature,
                request.top_p, request.repetition_penalty,
            ):
                import json as _json
                chunk = {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion.chunk",
                    "model": request.model,
                    "choices": [{"delta": {"content": token}, "index": 0, "finish_reason": None}],
                }
                yield f"data: {_json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    content, latency, n_tokens = _generate(
        prompt, request.max_tokens, request.temperature,
        request.top_p, request.repetition_penalty,
    )

    return {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": len(_tokenizer.encode(prompt)),
            "completion_tokens": n_tokens,
            "total_tokens": len(_tokenizer.encode(prompt)) + n_tokens,
        },
        "x_latency_seconds": round(latency, 3),
    }


@app.post("/v1/completions")
async def completions(request: CompletionRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    text, latency, n_tokens = _generate(
        request.prompt, request.max_tokens, request.temperature,
    )

    return {
        "id": f"cmpl-{int(time.time())}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [{"text": text, "index": 0, "finish_reason": "stop"}],
        "usage": {"completion_tokens": n_tokens},
        "x_latency_seconds": round(latency, 3),
    }
