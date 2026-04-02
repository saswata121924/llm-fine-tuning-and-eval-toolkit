#!/usr/bin/env bash
# scripts/run_pipeline.sh
# OLFET — End-to-end pipeline launcher (FR-01: single script execution)
#
# Usage:
#   bash scripts/run_pipeline.sh [--skip-data] [--skip-train] [--skip-eval]
#
# Environment variables:
#   WANDB_API_KEY   — Required for W&B logging
#   HF_TOKEN        — Required for pushing to Hugging Face Hub
#   GEMINI_API_KEY  — Required for LLM-as-Judge eval step

set -euo pipefail

# ── Defaults ──────────────────────────────────────────────────────────────
SKIP_DATA=false
SKIP_TRAIN=false
SKIP_EVAL=false
TRAINING_CONFIG="configs/training_config.yaml"
LORA_CONFIG="configs/lora_config.yaml"
EVAL_CONFIG="configs/eval_config.yaml"

# ── Argument parsing ───────────────────────────────────────────────────────
for arg in "$@"; do
  case $arg in
    --skip-data)  SKIP_DATA=true ;;
    --skip-train) SKIP_TRAIN=true ;;
    --skip-eval)  SKIP_EVAL=true ;;
    *) echo "Unknown argument: $arg"; exit 1 ;;
  esac
done

# ── Banner ─────────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║   OLFET — Open-Source LLM Fine-Tuning + Eval Toolkit        ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# ── Environment checks ─────────────────────────────────────────────────────
echo "▶ Checking environment ..."

if [ -z "${WANDB_API_KEY:-}" ]; then
  echo "  ⚠  WANDB_API_KEY not set — W&B logging will be disabled"
fi

if [ -z "${GEMINI_API_KEY:-}" ]; then
  echo "  ⚠  GEMINI_API_KEY not set — LLM-as-Judge eval will be skipped"
fi

python -c "import torch; assert torch.cuda.is_available(), 'No GPU found!'" || {
  echo "  ❌ CUDA not available. Training requires at least one GPU."
  exit 1
}

GPU_MEM=$(python -c "import torch; print(torch.cuda.get_device_properties(0).total_memory // 1e9, 'GB')")
echo "  ✅ GPU detected: $(python -c "import torch; print(torch.cuda.get_device_name(0))") — ${GPU_MEM}"

# ── Stage 1: Data Preparation ─────────────────────────────────────────────
if [ "$SKIP_DATA" = false ]; then
  echo ""
  echo "═══════════════════════════════════════════"
  echo "  Stage 1 / 4 — Data Preparation"
  echo "═══════════════════════════════════════════"
  python data/prepare_dataset.py --config "$TRAINING_CONFIG"
  echo "  ✅ Data preparation complete"
else
  echo "  ⏭  Skipping data preparation (--skip-data)"
fi

# ── Stage 2: Fine-Tuning ───────────────────────────────────────────────────
if [ "$SKIP_TRAIN" = false ]; then
  echo ""
  echo "═══════════════════════════════════════════"
  echo "  Stage 2 / 4 — Fine-Tuning (QLoRA)"
  echo "═══════════════════════════════════════════"
  python train/train.py \
    --training-config "$TRAINING_CONFIG" \
    --lora-config "$LORA_CONFIG"
  echo "  ✅ Training complete"
else
  echo "  ⏭  Skipping training (--skip-train)"
fi

# ── Stage 3: Evaluation ────────────────────────────────────────────────────
if [ "$SKIP_EVAL" = false ]; then
  echo ""
  echo "═══════════════════════════════════════════"
  echo "  Stage 3 / 4 — Evaluation Harness"
  echo "═══════════════════════════════════════════"
  python eval/run_eval.py --config "$EVAL_CONFIG"
  echo "  ✅ Evaluation complete — report at eval/report.html"
else
  echo "  ⏭  Skipping evaluation (--skip-eval)"
fi

# ── Stage 4: Serving ───────────────────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════"
echo "  Stage 4 / 4 — Inference Server"
echo "═══════════════════════════════════════════"
echo ""
echo "  To start the inference server, run:"
echo ""
echo "    python serve/launch.py --config $EVAL_CONFIG"
echo ""
echo "  API docs: http://localhost:8000/docs"
echo "  Health:   http://localhost:8000/health"

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║   ✅  Pipeline complete!                                     ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
