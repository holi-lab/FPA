#!/bin/bash
# ============================================================================
# eval.sh - Evaluation Script for HALOs (matches train.sh eval section)
# ============================================================================

# Determine script directory and move to HALOs
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../HALOs" || exit

# Load environment variables
if [ -f ".env" ]; then
    export $(grep -v '^#' .env | xargs)
fi

# Use the project .venv if it exists
PROJECT_VENV="$SCRIPT_DIR/../.venv"
if [ -d "$PROJECT_VENV" ]; then
    export PATH="$PROJECT_VENV/bin:$PATH"
fi

# ========== COMMAND LINE ARGUMENTS ==========
# Usage: ./eval.sh [CHECKPOINT] [NUM_SAMPLES] [DATASETS]
# Example: ./eval.sh outputs/ckpt/my-exp/FINAL 8
# Example: ./eval.sh outputs/ckpt/my-exp/FINAL 8 "gsm8k math500"
CHECKPOINT="${1:?usage: eval.sh <checkpoint dir or HF model id> [...]}"
NUM_SAMPLES_PER_PROMPT="${2:-8}"
EVAL_DATASETS="${3:-gsm8k math500 mathphard mathpeasy amc23 amc24 gaokao2023en olympiadbench aime2024 aime2025}"
echo "Args received: CHECKPOINT=$CHECKPOINT, NUM_SAMPLES=$NUM_SAMPLES_PER_PROMPT"
echo "Datasets: $EVAL_DATASETS"

# ========== EVALUATION CONFIGURATION (from train.sh) ==========

# Hardware configuration
GPU_DEVICES="${GPU_DEVICES:-0}"  # Comma-separated GPU IDs (override via env)
GPU_COUNT=$(echo ${GPU_DEVICES} | tr -cd ',' | wc -c)
GPU_COUNT=$((GPU_COUNT + 1))  # Count is commas + 1

# Evaluation parameters (same as train.sh)
MAX_TOKENS="${MAX_TOKENS:-2048}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
TEMPERATURE=0.7

# ========== ENVIRONMENT SETUP ==========
export CUDA_VISIBLE_DEVICES=${GPU_DEVICES}
export HF_DATASETS_OFFLINE=0
export HF_HUB_OFFLINE=0

# ========== UNIFIED EVALUATION (exact same as train.sh) ==========
echo ""
echo "============================================================"
echo "Starting Unified Evaluation Pipeline"
echo "============================================================"
echo "Checkpoint: ${CHECKPOINT}"
echo "Datasets: ${EVAL_DATASETS}"
echo "Samples per prompt: ${NUM_SAMPLES_PER_PROMPT}"
echo "============================================================"

python eval.py "${CHECKPOINT}" \
    --datasets ${EVAL_DATASETS} \
    --gpu_count ${GPU_COUNT} \
    --num_samples ${NUM_SAMPLES_PER_PROMPT} \
    --temperature ${TEMPERATURE} \
    --max_tokens ${MAX_TOKENS} \
    --max_model_len ${MAX_MODEL_LEN} \
    --use_chat_template

# EVAL_DATASETS="amc23 amc24 aime2024 aime2025 aime2026"
# NUM_SAMPLES_PER_PROMPT=32
# python eval.py "${CHECKPOINT}" \
#     --datasets ${EVAL_DATASETS} \
#     --gpu_count ${GPU_COUNT} \
#     --num_samples ${NUM_SAMPLES_PER_PROMPT} \
#     --temperature ${TEMPERATURE} \
#     --max_tokens ${MAX_TOKENS} \
#     --max_model_len ${MAX_MODEL_LEN} \
#     --use_chat_template

echo ""
echo "============================================================"
echo "Evaluation Complete!"
echo "============================================================"
