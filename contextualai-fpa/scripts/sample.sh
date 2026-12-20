#!/bin/bash
# ============================================================================
# sample.sh - Sample from Training Sets and Score
# ============================================================================
# This script samples from GSM8K and MATH train sets n times and scores them.
# Usage: ./sample.sh [CHECKPOINT_OR_BASE_MODEL] [NUM_SAMPLES] [LORA_PATH] [USE_CHAT_TEMPLATE]
# Example: ./sample.sh Qwen/Qwen2.5-Math-7B 8 "" true
# Example (LoRA): ./sample.sh Qwen/Qwen2.5-Math-7B 8 outputs/my-exp/step_1000 false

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
# Usage: ./sample.sh [MODEL_PATH] [NUM_SAMPLES] [LORA_PATH] [USE_CHAT_TEMPLATE]
MODEL_PATH="${1:-Qwen/Qwen2.5-Math-7B}"  # $1: model path
NUM_SAMPLES="${2:-8}"                     # $2: number of samples per prompt (default: 8)
LORA_PATH="${3:-}"                        # $3: optional LoRA adapter path
USE_CHAT_TEMPLATE="${4:-false}"           # $4: use chat template (true/false, default: false)

echo "Args received: MODEL=$MODEL_PATH, NUM_SAMPLES=$NUM_SAMPLES, CHAT_TEMPLATE=$USE_CHAT_TEMPLATE"
if [ -n "$LORA_PATH" ]; then
    echo "LoRA Path: $LORA_PATH"
fi

# ========== SAMPLING PARAMETERS ==========
GPU_DEVICES="${GPU_DEVICES:-0}"  # Comma-separated GPU IDs (override via env)
GPU_COUNT=$(( $(echo "${GPU_DEVICES}" | tr -cd ',' | wc -c) + 1 ))
GPU_MEMORY_UTILIZATION=0.8  # Maximize GPU memory usage
TEMPERATURE=0.7
MAX_TOKENS=2048
MAX_MODEL_LEN=4096
MAX_NUM_SEQS=500

# Datasets to sample from (these are train sets)
TRAIN_DATASETS="hendrycks_MATH"

# Output directory
if [ -n "$LORA_PATH" ]; then
    # Extract experiment name and checkpoint from LoRA path
    EXP_NAME=$(basename $(dirname "$LORA_PATH"))
    CKPT_NAME=$(basename "$LORA_PATH")
    OUTPUT_DIR="../outputs/solved/${EXP_NAME}/${CKPT_NAME}/train_samples"
else
    # Use model name for base model
    MODEL_BASENAME=$(basename "$MODEL_PATH")
    OUTPUT_DIR="../outputs/solved/${MODEL_BASENAME}/train_samples"
fi

mkdir -p "$OUTPUT_DIR"

# ========== ENVIRONMENT SETUP ==========
export CUDA_VISIBLE_DEVICES=${GPU_DEVICES}
export HF_DATASETS_OFFLINE=0
export HF_HUB_OFFLINE=0

echo "============================================================"
echo "Training Set Sampling Pipeline"
echo "============================================================"
echo "Model: ${MODEL_PATH}"
if [ -n "$LORA_PATH" ]; then
    echo "LoRA Adapter: ${LORA_PATH}"
fi
echo "Output dir: ${OUTPUT_DIR}"
echo "Datasets: ${TRAIN_DATASETS}"
echo "Samples per prompt: ${NUM_SAMPLES}"
echo "Temperature: ${TEMPERATURE}"
echo "============================================================"
echo ""

# ========== SAMPLING LOOP ==========
for dataset in $TRAIN_DATASETS; do
    echo "============================================================"
    echo "Sampling from: ${dataset} (train split)"
    echo "============================================================"
    
    OUTPUT_FILE="${OUTPUT_DIR}/${dataset}_train_samples.json"
    SCORE_FILE="${OUTPUT_DIR}/${dataset}_train_score.json"
    
    # Build the command for sample.py
    CMD="python -m train.sample ${MODEL_PATH}"
    CMD="$CMD --datasets ${dataset}"
    CMD="$CMD --output_file ${OUTPUT_FILE}"
    CMD="$CMD --gpu_count ${GPU_COUNT}"
    CMD="$CMD --num_samples_per_prompt ${NUM_SAMPLES}"
    CMD="$CMD --temperature ${TEMPERATURE}"
    CMD="$CMD --max_tokens ${MAX_TOKENS}"
    CMD="$CMD --max_model_len ${MAX_MODEL_LEN}"
    CMD="$CMD --engine_max_seqs ${MAX_NUM_SEQS}"
    CMD="$CMD --split train"
    CMD="$CMD --mode math"
    if [ "$USE_CHAT_TEMPLATE" = "true" ]; then
        CMD="$CMD --use_chat_template"
    fi
    
    if [ -n "$LORA_PATH" ]; then
        CMD="$CMD --lora_path ${LORA_PATH}"
    fi
    
    echo "Running: $CMD"
    eval $CMD
    
    # Check if sampling succeeded
    if [ $? -eq 0 ] && [ -f "$OUTPUT_FILE" ]; then
        echo ""
        echo "Sampling complete. Output saved to: ${OUTPUT_FILE}"
        echo ""
        
        # ========== SCORING ==========
        echo "------------------------------------------------------------"
        echo "Scoring ${dataset} train samples..."
        echo "------------------------------------------------------------"
        
        # Run scoring using Python directly
        python -c "
import json
from score import generate_accuracy_report

# Load samples
with open('${OUTPUT_FILE}', 'r', encoding='utf-8') as f:
    samples = json.load(f)

# Run scoring
results = generate_accuracy_report(
    samples=samples,
    is_mcq=False,
    max_k=${NUM_SAMPLES},
    skip_equiv=False,
    max_distinct_answers=20,
    show_progress=True
)

# Save results
with open('${SCORE_FILE}', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# Print summary
print('\n${dataset} Train Set Results:')
pass_at_k = results.get('pass_at_k', {})
print(f\"  Pass@1: {pass_at_k.get(1, pass_at_k.get('1', 'N/A'))}%\")
print(f\"  Pass@${NUM_SAMPLES}: {pass_at_k.get(${NUM_SAMPLES}, pass_at_k.get('${NUM_SAMPLES}', 'N/A'))}%\")
print(f\"  Majority Vote: {results.get('majority_vote', {}).get('percentage', 'N/A')}%\")
print(f\"  Score saved to: ${SCORE_FILE}\")
"
        
    else
        echo "ERROR: Sampling failed for ${dataset}"
    fi
    
    echo ""
done

# ========== SUMMARY ==========
echo "============================================================"
echo "Training Set Sampling Complete!"
echo "============================================================"
echo "All results saved to: ${OUTPUT_DIR}"
echo ""
echo "Summary files:"
for dataset in $TRAIN_DATASETS; do
    SCORE_FILE="${OUTPUT_DIR}/${dataset}_train_score.json"
    if [ -f "$SCORE_FILE" ]; then
        echo "  - ${dataset}: ${SCORE_FILE}"
    fi
done
echo "============================================================"
