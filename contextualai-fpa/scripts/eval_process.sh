#!/bin/bash
# ============================================================================
# eval_process.sh - Evaluate All Training Checkpoints (including intermediate)
# ============================================================================
# This script evaluates all checkpoints in a training output directory:
# - Intermediate checkpoints (LoRA adapters): step_XXX folders
# - Final checkpoint (merged model): FINAL folder
#
# Usage:
#   ./eval_process.sh <base_model> <experiment_dir> [gpu_count] [datasets]
#
# Example:
#   ./eval_process.sh Qwen/Qwen2.5-Math-7B outputs/my-experiment 4 "gsm8k math500"

set -e

# Determine script directory and move to HALOs
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../HALOs" || exit

# Load environment variables
if [ -f ".env" ]; then
    export $(grep -v '^#' .env | xargs)
fi

# Force use of local .venv if it exists
PROJECT_VENV="$SCRIPT_DIR/../.venv"
if [ -d "$PROJECT_VENV" ]; then
    export PATH="$PROJECT_VENV/bin:$PATH"
fi

# ========== ARGUMENTS ==========
BASE_MODEL="${1:?Error: Base model path required (e.g., Qwen/Qwen2.5-Math-7B)}"
EXPERIMENT_DIR="${2:?Error: Experiment directory required (e.g., outputs/my-experiment)}"
GPU_COUNT="${3:-1}"
DATASETS="${4:-gsm8k math500}"

# ========== INFERENCE PARAMETERS ==========
MAX_TOKENS=4096
MAX_MODEL_LEN=8192
TEMPERATURE=0.7
NUM_SAMPLES=8

# ========== ENVIRONMENT SETUP ==========
export HF_DATASETS_OFFLINE=0
export HF_HUB_OFFLINE=0

# ============================================================================
# MAIN SCRIPT
# ============================================================================

echo "============================================================"
echo "HALOs Training Process Evaluation"
echo "============================================================"
echo "Base Model: ${BASE_MODEL}"
echo "Experiment Dir: ${EXPERIMENT_DIR}"
echo "GPUs: ${GPU_COUNT}"
echo "Datasets: ${DATASETS}"
echo "Samples per prompt: ${NUM_SAMPLES}"
echo "============================================================"

# Check if experiment directory exists
if [ ! -d "${EXPERIMENT_DIR}" ]; then
    echo "Error: Experiment directory not found: ${EXPERIMENT_DIR}"
    exit 1
fi

# Get experiment name from directory
EXP_NAME=$(basename "${EXPERIMENT_DIR}")

# Find all checkpoint directories
# These are typically: step_1000, step_2000, ..., FINAL
CHECKPOINTS=()

# Find step_* directories (intermediate LoRA checkpoints)
while IFS= read -r -d '' ckpt; do
    CHECKPOINTS+=("$ckpt")
done < <(find "${EXPERIMENT_DIR}" -maxdepth 1 -type d -name "step_*" -print0 | sort -zV)

# Check for FINAL directory (merged model)
if [ -d "${EXPERIMENT_DIR}/FINAL" ]; then
    CHECKPOINTS+=("${EXPERIMENT_DIR}/FINAL")
fi

if [ ${#CHECKPOINTS[@]} -eq 0 ]; then
    echo "No checkpoints found in ${EXPERIMENT_DIR}"
    echo "Looking for: step_* directories or FINAL directory"
    exit 1
fi

echo ""
echo "Found ${#CHECKPOINTS[@]} checkpoint(s):"
for ckpt in "${CHECKPOINTS[@]}"; do
    echo "  - $(basename "$ckpt")"
done
echo ""

# Create summary directory
# Create summary directory in solved/EXP_NAME
SUMMARY_DIR="../outputs/solved/${EXP_NAME}/eval_summary"
mkdir -p "${SUMMARY_DIR}"

# Track all results for final summary
declare -A ALL_RESULTS

# Evaluate each checkpoint
for CKPT_PATH in "${CHECKPOINTS[@]}"; do
    CKPT_NAME=$(basename "${CKPT_PATH}")
    
    echo ""
    echo "============================================================"
    echo "Evaluating: ${CKPT_NAME}"
    echo "============================================================"
    
    # Determine if this is a LoRA checkpoint or merged model
    if [ "${CKPT_NAME}" = "FINAL" ]; then
        # FINAL is a merged model, evaluate directly
        echo "Type: Merged Model"
        OUTPUT_DIR="../outputs/solved/${EXP_NAME}/${CKPT_NAME}"
        
        python eval.py "${CKPT_PATH}" \
            --datasets ${DATASETS} \
            --gpu_count ${GPU_COUNT} \
            --num_samples ${NUM_SAMPLES} \
            --temperature ${TEMPERATURE} \
            --max_tokens ${MAX_TOKENS} \
            --max_model_len ${MAX_MODEL_LEN} \
            --output_dir "${OUTPUT_DIR}" \
            --use_chat_template
    else
        # Intermediate checkpoint is a LoRA adapter
        echo "Type: LoRA Adapter"
        OUTPUT_DIR="../outputs/solved/${EXP_NAME}/${CKPT_NAME}"
        
        python eval.py \
            --base_model "${BASE_MODEL}" \
            --lora_path "${CKPT_PATH}" \
            --datasets ${DATASETS} \
            --gpu_count ${GPU_COUNT} \
            --num_samples ${NUM_SAMPLES} \
            --temperature ${TEMPERATURE} \
            --max_tokens ${MAX_TOKENS} \
            --max_model_len ${MAX_MODEL_LEN} \
            --output_dir "${OUTPUT_DIR}" \
            --use_chat_template
    fi
    
    # Copy summary to consolidated location
    if [ -f "${OUTPUT_DIR}/summary.json" ]; then
        cp "${OUTPUT_DIR}/summary.json" "${SUMMARY_DIR}/${CKPT_NAME}_summary.json"
    fi
done

# ============================================================================
# Generate consolidated summary
# ============================================================================
echo ""
echo "============================================================"
echo "Generating Consolidated Summary"
echo "============================================================"

# Create a Python script to consolidate results
python3 << 'PYTHON_SCRIPT'
import json
import os
from pathlib import Path

summary_dir = Path(os.environ.get('SUMMARY_DIR', 'eval_summary'))
exp_name = os.environ.get('EXP_NAME', 'experiment')

all_summaries = {}
checkpoint_order = []

# Read all summary files
for summary_file in sorted(summary_dir.glob('*_summary.json')):
    ckpt_name = summary_file.stem.replace('_summary', '')
    checkpoint_order.append(ckpt_name)
    
    with open(summary_file, 'r') as f:
        all_summaries[ckpt_name] = json.load(f)

# Create consolidated summary
consolidated = {
    'experiment': exp_name,
    'checkpoints': checkpoint_order,
    'results': {}
}

# Extract scores for each checkpoint
for ckpt_name in checkpoint_order:
    summary = all_summaries.get(ckpt_name, {})
    scores = summary.get('scores', {})
    
    consolidated['results'][ckpt_name] = {}
    for dataset, score_data in scores.items():
        if 'error' in score_data:
            consolidated['results'][ckpt_name][dataset] = {'error': score_data['error']}
        else:
            passk = score_data.get('pass_at_k', {})
            consolidated['results'][ckpt_name][dataset] = {
                'pass@1': passk.get(1, passk.get('1', None)),
                'pass@8': passk.get(8, passk.get('8', None)),
                'majority_vote': score_data.get('majority_vote', {}).get('percentage', None)
            }

# Save consolidated summary
output_file = summary_dir / 'consolidated_summary.json'
with open(output_file, 'w') as f:
    json.dump(consolidated, f, indent=2)

print(f"Consolidated summary saved to: {output_file}")

# Print table
print("\n" + "=" * 70)
print("EVALUATION RESULTS ACROSS CHECKPOINTS")
print("=" * 70)

# Get all datasets
all_datasets = set()
for ckpt_results in consolidated['results'].values():
    all_datasets.update(ckpt_results.keys())
all_datasets = sorted(all_datasets)

# Print header
header = f"{'Checkpoint':<15}"
for ds in all_datasets:
    header += f" {ds:<12}"
print(header)
print("-" * 70)

# Print each checkpoint
for ckpt_name in checkpoint_order:
    row = f"{ckpt_name:<15}"
    ckpt_results = consolidated['results'].get(ckpt_name, {})
    for ds in all_datasets:
        ds_result = ckpt_results.get(ds, {})
        if 'error' in ds_result:
            row += f" {'ERROR':<12}"
        else:
            p1 = ds_result.get('pass@1')
            row += f" {p1 if p1 else 'N/A':<12}"
    print(row)

print("=" * 70)
PYTHON_SCRIPT

echo ""
echo "============================================================"
echo "Evaluation Complete!"
echo "============================================================"
echo "Individual results: ../outputs/solved/${EXP_NAME}/"
echo "Consolidated summary: ${SUMMARY_DIR}/consolidated_summary.json"
echo "============================================================"
