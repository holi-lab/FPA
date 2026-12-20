#!/bin/bash
# ============================================================================
# train.sh - Training + Unified Evaluation Script for HALOs
# ============================================================================

find_free_port() {
    local port
    while true; do
        # Generate a random port number between 29500 and 29510
        port=$(shuf -i 29500-29510 -n 1)
        # Check if the port is in use
        if ! netstat -tuln | grep -q ":$port "; then
            echo "$port"
            break
        fi
    done
}
FREE_PORT=$(find_free_port)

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
# Usage: ./train.sh [LOSS] [LEARNING_RATE] [FPA_LAMBDA]
# Example: ./train.sh fpa 5e-6 1
LOSS="${1:-fpa}"              # $1: loss config name under HALOs/config/loss
LEARNING_RATE="${2:-5e-6}"    # $2: learning rate

echo "Args received: LOSS=$LOSS, LR=$LEARNING_RATE"

# ========== HYPERPARAMETERS ==========
# Model configuration
MODEL_NAME="Qwen/Qwen2.5-Math-7B"
BETA=0.1
USE_PEFT=false

# Training configuration
BATCH_SIZE=16                 # per optimizer micro-step, summed over GPUs
GRAD_ACCUM_STEPS=4            # effective batch size = BATCH_SIZE * GRAD_ACCUM_STEPS = 64
EVAL_BATCH_SIZE=32
N_EPOCHS=3
EVAL_EVERY=10000
ENABLE_INTERMEDIATE_CHECKPOINTS=true
LOSSLAMBDA="${3:-1}"          # $3: FPA extrapolation strength (loss.fpa_lambda)

# Hardware configuration
GPU_DEVICES="${GPU_DEVICES:-0}"  # Comma-separated GPU IDs (override via env)

# Dataset configuration
DATASETS="${DATASETS:-[data/hendrycks_MATH_train_samples_pairwise_feedback.json]}"   # relative to HALOs/
CACHE_DIR="../outputs/ckpt"

# Evaluation configuration
EVAL_DATASETS="gsm8k math500 aime2024 amc23 gaokao2023en olympiadbench"  # Datasets for eval.py
NUM_SAMPLES_PER_PROMPT=8
MAX_TOKENS=2048
MAX_MODEL_LEN=4096
TEMPERATURE=0.7

# Output naming
EXP_NAME="qwen-math-${LOSS}-${LOSSLAMBDA}-${LEARNING_RATE}_MATH_BIN"

# ========== ENVIRONMENT SETUP ==========
export CUDA_VISIBLE_DEVICES=${GPU_DEVICES}
export MODEL_PATH=${MODEL_NAME}
export CKPT=${CACHE_DIR}/${EXP_NAME}/FINAL
export HF_DATASETS_OFFLINE=0
export HF_HUB_OFFLINE=0

GPU_COUNT=$(echo ${GPU_DEVICES} | tr -cd ',' | wc -c)
GPU_COUNT=$((GPU_COUNT + 1))  # Count is commas + 1
CONFIG_FILE="accelerate_config/fsdp_${GPU_COUNT}gpu.yaml"
echo "Using ${GPU_COUNT} GPUs with config: ${CONFIG_FILE}"

# ========== TRAINING ==========
echo "============================================================"
echo "Starting Training"
echo "============================================================"
echo "Model: ${MODEL_NAME}"
echo "Loss: ${LOSS} (lambda=${LOSSLAMBDA})"
echo "Learning Rate: ${LEARNING_RATE}"
echo "Epochs: ${N_EPOCHS}"
echo "============================================================"

accelerate launch \
  --config_file ${CONFIG_FILE} \
  --main_process_port ${FREE_PORT} \
  launch.py \
  loss=${LOSS} \
  model=qwen exp_name=${EXP_NAME} \
  datasets=${DATASETS} \
  ++cache_dir=${CACHE_DIR} \
  ++model.name_or_path=${MODEL_PATH} \
  ++lr=${LEARNING_RATE} \
  ++loss.beta=${BETA} \
  ++model.batch_size=${BATCH_SIZE} \
  ++model.gradient_accumulation_steps=${GRAD_ACCUM_STEPS} \
  ++model.eval_batch_size=${EVAL_BATCH_SIZE} \
  ++intermediate_checkpoints=${ENABLE_INTERMEDIATE_CHECKPOINTS} \
  ++eval_every=${EVAL_EVERY} \
  ++model.use_peft=${USE_PEFT} \
  ++loss.fpa_lambda=${LOSSLAMBDA} \
  ++n_epochs=${N_EPOCHS}

# ========== UNIFIED EVALUATION ==========
echo ""
echo "============================================================"
echo "Starting Unified Evaluation Pipeline"
echo "============================================================"
echo "Checkpoint: ${CKPT}"
echo "Datasets: ${EVAL_DATASETS}"
echo "Samples per prompt: ${NUM_SAMPLES_PER_PROMPT}"
echo "============================================================"

python eval.py "${CKPT}" \
    --datasets ${EVAL_DATASETS} \
    --gpu_count ${GPU_COUNT} \
    --num_samples ${NUM_SAMPLES_PER_PROMPT} \
    --temperature ${TEMPERATURE} \
    --max_tokens ${MAX_TOKENS} \
    --max_model_len ${MAX_MODEL_LEN} \
   # --use_chat_template

echo ""
echo "============================================================"
echo "Training + Evaluation Complete!"
echo "Results saved to: ../outputs/ckpt/${EXP_NAME}/FINAL/"
echo "============================================================"
