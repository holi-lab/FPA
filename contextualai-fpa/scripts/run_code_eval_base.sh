#!/usr/bin/env bash
set -euo pipefail

# Works inside or outside Slurm; the job id is only used for logging and port selection.
SLURM_JOB_ID="${SLURM_JOB_ID:-$$}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-meta-llama/Llama-3.2-3B-Instruct}"
MODEL_TAG="${MODEL_TAG:-$(basename "${MODEL_PATH}" | tr '[:upper:]' '[:lower:]')}"
TACO_COUNT="${TACO_COUNT:-200}"
TACO_N="${TACO_N:-4}"
SEED="${SEED:-42}"
TASKS_PATH="${TASKS_PATH:-${ROOT_DIR}/HALOs/data/taco_easy_${TACO_COUNT}_seed${SEED}.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/code_eval/${MODEL_TAG}/taco_easy_${TACO_COUNT}_n${TACO_N}_seed${SEED}}"
PAIRWISE_PATH="${PAIRWISE_PATH:-${ROOT_DIR}/HALOs/data/${MODEL_TAG}_taco_easy_pairwise_feedback.json}"
HOLDOUT_PATH="${HOLDOUT_PATH:-${ROOT_DIR}/HALOs/data/${MODEL_TAG}_taco_easy_holdout_tasks.jsonl}"

# MODEL_PATH may be a local directory or a Hugging Face model id.
if [[ -d "${MODEL_PATH}" && ! -f "${MODEL_PATH}/config.json" ]]; then echo "Missing model: ${MODEL_PATH}" >&2; exit 1; fi

if [[ -f "${ROOT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.env"
  set +a
fi

export PATH="${ROOT_DIR}/.venv/bin:${PATH}"
export TOKENIZERS_PARALLELISM=false
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1
export HF_HUB_OFFLINE=0
export HF_DATASETS_OFFLINE=0

cd "${ROOT_DIR}/HALOs"
echo "job=${SLURM_JOB_ID} host=$(hostname) cuda=${CUDA_VISIBLE_DEVICES:-unset}"
echo "model=${MODEL_PATH} tasks=${TACO_COUNT} samples_per_task=${TACO_N} output=${OUTPUT_DIR}"

if [[ ! -s "${TASKS_PATH}" ]]; then
  "${ROOT_DIR}/.venv/bin/python" -m code_eval.prepare_taco_subset \
    --output "${TASKS_PATH}" \
    --count "${TACO_COUNT}" \
    --difficulties EASY \
    --seed "${SEED}"
fi

SUMMARY_PATH="${OUTPUT_DIR}/results.jsonl.summary.json"
if [[ ! -s "${SUMMARY_PATH}" ]]; then
  EVAL_ARGS=(
    -m code_eval.taco_vllm_eval
    --tasks "${TASKS_PATH}"
    --model "${MODEL_PATH}"
    --output-dir "${OUTPUT_DIR}"
    --n "${TACO_N}"
    --temperature 0.7
    --top-p 0.95
    --max-tokens 2048
    --max-model-len 4096
    --tensor-parallel-size 2
    --gpu-memory-utilization 0.9
    --batch-prompts 32
    --use-chat-template
    --seed "${SEED}"
    --eval-workers 16
    --task-timeout 20
    --per-test-timeout 5
    --flush-every 50
  )
  if [[ -s "${OUTPUT_DIR}/samples.jsonl" ]]; then
    EVAL_ARGS+=(--samples "${OUTPUT_DIR}/samples.jsonl")
  fi
  "${ROOT_DIR}/.venv/bin/python" "${EVAL_ARGS[@]}"
else
  echo "Reusing completed evaluation: ${SUMMARY_PATH}"
fi

"${ROOT_DIR}/.venv/bin/python" -m code_eval.build_taco_pairwise \
  --results "${OUTPUT_DIR}/results.jsonl" \
  --output "${PAIRWISE_PATH}" \
  --test-frac 0.2 \
  --seed "${SEED}"

"${ROOT_DIR}/.venv/bin/python" -m code_eval.build_taco_holdout \
  --pairwise "${PAIRWISE_PATH}" \
  --results "${OUTPUT_DIR}/results.jsonl" \
  --output "${HOLDOUT_PATH}"

echo "Code evaluation and pairwise-data generation complete."
