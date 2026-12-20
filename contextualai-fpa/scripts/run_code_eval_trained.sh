#!/usr/bin/env bash
set -euo pipefail

# Works inside or outside Slurm; the job id is only used for logging and port selection.
SLURM_JOB_ID="${SLURM_JOB_ID:-$$}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOSS_NAME="${1:?usage: run_code_eval_trained.sh <dpo|off_rl|fpa>}"
MODEL_PATH="${MODEL_PATH:-meta-llama/Llama-3.2-3B-Instruct}"
MODEL_TAG="${MODEL_TAG:-$(basename "${MODEL_PATH}" | tr '[:upper:]' '[:lower:]')}"
PAIRWISE_PATH="${PAIRWISE_PATH:-${ROOT_DIR}/HALOs/data/${MODEL_TAG}_taco_easy_pairwise_feedback.json}"
BASE_RESULTS="${BASE_RESULTS:-${ROOT_DIR}/outputs/code_eval/${MODEL_TAG}/taco_easy_200_n4_seed42/results.jsonl}"
HOLDOUT_PATH="${HOLDOUT_PATH:-${ROOT_DIR}/HALOs/data/${MODEL_TAG}_taco_easy_holdout_tasks.jsonl}"

case "${LOSS_NAME}" in
  dpo|off_rl|fpa) ;;
  *) echo "ERROR: loss must be dpo, off_rl, or fpa" >&2; exit 2 ;;
esac
EXP_NAME="${EXP_NAME:-${MODEL_TAG}-code-${LOSS_NAME//_/-}}"

if [[ -f "${ROOT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.env"
  set +a
fi
export PATH="${ROOT_DIR}/.venv/bin:${PATH}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1

cd "${ROOT_DIR}/HALOs"
if [[ ! -s "${HOLDOUT_PATH}" ]]; then
  "${ROOT_DIR}/.venv/bin/python" -m code_eval.build_taco_holdout \
    --pairwise "${PAIRWISE_PATH}" \
    --results "${BASE_RESULTS}" \
    --output "${HOLDOUT_PATH}"
fi

RUN_DIR="${ROOT_DIR}/outputs/ckpt/${EXP_NAME}"
shopt -s nullglob
CHECKPOINTS=("${RUN_DIR}"/step-* "${RUN_DIR}"/FINAL)
if (( ${#CHECKPOINTS[@]} == 0 )); then
  echo "No checkpoints found under ${RUN_DIR}" >&2
  exit 1
fi

for CHECKPOINT in "${CHECKPOINTS[@]}"; do
  TAG="$(basename "${CHECKPOINT}")"
  OUTPUT_DIR="${ROOT_DIR}/outputs/code_eval_trained/${EXP_NAME}/${TAG}/taco_holdout_n8"
  if [[ -s "${OUTPUT_DIR}/results.jsonl.summary.json" ]]; then
    echo "Reusing completed evaluation: ${OUTPUT_DIR}"
  else
    "${ROOT_DIR}/.venv/bin/python" -m code_eval.taco_vllm_eval \
      --tasks "${HOLDOUT_PATH}" \
      --model "${CHECKPOINT}" \
      --output-dir "${OUTPUT_DIR}" \
      --n 8 \
      --temperature 0.7 \
      --top-p 0.95 \
      --max-tokens 2048 \
      --max-model-len 4096 \
      --tensor-parallel-size 2 \
      --gpu-memory-utilization 0.9 \
      --batch-prompts 16 \
      --use-chat-template \
      --seed 42 \
      --eval-workers 16 \
      --task-timeout 20 \
      --per-test-timeout 5 \
      --flush-every 50
  fi

  FULL_BENCHMARK_DIR="${ROOT_DIR}/outputs/code_eval_trained/${EXP_NAME}/${TAG}/full_benchmarks_n8_seed42"
  "${ROOT_DIR}/scripts/run_code_benchmarks.sh" "${CHECKPOINT}" "${FULL_BENCHMARK_DIR}"
done
