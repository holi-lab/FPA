#!/usr/bin/env bash
set -euo pipefail

# Works inside or outside Slurm; the job id is only used for logging and port selection.
SLURM_JOB_ID="${SLURM_JOB_ID:-$$}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${1:?usage: run_code_benchmarks.sh <model-path> <output-dir>}"
OUTPUT_DIR="${2:?usage: run_code_benchmarks.sh <model-path> <output-dir>}"
PYTHON_BIN="${CODE_EVAL_PYTHON:-${ROOT_DIR}/.code-eval-env/bin/python}"
LCB_DIR="${LCB_DIR:-${ROOT_DIR}/external/LiveCodeBench}"
LCB_MODEL_KEY="${LCB_MODEL_KEY:-meta-llama/Meta-Llama-3.1-8B-Instruct}"
LCB_MODEL_REPR="${LCB_MODEL_REPR:-Meta-Llama-3.1-8B-Instruct}"
SEED="${CODE_EVAL_SEED:-42}"

# MODEL_PATH may be a local directory or a Hugging Face model id.
if [[ -d "${MODEL_PATH}" && ! -f "${MODEL_PATH}/config.json" ]]; then echo "Missing model: ${MODEL_PATH}" >&2; exit 1; fi
[[ -x "${PYTHON_BIN}" ]] || { echo "Missing isolated code-eval Python: ${PYTHON_BIN}" >&2; exit 1; }
[[ -d "${LCB_DIR}/lcb_runner" ]] || { echo "Missing LiveCodeBench checkout: ${LCB_DIR}" >&2; exit 1; }

if [[ -f "${ROOT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.env"
  set +a
fi

export PYTHONPATH="${ROOT_DIR}/HALOs:${LCB_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1
export HF_HUB_OFFLINE=0
export HF_DATASETS_OFFLINE=0
export LCB_GPU_MEM_UTIL="${LCB_GPU_MEM_UTIL:-0.9}"
export LCB_GLOBAL_TIMEOUT_CAP="${LCB_GLOBAL_TIMEOUT_CAP:-180}"

mkdir -p "${OUTPUT_DIR}"
cd "${ROOT_DIR}/HALOs"

EVALPLUS_ROOT="${OUTPUT_DIR}/evalplus"
if [[ -s "${EVALPLUS_ROOT}/humaneval_avg8_pass8.json" && -s "${EVALPLUS_ROOT}/mbpp_avg8_pass8.json" ]]; then
  echo "Reusing completed EvalPlus output: ${EVALPLUS_ROOT}"
else
  rm -rf "${EVALPLUS_ROOT}"
  "${PYTHON_BIN}" -m code_eval.run_evalplus \
    --model "${MODEL_PATH}" \
    --datasets humaneval mbpp \
    --backend vllm \
    --gpu-count 2 \
    --root "${EVALPLUS_ROOT}" \
    --no-force-base-prompt \
    --no-greedy \
    --n-samples 8 \
    --temperature 0.7 \
    --max-new-tokens 2048 \
    --k 8 \
    --seed "${SEED}"
fi

LCB_RESULT="${OUTPUT_DIR}/lcb_release_v6/avg8_pass8.json"
if [[ -s "${LCB_RESULT}" ]]; then
  echo "Reusing completed LiveCodeBench output: ${LCB_RESULT}"
else
  LCB_WORK_OUTPUT="${LCB_DIR}/output/${LCB_MODEL_REPR}"
  rm -rf "${LCB_WORK_OUTPUT}" "${OUTPUT_DIR}/lcb_release_v6"
  "${PYTHON_BIN}" -m code_eval.run_livecodebench \
    --model "${LCB_MODEL_KEY}" \
    --local-model-path "${MODEL_PATH}" \
    --lcb-dir "${LCB_DIR}" \
    --release-version release_v6 \
    --gpu-count 2 \
    --n 8 \
    --temperature 0.7 \
    --max-tokens 2048 \
    --model-repr "${LCB_MODEL_REPR}" \
    --k 8 \
    --seed "${SEED}"
  mkdir -p "${OUTPUT_DIR}/lcb_release_v6"
  cp -a "${LCB_WORK_OUTPUT}/." "${OUTPUT_DIR}/lcb_release_v6/"
fi

for artifact in \
  "${EVALPLUS_ROOT}/humaneval_avg8_pass8.json" \
  "${EVALPLUS_ROOT}/mbpp_avg8_pass8.json" \
  "${LCB_RESULT}"; do
  [[ -s "${artifact}" ]] || { echo "ERROR: missing benchmark result ${artifact}" >&2; exit 1; }
done

echo "HumanEval+, MBPP+, and LiveCodeBench completed for ${MODEL_PATH}"
