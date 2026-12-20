#!/usr/bin/env bash
set -euo pipefail

# Works inside or outside Slurm; the job id is only used for logging and port selection.
SLURM_JOB_ID="${SLURM_JOB_ID:-$$}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOSS_NAME="${1:?usage: run_code_train.sh <dpo|off_rl|fpa>}"
MODEL_PATH="${MODEL_PATH:-meta-llama/Llama-3.2-3B-Instruct}"
MODEL_TAG="${MODEL_TAG:-$(basename "${MODEL_PATH}" | tr '[:upper:]' '[:lower:]')}"
MODEL_CONFIG="${MODEL_CONFIG:-llama}"   # file name under HALOs/config/model
DATA_PATH="${DATA_PATH:-${ROOT_DIR}/HALOs/data/${MODEL_TAG}_taco_easy_pairwise_feedback.json}"

case "${LOSS_NAME}" in
  dpo)
    EXP_SUFFIX=dpo
    LOSS_ARGS=(loss.beta=0.1)
    ;;
  off_rl)
    EXP_SUFFIX=off-rl
    LOSS_ARGS=()
    ;;
  fpa)
    EXP_SUFFIX=fpa
    LOSS_ARGS=(loss.fpa_lambda=2)
    ;;
  *) echo "ERROR: loss must be dpo, off_rl, or fpa" >&2; exit 2 ;;
esac

# MODEL_PATH may be a local directory or a Hugging Face model id.
if [[ -d "${MODEL_PATH}" && ! -f "${MODEL_PATH}/config.json" ]]; then echo "Missing model: ${MODEL_PATH}" >&2; exit 1; fi
[[ -s "${DATA_PATH}" ]] || { echo "Missing generated pairwise data: ${DATA_PATH}" >&2; exit 1; }

if [[ -f "${ROOT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.env"
  set +a
fi

export PATH="${ROOT_DIR}/.venv/bin:${PATH}"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

TRAIN_COUNT="$("${ROOT_DIR}/.venv/bin/python" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(sum(x.get("split")=="train" for x in d))' "${DATA_PATH}")"
USABLE_COUNT=$((TRAIN_COUNT / 8 * 8))
HALF_EPOCH=$((USABLE_COUNT / 2 / 8 * 8))
if (( HALF_EPOCH < 8 )); then
  echo "ERROR: generated data has only ${TRAIN_COUNT} train pairs; need at least 16." >&2
  exit 1
fi

EXP_NAME="${EXP_NAME:-${MODEL_TAG}-code-${EXP_SUFFIX}}"
CACHE_DIR="${CACHE_DIR:-${ROOT_DIR}/outputs/ckpt}"
RUN_DIR="${CACHE_DIR}/${EXP_NAME}"
if [[ -f "${RUN_DIR}/FINAL/config.json" ]]; then
  echo "FINAL already exists; refusing to overwrite ${RUN_DIR}/FINAL"
  exit 0
fi

PORT=$((20000 + SLURM_JOB_ID % 20000))
cd "${ROOT_DIR}/HALOs"

echo "job=${SLURM_JOB_ID} host=$(hostname) cuda=${CUDA_VISIBLE_DEVICES:-unset}"
echo "loss=${LOSS_NAME} train_pairs=${TRAIN_COUNT} half_epoch=${HALF_EPOCH} output=${RUN_DIR}"

exec "${ROOT_DIR}/.venv/bin/accelerate" launch \
  --config_file accelerate_config/fsdp_2gpu.yaml \
  --main_process_port "${PORT}" \
  launch.py \
  loss="${LOSS_NAME}" \
  model="${MODEL_CONFIG}" \
  exp_name="${EXP_NAME}" \
  "datasets=[${DATA_PATH}]" \
  "cache_dir=${CACHE_DIR}" \
  "model.name_or_path=${MODEL_PATH}" \
  lr=5e-6 \
  "${LOSS_ARGS[@]}" \
  model.batch_size=8 \
  model.gradient_accumulation_steps=4 \
  model.eval_batch_size=8 \
  model.max_length=2048 \
  model.max_prompt_length=1024 \
  model.attn_implementation=sdpa \
  model.activation_checkpointing=true \
  model.use_peft=false \
  model.use_chat_template=true \
  model.chat_template_path=null \
  n_epochs=1 \
  n_eval_examples=8 \
  warmup_steps=10 \
  do_first_eval=false \
  intermediate_checkpoints=true \
  save_optimizer_in_intermediate=false \
  eval_every="${HALF_EPOCH}" \
  cache_reference_logprobs=false \
  max_prompt_count=null \
  wandb.enabled=false
