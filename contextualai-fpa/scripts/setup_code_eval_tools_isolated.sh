#!/usr/bin/env bash
set -euo pipefail

# Works inside or outside Slurm; the job id is only used for logging and port selection.
SLURM_JOB_ID="${SLURM_JOB_ID:-$$}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_PYTHON="${BASE_PYTHON:-$(command -v python3)}"
MAIN_PYTHON="${MAIN_PYTHON:-${ROOT_DIR}/.venv/bin/python}"
ENV_DIR="${CODE_EVAL_ENV:-${ROOT_DIR}/.code-eval-env}"
LCB_DIR="${LCB_DIR:-${ROOT_DIR}/external/LiveCodeBench}"

[[ -x "${BASE_PYTHON}" ]] || { echo "Missing Python: ${BASE_PYTHON}" >&2; exit 1; }
[[ -x "${MAIN_PYTHON}" ]] || { echo "Missing FPA Python: ${MAIN_PYTHON}" >&2; exit 1; }

mkdir -p "${ROOT_DIR}/external" "${ROOT_DIR}/.pip-cache"
if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  "${BASE_PYTHON}" -m venv "${ENV_DIR}"
fi

# Reuse the already tested FPA CUDA/vLLM stack without installing into or
# upgrading the training environment. Only EvalPlus/LCB-specific packages live
# in the isolated venv.
MAIN_SITE="$(${MAIN_PYTHON} -c 'import site; print(site.getsitepackages()[0])')"
ENV_SITE="$(${ENV_DIR}/bin/python -c 'import site; print(site.getsitepackages()[0])')"
printf '%s\n' "${MAIN_SITE}" > "${ENV_SITE}/fpa-main-venv.pth"

export PIP_CACHE_DIR="${ROOT_DIR}/.pip-cache"
"${ENV_DIR}/bin/python" -m pip install --upgrade pip
# Version 0.3.1 is the API targeted by the imported wrapper.
"${ENV_DIR}/bin/python" -m pip install "evalplus==0.3.1"

if [[ ! -d "${LCB_DIR}/.git" ]]; then
  git clone --depth 1 https://github.com/LiveCodeBench/LiveCodeBench.git "${LCB_DIR}"
else
  echo "Reusing existing LiveCodeBench checkout: ${LCB_DIR}"
fi

"${ENV_DIR}/bin/python" -m pip install --no-deps -e "${LCB_DIR}"

cd "${ROOT_DIR}"
PYTHONPATH="${ROOT_DIR}/HALOs:${LCB_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
  "${ENV_DIR}/bin/python" - <<'PY'
import evalplus
import lcb_runner
import torch
import transformers
import vllm

print("evalplus", getattr(evalplus, "__version__", "unknown"))
print("lcb_runner", lcb_runner.__file__)
print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
PY

git -C "${LCB_DIR}" rev-parse HEAD > "${ROOT_DIR}/external/LiveCodeBench.commit"
echo "Isolated code-evaluation tools are ready in ${ENV_DIR}"
