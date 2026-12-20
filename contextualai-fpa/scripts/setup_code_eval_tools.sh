#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

UV_CACHE_DIR="${UV_CACHE_DIR:-${ROOT_DIR}/.uv-cache}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT_DIR}/.venv/bin/python}"

if [ ! -x "${PYTHON_BIN}" ]; then
  echo "Missing venv python: ${PYTHON_BIN}"
  exit 1
fi

echo "Installing EvalPlus into ${PYTHON_BIN}"
UV_CACHE_DIR="${UV_CACHE_DIR}" uv pip install --python "${PYTHON_BIN}" "evalplus[vllm]"

mkdir -p external
if [ ! -d external/LiveCodeBench/.git ]; then
  echo "Cloning LiveCodeBench"
  git clone https://github.com/LiveCodeBench/LiveCodeBench.git external/LiveCodeBench
else
  echo "LiveCodeBench already exists: external/LiveCodeBench"
fi

echo "Installing LiveCodeBench editable into ${PYTHON_BIN}"
UV_CACHE_DIR="${UV_CACHE_DIR}" uv pip install --python "${PYTHON_BIN}" -e external/LiveCodeBench

echo "Done."

