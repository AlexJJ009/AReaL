#!/usr/bin/env bash
# Unified 8-GPU τ²-bench (3-user) + AgentNoiseBench (3-user x 12-cond) evaluator launcher (V2).
# Canonical location in repo: scripts/benchmark/eval/launch_unified_eval.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D="${D:-/root/phai-data/lgx}"
REPO="${REPO:-$D/Areal}"
if [[ -f "$D/bin/lib.sh" ]]; then
  # shellcheck disable=SC1091
  source "$D/bin/lib.sh"
fi

# Clean local proxy vars so loopback SGLang endpoints never hit egress relay
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true

export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export CUDA_HOME="/root/phai-data/zjy/sglang-qwen38/toolchain-nvcc130/nvidia/cu13"
CU13_INC="/root/phai-data/zjy/sglang-qwen38/venv/lib/python3.12/site-packages/nvidia/cu13/include"
export NVCC_PREPEND_FLAGS="-Xcompiler -idirafter,${CU13_INC}/cccl -Xcompiler -idirafter,${CU13_INC}"
export PATH="${REPO}/.venv/bin:${CUDA_HOME}/bin:${D}/bin:${PATH:-}"

EVAL_PY="${EVAL_PY:-$SCRIPT_DIR/eval_unified_matrix.py}"
if [[ ! -f "$EVAL_PY" ]]; then
  EVAL_PY="$REPO/scripts/benchmark/eval/eval_unified_matrix.py"
fi

exec "${REPO}/.venv/bin/python" -u "$EVAL_PY" "$@"
