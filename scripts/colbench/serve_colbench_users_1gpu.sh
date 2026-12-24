#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Co-locate all 3 Qwen user simulators + 1 dedicated Async Eval Policy SGLang server
# on a SINGLE H200 GPU (141 GiB) for 4-GPU ColBench RL:
#   qwen38-27b           Qwen/Qwen3.8-27B-FP8         :30000 -> gateway :23000 (mem=0.38, ctx=16384, max_bs=64)
#   qwen3-4b             Qwen/Qwen3-4B-Instruct-2507  :30001 -> gateway :23001 (mem=0.14, ctx=16384, max_bs=64)
#   qwen35-4b            Qwen/Qwen3.5-4B              :30002 -> gateway :23002 (mem=0.14, ctx=16384, max_bs=64)
#   colbench-eval-policy Qwen/Qwen3-4B-Instruct-2507  :30090 (direct localhost, mem=0.32, ctx=16384, max_bs=64)
#
# Total static fraction = 0.38 + 0.14 + 0.14 + 0.32 = 0.98 (utilizing 22.4 GiB of the 49.2 GiB
# measured free VRAM on GPU 0 to expand :30090 KV cache >10x while keeping ~26.8 GiB headroom). Sequential boot guarantees each SGLang process completes static KV allocation
# and CUDA graph capture cleanly without transient VRAM spikes colliding on GPU 0.
#
# Usage:
#   COLBENCH_USER_GPU=0 serve_colbench_users_1gpu.sh <start|stop|status|smoke> [all|qwen38-27b|qwen3-4b|qwen35-4b|eval-policy]
set -euo pipefail
export UV_USE_IO_URING=0

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE_SCRIPT="${SERVE_LOCAL_USERS_SH:-${REPO_ROOT}/scripts/ailab/serve-local-users.sh}"
if [[ ! -x "${BASE_SCRIPT}" && -x "/root/phai-data/lgx/bin/serve-local-users.sh" ]]; then
  BASE_SCRIPT="/root/phai-data/lgx/bin/serve-local-users.sh"
fi

WORKSPACE_ROOT="${AREAL_WORKSPACE_ROOT:-/root/phai-data/lgx}"
if [[ -z "${SGLANG_STACK:-}" ]]; then
  if [[ -x "${WORKSPACE_ROOT}/sglang-b300/venv/bin/python" ]]; then
    STACK="${WORKSPACE_ROOT}/sglang-b300"
  else
    STACK="/root/phai-data/zjy/sglang-qwen38"
  fi
else
  STACK="${SGLANG_STACK}"
fi
STATE_ROOT="${SGLANG_LOCAL_USERS_STATE_ROOT:-${WORKSPACE_ROOT}/sglang-local-users}"
FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-${WORKSPACE_ROOT}/sglang-qwen38-serve/workspace}"
DRIVER_LIB_DIR="${DRIVER_LIB_DIR:-/usr/lib/x86_64-linux-gnu}"
STARTUP_TIMEOUT_SECS="${STARTUP_TIMEOUT_SECS:-420}"

USER_GPU="${COLBENCH_USER_GPU:-0}"
USER_CTX="${COLBENCH_USER_CONTEXT_LENGTH:-16384}"
USER_MAX_RUNNING="${COLBENCH_USER_MAX_RUNNING:-64}"

WITH_ASYNC_EVAL="${COLBENCH_WITH_ASYNC_EVAL:-1}"
EVAL_POLICY_PORT="${COLBENCH_EVAL_POLICY_PORT:-30090}"
EVAL_POLICY_MODEL_PATH="${COLBENCH_EVAL_POLICY_MODEL_PATH:-${WORKSPACE_ROOT}/models/Qwen3-4B-Instruct-2507}"
EVAL_POLICY_SERVED_NAME="${COLBENCH_EVAL_POLICY_SERVED_NAME:-colbench-eval-policy}"
EVAL_POLICY_MEM_FRACTION="${COLBENCH_EVAL_POLICY_MEM_FRACTION:-0.32}"
EVAL_POLICY_MAX_RUNNING="${COLBENCH_EVAL_POLICY_MAX_RUNNING:-64}"
EVAL_RUN_DIR="${STATE_ROOT}/run/$(hostname -s)/colbench-eval-policy"

export QWEN38_27B_GPU="${QWEN38_27B_GPU:-${USER_GPU}}"
export QWEN3_4B_GPU="${QWEN3_4B_GPU:-${USER_GPU}}"
export QWEN35_4B_GPU="${QWEN35_4B_GPU:-${USER_GPU}}"

export QWEN38_27B_CONTEXT_LENGTH="${QWEN38_27B_CONTEXT_LENGTH:-${USER_CTX}}"
export QWEN3_4B_CONTEXT_LENGTH="${QWEN3_4B_CONTEXT_LENGTH:-${USER_CTX}}"
export QWEN35_4B_CONTEXT_LENGTH="${QWEN35_4B_CONTEXT_LENGTH:-${USER_CTX}}"

export QWEN38_27B_MEM_FRACTION="${QWEN38_27B_MEM_FRACTION:-0.38}"
export QWEN3_4B_MEM_FRACTION="${QWEN3_4B_MEM_FRACTION:-0.14}"
export QWEN35_4B_MEM_FRACTION="${QWEN35_4B_MEM_FRACTION:-0.14}"

export QWEN38_27B_MAX_RUNNING="${QWEN38_27B_MAX_RUNNING:-${USER_MAX_RUNNING}}"
export QWEN3_4B_MAX_RUNNING="${QWEN3_4B_MAX_RUNNING:-${USER_MAX_RUNNING}}"
export QWEN35_4B_MAX_RUNNING="${QWEN35_4B_MAX_RUNNING:-${USER_MAX_RUNNING}}"

eval_alive() {
  local pf="${EVAL_RUN_DIR}/sglang.pid"
  [[ -f "${pf}" ]] || return 1
  local pid
  pid="$(cat "${pf}" 2>/dev/null || true)"
  [[ -n "${pid}" && -r "/proc/${pid}/cmdline" ]] || return 1
  tr '\0' ' ' < "/proc/${pid}/cmdline" | grep -qF -- "sglang.launch_server"
}

eval_healthy() {
  python3 -I - "${EVAL_POLICY_PORT}" <<'PY'
import sys, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
resp = opener.open(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=5)
sys.exit(0 if resp.status == 200 else 1)
PY
}

start_eval_policy() {
  [[ -d "${EVAL_POLICY_MODEL_PATH}" ]] || { echo "[eval-policy] missing model path: ${EVAL_POLICY_MODEL_PATH}" >&2; exit 1; }
  [[ -x "${STACK}/venv/bin/python" ]] || { echo "[eval-policy] missing SGLang venv: ${STACK}/venv/bin/python" >&2; exit 1; }
  mkdir -p "${EVAL_RUN_DIR}/cuda-lib" "${FLASHINFER_WORKSPACE_BASE}"
  ln -sfn "${STACK}/venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13" "${EVAL_RUN_DIR}/cuda-lib/libcudart.so"

  if eval_alive; then
    echo "[eval-policy] already running on :${EVAL_POLICY_PORT} (pid $(cat "${EVAL_RUN_DIR}/sglang.pid"))"
  else
    local cu13_include="${STACK}/venv/lib/python3.12/site-packages/nvidia/cu13/include"
    (
      unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
      export LD_LIBRARY_PATH="${DRIVER_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
      export LIBRARY_PATH="${EVAL_RUN_DIR}/cuda-lib:${DRIVER_LIB_DIR}:${STACK}/venv/lib/python3.12/site-packages/nvidia/cu13/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"
      if [[ -d "${STACK}/toolchain-nvcc130/nvidia/cu13" ]]; then
        export CUDA_HOME="${STACK}/toolchain-nvcc130/nvidia/cu13"
      else
        export CUDA_HOME="${STACK}/venv/lib/python3.12/site-packages/nvidia/cu13"
      fi
      export PATH="${STACK}/venv/bin:${CUDA_HOME}/bin:${PATH}"
      export NVCC_PREPEND_FLAGS="-Xcompiler -idirafter,${cu13_include}/cccl -Xcompiler -idirafter,${cu13_include}${NVCC_PREPEND_FLAGS:+ ${NVCC_PREPEND_FLAGS}}"
      export FLASHINFER_CUBIN_DIR="${STACK}/flashinfer-cubins"
      export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE}"
      export CUDA_DEVICE_ORDER=PCI_BUS_ID
      export CUDA_VISIBLE_DEVICES="${USER_GPU}"
      export HF_HUB_OFFLINE=1
      export TRANSFORMERS_OFFLINE=1
      export OMP_NUM_THREADS=8
      exec setsid nohup bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "${EVAL_RUN_DIR}/sglang.pid" \
        "${STACK}/venv/bin/python" -m sglang.launch_server \
        --model-path "${EVAL_POLICY_MODEL_PATH}" \
        --served-model-name "${EVAL_POLICY_SERVED_NAME}" \
        --host 127.0.0.1 \
        --port "${EVAL_POLICY_PORT}" \
        --tp-size 1 \
        --context-length "${USER_CTX}" \
        --dtype bfloat16 \
        --kv-cache-dtype auto \
        --mem-fraction-static "${EVAL_POLICY_MEM_FRACTION}" \
        --max-running-requests "${EVAL_POLICY_MAX_RUNNING}" \
        --cuda-graph-max-bs-decode "${EVAL_POLICY_MAX_RUNNING}" \
        > "${EVAL_RUN_DIR}/sglang.log" 2>&1 < /dev/null
    ) &
    local wi=0
    while [[ ! -s "${EVAL_RUN_DIR}/sglang.pid" && "${wi}" -lt 50 ]]; do sleep 0.1; wi=$((wi + 1)); done
    echo "[eval-policy] started (pid $(cat "${EVAL_RUN_DIR}/sglang.pid" 2>/dev/null || echo unknown)) on :${EVAL_POLICY_PORT}"
  fi

  local deadline=$((SECONDS + STARTUP_TIMEOUT_SECS))
  while (( SECONDS < deadline )); do
    if eval_healthy 2>/dev/null; then
      echo "[eval-policy] healthy on :${EVAL_POLICY_PORT} (gpu ${USER_GPU}, mem=${EVAL_POLICY_MEM_FRACTION})"
      return 0
    fi
    if ! eval_alive; then
      echo "[eval-policy] FAILED before becoming healthy. Tail of ${EVAL_RUN_DIR}/sglang.log:" >&2
      tail -n 40 "${EVAL_RUN_DIR}/sglang.log" >&2 || true
      return 1
    fi
    sleep 3
  done
  echo "[eval-policy] TIMEOUT waiting for :${EVAL_POLICY_PORT}" >&2
  return 1
}

stop_eval_policy() {
  local pf="${EVAL_RUN_DIR}/sglang.pid"
  if [[ -f "${pf}" ]]; then
    local pid
    pid="$(cat "${pf}" 2>/dev/null || true)"
    if [[ -n "${pid}" ]]; then
      kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    fi
    rm -f "${pf}"
    echo "[eval-policy] stopped"
  fi
}

status_eval_policy() {
  local s_state="stopped" h_state="not_ready"
  if eval_alive; then
    s_state="running($(cat "${EVAL_RUN_DIR}/sglang.pid"))"
  fi
  if eval_healthy 2>/dev/null; then
    h_state="healthy"
  fi
  printf '%-16s gpu=%-2s sglang=:%-5s(%-15s) health=%s\n' \
    "eval-policy" "${USER_GPU}" "${EVAL_POLICY_PORT}" "${s_state}" "${h_state}"
}

smoke_eval_policy() {
  python3 -I - "${EVAL_POLICY_PORT}" "${EVAL_POLICY_SERVED_NAME}" <<'PY'
import json, sys, urllib.request

port, model = sys.argv[1], sys.argv[2]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
base = f"http://127.0.0.1:{port}"
with opener.open(f"{base}/v1/models", timeout=30) as r:
    mids = [m["id"] for m in json.loads(r.read().decode()).get("data", [])]
assert model in mids, f"[eval-policy] expected {model} in {mids}"

req = urllib.request.Request(
    f"{base}/v1/chat/completions",
    data=json.dumps(
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Compute 17 * 23. Reply with the number."}],
        }
    ).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with opener.open(req, timeout=60) as r:
    body = json.loads(r.read().decode())
txt = body["choices"][0]["message"]["content"]
assert "391" in txt, f"[eval-policy] unexpected reply: {txt!r}"
print(f"[eval-policy] PASS | model={model} | port=:{port} | reply={txt.strip()[:40]!r}")
PY
}

ACTION="${1:-}"
TARGET="${2:-all}"

case "${ACTION}" in
  start)
    if [[ "${TARGET}" == "all" ]]; then
      echo "[colbench-gpu0] Sequential 1-GPU boot on GPU ${USER_GPU} (mem=0.38+0.14+0.14+${EVAL_POLICY_MEM_FRACTION}, ctx=${USER_CTX})"
      for prof in qwen38-27b qwen3-4b qwen35-4b; do
        bash "${BASE_SCRIPT}" start "${prof}"
      done
      if [[ "${WITH_ASYNC_EVAL}" -eq 1 ]]; then
        start_eval_policy
      fi
    elif [[ "${TARGET}" == "eval-policy" ]]; then
      start_eval_policy
    else
      bash "${BASE_SCRIPT}" start "${TARGET}"
    fi
    ;;
  stop)
    if [[ "${TARGET}" == "all" ]]; then
      stop_eval_policy
      bash "${BASE_SCRIPT}" stop all
    elif [[ "${TARGET}" == "eval-policy" ]]; then
      stop_eval_policy
    else
      bash "${BASE_SCRIPT}" stop "${TARGET}"
    fi
    ;;
  status)
    if [[ "${TARGET}" == "all" ]]; then
      bash "${BASE_SCRIPT}" status all
      if [[ "${WITH_ASYNC_EVAL}" -eq 1 ]]; then
        status_eval_policy
      fi
    elif [[ "${TARGET}" == "eval-policy" ]]; then
      status_eval_policy
    else
      bash "${BASE_SCRIPT}" status "${TARGET}"
    fi
    ;;
  smoke)
    if [[ "${TARGET}" == "all" ]]; then
      bash "${BASE_SCRIPT}" smoke all
      if [[ "${WITH_ASYNC_EVAL}" -eq 1 ]]; then
        smoke_eval_policy
      fi
    elif [[ "${TARGET}" == "eval-policy" ]]; then
      smoke_eval_policy
    else
      bash "${BASE_SCRIPT}" smoke "${TARGET}"
    fi
    ;;
  -h|--help|help)
    echo "Usage: $0 <start|stop|status|smoke> [all|qwen38-27b|qwen3-4b|qwen35-4b|eval-policy]"
    exit 0
    ;;
  *)
    echo "Usage: $0 <start|stop|status|smoke> [all|qwen38-27b|qwen3-4b|qwen35-4b|eval-policy]" >&2
    exit 2
    ;;
esac
