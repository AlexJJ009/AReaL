#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Start a dedicated SGLang server for the self-check scorer on two GPUs.
#
# Decision D2 (2026-11-21) is to REUSE the shared Qwen3.8-27B-FP8 service the
# pod already runs ($D/sglang-qwen38-serve, bearer auth, OpenAI-compatible).
# When that service is available, do not run this script: point
# SELFCHECK_BASE_URL at the shared endpoint and keep its two cards for the
# shared service's own use. This script exists for the case where the ablation
# owns all eight cards and no shared scorer is running.
#
# Usage:
#   scripts/tau2/launch_selfcheck_scorer.sh [start|status|stop] [sglang args...]
#
# Env knobs (defaults in brackets):
#   SELFCHECK_SCORER_GPUS   [6,7]                     physical cards to serve on
#   SELFCHECK_SCORER_PORT   [30100]                   listen port
#   SELFCHECK_SCORER_HOST   [127.0.0.1]               listen address
#   SELFCHECK_SCORER_MODEL_PATH  [$D/models/Qwen3.8-27B-FP8 if present,
#                                 else Qwen/Qwen3.8-27B-FP8]
#   SELFCHECK_MODEL         [Qwen/Qwen3.8-27B-FP8]    name clients must request
#   SELFCHECK_SCORER_CONTEXT [131072]                 context length
#   SELFCHECK_SCORER_LOG    [$TAU2_PPO_ARTIFACT_ROOT/selfcheck-scorer/sglang.log]
#   SGLANG_PYTHON           [<repo>/.venv/bin/python]
#
# Sizing: `--dp-size 2 --tp-size 1` puts one full replica on each card. The
# checkpoint is already FP8, so neither --dtype nor --quantization is passed;
# SGLang reads the quantization from the checkpoint config.
#
# Context length: the offline measurements saw a 58,748-token lite prompt plus
# a 16,384-token completion, so anything under ~80k truncates the worst case
# into `empty_output`, which falls back to Q=1.0 and silently turns the arm
# into a baseline. 131072 leaves headroom.
#
# NOT VERIFIED from WSL: the exact flags of the shared `qwen38-27b` profile,
# in particular whether it enables a reasoning parser. The offline self-check
# runs scored against that service with JSON-schema decoding, which constrains
# the whole completion, so no reasoning parser is set here. If a locally served
# scorer returns `<think>` text in `message.content`, add `--reasoning-parser
# qwen3` and re-check the invalid rate with scripts/tau2/selfcheck_report.py.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
ACTION="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi

GPUS="${SELFCHECK_SCORER_GPUS:-6,7}"
PORT="${SELFCHECK_SCORER_PORT:-30100}"
HOST="${SELFCHECK_SCORER_HOST:-127.0.0.1}"
SERVED_NAME="${SELFCHECK_MODEL:-Qwen/Qwen3.8-27B-FP8}"
CONTEXT="${SELFCHECK_SCORER_CONTEXT:-131072}"
SGLANG_PYTHON="${SGLANG_PYTHON:-${REPO_ROOT}/.venv/bin/python}"

DEFAULT_LOCAL_MODEL="${D:-}/models/Qwen3.8-27B-FP8"
if [[ -n "${SELFCHECK_SCORER_MODEL_PATH:-}" ]]; then
  MODEL_PATH="${SELFCHECK_SCORER_MODEL_PATH}"
elif [[ -n "${D:-}" && -d "${DEFAULT_LOCAL_MODEL}" ]]; then
  MODEL_PATH="${DEFAULT_LOCAL_MODEL}"
else
  # The worker has no public internet; a non-local path only works if the
  # weights are already in HF_HUB_CACHE.
  MODEL_PATH="${SERVED_NAME}"
fi

LOG_DIR="${SELFCHECK_SCORER_LOG_DIR:-${TAU2_PPO_ARTIFACT_ROOT:-/tmp}/selfcheck-scorer}"
LOG_FILE="${SELFCHECK_SCORER_LOG:-${LOG_DIR}/sglang-${PORT}.log}"
PID_FILE="${LOG_DIR}/sglang-${PORT}.pid"

health_url="http://${HOST}:${PORT}/health"

case "${ACTION}" in
  status)
    code="$(curl -s -o /dev/null -w '%{http_code}' "${health_url}" || true)"
    printf 'scorer %s: HTTP %s\n' "${health_url}" "${code:-000}"
    if [[ "${code}" == "200" ]]; then exit 0; fi
    exit 1
    ;;
  stop)
    if [[ ! -f "${PID_FILE}" ]]; then
      printf 'No pid file at %s\n' "${PID_FILE}" >&2
      exit 1
    fi
    pid="$(cat "${PID_FILE}")"
    kill "${pid}" 2>/dev/null || true
    rm -f "${PID_FILE}"
    printf 'Signalled scorer pid %s\n' "${pid}"
    exit 0
    ;;
  start) ;;
  *)
    printf 'Usage: launch_selfcheck_scorer.sh [start|status|stop]\n' >&2
    exit 2
    ;;
esac

mkdir -p "${LOG_DIR}"
if curl -s -o /dev/null -w '%{http_code}' "${health_url}" 2>/dev/null | grep -q 200; then
  printf 'A server already answers %s; not starting a second one\n' "${health_url}" >&2
  exit 1
fi

# The cards are shared with other projects: claim only what is free. The PATH
# nvidia-smi on this pod is a 0-byte stub that prints nothing and exits 0.
if [[ -x /usr/bin/nvidia-smi ]]; then
  printf 'Claiming GPUs %s. Current usage:\n' "${GPUS}"
  /usr/bin/nvidia-smi --query-gpu=index,memory.used,memory.total \
    --format=csv,noheader || true
fi

printf 'Serving %s as %s on GPUs %s, port %s\n' \
  "${MODEL_PATH}" "${SERVED_NAME}" "${GPUS}" "${PORT}"
printf 'Log: %s\n' "${LOG_FILE}"

CUDA_VISIBLE_DEVICES="${GPUS}" nohup "${SGLANG_PYTHON}" -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name "${SERVED_NAME}" \
  --host "${HOST}" --port "${PORT}" \
  --tp-size 1 --dp-size 2 \
  --context-length "${CONTEXT}" \
  --mem-fraction-static 0.85 \
  --max-running-requests 64 \
  "$@" >>"${LOG_FILE}" 2>&1 &
printf '%s\n' "$!" >"${PID_FILE}"

printf 'Waiting for readiness (max 20 min)...\n'
for _ in $(seq 1 240); do
  if ! kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
    printf 'Server died during startup; see %s\n' "${LOG_FILE}" >&2
    exit 1
  fi
  if [[ "$(curl -s -o /dev/null -w '%{http_code}' "${health_url}" || true)" == "200" ]]; then
    printf 'Ready. Export:\n  SELFCHECK_BASE_URL=http://%s:%s/v1\n  SELFCHECK_MODEL=%s\n' \
      "${HOST}" "${PORT}" "${SERVED_NAME}"
    exit 0
  fi
  sleep 5
done
printf 'Not ready after 20 min; see %s\n' "${LOG_FILE}" >&2
exit 1
