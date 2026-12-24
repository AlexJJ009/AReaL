#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Unified B300 + pueue Evaluation CLI Entrypoint (τ²-bench / NoiseBench / ColBench).
#
# Replaces AiLab `rjob` dispatch with local `pueue` queuing, fail-closed B300 GPU
# verification, and configurable workspace/eval output directories.
#
# Default mode is `--dry-run`; pass `--submit` to enqueue in `pueue`.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=./b300_primitives.sh
source "${REPO_ROOT}/scripts/b300/b300_primitives.sh"

BENCHMARK="colbench"
CARD="b300"
NUM_GPUS=2
GPU_IDS=""
PUEUE_GROUP=""
JOB_LABEL=""
WORKSPACE_ROOT="${B300_WORKSPACE_ROOT}"
EVAL_RUNS_DIR=""
ACTION="dry-run"
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: submit_b300_eval.sh --benchmark colbench|tau2 [options] [--dry-run|--submit|--run-now] [-- <eval_script_args...>]

Options:
  --benchmark colbench|tau2   Eval suite: colbench (eval_colbench_backend.py) or tau2 (eval_unseen_crossfamily.py)
  --card auto|b300|h200       Fail-closed GPU card check (default: b300)
  --gpus 1|2|3|4              Number of GPUs (default: 2)
  --gpu-ids CSV               Physical GPU indices (e.g. 1, 0,1, 2,3)
  --pueue-group GRP           pueue queue group (default: auto from --gpu-ids)
  --label NAME                pueue task label
  --workspace-root DIR        Parent workspace root (default: /root/phai-data/lgx)
  --eval-runs-root DIR        Eval output parent dir (default: <workspace-root>/eval-runs)
  --dry-run                   Print plan only (default)
  --submit                    Enqueue into pueue
  --run-now                   Run directly in foreground
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --benchmark) BENCHMARK="$2"; shift 2 ;;
    --card) CARD="$2"; shift 2 ;;
    --gpus) NUM_GPUS="$2"; shift 2 ;;
    --gpu-ids) GPU_IDS="$2"; shift 2 ;;
    --pueue-group) PUEUE_GROUP="$2"; shift 2 ;;
    --label) JOB_LABEL="$2"; shift 2 ;;
    --workspace-root) WORKSPACE_ROOT="$2"; shift 2 ;;
    --eval-runs-root) EVAL_RUNS_DIR="$2"; shift 2 ;;
    --dry-run) ACTION="dry-run"; shift ;;
    --submit) ACTION="submit"; shift ;;
    --run-now) ACTION="run-now"; shift ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

export AREAL_WORKSPACE_ROOT="${WORKSPACE_ROOT%/}"
B300_WORKSPACE_ROOT="${AREAL_WORKSPACE_ROOT}"
EVAL_RUNS_DIR="${EVAL_RUNS_DIR:-${B300_WORKSPACE_ROOT}/eval-runs}"

if [[ -z "${GPU_IDS}" ]]; then
  case "${NUM_GPUS}" in
    1) GPU_IDS="1" ;;
    2) GPU_IDS="0,1" ;;
    3) GPU_IDS="0,1,2" ;;
    4) GPU_IDS="0,1,2,3" ;;
    *) echo "ERROR: --gpus must be 1|2|3|4 (got '${NUM_GPUS}')" >&2; exit 2 ;;
  esac
fi

if [[ "${ACTION}" != "dry-run" ]]; then
  DETECTED_CARD="$(b300_verify_card "${CARD}" "${GPU_IDS}")"
  echo "[b300-guard] Verified GPUs (${GPU_IDS}) match card=${DETECTED_CARD}"
fi

[[ -n "${PUEUE_GROUP}" ]] || PUEUE_GROUP="$(b300_default_pueue_group "${GPU_IDS}")"
b300_compute_ports "${GPU_IDS}"
[[ -n "${JOB_LABEL}" ]] || JOB_LABEL="b300-eval-${BENCHMARK}-g${NUM_GPUS}"

PY_BIN="${REPO_ROOT}/.venv/bin/python"
case "${BENCHMARK}" in
  colbench)
    EVAL_CMD=("${PY_BIN}" "${REPO_ROOT}/scripts/benchmark/eval/eval_colbench_backend.py" --gpus "${GPU_IDS}" "${EXTRA_ARGS[@]}")
    ;;
  tau2)
    EVAL_CMD=("${PY_BIN}" "${REPO_ROOT}/scripts/benchmark/eval/eval_unseen_crossfamily.py" --gpus "${GPU_IDS}" --port-offset "${B300_PORT_OFFSET}" "${EXTRA_ARGS[@]}")
    ;;
  *)
    echo "ERROR: Unsupported --benchmark '${BENCHMARK}'" >&2
    exit 2
    ;;
esac

mkdir -p "${EVAL_RUNS_DIR}/_b300_jobs"
JOB_SCRIPT="${EVAL_RUNS_DIR}/_b300_jobs/${JOB_LABEL}-$(date -u +%Y%m%dT%H%M%SZ).sh"
printf -v QUOTED_EVAL '%q ' "${EVAL_CMD[@]}"

cat > "${JOB_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export AREAL_WORKSPACE_ROOT=${B300_WORKSPACE_ROOT@Q}
export AREAL_MODELS_ROOT="\${AREAL_WORKSPACE_ROOT}/models"
export AREAL_DATASETS_ROOT="\${AREAL_WORKSPACE_ROOT}/datasets"
export SGLANG_STACK="\${AREAL_WORKSPACE_ROOT}/sglang-b300"
export FLASHINFER_CUBIN_DIR="\${SGLANG_STACK}/flashinfer-cubins"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${GPU_IDS@Q}
export PYTHONPATH=${REPO_ROOT@Q}
cd ${REPO_ROOT@Q}
exec ${QUOTED_EVAL}
EOF
chmod +x "${JOB_SCRIPT}"

echo "=== B300 Eval Plan ==="
echo "  benchmark   : ${BENCHMARK}"
echo "  gpus        : ${NUM_GPUS}x (${GPU_IDS}, pueue_group=${PUEUE_GROUP})"
echo "  eval_root   : ${EVAL_RUNS_DIR}"
echo "  job_script  : ${JOB_SCRIPT}"

case "${ACTION}" in
  dry-run)
    echo "[dry-run] Would enqueue: pueue add -g ${PUEUE_GROUP} --label ${JOB_LABEL} -- bash ${JOB_SCRIPT}"
    ;;
  submit)
    b300_ensure_pueue_group "${PUEUE_GROUP}"
    pueue add -g "${PUEUE_GROUP}" --label "${JOB_LABEL}" -- bash "${JOB_SCRIPT}"
    ;;
  run-now)
    exec bash "${JOB_SCRIPT}"
    ;;
esac
