#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Clean launcher for User-Aware / Heterogeneous-User-Pool PPO arms on one 8xH200 pod:
#   GPU 0     Qwen/Qwen3.8-27B-FP8          :23000 (strong user + unified NL judge)
#   GPU 1     Qwen/Qwen3-4B-Instruct-2507   :23001 (weak user)
#             Qwen/Qwen3.5-4B               :23002 (medium user)
#   GPU 2-7   AReaL PPO training + in-training async evaluation (6 GPUs)
#
# Retains the checkpoint sweeper and post-run recover_checkpoint cleanup from
# the 2026-11-23 PPO launcher (without any self-check code or flags).
#
# Usage:
#   run_user_aware_ppo.sh ARM [smoke|formal] [--check-config] [overrides...]
#
# Required:
#   TAU2_PPO_ARTIFACT_ROOT   run output root (one subdirectory per arm)
#   TAU2_AREAL_PACK          absolute path to the AReaL v2 task pack
#   SAO_ARTIFACT_ROOT, HF_HUB_CACHE, TAU2_DATA_DIR
#   TAU2_USER_ENV_FILE       mode-0600 file exporting the user/judge API key
#   TAU2_USER_KEY_NAME       variable name exported in TAU2_USER_ENV_FILE
#                            (default: TAU2_LOCAL_USER_API_KEY)
#
# Optional:
#   TAU2_PPO_CONFIG          [config_user_aware_ppo.yaml] config file in examples/tau2/
#   TAU2_TRAIN_GPUS          [2,3,4,5,6,7] GPUs exposed to AReaL
#   TAU2_TRAIN_EPOCHS        [config default 8] epochs over the training pool
#   TAU2_CHECKPOINT_EVERY    [10] saver/recover/evaluator cadence in global steps
#   TAU2_CHECKPOINT_KEEP     [2] saved checkpoints to keep per engine
#   TAU2_SAMPLES_PER_TASK    [1] samples per task per epoch
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  run_user_aware_ppo.sh ARM [smoke|formal] [--check-config] [overrides...]

`smoke` and `formal` START TRAINING on the GPUs; `--check-config` is CPU-only.

Required: TAU2_PPO_ARTIFACT_ROOT TAU2_AREAL_PACK
          SAO_ARTIFACT_ROOT HF_HUB_CACHE TAU2_DATA_DIR
          TAU2_USER_ENV_FILE
Optional: TAU2_USER_KEY_NAME TAU2_PPO_CONFIG TAU2_TRAIN_GPUS
          TAU2_TRAIN_EPOCHS TAU2_CHECKPOINT_EVERY TAU2_CHECKPOINT_KEEP
          TAU2_SAMPLES_PER_TASK
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

ARM="$1"; shift
case "${ARM}" in
  -h|--help|help) usage; exit 0 ;;
esac

MODE="${1:-formal}"
case "${MODE}" in
  smoke|formal) shift ;;
  *) MODE=formal ;;
esac

PASSTHROUGH=("$@")

: "${TAU2_PPO_ARTIFACT_ROOT:?Set TAU2_PPO_ARTIFACT_ROOT}"
: "${TAU2_AREAL_PACK:?Set TAU2_AREAL_PACK to the AReaL v2 task pack}"

STUDY_ROOT="${TAU2_PPO_ARTIFACT_ROOT}/user-aware-ppo"
mkdir -p "${STUDY_ROOT}"

export TAU2_USER_KEY_NAME="${TAU2_USER_KEY_NAME:-TAU2_LOCAL_USER_API_KEY}"
export CUDA_VISIBLE_DEVICES="${TAU2_TRAIN_GPUS:-2,3,4,5,6,7}"
export AREAL_PORT_RANGE="${AREAL_PORT_RANGE:-10000:29999}"
export TAU2_ACTOR_PATH="${TAU2_ACTOR_PATH:-Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export LITELLM_LOCAL_MODEL_COST_MAP=True

# When SAO_ARTIFACT_ROOT/env/cuda-12.9 points to zjy's GPFS cu13 toolchain on pods
# without /usr/local/cuda-12.9, supply the matching cu13 headers & libcudart.so for
# FlashInfer JIT compilation.
_cu13_inc="/root/phai-data/zjy/sglang-qwen38/venv/lib/python3.12/site-packages/nvidia/cu13/include"
_cu13_lib="/root/phai-data/zjy/sglang-qwen38/venv/lib/python3.12/site-packages/nvidia/cu13/lib"
if [[ -d "${_cu13_inc}" && -z "${NVCC_PREPEND_FLAGS:-}" ]]; then
  export NVCC_PREPEND_FLAGS="-Xcompiler -idirafter,${_cu13_inc}/cccl -Xcompiler -idirafter,${_cu13_inc}"
  if [[ -n "${SAO_ARTIFACT_ROOT:-}" ]]; then
    mkdir -p "${SAO_ARTIFACT_ROOT}/env/cuda-lib"
    ln -sfn "${_cu13_lib}/libcudart.so.13" "${SAO_ARTIFACT_ROOT}/env/cuda-lib/libcudart.so"
    export LIBRARY_PATH="${SAO_ARTIFACT_ROOT}/env/cuda-lib:/usr/lib/x86_64-linux-gnu:${_cu13_lib}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
  fi
fi

ulimit -n 65536 2>/dev/null || true

CONFIG="${TAU2_PPO_CONFIG:-config_user_aware_ppo.yaml}"
CHECKPOINT_EVERY="${TAU2_CHECKPOINT_EVERY:-10}"
CHECKPOINT_KEEP="${TAU2_CHECKPOINT_KEEP:-2}"

# Keep the newest CHECKPOINT_KEEP saved checkpoints per engine (default + critic).
checkpoint_sweep_once() {
  local base="$1" keep="$2" engine_dir n i
  [[ -n "${base}" && -d "${base}" ]] || return 0
  while IFS= read -r engine_dir; do
    local -a ckpts=()
    while IFS= read -r line; do ckpts+=("${line#* }"); done < <(
      find "${engine_dir}" -mindepth 1 -maxdepth 1 -type d -name 'epoch*globalstep*' -printf '%f\n' 2>/dev/null \
        | sed -E 's/.*globalstep([0-9]+)$/\1 &/' | sort -n)
    n=${#ckpts[@]}
    (( n > keep )) || continue
    for (( i = 0; i < n - keep; i++ )); do
      [[ -n "${ckpts[$i]}" ]] || continue
      rm -rf -- "${engine_dir}/${ckpts[$i]}"
    done
  done < <(find "${base}" -mindepth 1 -type d \( -name default -o -name critic \) 2>/dev/null)
}

SWEEPER_PID=""
start_checkpoint_sweeper() {
  local run_root="$1"
  local log="$2"
  [[ -n "${run_root}" ]] || return 0
  (
    while :; do
      sleep 60
      checkpoint_sweep_once "${run_root}/checkpoints" "${CHECKPOINT_KEEP}" \
        || echo "sweeper: sweep failed (rc $?); continuing"
    done
  ) >>"${log}" 2>&1 &
  SWEEPER_PID=$!
}

stop_checkpoint_sweeper() {
  [[ -n "${SWEEPER_PID}" ]] || return 0
  local pid="${SWEEPER_PID}"
  SWEEPER_PID=""
  kill "${pid}" 2>/dev/null || true
  wait "${pid}" 2>/dev/null || true
  return 0
}

trap stop_checkpoint_sweeper EXIT INT TERM

# Prune recover_checkpoint only after exit 0; failed runs keep it for auto-resume.
prune_arm_recover_state() {
  local run_root="$1"
  local arm="$2"
  local base="${run_root%/}/checkpoints"
  local freed=0 d
  [[ -n "${run_root}" && "${run_root}" == /*/* && -d "${base}" ]] || return 0
  local sz
  while IFS= read -r -d '' d; do
    sz=$(du -sm "${d}" 2>/dev/null | cut -f1)
    freed=$((freed + ${sz:-0}))
    rm -rf -- "${d}"
  done < <(find "${base}" -mindepth 1 -type d -name recover_checkpoint -print0 2>/dev/null)
  printf 'arm %s: freed %d MiB of recover state\n' "${arm}" "${freed}"
}

run_root="${STUDY_ROOT}/${ARM}"
log_dir="${run_root}/launch"
mkdir -p "${log_dir}"
log_file="${log_dir}/$(date -u +%Y%m%dT%H%M%SZ).log"

mode_ovr=()
case "${MODE}" in
  smoke)
    mode_ovr=(
      experiment_mode=qualification
      evaluator.eval_before_train=false
      total_train_epochs=1
      total_train_steps=2
    )
    ;;
  formal)
    mode_ovr=(
      experiment_mode=formal
      evaluator.eval_before_train=false
    )
    ;;
esac
if [[ -n "${TAU2_TRAIN_EPOCHS:-}" && "${MODE}" == "formal" ]]; then
  mode_ovr+=("total_train_epochs=${TAU2_TRAIN_EPOCHS}")
fi

printf '=== arm %s (%s, %s) ===\n' "${ARM}" "${MODE}" "${CONFIG}"
printf '    run root : %s\n' "${run_root}"
printf '    log      : %s\n' "${log_file}"
printf '    gpus     : %s\n' "${CUDA_VISIBLE_DEVICES}"

start_checkpoint_sweeper "${run_root}" "${log_file}"

TAU2_RUN_ROOT="${run_root}" \
TAU2_TRIAL_NAME="${ARM}" \
TAU2_PPO_CONFIG="${CONFIG}" \
  bash "${REPO_ROOT}/scripts/tau2/run.sh" policy mixed ppo \
    "train_task_packs=[${TAU2_AREAL_PACK}]" \
    "samples_per_task_per_epoch=${TAU2_SAMPLES_PER_TASK:-1}" \
    "saver.freq_steps=${CHECKPOINT_EVERY}" \
    "recover.freq_steps=${CHECKPOINT_EVERY}" \
    "evaluator.freq_steps=${CHECKPOINT_EVERY}" \
    "${mode_ovr[@]}" "${PASSTHROUGH[@]}" 2>&1 | tee -a "${log_file}"
status="${PIPESTATUS[0]}"
stop_checkpoint_sweeper
checkpoint_sweep_once "${run_root}/checkpoints" "${CHECKPOINT_KEEP}"
[[ "${status}" -eq 0 ]] && prune_arm_recover_state "${run_root}" "${ARM}"
exit "${status}"
