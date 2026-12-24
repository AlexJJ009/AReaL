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
#   TAU2_CHECKPOINT_KEEP_MODE [best_latest] retention policy: best_latest | latest
#   TAU2_BEST_METRIC         [eval/reward_mean] async-eval metric key for best ckpt
#   TAU2_SAMPLES_PER_TASK    [1] samples per task per epoch
#   TAU2_ROLLOUT_DISABLE_RADIX_CACHE [false] set true to disable GPU L1 RadixCache on rollout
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
_cu13_root=""
for _cand in \
  "${SGLANG_STACK:-/root/phai-data/lgx/sglang-b300}/venv/lib/python3.12/site-packages/nvidia/cu13" \
  "${REPO_ROOT}/.venv/lib/python3.12/site-packages/nvidia/cu13" \
  "/root/phai-data/zjy/sglang-qwen38/venv/lib/python3.12/site-packages/nvidia/cu13"; do
  if [[ -d "${_cand}/include" && -f "${_cand}/lib/libcudart.so.13" ]]; then
    _cu13_root="${_cand}"
    break
  fi
done
if [[ -n "${_cu13_root}" && -z "${NVCC_PREPEND_FLAGS:-}" ]]; then
  _cu13_inc="${_cu13_root}/include"
  _cu13_lib="${_cu13_root}/lib"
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
CRITIC_CHECKPOINT_KEEP="${TAU2_CRITIC_CHECKPOINT_KEEP:-${CHECKPOINT_KEEP}}"
CHECKPOINT_KEEP_MODE="${TAU2_CHECKPOINT_KEEP_MODE:-best_latest}"
BEST_METRIC="${TAU2_BEST_METRIC:-eval/reward_mean}"
STAGE_TO_GDRIVE="${TAU2_STAGE_TO_GDRIVE:-1}"
GDRIVE_SWEEPER_SCRIPT="${REPO_ROOT}/scripts/ailab/checkpoint_stage_sweeper.sh"
GDRIVE_STAGING_ROOT="${TAU2_GDRIVE_STAGING_ROOT:-${TAU2_PPO_ARTIFACT_ROOT%/}/_gdrive_staging}"

# Resolve the best checkpoint directory basename (e.g. epoch5epochstep4globalstep59)
# from completed async-eval JSONs under run_root/evidence/async-eval/*.json.
resolve_best_checkpoint_name() {
  local run_root="$1" metric="$2"
  local eval_dir="${run_root%/}/evidence/async-eval"
  [[ -d "${eval_dir}" ]] || return 0
  python3 - "${eval_dir}" "${metric}" <<'PY' 2>/dev/null || true
import glob, json, os, sys

eval_dir, metric = sys.argv[1], sys.argv[2]
best_score = None
best_ver = -1
best_name = ""
for path in sorted(glob.glob(os.path.join(eval_dir, "*.json"))):
    try:
        with open(path, encoding="utf-8") as fh:
            rec = json.load(fh)
    except Exception:
        continue
    if rec.get("status") != "completed":
        continue
    metrics = rec.get("metrics") or {}
    val = metrics.get(metric)
    if val is None or isinstance(val, bool):
        continue
    score = float(val)
    ckpt_path = str(rec.get("checkpoint_path") or "").rstrip("/")
    ckpt_name = os.path.basename(ckpt_path) if ckpt_path else ""
    if not ckpt_name:
        continue
    ver = int(rec.get("version") or 0)
    if best_score is None or score > best_score or (score == best_score and ver > best_ver):
        best_score = score
        best_ver = ver
        best_name = ckpt_name
if best_name:
    print(best_name)
PY
}

# Keep CHECKPOINT_KEEP saved checkpoints per engine (default + critic).
# In best_latest mode (default when keep >= 2): always preserve the best checkpoint
# by BEST_METRIC (if present in engine_dir) plus the newest remaining slots.
checkpoint_sweep_once() {
  local base="$1" keep="$2" run_root="${3:-}" mode="${4:-${CHECKPOINT_KEEP_MODE:-best_latest}}"
  local metric="${5:-${BEST_METRIC:-eval/reward_mean}}" critic_keep="${6:-${CRITIC_CHECKPOINT_KEEP:-${keep}}}"
  local engine_dir engine_keep n i best_name=""
  [[ -n "${base}" && -d "${base}" ]] || return 0
  if [[ "${mode}" == "best_latest" && "${keep}" -ge 2 && -n "${run_root}" ]]; then
    best_name="$(resolve_best_checkpoint_name "${run_root}" "${metric}")"
  fi
  while IFS= read -r engine_dir; do
    engine_keep="${keep}"
    if [[ "${engine_dir}" == */critic ]]; then
      engine_keep="${critic_keep}"
    fi
    local -a ckpts=()
    while IFS= read -r line; do
      local cname="${line#* }"
      [[ -f "${engine_dir}/${cname}/config.json" ]] || continue
      ckpts+=("${cname}")
    done < <(
      find "${engine_dir}" -mindepth 1 -maxdepth 1 -type d -name 'epoch*globalstep*' -printf '%f\n' 2>/dev/null \
        | sed -E 's/.*globalstep([0-9]+)$/\1 &/' | sort -n)
    n=${#ckpts[@]}
    (( n > engine_keep )) || continue
    local has_best=0
    if [[ -n "${best_name}" && "${engine_keep}" -ge 2 ]]; then
      for c in "${ckpts[@]}"; do
        if [[ "${c}" == "${best_name}" ]]; then
          has_best=1
          break
        fi
      done
    fi
    local -a keep_set=()
    if (( has_best )); then
      keep_set+=("${best_name}")
    fi
    for (( i = n - 1; i >= 0 && ${#keep_set[@]} < engine_keep; i-- )); do
      local cand="${ckpts[$i]}"
      if (( has_best )) && [[ "${cand}" == "${best_name}" ]]; then
        continue
      fi
      keep_set+=("${cand}")
    done
    for c in "${ckpts[@]}"; do
      local keep_it=0 k
      for k in "${keep_set[@]}"; do
        if [[ "${c}" == "${k}" ]]; then
          keep_it=1
          break
        fi
      done
      (( keep_it )) && continue
      [[ -n "${c}" ]] || continue
      rm -rf -- "${engine_dir}/${c}"
    done
  done < <(find "${base}" -mindepth 1 -type d \( -name default -o -name critic \) 2>/dev/null)
}

run_checkpoint_sweep() {
  local action="$1"
  local run_root="$2"
  if [[ "${STAGE_TO_GDRIVE}" -eq 1 && -x "${GDRIVE_SWEEPER_SCRIPT}" ]]; then
    PPO_RUNS_ROOT="${TAU2_PPO_ARTIFACT_ROOT}" \
    STAGING_ROOT="${GDRIVE_STAGING_ROOT}" \
    CHECKPOINT_KEEP="${CHECKPOINT_KEEP}" \
    ACTOR_CHECKPOINT_KEEP="${CHECKPOINT_KEEP}" \
    CRITIC_CHECKPOINT_KEEP="${CRITIC_CHECKPOINT_KEEP}" \
    CHECKPOINT_KEEP_MODE="${CHECKPOINT_KEEP_MODE}" \
    BEST_METRIC="${BEST_METRIC}" \
    REQUIRE_EVAL_EVIDENCE="${TAU2_REQUIRE_EVAL_EVIDENCE:-auto}" \
      bash "${GDRIVE_SWEEPER_SCRIPT}" "${action}" "${run_root}"
  else
    checkpoint_sweep_once "${run_root}/checkpoints" "${CHECKPOINT_KEEP}" "${run_root}" "${CHECKPOINT_KEEP_MODE}" "${BEST_METRIC}" "${CRITIC_CHECKPOINT_KEEP}"
  fi
}

SWEEPER_PID=""
start_checkpoint_sweeper() {
  local run_root="$1"
  local log="$2"
  [[ -n "${run_root}" ]] || return 0
  (
    while :; do
      sleep 60
      run_checkpoint_sweep "sweep-once" "${run_root}" \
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
    "sglang.disable_radix_cache=${TAU2_ROLLOUT_DISABLE_RADIX_CACHE:-false}" \
    "${mode_ovr[@]}" "${PASSTHROUGH[@]}" 2>&1 | tee -a "${log_file}"
status="${PIPESTATUS[0]}"
stop_checkpoint_sweeper
if [[ "${status}" -eq 0 ]]; then
  run_checkpoint_sweep "finalize" "${run_root}" >>"${log_file}" 2>&1 || true
else
  run_checkpoint_sweep "sweep-once" "${run_root}" >>"${log_file}" 2>&1 || true
fi
[[ "${status}" -eq 0 ]] && prune_arm_recover_state "${run_root}" "${ARM}"
exit "${status}"
