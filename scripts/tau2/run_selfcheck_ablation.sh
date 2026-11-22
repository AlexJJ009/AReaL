#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Seven-arm self-check ablation on one 8xH200 pod: 2 cards serve the scorer,
# 6 train. Every arm runs PPO with `actor.adv_norm: null`, so the only variable
# across arms is omega_i (decision D1, 2026-11-21).
#
#   arm        selfcheck  prompt  variant  weighting
#   baseline   false      -       -        -
#   v43-traj   true       4.3     full     trajectory
#   v43-turn   true       4.3     full     turn
#   v43-lite   true       4.3     lite     trajectory
#   v42-traj   true       4.2     full     trajectory
#   v42-turn   true       4.2     full     turn
#   v42-lite   true       4.2     lite     trajectory
#
# Usage:
#   run_selfcheck_ablation.sh ARM [smoke|formal] [--check-config] [overrides...]
#   run_selfcheck_ablation.sh all [smoke|formal] [--keep-going] [overrides...]
#   run_selfcheck_ablation.sh list
#
# `smoke` and `formal` START TRAINING on the GPUs; `--check-config` is CPU-only
# and resolves the config and the task pool without launching workers.
#
# Required:
#   TAU2_PPO_ARTIFACT_ROOT   run output root (one subdirectory per arm)
#   TAU2_AREAL_PACK          absolute path to the AReaL v2 task pack
#   SAO_ARTIFACT_ROOT, HF_HUB_CACHE, TAU2_DATA_DIR, TAU2_DEEPSEEK_ENV_FILE
#                            as for scripts/tau2/run.sh
#   SELFCHECK_BASE_URL       scorer endpoint, e.g. http://127.0.0.1:23000/v1
#                            (not required for the baseline arm)
#
# Optional:
#   SELFCHECK_MODEL          [Qwen/Qwen3.8-27B-FP8] served name to request
#   TAU2_SELFCHECK_ENV_FILE  mode-0600 file exporting SELFCHECK_API_KEY; the
#                            value is never printed. Omit it for an endpoint
#                            without bearer auth (the scorer then warns once
#                            and sends a placeholder key).
#   TAU2_TRAIN_GPUS          [0,1,2,3,4,5] the six cards AReaL may use
#   TAU2_TRAIN_EPOCHS        [config default 8] epochs over the training pool.
#                            Steps = ceil(tasks * epochs / 128); size this
#                            against the pack actually mounted, because the
#                            cost of the whole study is seven times one arm.
#   TAU2_CHECKPOINT_EVERY    [10] saver cadence in global steps. Evaluation is
#                            offline, so these checkpoints are the deliverable.
#
# Telecom is excluded from the training pool (the arm configs pin
# `domains: [airline, retail]`), so TAU2_TELECOM_PACK is deliberately not read.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

ARMS=(baseline v43-traj v43-turn v43-lite v42-traj v42-turn v42-lite)

config_for() {
  case "$1" in
    baseline) printf 'config_selfcheck_baseline.yaml' ;;
    v43-traj) printf 'config_selfcheck_v43_traj.yaml' ;;
    v43-turn) printf 'config_selfcheck_v43_turn.yaml' ;;
    v43-lite) printf 'config_selfcheck_v43_lite.yaml' ;;
    v42-traj) printf 'config_selfcheck_v42_traj.yaml' ;;
    v42-turn) printf 'config_selfcheck_v42_turn.yaml' ;;
    v42-lite) printf 'config_selfcheck_v42_lite.yaml' ;;
    *) return 1 ;;
  esac
}

usage() {
  cat <<'EOF'
Usage:
  run_selfcheck_ablation.sh ARM [smoke|formal] [--check-config] [overrides...]
  run_selfcheck_ablation.sh all [smoke|formal] [--keep-going] [overrides...]
  run_selfcheck_ablation.sh list

ARM is one of: baseline v43-traj v43-turn v43-lite v42-traj v42-turn v42-lite

`smoke` and `formal` START TRAINING on the GPUs; `--check-config` is CPU-only.

Required: TAU2_PPO_ARTIFACT_ROOT TAU2_AREAL_PACK SELFCHECK_BASE_URL
          SAO_ARTIFACT_ROOT HF_HUB_CACHE TAU2_DATA_DIR TAU2_DEEPSEEK_ENV_FILE
Optional: SELFCHECK_MODEL TAU2_SELFCHECK_ENV_FILE TAU2_TRAIN_GPUS
          TAU2_TRAIN_EPOCHS TAU2_CHECKPOINT_EVERY TAU2_SAMPLES_PER_TASK

See the comment header of this file for what each one does.
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

ARM="$1"; shift
case "${ARM}" in
  -h|--help|help) usage; exit 0 ;;
  list) printf '%s\n' "${ARMS[@]}"; exit 0 ;;
esac
if [[ "${ARM}" != "all" ]] && ! config_for "${ARM}" >/dev/null; then
  printf 'Unknown arm: %s (one of: %s, all)\n' "${ARM}" "${ARMS[*]}" >&2
  exit 2
fi

MODE="${1:-formal}"
case "${MODE}" in
  smoke|formal) shift ;;
  *) MODE=formal ;;
esac

KEEP_GOING=0
PASSTHROUGH=()
for arg in "$@"; do
  if [[ "${arg}" == "--keep-going" ]]; then
    KEEP_GOING=1
  else
    PASSTHROUGH+=("${arg}")
  fi
done

: "${TAU2_PPO_ARTIFACT_ROOT:?Set TAU2_PPO_ARTIFACT_ROOT}"
: "${TAU2_AREAL_PACK:?Set TAU2_AREAL_PACK to the AReaL v2 task pack}"
# Checked before the first arm starts: in `all` mode an unset endpoint would
# otherwise surface only after the baseline arm had already finished training.
if [[ "${ARM}" != "baseline" ]]; then
  : "${SELFCHECK_BASE_URL:?Set SELFCHECK_BASE_URL to the scorer endpoint}"
fi

STUDY_ROOT="${TAU2_PPO_ARTIFACT_ROOT}/selfcheck-ablation"
mkdir -p "${STUDY_ROOT}"

# The scorer key never reaches the command line or the logs; only its presence
# is reported. run.sh applies the same 0600 rule to the DeepSeek key file.
if [[ -n "${TAU2_SELFCHECK_ENV_FILE:-}" ]]; then
  if [[ ! -f "${TAU2_SELFCHECK_ENV_FILE}" ]]; then
    printf 'TAU2_SELFCHECK_ENV_FILE does not exist: %s\n' \
      "${TAU2_SELFCHECK_ENV_FILE}" >&2
    exit 2
  fi
  if [[ "$(stat -c '%a' "${TAU2_SELFCHECK_ENV_FILE}")" != "600" ]]; then
    printf 'TAU2_SELFCHECK_ENV_FILE must have mode 0600: %s\n' \
      "${TAU2_SELFCHECK_ENV_FILE}" >&2
    exit 2
  fi
  set -a
  # shellcheck disable=SC1090
  source "${TAU2_SELFCHECK_ENV_FILE}"
  set +a
  : "${SELFCHECK_API_KEY:?SELFCHECK_API_KEY is missing from TAU2_SELFCHECK_ENV_FILE}"
fi

export SELFCHECK_MODEL="${SELFCHECK_MODEL:-Qwen/Qwen3.8-27B-FP8}"
# AReaL claims exactly the six training cards; the other two serve the scorer,
# which is an external endpoint rather than an AReaL worker.
export CUDA_VISIBLE_DEVICES="${TAU2_TRAIN_GPUS:-0,1,2,3,4,5}"
export TAU2_ACTOR_PATH="${TAU2_ACTOR_PATH:-Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export LITELLM_LOCAL_MODEL_COST_MAP=True

CHECKPOINT_EVERY="${TAU2_CHECKPOINT_EVERY:-10}"

run_arm() {
  local arm="$1"
  local config
  config="$(config_for "${arm}")"

  local run_root="${STUDY_ROOT}/${arm}"
  local log_dir="${run_root}/launch"
  mkdir -p "${log_dir}"
  local log_file
  log_file="${log_dir}/$(date -u +%Y%m%dT%H%M%SZ).log"

  local mode_ovr=()
  case "${MODE}" in
    smoke)
      # Two steps, no step-0 evaluation: enough to see the self-check path
      # end to end and read the trigger rate, not to compare arms.
      mode_ovr=(
        experiment_mode=qualification
        total_train_epochs=1
        total_train_steps=2
      )
      ;;
    formal) mode_ovr=(experiment_mode=formal) ;;
  esac
  if [[ -n "${TAU2_TRAIN_EPOCHS:-}" && "${MODE}" == "formal" ]]; then
    mode_ovr+=("total_train_epochs=${TAU2_TRAIN_EPOCHS}")
  fi

  printf '=== arm %s (%s, %s) ===\n' "${arm}" "${MODE}" "${config}"
  printf '    run root : %s\n' "${run_root}"
  printf '    log      : %s\n' "${log_file}"
  printf '    scorer   : %s (%s)\n' \
    "${SELFCHECK_BASE_URL:-n/a}" "${SELFCHECK_MODEL}"
  printf '    key      : %s\n' \
    "$([[ -n "${SELFCHECK_API_KEY:-}" ]] && echo 'SELFCHECK_API_KEY set' || echo 'unset')"

  # recover.mode=auto resumes this directory, so an arm keeps one run root.
  TAU2_RUN_ROOT="${run_root}" \
  TAU2_TRIAL_NAME="${arm}" \
  TAU2_PPO_CONFIG="${config}" \
    bash "${REPO_ROOT}/scripts/tau2/run.sh" policy mixed ppo \
      "train_task_packs=[${TAU2_AREAL_PACK}]" \
      "samples_per_task_per_epoch=${TAU2_SAMPLES_PER_TASK:-1}" \
      "saver.freq_steps=${CHECKPOINT_EVERY}" \
      "recover.freq_steps=${CHECKPOINT_EVERY}" \
      "${mode_ovr[@]}" "${PASSTHROUGH[@]}" 2>&1 | tee -a "${log_file}"
  # tee is the last pipeline element; read the launcher's own status.
  return "${PIPESTATUS[0]}"
}

if [[ "${ARM}" != "all" ]]; then
  run_arm "${ARM}"
  exit $?
fi

declare -a FAILED=()
for arm in "${ARMS[@]}"; do
  status=0
  run_arm "${arm}" || status=$?
  if [[ "${status}" -ne 0 ]]; then
    FAILED+=("${arm}:${status}")
    printf 'arm %s exited %d\n' "${arm}" "${status}" >&2
    if [[ "${KEEP_GOING}" -eq 0 ]]; then
      printf 'Stopping; pass --keep-going to run the remaining arms anyway.\n' >&2
      break
    fi
  fi
done

printf '\n=== summary (%s) ===\n' "${MODE}"
for arm in "${ARMS[@]}"; do
  entry=""
  for f in "${FAILED[@]+"${FAILED[@]}"}"; do
    [[ "${f%%:*}" == "${arm}" ]] && entry="${f##*:}"
  done
  if [[ -n "${entry}" ]]; then
    printf '  %-9s FAILED (exit %s)\n' "${arm}" "${entry}"
  else
    printf '  %-9s %s\n' "${arm}" "${STUDY_ROOT}/${arm}"
  fi
done
if [[ "${#FAILED[@]}" -gt 0 ]]; then
  exit 1
fi
