#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Seven-arm self-check ablation on one 8xH200 pod: 2 cards serve the 27B
# self-check scorer, 1 the local user simulator / NL judge, 5 train and
# evaluate (see
# the resource layout in examples/tau2/config_selfcheck_ablation.yaml). Every
# arm runs PPO with `actor.adv_norm: null`, so the only variable across arms is
# omega_i (decision D1, 2026-11-21).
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
#   SAO_ARTIFACT_ROOT, HF_HUB_CACHE, TAU2_DATA_DIR
#                            as for scripts/tau2/run.sh
#   TAU2_USER_ENV_FILE       mode-0600 file exporting the user-simulator and
#   TAU2_USER_KEY_NAME       NL-judge bearer key, and the variable it is in.
#                            The arm configs run both roles on the local
#                            Qwen3-4B service, so this is TAU2_LOCAL_USER_API_KEY
#                            and the gateway key, not a DeepSeek key.
#   SELFCHECK_BASE_URL       scorer endpoint, e.g. http://127.0.0.1:23000/v1
#                            (not required for the baseline arm)
#
# Optional:
#   SELFCHECK_MODEL          [Qwen/Qwen3.8-27B-FP8] served name to request
#   TAU2_SELFCHECK_ENV_FILE  mode-0600 file exporting SELFCHECK_API_KEY; the
#                            value is never printed. Omit it for an endpoint
#                            without bearer auth (the scorer then warns once
#                            and sends a placeholder key).
#   TAU2_TRAIN_GPUS          [3,4,5,6,7] the five cards AReaL may use: rollout 2,
#                            actor+critic 2, in-training evaluation 1. GPU 0-1
#                            serve the self-check scorer and GPU 2 the user
#                            simulator.
#   TAU2_TRAIN_EPOCHS        [config default 8] epochs over the training pool.
#                            Steps = ceil(tasks * epochs / 128); size this
#                            against the pack actually mounted, because the
#                            cost of the whole study is seven times one arm.
#   TAU2_CHECKPOINT_EVERY    [10] saver cadence in global steps, matching
#                            evaluator.freq_steps: every save is a point on the
#                            actor and critic curves.
#   TAU2_CHECKPOINT_KEEP     [2] how many saved checkpoints to keep per engine.
#                            A sweeper deletes older ones while the arm runs, so
#                            disk holds the newest two rather than all five.
#                            One save is 8.3 GB of actor plus 7.6 GB of critic
#                            weights, and the shared GPFS fileset had ~240 GB
#                            free on 2026-11-22 (254 GB earlier that day, before
#                            the smoke arms were pruned) -- keeping all of them
#                            for seven arms
#                            does not fit. Evaluation is now in-training
#                            (offline_eval_only: false), so a checkpoint no longer
#                            has to survive until a later offline pass reads it.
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
          SAO_ARTIFACT_ROOT HF_HUB_CACHE TAU2_DATA_DIR
          TAU2_USER_ENV_FILE TAU2_USER_KEY_NAME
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
# AReaL claims exactly the training cards; the other five serve the scorer and
# the user simulator, which are external endpoints rather than AReaL workers.
export CUDA_VISIBLE_DEVICES="${TAU2_TRAIN_GPUS:-3,4,5,6,7}"
export TAU2_ACTOR_PATH="${TAU2_ACTOR_PATH:-Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export LITELLM_LOCAL_MODEL_COST_MAP=True

# Headroom, not a fix for anything observed. Every in-flight episode holds HTTP
# connections to the user simulator, the NL judge and (on the self-check arms)
# the scorer, and an eval round adds its own; at
# rollout.max_concurrent_rollouts=256 plus 128 eval episodes, the 1024 open-file
# soft limit the pueue daemon passes down is thin. It was NOT the cause of the
# `[Errno 9] Bad file descriptor` rejections on the 2026-11-22 smoke: that run
# logged 14 EBADF and **zero** "too many open files", so nothing exhausted its
# fds. The hard limit is high on this pod (an SGLang server had 1048576), so
# only the soft limit moves. Best effort: a container that caps the hard limit
# must not stop the run.
ulimit -n 65536 2>/dev/null || true

CHECKPOINT_EVERY="${TAU2_CHECKPOINT_EVERY:-10}"
CHECKPOINT_KEEP="${TAU2_CHECKPOINT_KEEP:-2}"

# Checkpoint retention. The study saves actor and critic every CHECKPOINT_EVERY
# steps so both curves have points, but it cannot keep every save: measured
# 2026-11-22, one save is 8.3 GB (actor) + 7.6 GB (critic), and a running arm also
# holds a 92 GB recover_checkpoint. Seven arms x five saves does not fit in the
# ~240 GB the shared GPFS fileset had free on 2026-11-22.
#
# So a sweeper runs alongside the arm and keeps the newest CHECKPOINT_KEEP saves
# per engine. It only ever deletes saves older than the newest ones, so it cannot
# race the save in progress.
#
# NOTE: the second retained slot is "previous", not "best". Selecting by score
# needs no AReaL change but is not done here: the eval engine already writes
# every eval episode to <stats log path>/eval-rollout/<weight_version>/*.jsonl
# with its rewards (areal/infra/workflow_executor.py:1035,1208), so a step/score
# mapping exists on disk -- but the directory is named by the batch's max weight
# version rather than the global step, and the mapping has to survive a
# recover.mode=auto resume. Both need checking before this function is allowed
# to choose what to delete.
checkpoint_sweep_once() {
  local base="$1" keep="$2" engine_dir n i
  [[ -n "${base}" && -d "${base}" ]] || return 0
  while IFS= read -r engine_dir; do
    local -a ckpts=()
    # Order by the globalstep the directory name ends with, oldest first.
    while IFS= read -r line; do ckpts+=("${line#* }"); done < <(
      find "${engine_dir}" -mindepth 1 -maxdepth 1 -type d -name 'epoch*globalstep*' -printf '%f\n' 2>/dev/null \
        | sed -E 's/.*globalstep([0-9]+)$/\1 &/' | sort -n)
    n=${#ckpts[@]}
    (( n > keep )) || continue
    for (( i = 0; i < n - keep; i++ )); do
      # Insurance on an `rm -rf`: an empty element would make this
      # `rm -rf -- "${engine_dir}/"` and take the engine directory with it.
      [[ -n "${ckpts[$i]}" ]] || continue
      rm -rf -- "${engine_dir}/${ckpts[$i]}"
    done
  done < <(find "${base}" -mindepth 1 -type d \( -name default -o -name critic \) 2>/dev/null)
}

SWEEPER_PID=""
# The redirection is not cosmetic. A background subshell inherits the launcher's
# stdout, which in `run_arm` is a pipe into `tee`; if the sweeper ever outlives
# the launcher (SIGKILL, or the pre-fix bug below) it holds that pipe open and
# every reader downstream waits forever. That is what the two "SSH deadline"
# cut-offs on 2026-11-22 actually were: a `--check-config` whose `grep | head`
# consumer never saw EOF because an orphaned sweeper still owned the write end.
# Pointing the sweeper at the arm log removes the mechanism and keeps any `rm`
# error on record.
start_checkpoint_sweeper() {
  local run_root="$1"
  local log="$2"
  [[ -n "${run_root}" ]] || return 0
  (
    while :; do
      sleep 60
      # The subshell inherits errexit, so without this a single failed `rm`
      # would kill the sweeper and silently stop enforcing retention for the
      # rest of the arm -- the kind of absence that never renders as a failure.
      checkpoint_sweep_once "${run_root}/checkpoints" "${CHECKPOINT_KEEP}" \
        || echo "sweeper: sweep failed (rc $?); continuing"
    done
  ) >>"${log}" 2>&1 &
  SWEEPER_PID=$!
}

# Both `kill` and `wait` are expected to "fail" here and neither failure means
# anything: `wait` on a process this function just SIGTERMed returns 143, and a
# second call finds the pid already reaped and `kill` returns 1. Under `set -e`
# the bare 143 aborted the script mid-function, so `SWEEPER_PID=""` never ran,
# the EXIT trap re-entered with the stale pid, and its failing `kill` became the
# script's exit status: a successful single-arm `--check-config` exited 1
# (measured 2026-11-22; `all` mode hid it because `run_arm || status=$?` puts the
# function in a condition context, where errexit is suspended). So clear the pid
# before signalling -- the trap must find nothing to re-do -- and swallow both
# statuses explicitly.
stop_checkpoint_sweeper() {
  [[ -n "${SWEEPER_PID}" ]] || return 0
  local pid="${SWEEPER_PID}"
  SWEEPER_PID=""
  kill "${pid}" 2>/dev/null || true
  wait "${pid}" 2>/dev/null || true
  return 0
}

# Without this the sweeper outlives a killed launcher and loops forever: a
# --check-config run cut short by an SSH deadline on 2026-11-22 left one behind
# (`ps -eo pid,ppid,args | grep 'slee[p] 6'` found it still spinning).
trap stop_checkpoint_sweeper EXIT INT TERM

# Once an arm has finished cleanly its recover_checkpoint -- actor and critic model
# plus optimizer state, 92 GB, overwritten in place during the run -- has nothing
# left to recover. Only on exit 0: a failed arm keeps it so recover.mode=auto can
# resume. The saved checkpoints themselves are left alone; the sweeper owns those.
prune_arm_recover_state() {
  # One `local` per dependent assignment: `local a="$1" b="${a}/x"` does NOT see
  # a's new value, it expands the old (here empty) one, and b became "/checkpoints"
  # -- a find-and-delete rooted at /. The absolute-path guard below is the backstop.
  local run_root="$1"
  local arm="$2"
  local base="${run_root%/}/checkpoints"
  local freed=0 d
  [[ -n "${run_root}" && "${run_root}" == /*/* && -d "${base}" ]] || return 0
  local sz
  while IFS= read -r -d '' d; do
    # `$((freed + $(du …)))` is the same errexit trap as the sweeper's `wait`:
    # a failed `du` makes the substitution empty, the arithmetic a syntax error,
    # and the abort leaves half the recover state on disk.
    sz=$(du -sm "${d}" 2>/dev/null | cut -f1)
    freed=$((freed + ${sz:-0}))
    rm -rf -- "${d}"
  done < <(find "${base}" -mindepth 1 -type d -name recover_checkpoint -print0 2>/dev/null)
  printf 'arm %s: freed %d MiB of recover state\n' "${arm}" "${freed}"
}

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
      # eval_before_train must equal (experiment_mode == formal); see
      # validate_ppo_contract in examples/tau2/train.py. Set here, with the mode,
      # so the two cannot drift apart.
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
        evaluator.eval_before_train=true
      )
      ;;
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

  start_checkpoint_sweeper "${run_root}" "${log_file}"

  # recover.mode=auto resumes this directory, so an arm keeps one run root.
  TAU2_RUN_ROOT="${run_root}" \
  TAU2_TRIAL_NAME="${arm}" \
  TAU2_PPO_CONFIG="${config}" \
    bash "${REPO_ROOT}/scripts/tau2/run.sh" policy mixed ppo \
      "train_task_packs=[${TAU2_AREAL_PACK}]" \
      "samples_per_task_per_epoch=${TAU2_SAMPLES_PER_TASK:-1}" \
      "saver.freq_steps=${CHECKPOINT_EVERY}" \
      "recover.freq_steps=${CHECKPOINT_EVERY}" \
      "evaluator.freq_steps=${CHECKPOINT_EVERY}" \
      "${mode_ovr[@]}" "${PASSTHROUGH[@]}" 2>&1 | tee -a "${log_file}"
  # tee is the last pipeline element; read the launcher's own status.
  local status="${PIPESTATUS[0]}"
  stop_checkpoint_sweeper
  checkpoint_sweep_once "${run_root}/checkpoints" "${CHECKPOINT_KEEP}"
  [[ "${status}" -eq 0 ]] && prune_arm_recover_state "${run_root}" "${arm}"
  return "${status}"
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
