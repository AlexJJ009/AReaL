#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Unified ColBench-Backend 4-GPU PPO / User-Aware PPO launcher.
#
# Presets (PRESET argument):
#   warmup               20-step pure critic + OnlineUserMemory warmup on 3 Qwen users
#   1user_whiten         Arm 1: Standard single-user PPO (27B user) with batch-whitened GAE
#   uacritic_userseq128  Arm 2: Full UA-PPO on 3 Qwen users (warm-started from warmup)
#   3user_whiten         Arm 3: Standard 3-user PPO with batch-whitened GAE
#   uacritic_bal         Optional ablation: UA-Critic + user_bal (token-balanced)
#   uacritic_emalen      Optional ablation: UA-Critic + user_ema_len (per-user EMA mean length)
#   uacritic_turn_mean   UA-Critic + turn_mean (Actor turn-mean, floor 64, cross-turn sum)
#   uacritic_turn_sqrt   UA-Critic + turn_sqrt (Actor turn-sqrt, floor 64, cross-turn sum)
#   uacritic_userwhiten_bal       UA-Critic + per-user adv_norm + user_bal
#   uacritic_userwhiten_turn_mean UA-Critic + per-user adv_norm + turn_mean (floor 64)
#   uacritic_userwhiten_turn_sqrt UA-Critic + per-user adv_norm + turn_sqrt (floor 64)
#   *_nowarm             Append _nowarm to any uacritic_* preset (or USE_WARMUP=0) for cold-start
#
# Usage:
#   run_colbench_ppo.sh <PRESET> [formal|smoke] [--check-config] [extra_overrides...]
#
# Key environment toggles:
#   COLBENCH_PPO_ARTIFACT_ROOT   [default: /root/phai-data/lgx/ppo-runs]
#   COLBENCH_STUDY_NAME          [default: colbench-user-aware-ppo]
#   COLBENCH_TRAIN_GPUS          [default: 1,2,3] (3 GPUs for AReaL; GPU 0 runs user sims)
#   REWARD_MODE                  [default: pass_frac] (pass_frac | strict_pass)
#   TRAIN_STEPS                  [default: 160]
#   TRAIN_EPOCHS                 [default: 3]
#   WARMUP_STEPS                 [default: 20]
#   USER_SEQ_MIN_TOKENS          [default: 128]
#   GRAD_COS_FREQ                [default: 10]
#   CHECKPOINT_EVERY             [default: 10]
#   EVAL_EVERY                   [default: 20] (3-user x 1000-task async eval on GPU 0 :30090)
#   CHECKPOINT_KEEP              [default: 2] (best + latest kept on GPFS; older staged for Drive)
#   STAGE_TO_GDRIVE              [default: 1] (1 = stage evicted checkpoints to _gdrive_staging)
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  run_colbench_ppo.sh <warmup|1user_whiten|uacritic_userseq128|3user_whiten|uacritic_bal|uacritic_emalen|uacritic_turn_mean|uacritic_turn_sqrt|uacritic_userwhiten_bal|uacritic_userwhiten_turn_mean|uacritic_userwhiten_turn_sqrt> [formal|smoke] [--check-config] [overrides...]

Examples:
  # CPU-only config verification (no GPUs or API keys needed):
  bash scripts/colbench/run_colbench_ppo.sh 1user_whiten formal --check-config
  bash scripts/colbench/run_colbench_ppo.sh uacritic_userseq128 formal --check-config
  bash scripts/colbench/run_colbench_ppo.sh 3user_whiten formal --check-config
  REWARD_MODE=strict_pass bash scripts/colbench/run_colbench_ppo.sh uacritic_userseq128 formal --check-config
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

PRESET="$1"
shift
case "${PRESET}" in
  -h|--help|help)
    usage
    exit 0
    ;;
esac

MODE="formal"
if [[ $# -gt 0 ]]; then
  case "$1" in
    formal|smoke)
      MODE="$1"
      shift
      ;;
  esac
fi

IS_CHECK_CONFIG=0
for arg in "$@"; do
  if [[ "${arg}" == "--check-config" ]]; then
    IS_CHECK_CONFIG=1
  fi
done
PASSTHROUGH=("$@")

ARTIFACT_ROOT="${COLBENCH_PPO_ARTIFACT_ROOT:-/root/phai-data/lgx/ppo-runs}"
STUDY_NAME="${COLBENCH_STUDY_NAME:-colbench-user-aware-ppo}"
if [[ "${IS_CHECK_CONFIG}" -eq 1 ]] && ! mkdir -p "${ARTIFACT_ROOT}" 2>/dev/null; then
  ARTIFACT_ROOT="${TMPDIR:-/tmp}/colbench-ppo-check"
fi
STUDY_ROOT="${ARTIFACT_ROOT%/}/${STUDY_NAME}"
mkdir -p "${STUDY_ROOT}"

WARMUP_STEPS="${WARMUP_STEPS:-20}"
USE_WARMUP="${USE_WARMUP:-1}"
if [[ "${PRESET}" == *_nowarm ]]; then
  USE_WARMUP=0
  PRESET="${PRESET%_nowarm}"
fi
if [[ "${USE_WARMUP}" -eq 1 ]]; then
  WARM_TAG="w${WARMUP_STEPS}mem"
else
  WARM_TAG="nowarm"
fi
TRAIN_STEPS="${TRAIN_STEPS:-160}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-3}"
REWARD_MODE="${REWARD_MODE:-pass_frac}"
USER_SEQ_MIN_TOKENS="${USER_SEQ_MIN_TOKENS:-128}"
USER_TURN_MIN_TOKENS="${USER_TURN_MIN_TOKENS:-64}"
USER_EMA_LEN_CLIP_MIN="${USER_EMA_LEN_CLIP_MIN:-0.5}"
USER_EMA_LEN_CLIP_MAX="${USER_EMA_LEN_CLIP_MAX:-2.0}"
GRAD_COS_FREQ="${GRAD_COS_FREQ:-10}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-10}"
EVAL_EVERY="${EVAL_EVERY:-20}"
CHECKPOINT_KEEP="${CHECKPOINT_KEEP:-2}"
CHECKPOINT_KEEP_MODE="${CHECKPOINT_KEEP_MODE:-best_latest}"
BEST_METRIC="${BEST_METRIC:-eval/reward_mean}"
STAGE_TO_GDRIVE="${STAGE_TO_GDRIVE:-1}"
ONLINE_EVAL_ENABLED="${ONLINE_EVAL_ENABLED:-1}"

WARMUP_ARM="${WARMUP_ARM:-warmup-uacritic-3user-colbench-s${WARMUP_STEPS}}"
ARM_1USER="${ARM_1USER:-colbench-base-1user-27b-whiten}"
ARM_3USER="${ARM_3USER:-colbench-base-3user-whiten}"
ARM_UASEQ="${ARM_UASEQ:-colbench-m1-uacritic-userseq${USER_SEQ_MIN_TOKENS}-${WARM_TAG}}"
ARM_UABAL="${ARM_UABAL:-colbench-m1-uacritic-bal-${WARM_TAG}}"
ARM_UAEMA="${ARM_UAEMA:-colbench-m1-uacritic-emalen-${WARM_TAG}}"
ARM_UATURNMEAN="${ARM_UATURNMEAN:-colbench-m1-uacritic-turnmean${USER_TURN_MIN_TOKENS}-${WARM_TAG}}"
ARM_UATURNSQRT="${ARM_UATURNSQRT:-colbench-m1-uacritic-turnsqrt${USER_TURN_MIN_TOKENS}-${WARM_TAG}}"
ARM_UAUSERWHITENBAL="${ARM_UAUSERWHITENBAL:-colbench-m1-uacritic-userwhiten-bal-${WARM_TAG}}"
ARM_UAUSERWHITENTURNMEAN="${ARM_UAUSERWHITENTURNMEAN:-colbench-m1-uacritic-userwhiten-turnmean${USER_TURN_MIN_TOKENS}-${WARM_TAG}}"
ARM_UAUSERWHITENTURNSQRT="${ARM_UAUSERWHITENTURNSQRT:-colbench-m1-uacritic-userwhiten-turnsqrt${USER_TURN_MIN_TOKENS}-${WARM_TAG}}"

resolve_latest_critic_ckpt() {
  local warmup_root="$1"
  local ckpt=""
  if [[ -d "${warmup_root}/checkpoints" ]]; then
    ckpt="$(
      find "${warmup_root}/checkpoints" -type d -path '*/critic/epoch*globalstep*' -printf '%p\n' 2>/dev/null \
        | sed -E 's/.*globalstep([0-9]+)$/\1 &/' \
        | sort -n \
        | tail -n 1 \
        | cut -d' ' -f2-
    )"
  fi
  printf '%s' "${ckpt}"
}

append_warmup_overrides_if_enabled() {
  if [[ "${USE_WARMUP}" -ne 1 ]]; then
    return 0
  fi
  local warmup_dir="${STUDY_ROOT}/${WARMUP_ARM}"
  local warmup_critic
  warmup_critic="$(resolve_latest_critic_ckpt "${warmup_dir}")"
  local warmup_mem="${warmup_dir}/user_memory_state.json"
  if [[ "${IS_CHECK_CONFIG}" -eq 0 && "${MODE}" == "formal" && "${ALLOW_COLD_START:-0}" != "1" ]]; then
    if [[ -z "${warmup_critic}" || ! -d "${warmup_critic}" || ! -f "${warmup_mem}" ]]; then
      echo "ERROR: Missing warmup artifacts under ${warmup_dir} (run 'warmup' first or use *_nowarm / USE_WARMUP=0)." >&2
      exit 1
    fi
  fi
  if [[ -n "${warmup_critic}" && -d "${warmup_critic}" ]]; then
    PRESET_OVRS+=("critic.path=${warmup_critic}")
  fi
  if [[ -f "${warmup_mem}" ]]; then
    PRESET_OVRS+=("user_memory_init_path=${warmup_mem}")
  fi
}

PRESET_OVRS=()
case "${PRESET}" in
  warmup)
    ARM="${COLBENCH_ARM_NAME:-${WARMUP_ARM}}"
    CONFIG_NAME="config_colbench_multi_user_ppo.yaml"
    PRESET_OVRS=(
      "total_train_epochs=1"
      "total_train_steps=${WARMUP_STEPS}"
      "num_critic_only_steps=${WARMUP_STEPS}"
      "online_eval_enabled=false"
      "user_loss_agg_mode=none"
      "critic_user_memory=true"
      "critic_user_scenario=false"
      "user_grad_cosine_freq=0"
    )
    ;;
  1user_whiten)
    ARM="${COLBENCH_ARM_NAME:-${ARM_1USER}}"
    CONFIG_NAME="config_colbench_ppo.yaml"
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "num_critic_only_steps=0"
      "actor.adv_norm.mean_level=batch"
      "actor.adv_norm.std_level=batch"
      "user_loss_agg_mode=none"
      "critic_user_memory=false"
      "critic_user_scenario=false"
      "user_grad_cosine_freq=0"
    )
    ;;
  3user_whiten)
    ARM="${COLBENCH_ARM_NAME:-${ARM_3USER}}"
    CONFIG_NAME="config_colbench_multi_user_ppo.yaml"
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "num_critic_only_steps=0"
      "actor.adv_norm.mean_level=batch"
      "actor.adv_norm.std_level=batch"
      "user_loss_agg_mode=none"
      "critic_user_memory=false"
      "critic_user_scenario=false"
      "user_grad_cosine_freq=${GRAD_COS_FREQ}"
    )
    ;;
  uacritic_userseq128|user_seq)
    ARM="${COLBENCH_ARM_NAME:-${ARM_UASEQ}}"
    CONFIG_NAME="config_colbench_multi_user_ppo.yaml"
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "num_critic_only_steps=0"
      "actor.adv_norm.mean_level=null"
      "actor.adv_norm.std_level=batch"
      "user_loss_agg_mode=user_seq"
      "user_seq_min_tokens=${USER_SEQ_MIN_TOKENS}"
      "critic_user_memory=true"
      "critic_user_scenario=false"
      "user_grad_cosine_freq=${GRAD_COS_FREQ}"
    )
    append_warmup_overrides_if_enabled
    ;;
  uacritic_bal|bal)
    ARM="${COLBENCH_ARM_NAME:-${ARM_UABAL}}"
    CONFIG_NAME="config_colbench_multi_user_ppo.yaml"
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "num_critic_only_steps=0"
      "actor.adv_norm.mean_level=null"
      "actor.adv_norm.std_level=batch"
      "user_loss_agg_mode=user_bal"
      "user_seq_min_tokens=0"
      "critic_user_memory=true"
      "critic_user_scenario=false"
      "user_grad_cosine_freq=${GRAD_COS_FREQ}"
    )
    append_warmup_overrides_if_enabled
    ;;
  uacritic_emalen|user_ema_len)
    ARM="${COLBENCH_ARM_NAME:-${ARM_UAEMA}}"
    CONFIG_NAME="config_colbench_multi_user_ppo.yaml"
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "num_critic_only_steps=0"
      "actor.adv_norm.mean_level=null"
      "actor.adv_norm.std_level=batch"
      "user_loss_agg_mode=user_ema_len"
      "user_seq_min_tokens=0"
      "user_ema_len_clip_min=${USER_EMA_LEN_CLIP_MIN}"
      "user_ema_len_clip_max=${USER_EMA_LEN_CLIP_MAX}"
      "critic_user_memory=true"
      "critic_user_scenario=false"
      "user_grad_cosine_freq=${GRAD_COS_FREQ}"
    )
    append_warmup_overrides_if_enabled
    ;;
  uacritic_turn_mean|turn_mean)
    ARM="${COLBENCH_ARM_NAME:-${ARM_UATURNMEAN}}"
    CONFIG_NAME="config_colbench_multi_user_ppo.yaml"
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "num_critic_only_steps=0"
      "actor.adv_norm.mean_level=null"
      "actor.adv_norm.std_level=batch"
      "user_loss_agg_mode=turn_mean"
      "user_seq_min_tokens=0"
      "user_turn_min_tokens=${USER_TURN_MIN_TOKENS}"
      "critic_user_memory=true"
      "critic_user_scenario=false"
      "user_grad_cosine_freq=${GRAD_COS_FREQ}"
    )
    append_warmup_overrides_if_enabled
    ;;
  uacritic_turn_sqrt|turn_sqrt)
    ARM="${COLBENCH_ARM_NAME:-${ARM_UATURNSQRT}}"
    CONFIG_NAME="config_colbench_multi_user_ppo.yaml"
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "num_critic_only_steps=0"
      "actor.adv_norm.mean_level=null"
      "actor.adv_norm.std_level=batch"
      "user_loss_agg_mode=turn_sqrt"
      "user_seq_min_tokens=0"
      "user_turn_min_tokens=${USER_TURN_MIN_TOKENS}"
      "critic_user_memory=true"
      "critic_user_scenario=false"
      "user_grad_cosine_freq=${GRAD_COS_FREQ}"
    )
    append_warmup_overrides_if_enabled
    ;;
  uacritic_userwhiten_bal|userwhiten_bal)
    ARM="${COLBENCH_ARM_NAME:-${ARM_UAUSERWHITENBAL}}"
    CONFIG_NAME="config_colbench_multi_user_ppo.yaml"
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "num_critic_only_steps=0"
      "actor.user_adv_norm=true"
      "actor.adv_norm.mean_level=null"
      "actor.adv_norm.std_level=batch"
      "user_loss_agg_mode=user_bal"
      "user_seq_min_tokens=0"
      "critic_user_memory=true"
      "critic_user_scenario=false"
      "user_grad_cosine_freq=${GRAD_COS_FREQ}"
    )
    append_warmup_overrides_if_enabled
    ;;
  uacritic_userwhiten_turn_mean|userwhiten_turn_mean)
    ARM="${COLBENCH_ARM_NAME:-${ARM_UAUSERWHITENTURNMEAN}}"
    CONFIG_NAME="config_colbench_multi_user_ppo.yaml"
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "num_critic_only_steps=0"
      "actor.user_adv_norm=true"
      "actor.adv_norm.mean_level=null"
      "actor.adv_norm.std_level=batch"
      "user_loss_agg_mode=turn_mean"
      "user_seq_min_tokens=0"
      "user_turn_min_tokens=${USER_TURN_MIN_TOKENS}"
      "critic_user_memory=true"
      "critic_user_scenario=false"
      "user_grad_cosine_freq=${GRAD_COS_FREQ}"
    )
    append_warmup_overrides_if_enabled
    ;;
  uacritic_userwhiten_turn_sqrt|userwhiten_turn_sqrt)
    ARM="${COLBENCH_ARM_NAME:-${ARM_UAUSERWHITENTURNSQRT}}"
    CONFIG_NAME="config_colbench_multi_user_ppo.yaml"
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "num_critic_only_steps=0"
      "actor.user_adv_norm=true"
      "actor.adv_norm.mean_level=null"
      "actor.adv_norm.std_level=batch"
      "user_loss_agg_mode=turn_sqrt"
      "user_seq_min_tokens=0"
      "user_turn_min_tokens=${USER_TURN_MIN_TOKENS}"
      "critic_user_memory=true"
      "critic_user_scenario=false"
      "user_grad_cosine_freq=${GRAD_COS_FREQ}"
    )
    append_warmup_overrides_if_enabled
    ;;
  *)
    echo "Unknown preset: ${PRESET}" >&2
    usage >&2
    exit 2
    ;;
esac

MODE_OVRS=()
case "${MODE}" in
  smoke)
    MODE_OVRS=(
      "experiment_mode=qualification"
      "task_limit=256"
      "econfig.num_eval_tasks=32"
      "total_train_epochs=1"
      "total_train_steps=2"
      "saver.freq_steps=2"
      "recover.freq_steps=2"
      "evaluator.freq_steps=2"
    )
    if [[ "${PRESET}" == "warmup" ]]; then
      MODE_OVRS+=("num_critic_only_steps=2")
    fi
    ;;
  formal)
    MODE_OVRS=(
      "experiment_mode=formal"
      "saver.freq_steps=${CHECKPOINT_EVERY}"
      "recover.freq_steps=${CHECKPOINT_EVERY}"
      "evaluator.freq_steps=${EVAL_EVERY}"
    )
    if [[ "${ONLINE_EVAL_ENABLED}" == "0" ]]; then
      MODE_OVRS+=(
        "online_eval_enabled=false"
        "async_eval_policy_url=null"
      )
      CHECKPOINT_KEEP_MODE="latest"
    fi
    ;;
esac

RUN_ROOT="${STUDY_ROOT}/${ARM}"
mkdir -p "${RUN_ROOT}/launch"

export COLBENCH_RUN_ROOT="${RUN_ROOT}"
export COLBENCH_TRIAL_NAME="${ARM}"
export COLBENCH_USER_KEY_NAME="${COLBENCH_USER_KEY_NAME:-TAU2_LOCAL_USER_API_KEY}"
export CUDA_VISIBLE_DEVICES="${COLBENCH_TRAIN_GPUS:-1,2,3}"
export AREAL_PORT_RANGE="${AREAL_PORT_RANGE:-10000:29999}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${TAU2_USER_ENV_FILE:-}" && -f "${TAU2_USER_ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${TAU2_USER_ENV_FILE}"
elif [[ -z "${!COLBENCH_USER_KEY_NAME:-}" && -f "/root/phai-dev/home/.config/phai-keys/sglang-gateway.key" ]]; then
  export "${COLBENCH_USER_KEY_NAME}"="$(tr -d '[:space:]' < /root/phai-dev/home/.config/phai-keys/sglang-gateway.key)"
fi

PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi
CONFIG_PATH="${REPO_ROOT}/examples/colbench/${CONFIG_NAME}"

CMD=(
  "${PYTHON_BIN}" -u "${REPO_ROOT}/examples/colbench/train.py"
  --config "${CONFIG_PATH}"
  "trial_name=${ARM}"
  "cluster.fileroot=${RUN_ROOT}"
  "econfig.reward_mode=${REWARD_MODE}"
  "${PRESET_OVRS[@]}"
  "${MODE_OVRS[@]}"
  "${PASSTHROUGH[@]}"
)

if [[ "${IS_CHECK_CONFIG}" -eq 1 ]]; then
  exec "${CMD[@]}"
fi

export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1
export SAO_ARTIFACT_ROOT="${SAO_ARTIFACT_ROOT:-/root/phai-data/lgx/_artifacts/sao}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${SAO_ARTIFACT_ROOT}/env/hf/hub}"
if [[ -f "${REPO_ROOT}/scripts/sao/runtime_env.sh" && -d "${SAO_ARTIFACT_ROOT}" ]]; then
  # shellcheck source=../sao/runtime_env.sh
  source "${REPO_ROOT}/scripts/sao/runtime_env.sh"
fi
export WANDB_MODE="${COLBENCH_WANDB_MODE:-offline}"

TMS_CUDA_RUNTIME_LIB="$(
  "${PYTHON_BIN}" -c \
    'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cuda_runtime/lib")' 2>/dev/null || true
)"
if [[ -n "${TMS_CUDA_RUNTIME_LIB}" && -d "${TMS_CUDA_RUNTIME_LIB}" ]]; then
  export LD_LIBRARY_PATH="${TMS_CUDA_RUNTIME_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
if [[ "${PYTHON_BIN}" == */* ]]; then
  export PATH="$(cd -- "$(dirname -- "${PYTHON_BIN}")" && pwd)${PATH:+:${PATH}}"
fi

ulimit -n 65536 2>/dev/null || true
LOG_FILE="${RUN_ROOT}/launch/$(date -u +%Y%m%dT%H%M%SZ).log"

SWEEPER_SCRIPT="${REPO_ROOT}/scripts/ailab/checkpoint_stage_sweeper.sh"
SWEEPER_PID=""
STAGING_ROOT="${COLBENCH_GDRIVE_STAGING_ROOT:-${ARTIFACT_ROOT%/}/_gdrive_staging}"
SWEEPER_REQUIRE_EVAL="1"
SWEEPER_ACTOR_REQUIRE_EVAL="inherit"
SWEEPER_CRITIC_REQUIRE_EVAL="inherit"
SWEEPER_CRITIC_KEEP="${CRITIC_CHECKPOINT_KEEP:-${CHECKPOINT_KEEP}}"
SWEEPER_CRITIC_FINALIZE_KEEP="${CRITIC_FINALIZE_KEEP:-${SWEEPER_CRITIC_KEEP}}"
if [[ "${PRESET}" == "warmup" ]]; then
  SWEEPER_REQUIRE_EVAL="0"
elif [[ "${ONLINE_EVAL_ENABLED}" == "0" ]]; then
  # Offline-eval + prune-to-best+latest mode: hold both Actor and Critic checkpoints
  # on GPFS during training so Drive upload is deferred until offline Seen-3 eval
  # deletes non-best/latest steps and only backs up best + latest (~31 GiB/arm).
  SWEEPER_REQUIRE_EVAL="1"
  SWEEPER_ACTOR_REQUIRE_EVAL="${ACTOR_REQUIRE_EVAL_EVIDENCE:-1}"
  SWEEPER_CRITIC_REQUIRE_EVAL="${CRITIC_REQUIRE_EVAL_EVIDENCE:-1}"
  SWEEPER_CRITIC_KEEP="${CRITIC_CHECKPOINT_KEEP:-${CHECKPOINT_KEEP}}"
  SWEEPER_CRITIC_FINALIZE_KEEP="${CRITIC_FINALIZE_KEEP:-${CHECKPOINT_KEEP}}"
fi

stop_sweeper() {
  if [[ -n "${SWEEPER_PID}" ]]; then
    local pid="${SWEEPER_PID}"
    SWEEPER_PID=""
    kill "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
  fi
}
trap stop_sweeper EXIT INT TERM

if [[ "${STAGE_TO_GDRIVE}" -eq 1 && -x "${SWEEPER_SCRIPT}" ]]; then
  (
    while :; do
      sleep 45
      PPO_RUNS_ROOT="${ARTIFACT_ROOT}" \
      STAGING_ROOT="${STAGING_ROOT}" \
      CHECKPOINT_KEEP="${CHECKPOINT_KEEP}" \
      CRITIC_CHECKPOINT_KEEP="${SWEEPER_CRITIC_KEEP}" \
      CHECKPOINT_KEEP_MODE="${CHECKPOINT_KEEP_MODE}" \
      BEST_METRIC="${BEST_METRIC}" \
      REQUIRE_EVAL_EVIDENCE="${SWEEPER_REQUIRE_EVAL}" \
      ACTOR_REQUIRE_EVAL_EVIDENCE="${SWEEPER_ACTOR_REQUIRE_EVAL}" \
      CRITIC_REQUIRE_EVAL_EVIDENCE="${SWEEPER_CRITIC_REQUIRE_EVAL}" \
        bash "${SWEEPER_SCRIPT}" sweep-once "${RUN_ROOT}" \
        || echo "[sweeper] sweep-once returned non-zero; continuing"
    done
  ) >>"${LOG_FILE}" 2>&1 &
  SWEEPER_PID=$!
fi

printf '=== ColBench PPO arm=%s preset=%s mode=%s reward=%s ===\n' "${ARM}" "${PRESET}" "${MODE}" "${REWARD_MODE}"
printf '    run_root : %s\n' "${RUN_ROOT}"
printf '    log_file : %s\n' "${LOG_FILE}"
printf '    gpus     : %s\n' "${CUDA_VISIBLE_DEVICES}"

set +e
"${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
STATUS="${PIPESTATUS[0]}"
set -e

stop_sweeper

if [[ "${STAGE_TO_GDRIVE}" -eq 1 && -x "${SWEEPER_SCRIPT}" ]]; then
  SWEEP_ACTION="sweep-once"
  if [[ "${STATUS}" -eq 0 ]]; then
    SWEEP_ACTION="finalize"
  fi
  PPO_RUNS_ROOT="${ARTIFACT_ROOT}" \
  STAGING_ROOT="${STAGING_ROOT}" \
  CHECKPOINT_KEEP="${CHECKPOINT_KEEP}" \
  CRITIC_CHECKPOINT_KEEP="${SWEEPER_CRITIC_FINALIZE_KEEP}" \
  CHECKPOINT_KEEP_MODE="${CHECKPOINT_KEEP_MODE}" \
  BEST_METRIC="${BEST_METRIC}" \
  REQUIRE_EVAL_EVIDENCE="${SWEEPER_REQUIRE_EVAL}" \
  ACTOR_REQUIRE_EVAL_EVIDENCE="${SWEEPER_ACTOR_REQUIRE_EVAL}" \
  CRITIC_REQUIRE_EVAL_EVIDENCE="${SWEEPER_CRITIC_REQUIRE_EVAL}" \
    bash "${SWEEPER_SCRIPT}" "${SWEEP_ACTION}" "${RUN_ROOT}" >>"${LOG_FILE}" 2>&1 || true
fi

if [[ "${STATUS}" -eq 0 && -d "${RUN_ROOT}/checkpoints" ]]; then
  freed=0
  while IFS= read -r -d '' rdir; do
    sz="$(du -sm "${rdir}" 2>/dev/null | cut -f1 || echo 0)"
    freed=$((freed + ${sz:-0}))
    rm -rf -- "${rdir}"
  done < <(find "${RUN_ROOT}/checkpoints" -mindepth 1 -type d -name recover_checkpoint -print0 2>/dev/null)
  printf 'arm %s: freed %d MiB of recover_checkpoint state after clean exit\n' "${ARM}" "${freed}" | tee -a "${LOG_FILE}"
fi

exit "${STATUS}"
