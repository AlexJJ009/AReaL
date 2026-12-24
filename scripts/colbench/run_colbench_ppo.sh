#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Unified ColBench-Backend 4-GPU PPO / User-Aware PPO launcher.
#
# Presets (PRESET argument):
#   warmup               20-step pure critic + OnlineUserMemory warmup on 3 Qwen users
#   warmup_blind         20-step pure blind-critic warmup (critic_user_memory=false) on 3 Qwen users
#   1user_whiten         Arm 1: Standard single-user PPO (27B user) with batch-whitened GAE
#   uacritic_userseq128  Arm 2: Full UA-PPO on 3 Qwen users (warm-started from warmup)
#   3user_whiten         Arm 3: Standard 3-user PPO with batch-whitened GAE
#   3user_whiten_w20     Reverse control: 3-user batch-whitened PPO warm-started from warmup_blind
#   gigpo_3user_groupmixed  Exact-observation GiGPO, same 16x8 group_mixed budget
#   grpo_3user_groupmixed   3-user Async GRPO baseline (16x8=128, group_mixed cycling, 1x compute)
#   grpo_3user_promptfixed  3-user Async GRPO baseline (16x8=128, prompt-fixed stratified)
#   grpo_1user_27b          Single-user (27B) Async GRPO baseline (16x8=128)
#   uacritic_bal         Optional ablation: UA-Critic + user_bal (token-balanced)
#   uacritic_emalen      Optional ablation: UA-Critic + user_ema_len (per-user EMA mean length)
#   uacritic_turn_mean   UA-Critic + turn_mean (Actor turn-mean, floor 64, cross-turn sum)
#   uacritic_turn_sqrt   UA-Critic + turn_sqrt (Actor turn-sqrt, floor 64, cross-turn sum)
#   uacritic_userwhiten_bal       UA-Critic + per-user adv_norm + user_bal
#   uacritic_userwhiten_turn_mean UA-Critic + per-user adv_norm + turn_mean (floor 64)
#   uacritic_userwhiten_turn_sqrt UA-Critic + per-user adv_norm + turn_sqrt (floor 64)
#   *_nowarm             Append _nowarm to any uacritic_* preset (or USE_WARMUP=0) for cold-start
#   custom               Generic composable arm configured via COLBENCH_{USERS,CRITIC_MEM,CRITIC_SCENARIO,ADV_NORM,LOSS_AGG} + WARMUP_KIND + [extra_overrides...]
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
if [[ -z "${TRAIN_EPOCHS:-}" ]]; then
  if [[ "${PRESET}" == grpo_* || "${PRESET}" == gigpo_* || "${PRESET}" == 3user_groupmixed || "${PRESET}" == 3user_promptfixed ]]; then
    TRAIN_EPOCHS=$(( (TRAIN_STEPS + 624) / 625 ))
  elif (( TRAIN_STEPS <= 234 )); then
    TRAIN_EPOCHS=3
  else
    TRAIN_EPOCHS=$(( (TRAIN_STEPS + 77) / 78 ))
  fi
fi
STEP_TAG=""
if [[ "${TRAIN_STEPS}" -ne 160 ]]; then
  STEP_TAG="-s${TRAIN_STEPS}"
fi
REWARD_MODE="${REWARD_MODE:-pass_frac}"
REQUIRE_ANSWER_FORMAT="${REQUIRE_ANSWER_FORMAT:-1}"
case "${REQUIRE_ANSWER_FORMAT}" in
  1|true|True) REQUIRE_ANSWER_FORMAT=1; REQUIRE_FMT_BOOL="true"; FMT_TAG="-fmt" ;;
  0|false|False) REQUIRE_ANSWER_FORMAT=0; REQUIRE_FMT_BOOL="false"; FMT_TAG="" ;;
  *) echo "ERROR: REQUIRE_ANSWER_FORMAT must be 0|1 (got ${REQUIRE_ANSWER_FORMAT})" >&2; exit 2 ;;
esac
COLBENCH_ACTOR_MODEL="${COLBENCH_ACTOR_MODEL:-qwen3-4b}"
MODEL_TAG=""
case "${COLBENCH_ACTOR_MODEL}" in
  qwen3-4b|4b)
    COLBENCH_ACTOR_MODEL="qwen3-4b"
    export COLBENCH_ACTOR_PATH="${COLBENCH_ACTOR_PATH:-Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554}"
    ;;
  qwen3-8b|8b)
    COLBENCH_ACTOR_MODEL="qwen3-8b"
    MODEL_TAG="-qwen3-8b"
    export COLBENCH_ACTOR_PATH="${COLBENCH_ACTOR_PATH:-Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218}"
    export COLBENCH_GRPO_MAX_TOKENS_MB="${COLBENCH_GRPO_MAX_TOKENS_MB:-24576}"
    export COLBENCH_GRPO_SGLANG_MEM_FRAC="${COLBENCH_GRPO_SGLANG_MEM_FRAC:-0.80}"
    ;;
  *)
    echo "ERROR: COLBENCH_ACTOR_MODEL must be qwen3-4b|qwen3-8b (got ${COLBENCH_ACTOR_MODEL})" >&2
    exit 2
    ;;
esac
SUFFIX_TAG="${FMT_TAG}${STEP_TAG}${MODEL_TAG}"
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
PRUNE_CRITIC_DURING_TRAIN="${PRUNE_CRITIC_DURING_TRAIN:-0}"
CRITIC_IN_TRAIN_KEEP="${CRITIC_IN_TRAIN_KEEP:-1}"

WARMUP_ARM="${WARMUP_ARM:-warmup-uacritic-3user-colbench-s${WARMUP_STEPS}${FMT_TAG}${MODEL_TAG}}"
BLIND_WARMUP_ARM="${BLIND_WARMUP_ARM:-warmup-blind-3user-colbench-s${WARMUP_STEPS}${FMT_TAG}${MODEL_TAG}}"
ARM_1USER="${ARM_1USER:-colbench-base-1user-27b-whiten${SUFFIX_TAG}}"
ARM_3USER="${ARM_3USER:-colbench-base-3user-whiten${SUFFIX_TAG}}"
ARM_3USER_W20="${ARM_3USER_W20:-colbench-base-3user-whiten-w${WARMUP_STEPS}${SUFFIX_TAG}}"
ARM_GRPO_3USER_GM="${ARM_GRPO_3USER_GM:-colbench-grpo-3user-groupmixed${SUFFIX_TAG}}"
ARM_GRPO_3USER_PF="${ARM_GRPO_3USER_PF:-colbench-grpo-3user-promptfixed${SUFFIX_TAG}}"
ARM_GRPO_1USER="${ARM_GRPO_1USER:-colbench-grpo-1user-27b${SUFFIX_TAG}}"
ARM_UASEQ="${ARM_UASEQ:-colbench-m1-uacritic-userseq${USER_SEQ_MIN_TOKENS}-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UABAL="${ARM_UABAL:-colbench-m1-uacritic-bal-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UAEMA="${ARM_UAEMA:-colbench-m1-uacritic-emalen-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UATURNMEAN="${ARM_UATURNMEAN:-colbench-m1-uacritic-turnmean${USER_TURN_MIN_TOKENS}-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UATURNSQRT="${ARM_UATURNSQRT:-colbench-m1-uacritic-turnsqrt${USER_TURN_MIN_TOKENS}-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UAUSERWHITENBAL="${ARM_UAUSERWHITENBAL:-colbench-m1-uacritic-userwhiten-bal-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UAUSERWHITENTURNMEAN="${ARM_UAUSERWHITENTURNMEAN:-colbench-m1-uacritic-userwhiten-turnmean${USER_TURN_MIN_TOKENS}-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UAUSERWHITENTURNSQRT="${ARM_UAUSERWHITENTURNSQRT:-colbench-m1-uacritic-userwhiten-turnsqrt${USER_TURN_MIN_TOKENS}-${WARM_TAG}${SUFFIX_TAG}}"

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

append_blind_warmup_overrides_if_enabled() {
  if [[ "${USE_WARMUP}" -ne 1 ]]; then
    return 0
  fi
  local warmup_dir="${STUDY_ROOT}/${BLIND_WARMUP_ARM}"
  local warmup_critic
  warmup_critic="$(resolve_latest_critic_ckpt "${warmup_dir}")"
  if [[ "${IS_CHECK_CONFIG}" -eq 0 && "${MODE}" == "formal" && "${ALLOW_COLD_START:-0}" != "1" ]]; then
    if [[ -z "${warmup_critic}" || ! -d "${warmup_critic}" ]]; then
      echo "ERROR: Missing blind warmup critic checkpoint under ${warmup_dir} (run 'warmup_blind' first)." >&2
      exit 1
    fi
  fi
  if [[ -n "${warmup_critic}" && -d "${warmup_critic}" ]]; then
    PRESET_OVRS+=("critic.path=${warmup_critic}")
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
  warmup_blind)
    ARM="${COLBENCH_ARM_NAME:-${BLIND_WARMUP_ARM}}"
    CONFIG_NAME="config_colbench_multi_user_ppo.yaml"
    PRESET_OVRS=(
      "total_train_epochs=1"
      "total_train_steps=${WARMUP_STEPS}"
      "num_critic_only_steps=${WARMUP_STEPS}"
      "online_eval_enabled=false"
      "user_loss_agg_mode=none"
      "critic_user_memory=false"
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
  3user_whiten_w20)
    ARM="${COLBENCH_ARM_NAME:-${ARM_3USER_W20}}"
    CONFIG_NAME="config_colbench_multi_user_ppo.yaml"
    USE_WARMUP=1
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
    append_blind_warmup_overrides_if_enabled
    ;;
  gigpo_3user_groupmixed|grpo_3user_groupmixed|3user_groupmixed)
    ARM="${COLBENCH_ARM_NAME:-${ARM_GRPO_3USER_GM}}"
    CONFIG_NAME="config_colbench_multi_user_grpo.yaml"
    USE_WARMUP=0
    PRUNE_CRITIC_DURING_TRAIN=0
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "econfig.user_sampling=group_mixed"
      "rollout.backend=${COLBENCH_GRPO_ROLLOUT_BACKEND:-sglang:d1p1t1}"
      "actor.backend=${COLBENCH_GRPO_ACTOR_BACKEND:-fsdp:d2p1t1}"
      "actor.mb_spec.max_tokens_per_mb=${COLBENCH_GRPO_MAX_TOKENS_MB:-49152}"
      "actor.eps_clip_higher=${COLBENCH_GRPO_EPS_CLIP_HIGHER:-0.28}"
      "sglang.mem_fraction_static=${COLBENCH_GRPO_SGLANG_MEM_FRAC:-0.85}"
      "sglang.max_running_requests=${COLBENCH_GRPO_SGLANG_MAX_REQ:-128}"
    )
    if [[ "$PRESET" == gigpo_3user_groupmixed ]]; then
      ARM="${COLBENCH_ARM_NAME:-colbench-gigpo-3user-groupmixed${SUFFIX_TAG}}"
      PRESET_OVRS+=(
        "algorithm=gigpo"
        "actor.reward_norm=null"
        "experiment_name=colbench-gigpo-baseline"
        "stats_logger.wandb.tags=[colbench-backend,gigpo,qwen3-4b-instruct,multi-user-gigpo]"
      )
    fi
    ;;
  grpo_3user_promptfixed|3user_promptfixed)
    ARM="${COLBENCH_ARM_NAME:-${ARM_GRPO_3USER_PF}}"
    CONFIG_NAME="config_colbench_multi_user_grpo.yaml"
    USE_WARMUP=0
    PRUNE_CRITIC_DURING_TRAIN=0
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "econfig.user_sampling=stratified"
      "rollout.backend=${COLBENCH_GRPO_ROLLOUT_BACKEND:-sglang:d1p1t1}"
      "actor.backend=${COLBENCH_GRPO_ACTOR_BACKEND:-fsdp:d2p1t1}"
      "actor.mb_spec.max_tokens_per_mb=${COLBENCH_GRPO_MAX_TOKENS_MB:-49152}"
      "actor.eps_clip_higher=${COLBENCH_GRPO_EPS_CLIP_HIGHER:-0.28}"
      "sglang.mem_fraction_static=${COLBENCH_GRPO_SGLANG_MEM_FRAC:-0.85}"
      "sglang.max_running_requests=${COLBENCH_GRPO_SGLANG_MAX_REQ:-128}"
    )
    ;;
  grpo_1user_27b)
    ARM="${COLBENCH_ARM_NAME:-${ARM_GRPO_1USER}}"
    CONFIG_NAME="config_colbench_multi_user_grpo.yaml"
    USE_WARMUP=0
    PRUNE_CRITIC_DURING_TRAIN=0
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "econfig.user_pool=[]"
      "econfig.user_sampling=stratified"
      "rollout.backend=${COLBENCH_GRPO_ROLLOUT_BACKEND:-sglang:d1p1t1}"
      "actor.backend=${COLBENCH_GRPO_ACTOR_BACKEND:-fsdp:d2p1t1}"
      "actor.mb_spec.max_tokens_per_mb=${COLBENCH_GRPO_MAX_TOKENS_MB:-49152}"
      "actor.eps_clip_higher=${COLBENCH_GRPO_EPS_CLIP_HIGHER:-0.28}"
      "sglang.mem_fraction_static=${COLBENCH_GRPO_SGLANG_MEM_FRAC:-0.85}"
      "sglang.max_running_requests=${COLBENCH_GRPO_SGLANG_MAX_REQ:-128}"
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
  custom)
    C_USERS="${COLBENCH_USERS:-3user}"
    C_CMEM="${COLBENCH_CRITIC_MEM:-1}"
    C_CSCEN="${COLBENCH_CRITIC_SCENARIO:-0}"
    C_ADV="${COLBENCH_ADV_NORM:-std_only}"
    C_AGG="${COLBENCH_LOSS_AGG:-none}"
    C_WKIND="${WARMUP_KIND:-auto}"

    case "${C_USERS}" in
      3user) CONFIG_NAME="config_colbench_multi_user_ppo.yaml" ;;
      1user) CONFIG_NAME="config_colbench_ppo.yaml" ;;
      *) echo "ERROR: COLBENCH_USERS must be 3user|1user (got ${C_USERS})" >&2; exit 2 ;;
    esac
    case "${C_CMEM}" in
      1|true) C_CMEM_BOOL="true"; C_CTAG="uacritic" ;;
      0|false) C_CMEM_BOOL="false"; C_CTAG="blind" ;;
      *) echo "ERROR: COLBENCH_CRITIC_MEM must be 0|1 (got ${C_CMEM})" >&2; exit 2 ;;
    esac
    case "${C_CSCEN}" in
      1|true) C_CSCEN_BOOL="true"; C_CTAG="${C_CTAG}scen" ;;
      0|false) C_CSCEN_BOOL="false" ;;
      *) echo "ERROR: COLBENCH_CRITIC_SCENARIO must be 0|1 (got ${C_CSCEN})" >&2; exit 2 ;;
    esac
    case "${C_ADV}" in
      batch_whiten|whiten)
        C_UADV_BOOL="false"; C_MEAN_LVL="batch"; C_STD_LVL="batch"; C_ATAG="whiten" ;;
      std_only|uncentered)
        C_UADV_BOOL="false"; C_MEAN_LVL="null"; C_STD_LVL="batch"; C_ATAG="stdonly" ;;
      user_whiten|user_center|per_user)
        C_UADV_BOOL="true"; C_MEAN_LVL="null"; C_STD_LVL="batch"; C_ATAG="userwhiten" ;;
      *) echo "ERROR: COLBENCH_ADV_NORM must be batch_whiten|std_only|user_whiten (got ${C_ADV})" >&2; exit 2 ;;
    esac
    case "${C_AGG}" in
      none|user_bal|turn_mean|turn_sqrt|user_seq|user_ema_len) ;;
      *) echo "ERROR: Unsupported COLBENCH_LOSS_AGG=${C_AGG}" >&2; exit 2 ;;
    esac
    if [[ "${C_WKIND}" == "auto" ]]; then
      if [[ "${USE_WARMUP}" -eq 0 ]]; then
        C_WKIND="none"
      elif [[ "${C_CMEM_BOOL}" == "true" ]]; then
        C_WKIND="uacritic"
      else
        C_WKIND="blind"
      fi
    fi
    case "${C_WKIND}" in
      none|0) USE_WARMUP=0; C_WTAG="nowarm" ;;
      uacritic|1) USE_WARMUP=1; C_WTAG="w${WARMUP_STEPS}mem" ;;
      blind) USE_WARMUP=1; C_WTAG="w${WARMUP_STEPS}" ;;
      *) echo "ERROR: WARMUP_KIND must be none|uacritic|blind|auto (got ${C_WKIND})" >&2; exit 2 ;;
    esac

    DEFAULT_CUSTOM_ARM="colbench-${C_USERS}-${C_CTAG}-${C_ATAG}-${C_AGG//_/}-${C_WTAG}${SUFFIX_TAG}"
    ARM="${COLBENCH_ARM_NAME:-${DEFAULT_CUSTOM_ARM}}"
    C_GCOS="${GRAD_COS_FREQ}"
    if [[ "${C_USERS}" == "1user" ]]; then
      C_GCOS=0
    fi
    PRESET_OVRS=(
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "num_critic_only_steps=0"
      "actor.user_adv_norm=${C_UADV_BOOL}"
      "actor.adv_norm.mean_level=${C_MEAN_LVL}"
      "actor.adv_norm.std_level=${C_STD_LVL}"
      "user_loss_agg_mode=${C_AGG}"
      "user_seq_min_tokens=${USER_SEQ_MIN_TOKENS}"
      "user_turn_min_tokens=${USER_TURN_MIN_TOKENS}"
      "user_ema_len_clip_min=${USER_EMA_LEN_CLIP_MIN}"
      "user_ema_len_clip_max=${USER_EMA_LEN_CLIP_MAX}"
      "critic_user_memory=${C_CMEM_BOOL}"
      "critic_user_scenario=${C_CSCEN_BOOL}"
      "user_grad_cosine_freq=${C_GCOS}"
    )
    if [[ "${C_AGG}" != "user_seq" ]]; then
      PRESET_OVRS+=("user_seq_min_tokens=0")
    fi
    if [[ "${C_WKIND}" == "uacritic" ]]; then
      append_warmup_overrides_if_enabled
    elif [[ "${C_WKIND}" == "blind" ]]; then
      append_blind_warmup_overrides_if_enabled
    fi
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
    if [[ "${PRESET}" == "warmup" || "${PRESET}" == "warmup_blind" ]]; then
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

MODEL_OVRS=()
if [[ "${COLBENCH_ACTOR_MODEL}" == "qwen3-8b" ]]; then
  if [[ "${PRESET}" != grpo_* && "${PRESET}" != gigpo_* && "${PRESET}" != 3user_groupmixed && "${PRESET}" != 3user_promptfixed ]]; then
    # On d2p1t1 (2x H200), colocated 8B Actor + 8B Critic fp32 FSDP states total ~125 GiB/GPU
    # before activations; TMS Critic offload swaps the inactive role to DDR5 so peak VRAM stays ~93-108 GiB.
    MODEL_OVRS=(
      "enable_offload=true"
      "critic.offload=true"
      "actor.mb_spec.max_tokens_per_mb=16384"
      "critic.mb_spec.max_tokens_per_mb=20480"
    )
    if [[ " ${PASSTHROUGH[*]} " != *"PYTORCH_CUDA_ALLOC_CONF"* ]]; then
      MODEL_OVRS+=("~actor.scheduling_spec.0.env_vars.PYTORCH_CUDA_ALLOC_CONF")
    fi
  fi
fi

CMD=(
  "${PYTHON_BIN}" -u "${REPO_ROOT}/examples/colbench/train.py"
  --config "${CONFIG_PATH}"
  "trial_name=${ARM}"
  "cluster.fileroot=${RUN_ROOT}"
  "econfig.reward_mode=${REWARD_MODE}"
  "econfig.require_answer_format=${REQUIRE_FMT_BOOL}"
  "${PRESET_OVRS[@]}"
  "${MODE_OVRS[@]}"
  "${MODEL_OVRS[@]}"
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
    'import os, sysconfig; p = sysconfig.get_path("purelib"); print(next((d for d, f in ((p + "/nvidia/cu13/lib", "libcudart.so.13"), (p + "/nvidia/cuda_runtime/lib", "libcudart.so.12")) if os.path.isfile(os.path.join(d, f))), ""))' 2>/dev/null || true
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
CRITIC_PRUNER_PID=""
STAGING_ROOT="${COLBENCH_GDRIVE_STAGING_ROOT:-${ARTIFACT_ROOT%/}/_gdrive_staging}"
SWEEPER_REQUIRE_EVAL="1"
SWEEPER_ACTOR_REQUIRE_EVAL="inherit"
SWEEPER_CRITIC_REQUIRE_EVAL="inherit"
SWEEPER_CRITIC_KEEP="${CRITIC_CHECKPOINT_KEEP:-${CHECKPOINT_KEEP}}"
SWEEPER_CRITIC_FINALIZE_KEEP="${CRITIC_FINALIZE_KEEP:-${SWEEPER_CRITIC_KEEP}}"
if [[ "${PRESET}" == "warmup" || "${PRESET}" == "warmup_blind" ]]; then
  SWEEPER_REQUIRE_EVAL="0"
  PRUNE_CRITIC_DURING_TRAIN=0
elif [[ "${ONLINE_EVAL_ENABLED}" == "0" ]]; then
  # Offline-eval + prune-to-best+latest mode: hold Actor checkpoints on GPFS
  # during training so post-train Seen-3 curve eval scores every saved step
  # and retains best + latest (~15 GiB/arm). When PRUNE_CRITIC_DURING_TRAIN=1,
  # older completed Critic HF checkpoints (unused by offline Actor eval and
  # crash recovery) are trimmed during training to halve peak GPFS footprint
  # (e.g. 23 checkpoints at 230 steps / freq=10: ~190 GiB instead of ~365 GiB).
  SWEEPER_REQUIRE_EVAL="1"
  SWEEPER_ACTOR_REQUIRE_EVAL="${ACTOR_REQUIRE_EVAL_EVIDENCE:-1}"
  SWEEPER_CRITIC_REQUIRE_EVAL="${CRITIC_REQUIRE_EVAL_EVIDENCE:-1}"
  SWEEPER_CRITIC_KEEP="${CRITIC_CHECKPOINT_KEEP:-${CHECKPOINT_KEEP}}"
  SWEEPER_CRITIC_FINALIZE_KEEP="${CRITIC_FINALIZE_KEEP:-${CHECKPOINT_KEEP}}"
fi

prune_old_critic_checkpoints_once() {
  local run_dir="$1"
  local keep_n="$2"
  "${PYTHON_BIN}" - "${run_dir}" "${keep_n}" <<'PY'
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

run_root = Path(sys.argv[1])
keep_n = max(1, int(sys.argv[2]))
ckpt_root = run_root / "checkpoints"
if not ckpt_root.is_dir():
    sys.exit(0)

step_re = re.compile(r"^epoch(\d+)epochstep(\d+)globalstep(\d+)$")
for critic_dir in sorted(ckpt_root.rglob("critic")):
    if not critic_dir.is_dir():
        continue
    completed: list[tuple[int, Path]] = []
    for child in critic_dir.iterdir():
        if not child.is_dir():
            continue
        m = step_re.match(child.name)
        if m is None or not (child / "config.json").is_file():
            continue
        has_weights = (child / "model.safetensors.index.json").is_file() or any(
            p.is_file() and p.stat().st_size > 0 for p in child.glob("*.safetensors")
        )
        if has_weights:
            completed.append((int(m.group(3)), child))
    completed.sort(key=lambda item: item[0])
    if len(completed) <= keep_n:
        continue
    for _, old_dir in completed[:-keep_n]:
        shutil.rmtree(old_dir, ignore_errors=True)
        print(f"[critic-pruner] Pruned intermediate critic checkpoint: {old_dir}", flush=True)
PY
}

stop_sweeper() {
  if [[ -n "${SWEEPER_PID}" ]]; then
    local pid="${SWEEPER_PID}"
    SWEEPER_PID=""
    kill "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
  fi
  if [[ -n "${CRITIC_PRUNER_PID}" ]]; then
    local cpid="${CRITIC_PRUNER_PID}"
    CRITIC_PRUNER_PID=""
    kill "${cpid}" 2>/dev/null || true
    wait "${cpid}" 2>/dev/null || true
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
elif [[ "${PRUNE_CRITIC_DURING_TRAIN}" -eq 1 ]]; then
  (
    while :; do
      sleep 45
      prune_old_critic_checkpoints_once "${RUN_ROOT}" "${CRITIC_IN_TRAIN_KEEP}" \
        || echo "[critic-pruner] prune_old_critic_checkpoints_once returned non-zero; continuing"
    done
  ) >>"${LOG_FILE}" 2>&1 &
  CRITIC_PRUNER_PID=$!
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
elif [[ "${PRUNE_CRITIC_DURING_TRAIN}" -eq 1 && "${STATUS}" -eq 0 ]]; then
  prune_old_critic_checkpoints_once "${RUN_ROOT}" "${CRITIC_IN_TRAIN_KEEP}" >>"${LOG_FILE}" 2>&1 || true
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
