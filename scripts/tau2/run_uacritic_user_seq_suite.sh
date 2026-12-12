#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Ready-to-launch Retail-632 experiment suite for:
#   1) warmup    : Pure critic-only warmup (30 steps, 0 actor updates, bias_init=0.39)
#                  that persists both the critic checkpoint and `user_memory_state.json`.
#   2) bal       : Control ablation loading the new warmup critic + OnlineUserMemory,
#                  keeping `user_loss_agg_mode=user_bal` + dynamics metrics.
#   3) user_seq     : Method arm loading the new warmup critic + OnlineUserMemory,
#                     switching to trajectory-level length normalization
#                     (`user_loss_agg_mode=user_seq`, `user_seq_min_tokens=128`) + dynamics metrics.
#   4) user_ema_len : Method arm using causal per-user EMA assistant token length denominator
#                     (`user_loss_agg_mode=user_ema_len`, clip `[0.5, 2.0]`) + dynamics metrics.
#
# Usage:
#   run_uacritic_user_seq_suite.sh <warmup|bal|user_seq|user_ema_len|all> [formal|smoke] [--check-config] [overrides...]
#
# Example (check config only, CPU-safe):
#   run_uacritic_user_seq_suite.sh user_seq formal --check-config
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
D="${D:-/root/phai-data/lgx}"

STAGE="${1:-}"
case "${STAGE}" in
  warmup|bal|user_seq|user_ema_len|turn_mean|turn_sqrt|userwhiten_bal|userwhiten_turn_mean|userwhiten_turn_sqrt|all) shift ;;
  *)
    echo "Usage: $0 <warmup|bal|user_seq|user_ema_len|turn_mean|turn_sqrt|userwhiten_bal|userwhiten_turn_mean|userwhiten_turn_sqrt|all> [formal|smoke] [--check-config] [overrides...]" >&2
    exit 2
    ;;
esac

MODE="${1:-formal}"
case "${MODE}" in
  formal|smoke) shift ;;
  *) MODE=formal ;;
esac

EXTRA_ARGS=("$@")

export TAU2_PPO_ARTIFACT_ROOT="${TAU2_PPO_ARTIFACT_ROOT:-$D/ppo-runs}"
export TAU2_AREAL_PACK="${TAU2_AREAL_PACK:-$D/datasets/tau2-packs/areal-retail-563}"
export SAO_ARTIFACT_ROOT="${SAO_ARTIFACT_ROOT:-$D/_artifacts/sao}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$D/_artifacts/sao/env/hf/hub}"
export TAU2_DATA_DIR="${TAU2_DATA_DIR:-$D/datasets/tau2-data-fixed-v3/data}"
export TAU2_USER_ENV_FILE="${TAU2_USER_ENV_FILE:-$D/home/.config/local-user-gateway.env}"
export TAU2_PPO_CONFIG="${TAU2_PPO_CONFIG:-config_multi_user_ppo.yaml}"
export TAU2_TRAIN_GPUS="${TAU2_TRAIN_GPUS:-2,3,4,5,6,7}"
export TAU2_CHECKPOINT_EVERY="${TAU2_CHECKPOINT_EVERY:-10}"
export TAU2_CHECKPOINT_KEEP="${TAU2_CHECKPOINT_KEEP:-2}"

WARMUP_STEPS="${WARMUP_STEPS:-30}"
WARMUP_ARM="${WARMUP_ARM:-warmup-uacritic-3user-retail-s${WARMUP_STEPS}}"
BAL_ARM="${BAL_ARM:-retail-m1-uacritic-bal-w${WARMUP_STEPS}mem}"
USER_SEQ_ARM="${USER_SEQ_ARM:-retail-m1-uacritic-userseq128-w${WARMUP_STEPS}mem}"
USER_EMA_LEN_ARM="${USER_EMA_LEN_ARM:-retail-m1-uacritic-emalen-w${WARMUP_STEPS}mem}"
TURN_MEAN_ARM="${TURN_MEAN_ARM:-retail-m1-uacritic-turnmean64-w${WARMUP_STEPS}mem}"
TURN_SQRT_ARM="${TURN_SQRT_ARM:-retail-m1-uacritic-turnsqrt64-w${WARMUP_STEPS}mem}"
USERWHITEN_BAL_ARM="${USERWHITEN_BAL_ARM:-retail-m1-uacritic-userwhiten-bal-w${WARMUP_STEPS}mem}"
USERWHITEN_TURN_MEAN_ARM="${USERWHITEN_TURN_MEAN_ARM:-retail-m1-uacritic-userwhiten-turnmean64-w${WARMUP_STEPS}mem}"
USERWHITEN_TURN_SQRT_ARM="${USERWHITEN_TURN_SQRT_ARM:-retail-m1-uacritic-userwhiten-turnsqrt64-w${WARMUP_STEPS}mem}"
USER_SEQ_MIN_TOKENS="${USER_SEQ_MIN_TOKENS:-128}"
USER_TURN_MIN_TOKENS="${USER_TURN_MIN_TOKENS:-64}"
USER_EMA_LEN_CLIP_MIN="${USER_EMA_LEN_CLIP_MIN:-0.5}"
USER_EMA_LEN_CLIP_MAX="${USER_EMA_LEN_CLIP_MAX:-2.0}"
GRAD_COS_FREQ="${GRAD_COS_FREQ:-10}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-24}"

STUDY_ROOT="${TAU2_PPO_ARTIFACT_ROOT}/user-aware-ppo"
WARMUP_ROOT="${STUDY_ROOT}/${WARMUP_ARM}"
WARMUP_MEM_JSON="${WARMUP_ROOT}/user_memory_state.json"

resolve_warmup_critic_ckpt() {
  local ckpt
  ckpt="$(find "${WARMUP_ROOT}/checkpoints" -type d -path '*/critic/epoch*globalstep*' 2>/dev/null \
    | sed -E 's/.*globalstep([0-9]+)$/\1 &/' | sort -n | tail -1 | awk '{print $2}')"
  if [[ -z "${ckpt}" ]]; then
    echo "ERROR: warmup critic checkpoint not found under ${WARMUP_ROOT}/checkpoints; run 'warmup' stage first." >&2
    return 1
  fi
  printf '%s' "${ckpt}"
}

COMMON_RETAIL_OVR=(
  "domains=[retail]"
  "eval_domains=[airline,retail]"
  "econfig.domain=mixed"
  "critic_user_memory=true"
  "critic_user_scenario=true"
  "user_memory_enabled=true"
)

run_warmup() {
  # Pure critic-only warmup: 0 actor updates, bias_init=0.39, saves critic + user_memory_state.json.
  local warmup_epochs=$(( (WARMUP_STEPS + 4) / 5 ))
  TAU2_TRAIN_EPOCHS="${warmup_epochs}" \
  TAU2_CHECKPOINT_EVERY="${WARMUP_STEPS}" \
  TAU2_CHECKPOINT_KEEP=1 \
    bash "${REPO_ROOT}/scripts/tau2/run_user_aware_ppo.sh" \
      "${WARMUP_ARM}" "${MODE}" \
      "${COMMON_RETAIL_OVR[@]}" \
      "num_critic_only_steps=${WARMUP_STEPS}" \
      "total_train_steps=${WARMUP_STEPS}" \
      "critic_head_bias_init=0.39" \
      "user_loss_agg_mode=none" \
      "user_grad_cosine_freq=0" \
      "${EXTRA_ARGS[@]}"
}

run_rl_arm() {
  local arm_name="$1"
  local agg_mode="$2"
  local min_tok="$3"
  local user_adv_norm="${4:-false}"
  local critic_ckpt="${WARMUP_CRITIC_CKPT:-}"
  if [[ -z "${critic_ckpt}" ]]; then
    if [[ " ${EXTRA_ARGS[*]} " == *" --check-config "* ]]; then
      critic_ckpt="${TAU2_ACTOR_PATH:-Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554}"
    else
      critic_ckpt="$(resolve_warmup_critic_ckpt)"
    fi
  fi
  local mem_ovr=()
  if [[ -f "${WARMUP_MEM_JSON}" ]]; then
    mem_ovr+=("user_memory_init_path=${WARMUP_MEM_JSON}")
  elif [[ " ${EXTRA_ARGS[*]} " != *" --check-config "* ]]; then
    echo "ERROR: warmup memory state missing at ${WARMUP_MEM_JSON}; run 'warmup' stage first." >&2
    return 1
  fi
  TAU2_TRAIN_EPOCHS="${TRAIN_EPOCHS}" \
    bash "${REPO_ROOT}/scripts/tau2/run_user_aware_ppo.sh" \
      "${arm_name}" "${MODE}" \
      "${COMMON_RETAIL_OVR[@]}" \
      "critic.path=${critic_ckpt}" \
      "num_critic_only_steps=0" \
      "actor.user_adv_norm=${user_adv_norm}" \
      "user_loss_agg_mode=${agg_mode}" \
      "user_seq_min_tokens=${min_tok}" \
      "user_turn_min_tokens=${USER_TURN_MIN_TOKENS}" \
      "user_ema_len_clip_min=${USER_EMA_LEN_CLIP_MIN}" \
      "user_ema_len_clip_max=${USER_EMA_LEN_CLIP_MAX}" \
      "user_grad_cosine_freq=${GRAD_COS_FREQ}" \
      "${mem_ovr[@]}" \
      "${EXTRA_ARGS[@]}"
}

case "${STAGE}" in
  warmup)
    run_warmup
    ;;
  bal)
    run_rl_arm "${BAL_ARM}" "user_bal" 0
    ;;
  user_seq)
    run_rl_arm "${USER_SEQ_ARM}" "user_seq" "${USER_SEQ_MIN_TOKENS}"
    ;;
  user_ema_len)
    run_rl_arm "${USER_EMA_LEN_ARM}" "user_ema_len" 0
    ;;
  turn_mean)
    run_rl_arm "${TURN_MEAN_ARM}" "turn_mean" 0
    ;;
  turn_sqrt)
    run_rl_arm "${TURN_SQRT_ARM}" "turn_sqrt" 0
    ;;
  userwhiten_bal)
    run_rl_arm "${USERWHITEN_BAL_ARM}" "user_bal" 0 true
    ;;
  userwhiten_turn_mean)
    run_rl_arm "${USERWHITEN_TURN_MEAN_ARM}" "turn_mean" 0 true
    ;;
  userwhiten_turn_sqrt)
    run_rl_arm "${USERWHITEN_TURN_SQRT_ARM}" "turn_sqrt" 0 true
    ;;
  all)
    run_warmup
    run_rl_arm "${BAL_ARM}" "user_bal" 0
    run_rl_arm "${USER_SEQ_ARM}" "user_seq" "${USER_SEQ_MIN_TOKENS}"
    ;;
esac
