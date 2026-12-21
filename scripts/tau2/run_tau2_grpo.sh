#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Thin launcher for τ² Async GRPO baselines (reuses AReaL's native async GRPO
# and run_user_aware_ppo.sh's sweeper / cu13 runtime / logging).
#
# Usage:
#   run_tau2_grpo.sh PRESET ARM [retail|mixed] [smoke|formal] [--check-config] [overrides...]
#
# Presets:
#   single-27b             Single frozen Qwen3.8-27B-FP8 user simulator (GPU 0)
#   3user-groupmixed       SCOPE-style within-group 3-user cycling (sample_idx % K)
#   gigpo-3user-groupmixed Exact-observation GiGPO on the same 3user-groupmixed pool
#   3user-promptfixed      Prompt-fixed stratified 3-user pool (one user per prompt group)
#
# Domain budgets (matched to PPO 120 steps / ~15k episodes at 16 prompts x 8 rollouts = 128):
#   retail            domains=[retail], eval_domains=[airline,retail], epochs=3  (120 steps)
#   mixed             domains=[airline,retail], eval_domains=[airline,retail], epochs=1 (120 steps)
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  run_tau2_grpo.sh PRESET ARM [retail|mixed] [smoke|formal] [--check-config] [overrides...]

Presets: single-27b | 3user-groupmixed | gigpo-3user-groupmixed | 3user-promptfixed
Domains: retail (default, 3 epochs = 120 steps) | mixed (1 epoch = 120 steps)
Modes  : formal (default) | smoke

Optional env overrides (in addition to run_user_aware_ppo.sh):
  TAU2_GRPO_ROLLOUT_BACKEND  [sglang:d3p1t1]
  TAU2_GRPO_ACTOR_BACKEND    [fsdp:d2p1t1]
  TAU2_GRPO_MAX_TOKENS_MB    [49152]
  TAU2_GRPO_EPS_CLIP_HIGHER  [0.28]
  TAU2_GRPO_SGLANG_MEM_FRAC  [0.80]
  TAU2_GRPO_SGLANG_MAX_REQ   [128]
EOF
}

if [[ $# -lt 2 ]]; then
  usage >&2
  exit 2
fi

PRESET="$1"; shift
case "${PRESET}" in
  -h|--help|help) usage; exit 0 ;;
esac

ARM="$1"; shift

DOMAIN_MODE="retail"
case "${1:-}" in
  retail|mixed) DOMAIN_MODE="$1"; shift ;;
esac

RUN_MODE="formal"
case "${1:-}" in
  smoke|formal) RUN_MODE="$1"; shift ;;
esac

PASSTHROUGH=("$@")

ALGO="grpo"
EXP_NAME="tau2-grpo-baseline"
REWARD_NORM_OVRS=(
  +actor.reward_norm.mean_level=group
  +actor.reward_norm.std_level=group
  +actor.reward_norm.group_size=8
)
case "${PRESET}" in
  single-27b)
    CONFIG="config_user_aware_ppo.yaml"
    PRESET_OVR=()
    ;;
  3user-groupmixed|grpo_3user_groupmixed)
    CONFIG="config_multi_user_ppo.yaml"
    PRESET_OVR=(
      econfig.user_sampling=group_mixed
      user_loss_agg_mode=none
      critic_user_memory=false
      critic_user_scenario=false
    )
    ;;
  gigpo-3user-groupmixed|gigpo_3user_groupmixed)
    ALGO="gigpo"
    EXP_NAME="tau2-gigpo-baseline"
    REWARD_NORM_OVRS=(actor.reward_norm=null)
    CONFIG="config_multi_user_ppo.yaml"
    PRESET_OVR=(
      econfig.user_sampling=group_mixed
      user_loss_agg_mode=none
      critic_user_memory=false
      critic_user_scenario=false
    )
    ;;
  3user-promptfixed|grpo_3user_promptfixed)
    CONFIG="config_multi_user_ppo.yaml"
    PRESET_OVR=(
      econfig.user_sampling=stratified
      user_loss_agg_mode=none
      critic_user_memory=false
      critic_user_scenario=false
    )
    ;;
  *)
    printf 'Unknown GRPO/GiGPO preset: %s (expected single-27b | 3user-groupmixed | gigpo-3user-groupmixed | 3user-promptfixed)\n' "${PRESET}" >&2
    exit 2
    ;;
esac

case "${DOMAIN_MODE}" in
  retail)
    DEFAULT_EPOCHS=3
    DOMAIN_OVR=(
      "domains=[retail]"
      "eval_domains=[airline,retail]"
      "econfig.domain=mixed"
    )
    DEFAULT_BEST_METRIC="eval/retail/reward_mean"
    ;;
  mixed)
    DEFAULT_EPOCHS=1
    DOMAIN_OVR=(
      "domains=[airline,retail]"
      "eval_domains=[airline,retail]"
      "econfig.domain=mixed"
    )
    DEFAULT_BEST_METRIC="eval/reward_mean"
    ;;
esac

export TAU2_PPO_CONFIG="${CONFIG}"
export TAU2_TRAIN_EPOCHS="${TAU2_TRAIN_EPOCHS:-${DEFAULT_EPOCHS}}"
export TAU2_CHECKPOINT_KEEP_MODE="${TAU2_CHECKPOINT_KEEP_MODE:-best_latest}"
export TAU2_BEST_METRIC="${TAU2_BEST_METRIC:-${DEFAULT_BEST_METRIC}}"

exec bash "${REPO_ROOT}/scripts/tau2/run_user_aware_ppo.sh" "${ARM}" "${RUN_MODE}" \
  "algorithm=${ALGO}" \
  critic=null \
  "experiment_name=${EXP_NAME}" \
  "${DOMAIN_OVR[@]}" \
  "${PRESET_OVR[@]}" \
  train_batch_episodes=128 \
  train_dataset.batch_size=16 \
  gconfig.n_samples=8 \
  "rollout.backend=${TAU2_GRPO_ROLLOUT_BACKEND:-sglang:d3p1t1}" \
  rollout.max_concurrent_rollouts=32 \
  rollout.queue_size=64 \
  "actor.backend=${TAU2_GRPO_ACTOR_BACKEND:-fsdp:d2p1t1}" \
  "actor.mb_spec.max_tokens_per_mb=${TAU2_GRPO_MAX_TOKENS_MB:-49152}" \
  actor.kl_ctl=0.0 \
  actor.eps_clip=0.2 \
  "actor.eps_clip_higher=${TAU2_GRPO_EPS_CLIP_HIGHER:-0.28}" \
  actor.adv_norm=null \
  actor.critic_gae_lambda=null \
  "${REWARD_NORM_OVRS[@]}" \
  +eval_enable_radix_cache=true \
  "sglang.mem_fraction_static=${TAU2_GRPO_SGLANG_MEM_FRAC:-0.80}" \
  "sglang.max_running_requests=${TAU2_GRPO_SGLANG_MAX_REQ:-128}" \
  "${PASSTHROUGH[@]}"
