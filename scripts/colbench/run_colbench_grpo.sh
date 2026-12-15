#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Thin launcher for ColBench-Backend 4-GPU Async GRPO baselines (mirrors
# scripts/tau2/run_tau2_grpo.sh and reuses run_colbench_ppo.sh runtime/sweeper).
#
# Usage:
#   run_colbench_grpo.sh [3user-groupmixed|gigpo_3user_groupmixed|3user-promptfixed|single-27b] [ARM] [formal|smoke] [--check-config] [overrides...]
#
# Budget (1x compute matched to ColBench PPO 160 steps x 128 episodes = 20,480 episodes):
#   16 prompts/step x 8 group rollouts/prompt = 128 episodes/step, 160 steps (~2.05 eq epochs).
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  run_colbench_grpo.sh [3user-groupmixed|gigpo_3user_groupmixed|3user-promptfixed|single-27b] [ARM] [formal|smoke] [--check-config] [overrides...]

Presets:
  3user-groupmixed   SCOPE-style within-group 3-user cycling (default)
  gigpo_3user_groupmixed  Exact-observation GiGPO on the same three users
  3user-promptfixed  Prompt-fixed stratified 3-user pool
  single-27b         Single frozen Qwen3.8-27B-FP8 user simulator

Optional env overrides:
  COLBENCH_GRPO_ROLLOUT_BACKEND  [sglang:d1p1t1]
  COLBENCH_GRPO_ACTOR_BACKEND    [fsdp:d2p1t1]
  COLBENCH_GRPO_MAX_TOKENS_MB    [49152]
  COLBENCH_GRPO_EPS_CLIP_HIGHER  [0.28]
  COLBENCH_GRPO_SGLANG_MEM_FRAC  [0.85]
  COLBENCH_GRPO_SGLANG_MAX_REQ   [128]
EOF
}

PRESET="3user-groupmixed"
if [[ $# -gt 0 ]]; then
  case "$1" in
    -h|--help|help)
      usage
      exit 0
      ;;
    gigpo_3user_groupmixed)
      PRESET="$1"
      shift
      ;;
    3user-groupmixed|grpo_3user_groupmixed|3user_groupmixed)
      PRESET="grpo_3user_groupmixed"
      shift
      ;;
    3user-promptfixed|grpo_3user_promptfixed|3user_promptfixed)
      PRESET="grpo_3user_promptfixed"
      shift
      ;;
    single-27b|grpo_1user_27b|1user_27b)
      PRESET="grpo_1user_27b"
      shift
      ;;
  esac
fi
if [[ "${PRESET}" == "3user-groupmixed" ]]; then
  PRESET="grpo_3user_groupmixed"
fi

if [[ $# -gt 0 ]]; then
  case "$1" in
    formal|smoke|--*|-*|+*=*|*=*) ;;
    *)
      export COLBENCH_ARM_NAME="$1"
      shift
      ;;
  esac
fi

exec bash "${REPO_ROOT}/scripts/colbench/run_colbench_ppo.sh" "${PRESET}" "$@"
