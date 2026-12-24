#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standalone ColBench-Backend 4-GPU VAPO baseline launcher (arXiv:2504.05118).
#
# Kept strictly separate from scripts/colbench/run_colbench_ppo.sh so VAPO's
# Value-Pretraining + Length-Adaptive GAE + Decoupled-GAE + Clip-Higher pipeline
# never touches UA-PPO / PPO presets.
#
# Two-stage execution per arm:
#   Stage A (Value-Pretraining):
#     - warmup_3user     : 30 critic-only steps on 3 Qwen users (seed=WARMUP_SEED=10042)
#     - warmup_1user_27b : 30 critic-only steps on Qwen3.8-27B  (seed=WARMUP_SEED=10042)
#   Stage B (Main VAPO Actor+Critic RL, 160 steps on canonical seed=MAIN_SEED=42):
#     - 3user_ensemble   : VAPO + Ensemble Users (loads warmup_3user Critic weights)
#     - 1user_27b        : VAPO + Single User    (loads warmup_1user_27b Critic weights)
#
# Usage:
#   run_colbench_vapo.sh <warmup_3user|warmup_1user_27b|3user_ensemble|1user_27b> [formal|smoke] [--check-config] [overrides...]
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  run_colbench_vapo.sh <warmup_3user|warmup_1user_27b|3user_ensemble|1user_27b> [formal|smoke] [--check-config] [overrides...]

Presets:
  warmup_3user       Stage A: 30-step Critic Value-Pretraining on 3 Qwen users (randomized WARMUP_SEED=10042)
  warmup_1user_27b   Stage A: 30-step Critic Value-Pretraining on single 27B user (randomized WARMUP_SEED=10042)
  3user_ensemble     Stage B: 160-step VAPO + Ensemble Users (MAIN_SEED=42, initialized from warmup_3user Critic)
  1user_27b          Stage B: 160-step VAPO + Single User (MAIN_SEED=42, initialized from warmup_1user_27b Critic)

  --actor-gae-lambda 1.0  Formal three-user or single-27B fmt main-training ablation. Requires a completed warmup.
  --critic-input <name>   blind (default), memory, memory_scenario or scenario
                          Three-user memory and single-27B memory_scenario each use their own 30-step
                          warmup and require --no-adv-center for main training. Three-user scenario
                          reuses the Scenario warmup with optional --no-adv-center.
  --actor-gae-alpha 1.5   Use SAO actor GAE with a completed blind three-user fmt warmup.
  --no-adv-center         Keep batch std. May pair with --actor-gae-lambda 1.0, --defer-memory or critic updates.
  --loss-agg <mode>       Stage-B loss aggregation: none (default) | batch_turn_sqrt | turn_sqrt | turn_mean | user_bal
  --turn-min-tokens <N>   Actor-turn token floor for batch_turn_sqrt/turn_sqrt/turn_mean [default: 64]
  --critic-updates-before-actor <K>  Run K full critic updates on the memory_scenario --no-adv-center main trial.
  --no-adv-norm           Disable actor advantage normalization. Reuse the completed blind three-user fmt warmup.
  --warmup-critic-input <name>  Use scenario, memory_scenario or memory_scenario_shuffle with --no-adv-center.
                                memory_scenario_shuffle trains a separate 30-step shuffled MS critic.
                                Main memory_scenario inherits the Scenario snapshot. Main scenario loads weights only.
  --shuffle-warmup-memory       Permute MS prefixes across trajectories in warmup_3user only.
  --align-user-adv-mean         Align actor advantage means across users in the memory_scenario --no-adv-center main trial.
  --memory-init reset|pooled    Reuse the three-user memory_scenario critic with --no-adv-center. Reset or pool warmup memory.
  --defer-memory          With memory_scenario, warm up on Scenario only and start main training with empty memory.

Key environment toggles:
  COLBENCH_PPO_ARTIFACT_ROOT   [default: /root/phai-data/lgx/ppo-runs]
  COLBENCH_STUDY_NAME          [default: colbench-user-aware-ppo]
  COLBENCH_TRAIN_GPUS          [default: 1,2,3]
  WARMUP_STEPS                 [default: 30] Use 0 for memory_scenario with --no-adv-center.
  WARMUP_SEED                  [default: 10042] (distinct shuffle seed for Stage A Value-Pretraining)
  MAIN_SEED                    [default: 42]    (other seeds require a completed warmup for formal 3user_ensemble unless --defer-memory is set)
  TRAIN_STEPS                  [default: 160]
  TRAIN_EPOCHS                 [default: 3]
  CHECKPOINT_EVERY             [default: 20]
  ONLINE_EVAL_ENABLED          [default: 0]
  REWARD_MODE                  [default: pass_frac]
  REQUIRE_ANSWER_FORMAT        [default: 1]
  VAPO_CRITIC_INPUT            blind (default), memory, memory_scenario or scenario
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

RAW_PRESET="$1"
shift
case "${RAW_PRESET}" in
  -h|--help|help)
    usage
    exit 0
    ;;
  warmup_3user|warmup-3user)
    PRESET="warmup_3user"
    ;;
  warmup_1user_27b|warmup-1user-27b|warmup_1user|warmup-1user)
    PRESET="warmup_1user_27b"
    ;;
  3user_ensemble|3user-ensemble|vapo_3user|vapo-3user)
    PRESET="3user_ensemble"
    ;;
  1user_27b|1user-27b|vapo_1user|vapo-1user|vapo_1user_27b)
    PRESET="1user_27b"
    ;;
  *)
    echo "ERROR: Unknown VAPO preset '${RAW_PRESET}'" >&2
    usage >&2
    exit 2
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
LAMBDA_TAG=""
SAO_TAG=""
DEFER_TAG=""
NO_CENTER_TAG=""
NO_NORM_TAG=""
CRITIC_UPDATES=""
MEMORY_INIT=""
CROSS_WARMUP_INPUT=""
SHUFFLE_WARMUP=""
ALIGN_TAG=""
VAPO_LOSS_AGG="${VAPO_LOSS_AGG:-none}"
VAPO_TURN_MIN_TOKENS="${VAPO_TURN_MIN_TOKENS:-64}"
PASSTHROUGH=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --actor-model)
      if [[ -z "${2:-}" ]]; then
        echo "ERROR: --actor-model requires qwen3-4b or qwen3-8b" >&2
        exit 2
      fi
      COLBENCH_ACTOR_MODEL="$2"
      shift 2
      ;;
    --critic-input)
      if [[ -z "${2:-}" ]]; then
        echo "ERROR: --critic-input requires blind, memory, memory_scenario or scenario" >&2
        exit 2
      fi
      VAPO_CRITIC_INPUT="$2"
      shift 2
      ;;
    --critic-updates-before-actor)
      if ! [[ "${2:-}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: --critic-updates-before-actor requires a positive integer" >&2
        exit 2
      fi
      CRITIC_UPDATES="$2"
      shift 2
      ;;
    --warmup-critic-input)
      if [[ "${2:-}" != scenario && "${2:-}" != memory_scenario && "${2:-}" != memory_scenario_shuffle ]]; then
        echo "ERROR: --warmup-critic-input requires scenario, memory_scenario or memory_scenario_shuffle" >&2
        exit 2
      fi
      CROSS_WARMUP_INPUT="$2"
      shift 2
      ;;
    --shuffle-warmup-memory)
      SHUFFLE_WARMUP=1
      shift
      ;;
    --align-user-adv-mean)
      ALIGN_TAG="-align"
      shift
      ;;
    --memory-init)
      if [[ "${2:-}" != reset && "${2:-}" != pooled ]]; then
        echo "ERROR: --memory-init requires reset or pooled" >&2
        exit 2
      fi
      MEMORY_INIT="$2"
      shift 2
      ;;
    --defer-memory)
      DEFER_TAG="-defermem"
      shift
      ;;
    --actor-gae-alpha)
      if [[ "${2:-}" != 1.5 ]]; then
        echo "ERROR: --actor-gae-alpha accepts 1.5" >&2
        exit 2
      fi
      SAO_TAG="-sao"
      shift 2
      ;;
    --no-adv-norm)
      NO_NORM_TAG="-nonorm"
      shift
      ;;
    --no-adv-center)
      NO_CENTER_TAG="-nocenter"
      shift
      ;;
    --loss-agg)
      if [[ -z "${2:-}" ]]; then
        echo "ERROR: --loss-agg requires none|batch_turn_sqrt|turn_sqrt|turn_mean|user_bal" >&2
        exit 2
      fi
      VAPO_LOSS_AGG="$2"
      shift 2
      ;;
    --turn-min-tokens)
      if ! [[ "${2:-}" =~ ^[0-9]+$ ]]; then
        echo "ERROR: --turn-min-tokens requires a non-negative integer" >&2
        exit 2
      fi
      VAPO_TURN_MIN_TOKENS="$2"
      shift 2
      ;;
    --actor-gae-lambda)
      if [[ "${2:-}" != 1.0 ]]; then
        echo "ERROR: --actor-gae-lambda accepts 1.0" >&2
        exit 2
      fi
      LAMBDA_TAG="-lambda1"
      shift 2
      ;;
    *)
      if [[ "$1" == "--check-config" ]]; then
        IS_CHECK_CONFIG=1
      fi
      PASSTHROUGH+=("$1")
      shift
      ;;
  esac
done

ARTIFACT_ROOT="${COLBENCH_PPO_ARTIFACT_ROOT:-/root/phai-data/lgx/ppo-runs}"
STUDY_NAME="${COLBENCH_STUDY_NAME:-colbench-user-aware-ppo}"
if [[ "${IS_CHECK_CONFIG}" -eq 1 ]] && ! mkdir -p "${ARTIFACT_ROOT}" 2>/dev/null; then
  ARTIFACT_ROOT="${TMPDIR:-/tmp}/colbench-vapo-check"
fi
STUDY_ROOT="${ARTIFACT_ROOT%/}/${STUDY_NAME}"
mkdir -p "${STUDY_ROOT}"

WARMUP_STEPS="${WARMUP_STEPS:-30}"
WARMUP_SEED="${WARMUP_SEED:-10042}"
MAIN_SEED="${MAIN_SEED:-42}"
if ! [[ "${WARMUP_STEPS}" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "ERROR: WARMUP_STEPS must be a nonnegative integer" >&2
  exit 2
fi
if [[ "${WARMUP_STEPS}" != 0 && "${WARMUP_SEED}" == "${MAIN_SEED}" && "${ALLOW_SAME_WARMUP_SEED:-0}" != "1" ]]; then
  echo "ERROR: WARMUP_SEED (${WARMUP_SEED}) must differ from MAIN_SEED (${MAIN_SEED}) so Stage A Value-Pretraining does not memorize Stage B's Epoch-0 prefix." >&2
  exit 2
fi

TRAIN_STEPS="${TRAIN_STEPS:-160}"
if [[ -z "${TRAIN_EPOCHS:-}" ]]; then
  if (( TRAIN_STEPS <= 234 )); then
    TRAIN_EPOCHS=3
  else
    TRAIN_EPOCHS=$(( (TRAIN_STEPS + 77) / 78 ))
  fi
fi
WARMUP_EPOCHS=$(( (WARMUP_STEPS + 77) / 78 ))
if (( WARMUP_EPOCHS < 1 )); then
  WARMUP_EPOCHS=1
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
    ;;
  *)
    echo "ERROR: COLBENCH_ACTOR_MODEL must be qwen3-4b|qwen3-8b (got ${COLBENCH_ACTOR_MODEL})" >&2
    exit 2
    ;;
esac
if [[ -n "${LAMBDA_TAG}" && ( "${PRESET}" == warmup_* || "${MODE}" != formal || "${REQUIRE_ANSWER_FORMAT}" != 1 ) ]]; then
  echo "ERROR: --actor-gae-lambda 1.0 requires formal 3user_ensemble or 1user_27b with REQUIRE_ANSWER_FORMAT=1" >&2
  exit 2
fi
VAPO_CRITIC_INPUT="${VAPO_CRITIC_INPUT:-blind}"
if [[ ( -n "${NO_NORM_TAG}" && -n "${NO_CENTER_TAG}${LAMBDA_TAG}${SAO_TAG}${DEFER_TAG}" ) ||
      ( -n "${NO_CENTER_TAG}" && -n "${SAO_TAG}" ) ||
      ( -n "${SAO_TAG}" && -n "${LAMBDA_TAG}${DEFER_TAG}" ) ||
      ( -n "${DEFER_TAG}" && -n "${LAMBDA_TAG}" ) ]]; then
  echo "ERROR: --no-adv-norm, --no-adv-center, --actor-gae-lambda, --actor-gae-alpha and --defer-memory only allow --no-adv-center paired with either --actor-gae-lambda or --defer-memory" >&2
  exit 2
fi
if [[ -n "${NO_NORM_TAG}" && ( "${PRESET}" != 3user_ensemble || "${MODE}" != formal ||
      "${REQUIRE_ANSWER_FORMAT}" != 1 || "${VAPO_CRITIC_INPUT}" != blind ) ]]; then
  echo "ERROR: --no-adv-norm requires formal blind 3user_ensemble with format gate" >&2
  exit 2
fi
# These two variants build their own memory and critic before the no-center main trial.
TRAIN_MEMORY_WARMUP=""
if [[ "${VAPO_CRITIC_INPUT}" == memory || ( "${VAPO_CRITIC_INPUT}" == memory_scenario && ( "${PRESET}" == *1user* || "${COLBENCH_ACTOR_MODEL}" == qwen3-8b ) ) ]]; then
  if [[ ( "${VAPO_CRITIC_INPUT}" == memory && "${PRESET}" == *1user* ) ||
        "${MODE}" != formal || "${REQUIRE_ANSWER_FORMAT}" != 1 || "${REWARD_MODE}" != pass_frac ||
        "${WARMUP_STEPS}" != 30 || "${WARMUP_SEED}" != 10042 || "${TRAIN_STEPS}" != 160 || "${MAIN_SEED}" != 42 ||
        -n "${LAMBDA_TAG}${CRITIC_UPDATES}" || ( "${PRESET}" != warmup_* && -z "${NO_CENTER_TAG}" ) ]]; then
    echo "ERROR: three-user memory, 8B memory_scenario and single-27B memory_scenario require formal format-gated pass_frac, 30 warmup steps (seed 10042) and 160 main steps (seed 42) with --no-adv-center alone" >&2
    exit 2
  fi
  TRAIN_MEMORY_WARMUP=1
fi
if [[ -n "${SHUFFLE_WARMUP}" ]]; then
  if [[ "${PRESET}" != warmup_3user || "${VAPO_CRITIC_INPUT}" != memory_scenario ||
        "${MODE}" != formal || "${REQUIRE_ANSWER_FORMAT}" != 1 || "${REWARD_MODE}" != pass_frac ||
        "${WARMUP_STEPS}" != 30 || "${WARMUP_SEED}" != 10042 || "${TRAIN_STEPS}" != 160 || "${MAIN_SEED}" != 42 ||
        -n "${DEFER_TAG}${LAMBDA_TAG}${SAO_TAG}${NO_CENTER_TAG}${NO_NORM_TAG}${CRITIC_UPDATES}${MEMORY_INIT}${ALIGN_TAG}${CROSS_WARMUP_INPUT}" ]]; then
    echo "ERROR: --shuffle-warmup-memory requires the dedicated formal three-user MS format-gated warmup" >&2
    exit 2
  fi
  TRAIN_MEMORY_WARMUP=1
fi
SINGLE_FROM_MS=""
if [[ "${PRESET}" == 1user_27b && "${VAPO_CRITIC_INPUT}:${CROSS_WARMUP_INPUT}" == scenario:memory_scenario ]]; then
  SINGLE_FROM_MS=1
fi
if [[ -n "${NO_CENTER_TAG}" && ( "${MODE}" != formal || "${REQUIRE_ANSWER_FORMAT}" != 1 ||
      ( "${PRESET}" != 3user_ensemble && ( "${PRESET}" != 1user_27b || -z "${TRAIN_MEMORY_WARMUP}${SINGLE_FROM_MS}" ) ) ) ]]; then
  echo "ERROR: --no-adv-center requires formal 3user_ensemble or 1user_27b starting from memory_scenario with format gate" >&2
  exit 2
fi
if [[ -n "${SAO_TAG}" && ( "${PRESET}" != 3user_ensemble || "${MODE}" != formal ||
      "${REQUIRE_ANSWER_FORMAT}" != 1 || "${VAPO_CRITIC_INPUT}" != blind ) ]]; then
  echo "ERROR: --actor-gae-alpha 1.5 requires formal blind 3user_ensemble with format gate" >&2
  exit 2
fi
if [[ -n "${DEFER_TAG}" && ( "${PRESET}" == *1user* || "${MODE}" != formal ||
      "${REQUIRE_ANSWER_FORMAT}" != 1 || "${VAPO_CRITIC_INPUT}" != memory_scenario ) ]]; then
  echo "ERROR: --defer-memory requires formal three-user memory_scenario with format gate" >&2
  exit 2
fi
CROSS_TAG=""
if [[ -n "${MEMORY_INIT}${CROSS_WARMUP_INPUT}${ALIGN_TAG}" ]]; then
  if [[ ( -n "${MEMORY_INIT}" && -n "${CROSS_WARMUP_INPUT}${ALIGN_TAG}" ) ||
        ( -n "${CROSS_WARMUP_INPUT}" && -n "${ALIGN_TAG}" ) ]]; then
    echo "ERROR: --memory-init, --warmup-critic-input and --align-user-adv-mean are mutually exclusive" >&2
    exit 2
  fi
  case "${VAPO_CRITIC_INPUT}:${CROSS_WARMUP_INPUT}" in
    scenario:memory_scenario) CROSS_TAG="-from-ms" ;;
    scenario:memory_scenario_shuffle) CROSS_TAG="-from-ms-shuffle" ;;
    memory_scenario:scenario) CROSS_TAG="-from-scenario" ;;
    memory_scenario:) ;;
    *)
      echo "ERROR: --warmup-critic-input must switch between scenario and memory_scenario. --memory-init and --align-user-adv-mean require memory_scenario." >&2
      exit 2
      ;;
  esac
  if [[ ( "${PRESET}" != 3user_ensemble && -z "${SINGLE_FROM_MS}" ) || "${MODE}" != formal ||
        -z "${NO_CENTER_TAG}" ||
        -n "${LAMBDA_TAG}${SAO_TAG}${NO_NORM_TAG}${DEFER_TAG}${CRITIC_UPDATES}" ||
        "${REQUIRE_ANSWER_FORMAT}" != 1 || "${REWARD_MODE}" != pass_frac ||
        "${WARMUP_STEPS}" != 30 || "${WARMUP_SEED}" != 10042 || "${TRAIN_STEPS}" != 160 ||
        ( "${MAIN_SEED}" != 42 && ! ( "${MAIN_SEED}" == 43 && -z "${SINGLE_FROM_MS}" &&
          ( "${CROSS_TAG}" == -from-ms || -n "${ALIGN_TAG}" ) ) ) ]]; then
    echo "ERROR: --memory-init, --warmup-critic-input and --align-user-adv-mean require an approved formal arm with --no-adv-center alone, format-gated pass_frac, 30 warmup steps (seed 10042) and 160 main steps (seed 42, or 43 for three-user Scenario from MS or user alignment)" >&2
    exit 2
  fi
fi
if ! [[ "${MAIN_SEED}" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "ERROR: MAIN_SEED must be a non-negative integer" >&2
  exit 2
fi
if [[ -n "${CRITIC_UPDATES}" ]]; then
  if [[ -z "${NO_CENTER_TAG}" || -n "${LAMBDA_TAG}${DEFER_TAG}" || "${VAPO_CRITIC_INPUT}" != memory_scenario ||
        "${WARMUP_STEPS}" != 30 || "${WARMUP_SEED}" != 10042 || "${TRAIN_STEPS}" != 160 ||
        "${MAIN_SEED}" != 42 || "${REWARD_MODE}" != pass_frac ]]; then
    echo "ERROR: --critic-updates-before-actor requires memory_scenario with --no-adv-center alone, pass_frac, 30 warmup steps (seed 10042) and 160 main steps (seed 42)" >&2
    exit 2
  fi
fi
if [[ "${WARMUP_STEPS}" == 0 && ( "${VAPO_CRITIC_INPUT}" != memory_scenario ||
      -z "${NO_CENTER_TAG}" || -n "${LAMBDA_TAG}${DEFER_TAG}" || "${TRAIN_STEPS}" != 160 ) ]]; then
  echo "ERROR: zero warmup requires memory_scenario, 160 steps and --no-adv-center alone" >&2
  exit 2
fi
LOSS_AGG_TAG=""
case "${VAPO_LOSS_AGG}" in
  none) ;;
  batch_turn_sqrt) LOSS_AGG_TAG="-btsqrt${VAPO_TURN_MIN_TOKENS}" ;;
  turn_sqrt) LOSS_AGG_TAG="-tsqrt${VAPO_TURN_MIN_TOKENS}" ;;
  turn_mean) LOSS_AGG_TAG="-tmean${VAPO_TURN_MIN_TOKENS}" ;;
  user_bal) LOSS_AGG_TAG="-ubal" ;;
  *)
    echo "ERROR: --loss-agg must be none|batch_turn_sqrt|turn_sqrt|turn_mean|user_bal (got ${VAPO_LOSS_AGG})" >&2
    exit 2
    ;;
esac
if [[ -n "${LOSS_AGG_TAG}" && ( "${PRESET}" != 3user_ensemble || ( "${VAPO_CRITIC_INPUT}" != memory && "${VAPO_CRITIC_INPUT}" != memory_scenario ) || -z "${NO_CENTER_TAG}" ) ]]; then
  echo "ERROR: --loss-agg ${VAPO_LOSS_AGG} requires Stage-B 3user_ensemble with --critic-input memory|memory_scenario --no-adv-center" >&2
  exit 2
fi

SEED_TAG=""
if [[ "${MAIN_SEED}" != 42 ]]; then
  SEED_TAG="-seed${MAIN_SEED}"
fi
MAIN_TAG="${SEED_TAG}${LAMBDA_TAG}${NO_CENTER_TAG}${NO_NORM_TAG}${SAO_TAG}${DEFER_TAG}${CRITIC_UPDATES:+-k${CRITIC_UPDATES}}${MEMORY_INIT:+-${MEMORY_INIT}}${CROSS_TAG}${ALIGN_TAG}${LOSS_AGG_TAG}"
# Deferred memory has its own Scenario warmup, which can be created in this job.
REUSE_ONLY=""
if [[ "${VAPO_CRITIC_INPUT}" == scenario || -n "${LAMBDA_TAG}${NO_CENTER_TAG}" ||
      ( "${PRESET}" == 3user_ensemble && "${MODE}" == formal && -n "${MAIN_TAG}" && -z "${DEFER_TAG}" ) ]]; then
  REUSE_ONLY=1
fi
SUFFIX_TAG="${FMT_TAG}${STEP_TAG}${MODEL_TAG}"
CRITIC_TAG=""
case "${VAPO_CRITIC_INPUT}" in
  blind) ;;
  scenario)
    if [[ ( "${PRESET}" != 3user_ensemble && -z "${SINGLE_FROM_MS}" ) || "${MODE}" != formal || "${REQUIRE_ANSWER_FORMAT}" != 1 ||
          "${WARMUP_STEPS}" != 30 || "${TRAIN_STEPS}" != 160 || -n "${LAMBDA_TAG}" ||
          ( -z "${NO_CENTER_TAG}" && ( "${MAIN_SEED}" != 42 || "${WARMUP_SEED}" != 10042 || "${REWARD_MODE}" != pass_frac ) ) ]]; then
      echo "ERROR: scenario requires formal format-gated three users or single-27B from MS with 30 warmup steps, 160 main steps and either --no-adv-center or standard whitening (seed 42)" >&2
      exit 2
    fi
    CRITIC_TAG="-scenario"
    ;;
  memory)
    CRITIC_TAG="-memory"
    ;;
  memory_scenario)
    if [[ "${REQUIRE_ANSWER_FORMAT}" != 1 ]]; then
      echo "ERROR: memory_scenario requires REQUIRE_ANSWER_FORMAT=1" >&2
      exit 2
    fi
    CRITIC_TAG="-ms"
    if [[ "${MODE}" == smoke ]]; then
      CRITIC_TAG="-ms-smoke"
      WARMUP_STEPS=2
    fi
    ;;
  *) echo "ERROR: unknown VAPO_CRITIC_INPUT: ${VAPO_CRITIC_INPUT}" >&2; exit 2 ;;
esac

GRAD_COS_FREQ="${GRAD_COS_FREQ:-10}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"
EVAL_EVERY="${EVAL_EVERY:-20}"
ONLINE_EVAL_ENABLED="${ONLINE_EVAL_ENABLED:-0}"
PRUNE_CRITIC_DURING_TRAIN="${PRUNE_CRITIC_DURING_TRAIN:-1}"
CRITIC_IN_TRAIN_KEEP="${CRITIC_IN_TRAIN_KEEP:-1}"

WARMUP_CRITIC_TAG="${CRITIC_TAG}"
if [[ -n "${SHUFFLE_WARMUP}" || "${CROSS_WARMUP_INPUT}" == memory_scenario_shuffle ]]; then
  WARMUP_CRITIC_TAG="-ms-shuffle"
elif [[ "${CROSS_WARMUP_INPUT}" == memory_scenario ]]; then
  WARMUP_CRITIC_TAG="-ms"
elif [[ -n "${DEFER_TAG}" || "${CROSS_WARMUP_INPUT}" == scenario ]]; then
  WARMUP_CRITIC_TAG="-scenario"
fi
WARMUP_3USER_ARM="${WARMUP_3USER_ARM:-warmup-vapo-3user${WARMUP_CRITIC_TAG}-colbench-s${WARMUP_STEPS}${FMT_TAG}${MODEL_TAG}}"
WARMUP_1USER_ARM="${WARMUP_1USER_ARM:-warmup-vapo-1user-27b${WARMUP_CRITIC_TAG}-colbench-s${WARMUP_STEPS}${FMT_TAG}${MODEL_TAG}}"
ARM_VAPO_3USER="${ARM_VAPO_3USER:-colbench-vapo-3user${CRITIC_TAG}-w${WARMUP_STEPS}${SUFFIX_TAG}}"
ARM_VAPO_1USER="${ARM_VAPO_1USER:-colbench-vapo-1user-27b${CRITIC_TAG}-w${WARMUP_STEPS}${SUFFIX_TAG}}"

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

require_stage_a_critic_ckpt() {
  local warmup_arm_name="$1"
  local warmup_preset_hint="$2"
  local warmup_dir="${STUDY_ROOT}/${warmup_arm_name}"
  local warmup_critic
  warmup_critic="$(resolve_latest_critic_ckpt "${warmup_dir}")"
  local memory_path="${warmup_dir}/user_memory_state.json"
  # The pod checks both configs before a fresh Stage A. Predict the Saver path
  # only for that check. A partial warmup must still fail the checks below.
  if [[ ( -n "${TRAIN_MEMORY_WARMUP}" || "${CROSS_WARMUP_INPUT}" == memory_scenario_shuffle ) && "${IS_CHECK_CONFIG}" == 1 && -z "${warmup_critic}" && ! -e "${memory_path}" ]]; then
    local saver_user
    saver_user="$(python3 -c 'import getpass; print(getpass.getuser())')"
    PRESET_OVRS+=(
      "critic.path=${warmup_dir}/checkpoints/${saver_user}/\${experiment_name}/${warmup_arm_name}/critic/epoch0epochstep29globalstep29"
    )
    if [[ "${VAPO_CRITIC_INPUT}" == memory* ]]; then
      PRESET_OVRS+=("user_memory_init_path=${memory_path}")
    fi
    return
  fi
  if [[ -n "${REUSE_ONLY}" || ( -n "${DEFER_TAG}" && "${IS_CHECK_CONFIG}" == 0 ) ]]; then
    if [[ "${warmup_critic}" != *globalstep$(( WARMUP_STEPS - 1 )) || ! -s "${warmup_critic}/config.json" ||
          ( ! -s "${warmup_critic}/model.safetensors" && ! -s "${warmup_critic}/model.safetensors.index.json" ) ]]; then
      echo "ERROR: ${VAPO_CRITIC_INPUT}${MAIN_TAG} requires a completed Stage-A VAPO Critic checkpoint under ${warmup_dir}." >&2
      exit 1
    fi
  elif [[ "${IS_CHECK_CONFIG}" -eq 0 && "${MODE}" == "formal" ]]; then
    if [[ -z "${warmup_critic}" || ! -d "${warmup_critic}" ]]; then
      echo "ERROR: Missing Stage-A VAPO Value-Pretraining Critic checkpoint under ${warmup_dir} (run '${warmup_preset_hint}' first)." >&2
      exit 1
    fi
  fi
  if [[ "${VAPO_CRITIC_INPUT}" == memory* && -z "${DEFER_TAG}" ]]; then
    local memory_label="Memory + Scenario" user_count=3
    if [[ "${VAPO_CRITIC_INPUT}" == memory ]]; then memory_label="Memory"; fi
    if [[ "${CROSS_WARMUP_INPUT}" == scenario ]]; then memory_label="Scenario"; fi
    if [[ "${PRESET}" == 1user_27b ]]; then user_count=1; fi
    if [[ "${IS_CHECK_CONFIG}" == 0 || -n "${REUSE_ONLY}" ]]; then
      if [[ "${warmup_critic}" != *globalstep$(( WARMUP_STEPS - 1 )) || ! -s "${warmup_critic}/config.json" || ! -s "${memory_path}" ]]; then
        echo "ERROR: expected matching final ${memory_label} critic and user_memory_state.json under ${warmup_dir}. Restore the pair from the same warmup before retrying." >&2
        exit 1
      fi
      python3 - "${memory_path}" "${WARMUP_STEPS}" "${user_count}" "${memory_label}" "${MEMORY_INIT}${CROSS_TAG}${ALIGN_TAG}" <<'PYTHON'
import json, sys
from pathlib import Path

state = json.loads(Path(sys.argv[1]).read_text())
expected_users = {str(i) for i in range(int(sys.argv[3]))}
if state.get("step") != int(sys.argv[2]) or set(state.get("states", {})) != expected_users:
    raise SystemExit(f"Incomplete {sys.argv[4]} warmup state")
if sys.argv[5] and any(user.get("n") != 1280 for user in state["states"].values()):
    raise SystemExit(f"Incomplete {sys.argv[4]} warmup state: expected n=1280 per user")
PYTHON
    fi
    PRESET_OVRS+=("user_memory_init_path=${memory_path}")
  fi
  if [[ -n "${warmup_critic}" && -d "${warmup_critic}" ]]; then
    PRESET_OVRS+=("critic.path=${warmup_critic}")
  fi
}

IS_WARMUP_STAGE=0
PRESET_OVRS=()
case "${PRESET}" in
  warmup_3user)
    IS_WARMUP_STAGE=1
    ARM="${COLBENCH_ARM_NAME:-${WARMUP_3USER_ARM}}"
    PRESET_OVRS=(
      "seed=${WARMUP_SEED}"
      "total_train_epochs=${WARMUP_EPOCHS}"
      "total_train_steps=${WARMUP_STEPS}"
      "num_critic_only_steps=${WARMUP_STEPS}"
      "online_eval_enabled=false"
      "async_eval_policy_url=null"
      "user_grad_cosine_freq=0"
    )
    ;;
  warmup_1user_27b)
    IS_WARMUP_STAGE=1
    ARM="${COLBENCH_ARM_NAME:-${WARMUP_1USER_ARM}}"
    PRESET_OVRS=(
      "seed=${WARMUP_SEED}"
      "econfig.user_pool=[]"
      "total_train_epochs=${WARMUP_EPOCHS}"
      "total_train_steps=${WARMUP_STEPS}"
      "num_critic_only_steps=${WARMUP_STEPS}"
      "online_eval_enabled=false"
      "async_eval_policy_url=null"
      "user_grad_cosine_freq=0"
    )
    ;;
  3user_ensemble)
    ARM="${COLBENCH_ARM_NAME:-${ARM_VAPO_3USER}}${MAIN_TAG}"
    PRESET_OVRS=(
      "seed=${MAIN_SEED}"
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "num_critic_only_steps=0"
      "user_grad_cosine_freq=${GRAD_COS_FREQ}"
    )
    if [[ "${WARMUP_STEPS}" == 0 ]]; then
      PRESET_OVRS+=("+vapo_no_warmup=true" 'critic.path=${actor.path}')
    else
      require_stage_a_critic_ckpt "${WARMUP_3USER_ARM}" "warmup_3user"
    fi
    ;;
  1user_27b)
    ARM="${COLBENCH_ARM_NAME:-${ARM_VAPO_1USER}}${MAIN_TAG}"
    PRESET_OVRS=(
      "seed=${MAIN_SEED}"
      "econfig.user_pool=[]"
      "total_train_epochs=${TRAIN_EPOCHS}"
      "total_train_steps=${TRAIN_STEPS}"
      "num_critic_only_steps=0"
      "user_grad_cosine_freq=0"
    )
    require_stage_a_critic_ckpt "${WARMUP_1USER_ARM}" "warmup_1user_27b"
    ;;
esac

if [[ -n "${LAMBDA_TAG}" ]]; then
  PRESET_OVRS+=("+vapo_actor_lambda1=true" "actor.gae_lambda=1.0")
elif [[ -n "${SAO_TAG}" ]]; then
  PRESET_OVRS+=(
    "+vapo_actor_sao=true"
    "actor.gae_lambda=areal.trainer.ppo.lambda_fn.sao_length_adaptive_gae"
    "actor.gae_lambda_kwargs.alpha=1.5"
  )
elif [[ -n "${NO_NORM_TAG}" ]]; then
  PRESET_OVRS+=("actor.adv_norm=null")
fi
if [[ -n "${NO_CENTER_TAG}" ]]; then
  PRESET_OVRS+=("+actor.center_advantages=false")
fi
if [[ "${VAPO_LOSS_AGG}" != "none" && "${IS_WARMUP_STAGE}" == 0 ]]; then
  PRESET_OVRS+=(
    "user_loss_agg_mode=${VAPO_LOSS_AGG}"
    "user_turn_min_tokens=${VAPO_TURN_MIN_TOKENS}"
  )
fi
if [[ -n "${CRITIC_UPDATES}" ]]; then
  PRESET_OVRS+=("critic_updates_before_actor=${CRITIC_UPDATES}")
fi
if [[ -n "${CROSS_WARMUP_INPUT}" ]]; then
  PRESET_OVRS+=("+vapo_warmup_input=${CROSS_WARMUP_INPUT}")
elif [[ -n "${ALIGN_TAG}" ]]; then
  PRESET_OVRS+=("+actor.align_user_adv_mean=true")
elif [[ -n "${MEMORY_INIT}" ]]; then
  PRESET_OVRS+=("+vapo_memory_init=${MEMORY_INIT}")
fi
if [[ -n "${SHUFFLE_WARMUP}" ]]; then
  PRESET_OVRS+=("+vapo_shuffle_warmup_memory=true")
fi
if [[ -n "${TRAIN_MEMORY_WARMUP}" && "${IS_WARMUP_STAGE}" == 1 ]]; then
  PRESET_OVRS+=('critic.path=${actor.path}')
fi
if [[ "${VAPO_CRITIC_INPUT}" == memory ]]; then
  PRESET_OVRS+=("critic_user_memory=true" "critic_user_scenario=false")
elif [[ "${VAPO_CRITIC_INPUT}" == scenario ]]; then
  PRESET_OVRS+=("+vapo_scenario_only=true" "critic_user_memory=false" "critic_user_scenario=true")
elif [[ "${VAPO_CRITIC_INPUT}" == memory_scenario ]]; then
  if [[ -n "${DEFER_TAG}" ]]; then
    PRESET_OVRS+=("+vapo_defer_memory=true")
  fi
  if [[ -n "${DEFER_TAG}" && "${IS_WARMUP_STAGE}" == 1 ]]; then
    PRESET_OVRS+=("critic_user_memory=false" "critic_user_scenario=true")
  else
    PRESET_OVRS+=("critic_user_memory=true" "critic_user_scenario=true")
  fi
fi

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
    if [[ "${IS_WARMUP_STAGE}" -eq 1 ]]; then
      MODE_OVRS+=("num_critic_only_steps=2")
    fi
    ;;
  formal)
    if [[ "${IS_WARMUP_STAGE}" -eq 1 ]]; then
      MODE_OVRS=(
        "experiment_mode=formal"
        "saver.freq_steps=${WARMUP_STEPS}"
        "recover.freq_steps=${WARMUP_STEPS}"
        "evaluator.freq_steps=${WARMUP_STEPS}"
      )
      PRUNE_CRITIC_DURING_TRAIN=0
    else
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
      fi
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
CONFIG_PATH="${REPO_ROOT}/examples/colbench/config_colbench_vapo.yaml"

MODEL_OVRS=()
if [[ "${COLBENCH_ACTOR_MODEL}" == "qwen3-8b" ]]; then
  MODEL_OVRS=(
    "actor.path=${COLBENCH_ACTOR_PATH}"
    "enable_offload=true"
    "critic.offload=true"
    "actor.mb_spec.max_tokens_per_mb=16384"
    "critic.mb_spec.max_tokens_per_mb=20480"
  )
  if [[ " ${PASSTHROUGH[*]} " != *"PYTORCH_CUDA_ALLOC_CONF"* ]]; then
    MODEL_OVRS+=("~actor.scheduling_spec.0.env_vars.PYTORCH_CUDA_ALLOC_CONF")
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
        print(f"[vapo-critic-pruner] Pruned intermediate critic checkpoint: {old_dir}", flush=True)
PY
}

CRITIC_PRUNER_PID=""
stop_pruner() {
  if [[ -n "${CRITIC_PRUNER_PID}" ]]; then
    local cpid="${CRITIC_PRUNER_PID}"
    CRITIC_PRUNER_PID=""
    kill "${cpid}" 2>/dev/null || true
    wait "${cpid}" 2>/dev/null || true
  fi
}
trap stop_pruner EXIT INT TERM

if [[ "${IS_WARMUP_STAGE}" -eq 0 && "${PRUNE_CRITIC_DURING_TRAIN}" -eq 1 ]]; then
  (
    while :; do
      sleep 45
      prune_old_critic_checkpoints_once "${RUN_ROOT}" "${CRITIC_IN_TRAIN_KEEP}" \
        || echo "[vapo-critic-pruner] prune_old_critic_checkpoints_once returned non-zero; continuing"
    done
  ) >>"${LOG_FILE}" 2>&1 &
  CRITIC_PRUNER_PID=$!
fi

printf '=== ColBench VAPO arm=%s preset=%s mode=%s reward=%s ===\n' "${ARM}" "${PRESET}" "${MODE}" "${REWARD_MODE}"
printf '    run_root : %s\n' "${RUN_ROOT}"
printf '    log_file : %s\n' "${LOG_FILE}"
printf '    gpus     : %s\n' "${CUDA_VISIBLE_DEVICES}"

set +e
"${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
STATUS="${PIPESTATUS[0]}"
set -e

stop_pruner

if [[ "${STATUS}" -eq 0 ]]; then
  if [[ "${IS_WARMUP_STAGE}" -eq 1 ]]; then
    # Verify Stage-A Critic checkpoint exists, then delete redundant frozen-Actor `default/` copy (~8 GiB).
    WARM_CRITIC_CKPT="$(resolve_latest_critic_ckpt "${RUN_ROOT}")"
    if [[ -z "${WARM_CRITIC_CKPT}" || ! -d "${WARM_CRITIC_CKPT}" ]]; then
      echo "ERROR: Stage-A VAPO warmup exited 0 but saved no Critic checkpoint under ${RUN_ROOT}/checkpoints" >&2
      exit 1
    fi
    while IFS= read -r -d '' ddir; do
      rm -rf -- "${ddir}"
      printf 'warmup %s: removed frozen-actor copy %s\n' "${ARM}" "${ddir}" | tee -a "${LOG_FILE}"
    done < <(find "${RUN_ROOT}/checkpoints" -mindepth 1 -type d -name default -print0 2>/dev/null)
  elif [[ "${PRUNE_CRITIC_DURING_TRAIN}" -eq 1 ]]; then
    prune_old_critic_checkpoints_once "${RUN_ROOT}" "${CRITIC_IN_TRAIN_KEEP}" >>"${LOG_FILE}" 2>&1 || true
  fi

  if [[ -d "${RUN_ROOT}/checkpoints" ]]; then
    freed=0
    while IFS= read -r -d '' rdir; do
      sz="$(du -sm "${rdir}" 2>/dev/null | cut -f1 || echo 0)"
      freed=$((freed + ${sz:-0}))
      rm -rf -- "${rdir}"
    done < <(find "${RUN_ROOT}/checkpoints" -mindepth 1 -type d -name recover_checkpoint -print0 2>/dev/null)
    printf 'arm %s: freed %d MiB of recover_checkpoint state after clean exit\n' "${ARM}" "${freed}" | tee -a "${LOG_FILE}"
  fi
fi

exit "${STATUS}"
