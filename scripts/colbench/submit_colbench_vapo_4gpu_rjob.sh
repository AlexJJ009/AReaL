#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standalone 4-GPU H200 RJob submitter for ColBench-Backend VAPO baselines (arXiv:2504.05118).
#
# Kept 100% separate from scripts/colbench/submit_colbench_4gpu_rjob.sh and
# scripts/train/submit_colbench_train.sh so VAPO never mixes with UA-PPO / PPO arms.
#
# End-to-end 4-GPU non-privileged pod pipeline per arm:
#   1. Stage A (Value-Pretraining, blind by default):
#        30 pure Critic-only steps (`num_critic_only_steps=30`) using a distinct
#        randomized task shuffle seed (`WARMUP_SEED=10042`) on the matching user setup:
#          - `3user_ensemble` -> 3 Seen Qwen users stratified (`warmup-vapo-3user-colbench-s30`)
#          - `1user_27b`      -> solo Qwen3.8-27B-FP8 on GPU 0 (`warmup-vapo-1user-27b-colbench-s30`)
#   2. Stage B (Main VAPO Actor+Critic RL):
#        160 full Actor+Critic steps (`MAIN_SEED=42`, `ckpt_every=20`, exact same 20,480-task
#        stream as PPO / UA-PPO) initialized from Stage A's Critic weights:
#          - `3user_ensemble` -> `colbench-vapo-3user-w30`
#          - `1user_27b`      -> `colbench-vapo-1user-27b-w30`
#   3. Stage-1 Post-Train Seen Eval + Prune (`best + latest` + Drive finalize):
#          - `3user_ensemble` -> Seen-3 macro `eval/reward_mean`
#          - `1user_27b`      -> Seen-1 `eval/qwen38-27b/pass_frac`
#   4. Stage-2 Post-Train Unseen Eval (3-User-GPU parallel):
#          - `3user_ensemble` -> `unseen4`
#          - `1user_27b`      -> `unseen7`
#
# Default mode runs `--dry-run`; pass `--submit` only after user approval.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../ailab/rjob_primitives.sh
source "${REPO_ROOT}/scripts/ailab/rjob_primitives.sh"

usage() {
  cat <<'EOF'
Usage:
  submit_colbench_vapo_4gpu_rjob.sh --arm <3user_ensemble|1user_27b> [options] [--dry-run|--submit]

Options:
  --arm <name>                  VAPO arm: 3user_ensemble (VAPO + Ensemble Users) or 1user_27b (VAPO + Single User)
  --actor-model <name>          Actor backbone: qwen3-4b (default) | qwen3-8b
  --critic-input <name>         blind (default), memory_scenario, scenario or memory
                                scenario reuses a Scenario warmup with optional --no-adv-center.
                                memory (three users) and single-user memory_scenario need --no-adv-center.
  --actor-gae-lambda 1.0        Three-user or single-27B fmt main-training ablation. Reuse a completed warmup.
  --actor-gae-alpha 1.5         Use SAO actor GAE with a completed blind three-user fmt warmup.
  --no-adv-center               Keep batch std. May pair with --actor-gae-lambda 1.0, --defer-memory or critic updates.
  --loss-agg <mode>             Stage-B loss aggregation: none (default) | batch_turn_sqrt | turn_sqrt | turn_mean | user_bal
  --turn-min-tokens <int>       Actor-turn token floor for turn-level loss agg [default: 64]
  --critic-updates-before-actor <K>  Run K full critic updates on the memory_scenario --no-adv-center main trial.
  --no-adv-norm                 Disable actor advantage normalization. Reuse the completed blind three-user fmt warmup.
  --warmup-critic-input <name>  Use scenario, memory_scenario or memory_scenario_shuffle with --no-adv-center.
                                memory_scenario_shuffle trains a separate 30-step shuffled MS critic.
                                Main memory_scenario inherits the Scenario snapshot. Main scenario loads weights only.
  --align-user-adv-mean         Align actor advantage means across users in the memory_scenario --no-adv-center main trial.
  --memory-init reset|pooled    Reuse the three-user memory_scenario critic with --no-adv-center. Reset or pool warmup memory.
  --defer-memory                With memory_scenario, warm up on Scenario only and start main training with empty memory.
  --warmup-steps <int>          Stage-A steps [default: 30]. Use 0 with memory_scenario and --no-adv-center for a cold start.
  --warmup-seed <int>           Stage-A randomized task shuffle seed [default: 10042] (must != --seed)
  --seed <int>                  Stage-B seed [default: 42]. Other seeds reuse a completed three-user warmup unless --defer-memory is set.
  --train-steps <int>           Stage-B full Actor+Critic update steps [default: 160]
  --train-epochs <int>          Stage-B epoch cap [default: 3]
  --checkpoint-every <int>      Checkpoint save interval [default: 20]
  --require-answer-format <0|1> Submission gate for training and evaluation [default: 1]
  --priority <int>              Volcano RJob priority [default: 3]
  --node-tag <tag>              Host tag (`auto`, `0111`, `1745`, or `node/gpu-lg-cmc-h-h200-...`) [default: auto]
  --job-name <name>             Optional explicit RJob name prefix
  --unseen-pool <pool>          Stage-2 unseen pool override (default: unseen4 for 3user, unseen7 for 1user)
  --post-unseen-eval <0|1>      Run Stage-2 unseen eval after Stage-1 prune [default: 1]
  --post-eval-archive-mode <m>  Post-eval GDrive archive mode (`move`|`copy_only`|`none`) [default: move]
  --dry-run                     Validate config + render RJob command without submitting (default)
  --submit                      Submit non-privileged 4-GPU RJob to cluster
EOF
}

DO_SUBMIT=0
TARGET_ARM=""
COLBENCH_ACTOR_MODEL="${COLBENCH_ACTOR_MODEL:-qwen3-4b}"
VAPO_CRITIC_INPUT="${VAPO_CRITIC_INPUT:-blind}"
LAMBDA_TAG=""
SAO_TAG=""
DEFER_TAG=""
NO_CENTER_TAG=""
NO_NORM_TAG=""
CRITIC_UPDATES=""
MEMORY_INIT=""
CROSS_WARMUP_INPUT=""
ALIGN_TAG=""
VAPO_LOSS_AGG="${VAPO_LOSS_AGG:-none}"
VAPO_TURN_MIN_TOKENS="${VAPO_TURN_MIN_TOKENS:-64}"
UNSEEN_POOL_OVERRIDE="${UNSEEN_POOL_OVERRIDE:-}"
VAPO_WARMUP_ARGS=()
VAPO_MAIN_ARGS=()
WARMUP_STEPS="${WARMUP_STEPS:-30}"
WARMUP_SEED="${WARMUP_SEED:-10042}"
MAIN_SEED="${MAIN_SEED:-42}"
TRAIN_STEPS="${TRAIN_STEPS:-160}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-3}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"
REQUIRE_ANSWER_FORMAT="${REQUIRE_ANSWER_FORMAT:-1}"
REWARD_MODE="${REWARD_MODE:-pass_frac}"
PRIORITY="${PRIORITY:-3}"
NODE_TAG="${NODE_TAG:-}"
JOB_NAME="${JOB_NAME:-}"
POST_TRAIN_EVAL_PRUNE="${POST_TRAIN_EVAL_PRUNE:-1}"
POST_TRAIN_UNSEEN_EVAL="${POST_TRAIN_UNSEEN_EVAL:-1}"
POST_EVAL_ARCHIVE_MODE="${POST_EVAL_ARCHIVE_MODE:-move}"
PER_GPU_EVAL_CONCURRENCY="${PER_GPU_EVAL_CONCURRENCY:-160}"
STAGE2_EVAL_CONCURRENCY="${STAGE2_EVAL_CONCURRENCY:-192}"
MIN_FREE_GIB="${MIN_FREE_GIB:-45}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --submit)
      DO_SUBMIT=1
      shift
      ;;
    --dry-run)
      DO_SUBMIT=0
      shift
      ;;
    --arm)
      TARGET_ARM="$2"
      shift 2
      ;;
    --actor-model)
      COLBENCH_ACTOR_MODEL="$2"
      shift 2
      ;;
    --critic-input)
      if [[ -z "${2:-}" ]]; then
        echo "ERROR: --critic-input requires blind, memory_scenario, scenario or memory" >&2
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
      VAPO_MAIN_ARGS=("$1" "$2")
      shift 2
      ;;
    --warmup-steps)
      WARMUP_STEPS="$2"
      shift 2
      ;;
    --warmup-seed)
      WARMUP_SEED="$2"
      shift 2
      ;;
    --seed)
      MAIN_SEED="$2"
      shift 2
      ;;
    --train-steps)
      TRAIN_STEPS="$2"
      shift 2
      ;;
    --train-epochs)
      TRAIN_EPOCHS="$2"
      shift 2
      ;;
    --checkpoint-every)
      CHECKPOINT_EVERY="$2"
      shift 2
      ;;
    --require-answer-format)
      REQUIRE_ANSWER_FORMAT="$2"
      shift 2
      ;;
    --priority)
      PRIORITY="$2"
      shift 2
      ;;
    --node-tag)
      NODE_TAG="$2"
      shift 2
      ;;
    --job-name)
      JOB_NAME="$2"
      shift 2
      ;;
    --unseen-pool)
      UNSEEN_POOL_OVERRIDE="$2"
      shift 2
      ;;
    --post-unseen-eval)
      POST_TRAIN_UNSEEN_EVAL="$2"
      shift 2
      ;;
    --post-eval-archive-mode)
      POST_EVAL_ARCHIVE_MODE="$2"
      shift 2
      ;;
    *)
      echo "ERROR: Unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${TARGET_ARM}" ]]; then
  echo "ERROR: --arm <3user_ensemble|1user_27b> is required." >&2
  usage >&2
  exit 2
fi
case "${POST_EVAL_ARCHIVE_MODE}" in
  move|copy_only|none) ;;
  *)
    echo "ERROR: --post-eval-archive-mode must be move|copy_only|none (got ${POST_EVAL_ARCHIVE_MODE})" >&2
    exit 2
    ;;
esac

case "${TARGET_ARM}" in
  3user_ensemble|3user-ensemble|vapo_3user|vapo-3user)
    CANON_ARM="3user_ensemble"
    USERS_MODE="3user"
    WARMUP_PRESET="warmup_3user"
    MAIN_PRESET="3user_ensemble"
    BEST_METRIC="eval/reward_mean"
    UNSEEN_POOL="unseen4"
    DEFAULT_JOB_BASE="lgx-colbench-vapo-3user-4gpu"
    ;;
  1user_27b|1user-27b|vapo_1user|vapo-1user|vapo_1user_27b)
    CANON_ARM="1user_27b"
    USERS_MODE="1user"
    WARMUP_PRESET="warmup_1user_27b"
    MAIN_PRESET="1user_27b"
    BEST_METRIC="eval/qwen38-27b/pass_frac"
    UNSEEN_POOL="unseen7"
    DEFAULT_JOB_BASE="lgx-colbench-vapo-1user-27b-4gpu"
    ;;
  *)
    echo "ERROR: Unsupported VAPO --arm '${TARGET_ARM}' (expected 3user_ensemble or 1user_27b)" >&2
    exit 2
    ;;
esac

if [[ -n "${UNSEEN_POOL_OVERRIDE}" ]]; then
  UNSEEN_POOL="${UNSEEN_POOL_OVERRIDE}"
fi

if ! [[ "${WARMUP_STEPS}" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "ERROR: --warmup-steps must be a nonnegative integer (got ${WARMUP_STEPS})" >&2
  exit 2
fi
if ! [[ "${TRAIN_STEPS}" =~ ^[1-9][0-9]*$ ]] || ! [[ "${TRAIN_EPOCHS}" =~ ^[1-9][0-9]*$ ]] || ! [[ "${CHECKPOINT_EVERY}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --train-steps, --train-epochs, and --checkpoint-every must be positive integers" >&2
  exit 2
fi
if (( TRAIN_STEPS > TRAIN_EPOCHS * 78 )); then
  echo "ERROR: --train-steps (${TRAIN_STEPS}) exceeds --train-epochs (${TRAIN_EPOCHS}) * 78 = $(( TRAIN_EPOCHS * 78 ))" >&2
  exit 2
fi
if [[ "${WARMUP_STEPS}" != 0 && "${WARMUP_SEED}" == "${MAIN_SEED}" ]]; then
  echo "ERROR: --warmup-seed (${WARMUP_SEED}) must differ from --seed (${MAIN_SEED})" >&2
  exit 2
fi

case "${REQUIRE_ANSWER_FORMAT}" in
  1|true|True) REQUIRE_ANSWER_FORMAT=1; FMT_TAG="-fmt" ;;
  0|false|False) REQUIRE_ANSWER_FORMAT=0; FMT_TAG="" ;;
  *) echo "ERROR: --require-answer-format must be 0|1 (got ${REQUIRE_ANSWER_FORMAT})" >&2; exit 2 ;;
esac
if [[ -n "${LAMBDA_TAG}" && "${REQUIRE_ANSWER_FORMAT}" != 1 ]]; then
  echo "ERROR: --actor-gae-lambda 1.0 requires --require-answer-format 1" >&2
  exit 2
fi
if [[ ( -n "${NO_NORM_TAG}" && -n "${NO_CENTER_TAG}${LAMBDA_TAG}${SAO_TAG}${DEFER_TAG}" ) ||
      ( -n "${NO_CENTER_TAG}" && -n "${SAO_TAG}" ) ||
      ( -n "${SAO_TAG}" && -n "${LAMBDA_TAG}${DEFER_TAG}" ) ||
      ( -n "${DEFER_TAG}" && -n "${LAMBDA_TAG}" ) ]]; then
  echo "ERROR: --no-adv-norm, --no-adv-center, --actor-gae-lambda, --actor-gae-alpha and --defer-memory only allow --no-adv-center paired with either --actor-gae-lambda or --defer-memory" >&2
  exit 2
fi
if [[ -n "${NO_NORM_TAG}" && ( "${CANON_ARM}" != 3user_ensemble ||
      "${REQUIRE_ANSWER_FORMAT}" != 1 || "${VAPO_CRITIC_INPUT}" != blind ) ]]; then
  echo "ERROR: --no-adv-norm requires formal blind 3user_ensemble with format gate" >&2
  exit 2
fi
# These memory controls own their Stage A instead of borrowing Blind weights.
TRAIN_MEMORY_WARMUP=""
if [[ "${VAPO_CRITIC_INPUT}" == memory || ( ( "${CANON_ARM}" == 1user_27b || "${COLBENCH_ACTOR_MODEL}" == qwen3-8b || "${COLBENCH_ACTOR_MODEL}" == 8b ) && "${VAPO_CRITIC_INPUT}" == memory_scenario ) ]]; then
  if [[ ( "${VAPO_CRITIC_INPUT}" == memory && "${CANON_ARM}" != 3user_ensemble ) ||
        -z "${NO_CENTER_TAG}" || -n "${LAMBDA_TAG}${DEFER_TAG}${CRITIC_UPDATES}" ||
        "${WARMUP_STEPS}" != 30 || "${WARMUP_SEED}" != 10042 || "${TRAIN_STEPS}" != 160 ||
        "${MAIN_SEED}" != 42 || "${REWARD_MODE}" != pass_frac || "${REQUIRE_ANSWER_FORMAT}" != 1 ]]; then
    echo "ERROR: three-user memory, 8B memory_scenario and single-user memory_scenario need --no-adv-center alone, format-gated pass_frac, 30 warmup steps (seed 10042) and 160 main steps (seed 42)" >&2
    exit 2
  fi
  TRAIN_MEMORY_WARMUP=1
fi
SINGLE_FROM_MS=""
if [[ "${CANON_ARM}" == 1user_27b && "${VAPO_CRITIC_INPUT}:${CROSS_WARMUP_INPUT}" == scenario:memory_scenario ]]; then
  SINGLE_FROM_MS=1
fi
if [[ -n "${NO_CENTER_TAG}" && ( ( "${CANON_ARM}" != 3user_ensemble && -z "${TRAIN_MEMORY_WARMUP}${SINGLE_FROM_MS}" ) || "${REQUIRE_ANSWER_FORMAT}" != 1 ) ]]; then
  echo "ERROR: --no-adv-center requires a format-gated three-user arm or single-user MS warmup" >&2
  exit 2
fi
if [[ -n "${SAO_TAG}" && ( "${CANON_ARM}" != 3user_ensemble ||
      "${REQUIRE_ANSWER_FORMAT}" != 1 || "${VAPO_CRITIC_INPUT}" != blind ) ]]; then
  echo "ERROR: --actor-gae-alpha 1.5 requires formal blind 3user_ensemble with format gate" >&2
  exit 2
fi
if [[ -n "${DEFER_TAG}" && ( "${CANON_ARM}" != 3user_ensemble ||
      "${REQUIRE_ANSWER_FORMAT}" != 1 || "${VAPO_CRITIC_INPUT}" != memory_scenario ) ]]; then
  echo "ERROR: --defer-memory requires formal three-user memory_scenario with format gate" >&2
  exit 2
fi
if [[ -n "${DEFER_TAG}" ]]; then
  VAPO_WARMUP_ARGS=(--defer-memory)
  VAPO_MAIN_ARGS=(--defer-memory)
elif [[ -n "${SAO_TAG}" ]]; then
  VAPO_MAIN_ARGS=(--actor-gae-alpha 1.5)
elif [[ -n "${NO_NORM_TAG}" ]]; then
  VAPO_MAIN_ARGS=(--no-adv-norm)
fi
if [[ -n "${NO_CENTER_TAG}" ]]; then
  VAPO_MAIN_ARGS+=(--no-adv-center)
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
  if [[ ( "${CANON_ARM}" != 3user_ensemble && -z "${SINGLE_FROM_MS}" ) ||
        -z "${NO_CENTER_TAG}" ||
        -n "${LAMBDA_TAG}${SAO_TAG}${NO_NORM_TAG}${DEFER_TAG}${CRITIC_UPDATES}" ||
        "${REQUIRE_ANSWER_FORMAT}" != 1 || "${REWARD_MODE}" != pass_frac ||
        "${WARMUP_STEPS}" != 30 || "${WARMUP_SEED}" != 10042 || "${TRAIN_STEPS}" != 160 ||
        ( "${MAIN_SEED}" != 42 && ! ( "${MAIN_SEED}" == 43 && -z "${SINGLE_FROM_MS}" &&
          ( "${CROSS_TAG}" == -from-ms || -n "${ALIGN_TAG}" ) ) ) ]]; then
    echo "ERROR: --memory-init, --warmup-critic-input and --align-user-adv-mean require an approved formal arm with --no-adv-center alone, format-gated pass_frac, 30 warmup steps (seed 10042) and 160 main steps (seed 42, or 43 for three-user Scenario from MS or user alignment)" >&2
    exit 2
  fi
  if [[ -n "${CROSS_WARMUP_INPUT}" ]]; then
    VAPO_MAIN_ARGS+=(--warmup-critic-input "${CROSS_WARMUP_INPUT}")
  elif [[ -n "${ALIGN_TAG}" ]]; then
    VAPO_MAIN_ARGS+=(--align-user-adv-mean)
  else
    VAPO_MAIN_ARGS+=(--memory-init "${MEMORY_INIT}")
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
  VAPO_MAIN_ARGS+=(--critic-updates-before-actor "${CRITIC_UPDATES}")
fi
if [[ "${VAPO_CRITIC_INPUT}" == scenario ]]; then
  if [[ ( "${CANON_ARM}" != 3user_ensemble && -z "${SINGLE_FROM_MS}" ) || "${REQUIRE_ANSWER_FORMAT}" != 1 ||
        "${WARMUP_STEPS}" != 30 || "${TRAIN_STEPS}" != 160 || -n "${LAMBDA_TAG}${DEFER_TAG}" ||
        ( -z "${NO_CENTER_TAG}" && ( "${MAIN_SEED}" != 42 || "${WARMUP_SEED}" != 10042 || "${REWARD_MODE}" != pass_frac ) ) ]]; then
    echo "ERROR: Scenario-only requires three users or single-27B from MS, format gate, 30 warmup steps and 160 main steps with optional --no-adv-center" >&2
    exit 2
  fi
elif [[ "${WARMUP_STEPS}" == 0 && ( "${VAPO_CRITIC_INPUT}" != memory_scenario ||
        -z "${NO_CENTER_TAG}" || -n "${LAMBDA_TAG}${DEFER_TAG}" || "${TRAIN_STEPS}" != 160 ) ]]; then
  echo "ERROR: zero warmup needs memory_scenario with 160 steps and --no-adv-center alone" >&2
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
if [[ -n "${LOSS_AGG_TAG}" ]]; then
  if [[ "${CANON_ARM}" != 3user_ensemble || ( "${VAPO_CRITIC_INPUT}" != memory && "${VAPO_CRITIC_INPUT}" != memory_scenario ) || -z "${NO_CENTER_TAG}" ]]; then
    echo "ERROR: --loss-agg ${VAPO_LOSS_AGG} requires 3user_ensemble with --critic-input memory|memory_scenario --no-adv-center" >&2
    exit 2
  fi
  VAPO_MAIN_ARGS+=(--loss-agg "${VAPO_LOSS_AGG}" --turn-min-tokens "${VAPO_TURN_MIN_TOKENS}")
fi

SEED_TAG=""
if [[ "${MAIN_SEED}" != 42 ]]; then
  SEED_TAG="-seed${MAIN_SEED}"
fi
JOB_SUFFIX="${NO_CENTER_TAG}${NO_NORM_TAG}${SAO_TAG}${DEFER_TAG}${CRITIC_UPDATES:+-k${CRITIC_UPDATES}}${MEMORY_INIT:+-${MEMORY_INIT}}${CROSS_TAG}${ALIGN_TAG}${LOSS_AGG_TAG}"
MAIN_TAG="${SEED_TAG}${LAMBDA_TAG}${JOB_SUFFIX}"
# Deferred memory has its own Scenario warmup, which can be created in this job.
REUSE_ONLY=""
if [[ -z "${TRAIN_MEMORY_WARMUP}" && ( "${VAPO_CRITIC_INPUT}" == scenario || -n "${LAMBDA_TAG}${NO_CENTER_TAG}" ||
      ( "${CANON_ARM}" == 3user_ensemble && -n "${MAIN_TAG}" && -z "${DEFER_TAG}" ) ) ]]; then
  REUSE_ONLY=1
fi
CRITIC_TAG=""
case "${VAPO_CRITIC_INPUT}" in
  blind) ;;
  scenario)
    CRITIC_TAG="-scenario"
    DEFAULT_JOB_BASE="${DEFAULT_JOB_BASE%-4gpu}-scenario-4gpu"
    ;;
  memory)
    CRITIC_TAG="-memory"
    DEFAULT_JOB_BASE="lgx-colbench-vapo-3user-memory-4gpu"
    ;;
  memory_scenario)
    if [[ "${REQUIRE_ANSWER_FORMAT}" != 1 ]]; then
      echo "ERROR: memory_scenario requires --require-answer-format 1" >&2
      exit 2
    fi
    CRITIC_TAG="-ms"
    DEFAULT_JOB_BASE="${DEFAULT_JOB_BASE%-4gpu}-ms-4gpu"
    ;;
  *) echo "ERROR: unknown --critic-input: ${VAPO_CRITIC_INPUT}" >&2; exit 2 ;;
esac
export VAPO_CRITIC_INPUT

MODEL_TAG=""
CKPT_GIB_EST=8
DEFAULT_EVAL_BASE_MODEL="/root/phai-data/lgx/models/Qwen3-4B-Instruct-2507"
case "${COLBENCH_ACTOR_MODEL}" in
  qwen3-4b|4b)
    COLBENCH_ACTOR_MODEL="qwen3-4b"
    ;;
  qwen3-8b|8b)
    COLBENCH_ACTOR_MODEL="qwen3-8b"
    MODEL_TAG="-qwen3-8b"
    CKPT_GIB_EST=16
    DEFAULT_EVAL_BASE_MODEL="/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
    ;;
  *)
    echo "ERROR: --actor-model must be qwen3-4b|qwen3-8b (got ${COLBENCH_ACTOR_MODEL})" >&2
    exit 2
    ;;
esac

STEP_TAG=""
if [[ "${TRAIN_STEPS}" -ne 160 ]]; then
  STEP_TAG="-s${TRAIN_STEPS}"
fi
SUFFIX_TAG="${FMT_TAG}${STEP_TAG}${MODEL_TAG}"

case "${NODE_TAG}" in
  auto) NODE_TAG="" ;;
  0111) NODE_TAG="node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn" ;;
  1745) NODE_TAG="node/gpu-lg-cmc-h-h200-1745.host.h.pjlab.org.cn" ;;
esac

NUM_GPUS=4
NUM_CPUS="${NUM_CPUS:-32}"
if [[ "${COLBENCH_ACTOR_MODEL}" == "qwen3-8b" ]]; then
  MEM_MIB="${MEM_MIB:-860160}"
else
  MEM_MIB="${MEM_MIB:-393216}"
fi
PRIVILEGED=0

WARMUP_CRITIC_TAG="${CRITIC_TAG}"
WARMUP_CRITIC_INPUT="${VAPO_CRITIC_INPUT}"
if [[ "${CROSS_WARMUP_INPUT}" == memory_scenario_shuffle ]]; then
  WARMUP_CRITIC_TAG="-ms-shuffle"
  WARMUP_CRITIC_INPUT="memory_scenario"
  VAPO_WARMUP_ARGS=(--critic-input memory_scenario --shuffle-warmup-memory)
  REUSE_ONLY=""
elif [[ "${CROSS_WARMUP_INPUT}" == memory_scenario ]]; then
  WARMUP_CRITIC_TAG="-ms"
  WARMUP_CRITIC_INPUT="memory_scenario"
elif [[ -n "${DEFER_TAG}" || "${CROSS_WARMUP_INPUT}" == scenario ]]; then
  WARMUP_CRITIC_TAG="-scenario"
  WARMUP_CRITIC_INPUT="scenario"
fi
WARMUP_3USER_ARM="warmup-vapo-3user${WARMUP_CRITIC_TAG}-colbench-s${WARMUP_STEPS}${FMT_TAG}${MODEL_TAG}"
WARMUP_1USER_ARM="warmup-vapo-1user-27b${WARMUP_CRITIC_TAG}-colbench-s${WARMUP_STEPS}${FMT_TAG}${MODEL_TAG}"
ARM_VAPO_3USER="colbench-vapo-3user${CRITIC_TAG}-w${WARMUP_STEPS}${SUFFIX_TAG}"
ARM_VAPO_1USER="colbench-vapo-1user-27b${CRITIC_TAG}-w${WARMUP_STEPS}${SUFFIX_TAG}"

if [[ "${CANON_ARM}" == "3user_ensemble" ]]; then
  WARMUP_DIR="${WARMUP_3USER_ARM}"
  TARGET_DIR="${ARM_VAPO_3USER}${MAIN_TAG}"
else
  WARMUP_DIR="${WARMUP_1USER_ARM}"
  TARGET_DIR="${ARM_VAPO_1USER}${MAIN_TAG}"
fi

if [[ "${WARMUP_STEPS}" == 0 ]]; then
  WARMUP_3USER_ARM=""
  WARMUP_DIR=""
  WARMUP_FINAL_GLOBALSTEP=""
else
  WARMUP_FINAL_GLOBALSTEP="$(( WARMUP_STEPS - 1 ))"
fi
FINAL_GLOBALSTEP="$(( TRAIN_STEPS - 1 ))"
EXPECTED_CKPTS=$(( (TRAIN_STEPS + CHECKPOINT_EVERY - 1) / CHECKPOINT_EVERY ))
AUTO_BETWEEN_GIB=$(( EXPECTED_CKPTS * CKPT_GIB_EST + 30 ))
if [[ "${COLBENCH_ACTOR_MODEL}" != "qwen3-8b" ]] && (( AUTO_BETWEEN_GIB < 140 )); then
  AUTO_BETWEEN_GIB=140
elif (( AUTO_BETWEEN_GIB < 90 )); then
  AUTO_BETWEEN_GIB=90
fi
BETWEEN_ARM_MIN_FREE_GIB="${BETWEEN_ARM_MIN_FREE_GIB:-${AUTO_BETWEEN_GIB}}"
GPFS_WAIT_MAX_SEC="${GPFS_WAIT_MAX_SEC:-14400}"

if [[ -n "${REUSE_ONLY}${DEFER_TAG}" ]]; then
  DEFAULT_JOB_BASE="${DEFAULT_JOB_BASE/-3user-/-3u-}"
fi
DEFAULT_JOB_NAME="${DEFAULT_JOB_BASE%-4gpu}${SEED_TAG}${LAMBDA_TAG}-w${WARMUP_STEPS}${SUFFIX_TAG}-4gpu"
# Keep the entire control suffix within the 46-character job name limit.
if [[ -n "${CRITIC_UPDATES}${ALIGN_TAG}" ]]; then
  DEFAULT_JOB_NAME="${DEFAULT_JOB_NAME%-4gpu}"
elif [[ -n "${CROSS_WARMUP_INPUT}" ]]; then
  DEFAULT_JOB_NAME="${DEFAULT_JOB_BASE%-4gpu}"
elif [[ -n "${MEMORY_INIT}" ]]; then
  DEFAULT_JOB_NAME="${DEFAULT_JOB_NAME%-fmt-4gpu}"
fi
DEFAULT_JOB_NAME="${DEFAULT_JOB_NAME:0:46}"
DEFAULT_JOB_NAME="${DEFAULT_JOB_NAME%-}"
JOB_NAME="${JOB_NAME:-${DEFAULT_JOB_NAME}}"
if [[ -n "${JOB_SUFFIX}" ]]; then
  JOB_NAME="${JOB_NAME%"${JOB_SUFFIX}"}"
  JOB_NAME="${JOB_NAME:0:46-${#JOB_SUFFIX}}"
  JOB_NAME="${JOB_NAME%-}${JOB_SUFFIX}"
fi

# Optional host-side Python `--check-config` (OFF by default so RJob submission on the
# 3-core/6GiB shared AiLab dev host stays pure-Bash <0.1s without importing PyTorch/Arrow
# over GPFS; `POD_CMD` always runs `--check-config` on the 32-core GPU worker at pod start).
if [[ "${CHECK_CONFIG_ON_SUBMIT:-0}" == "1" ]]; then
  if [[ -z "${REUSE_ONLY}" ]]; then
  COLBENCH_ACTOR_MODEL="${COLBENCH_ACTOR_MODEL}" WARMUP_STEPS="${WARMUP_STEPS}" WARMUP_SEED="${WARMUP_SEED}" MAIN_SEED="${MAIN_SEED}" \
    TRAIN_STEPS="${TRAIN_STEPS}" TRAIN_EPOCHS="${TRAIN_EPOCHS}" CHECKPOINT_EVERY="${CHECKPOINT_EVERY}" \
    REQUIRE_ANSWER_FORMAT="${REQUIRE_ANSWER_FORMAT}" REWARD_MODE="${REWARD_MODE}" ONLINE_EVAL_ENABLED=0 \
      bash "${REPO_ROOT}/scripts/colbench/run_colbench_vapo.sh" "${WARMUP_PRESET}" formal --check-config "${VAPO_WARMUP_ARGS[@]}" >/dev/null
  fi

  COLBENCH_ACTOR_MODEL="${COLBENCH_ACTOR_MODEL}" WARMUP_STEPS="${WARMUP_STEPS}" WARMUP_SEED="${WARMUP_SEED}" MAIN_SEED="${MAIN_SEED}" \
  TRAIN_STEPS="${TRAIN_STEPS}" TRAIN_EPOCHS="${TRAIN_EPOCHS}" CHECKPOINT_EVERY="${CHECKPOINT_EVERY}" \
  REQUIRE_ANSWER_FORMAT="${REQUIRE_ANSWER_FORMAT}" REWARD_MODE="${REWARD_MODE}" ONLINE_EVAL_ENABLED=0 \
    bash "${REPO_ROOT}/scripts/colbench/run_colbench_vapo.sh" "${MAIN_PRESET}" formal --check-config "${VAPO_MAIN_ARGS[@]}" >/dev/null
fi

echo "=== [ColBench VAPO 4-GPU Plan] ==="
echo "  arm             : ${CANON_ARM} (users=${USERS_MODE})"
if [[ "${WARMUP_STEPS}" == 0 ]]; then
  echo "  stage_a_warmup  : skipped (base model critic, empty memory)"
else
  echo "  stage_a_warmup  : ${WARMUP_DIR} (steps=${WARMUP_STEPS}, warmup_seed=${WARMUP_SEED}, ${WARMUP_CRITIC_INPUT} critic${REUSE_ONLY:+, reuse-only})"
fi
echo "  stage_b_vapo    : ${TARGET_DIR} (epochs=${TRAIN_EPOCHS}, steps=${TRAIN_STEPS}, main_seed=${MAIN_SEED}, ckpt_every=${CHECKPOINT_EVERY}, fmt_gate=${REQUIRE_ANSWER_FORMAT})"
echo "  stage_1_seen    : best_metric=${BEST_METRIC} -> prune to best+latest"
echo "  stage_2_unseen  : pool=${UNSEEN_POOL} (enabled=${POST_TRAIN_UNSEEN_EVAL}, archive_mode=${POST_EVAL_ARCHIVE_MODE})"
echo "  rjob_spec       : job=${JOB_NAME} gpu=${NUM_GPUS} priority=${PRIORITY} privileged=${PRIVILEGED} node_tag=${NODE_TAG:-<any>}"

POD_CMD=$(cat <<EOF
set -euo pipefail
$(rjob_emit_pod_prologue --local-user-key)

STACK="/root/phai-data/zjy/sglang-qwen38"
EVAL_STATE_DIR="\$D/sglang-local-users/run/\$(hostname -s)/post-train-eval-\$\$"
$(rjob_emit_claim_file colbench)
stop_post_eval_servers() {
  local _pids=()
  for port in 30091 30092 30093; do
    pf="\$EVAL_STATE_DIR/policy-\${port}.pid"
    if [[ -f "\$pf" ]]; then
      pid="\$(cat "\$pf" 2>/dev/null || true)"
      if [[ -n "\$pid" ]]; then
        kill -TERM -- "-\${pid}" 2>/dev/null || kill -TERM "\$pid" 2>/dev/null || true
        _pids+=("\$pid")
      fi
      rm -f "\$pf"
    fi
  done
  if (( \${#_pids[@]} > 0 )); then
    sleep 5
    for pid in "\${_pids[@]}"; do
      kill -KILL -- "-\${pid}" 2>/dev/null || kill -KILL "\$pid" 2>/dev/null || true
    done
  fi
}
cleanup_users() {
  rm -f "\$CLAIM_FILE" || true
  stop_post_eval_servers
  COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" stop all || true
}
trap cleanup_users EXIT INT TERM

$(rjob_emit_gpu_select "${NUM_GPUS}" colbench "${PRIVILEGED}")
export COLBENCH_USER_GPU="\${FREE_ARR[0]}"
TRAIN_3_GPUS="\${FREE_ARR[1]},\${FREE_ARR[2]},\${FREE_ARR[3]}"
echo "=== Selected 4 GPUs for VAPO: gpu0_users=\$COLBENCH_USER_GPU areal_3gpus=\$TRAIN_3_GPUS ==="

echo "=== [Precheck] GPFS disk space (>= ${MIN_FREE_GIB} GiB required) ==="
df -h /root/phai-data
$(rjob_emit_gpfs_headroom_fn "$GPFS_WAIT_MAX_SEC" "GDrive offload")
wait_for_gpfs_headroom "$MIN_FREE_GIB"

SEEN_USERS_RUNNING=0
SEEN_USERS_MODE=""
ensure_seen_users_running() {
  local req_mode="\${1:-3user}"
  if [[ "\$SEEN_USERS_RUNNING" -eq 1 && "\$SEEN_USERS_MODE" == "\$req_mode" ]]; then
    return 0
  fi
  if [[ "\$SEEN_USERS_RUNNING" -eq 1 ]]; then
    stop_seen_users
  fi
  if [[ "\$req_mode" == "1user" ]]; then
    echo "=== [VAPO Seen-1 User] Booting dedicated Qwen3.8-27B SOLO (mem=0.85, max_running=192) on GPU \$COLBENCH_USER_GPU ==="
    COLBENCH_WITH_ASYNC_EVAL=0 \
    QWEN38_27B_GPU="\$COLBENCH_USER_GPU" \
    QWEN38_27B_MEM_FRACTION=0.85 \
    QWEN38_27B_MAX_RUNNING=192 \
      bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start qwen38-27b
    COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" smoke qwen38-27b
  else
    echo "=== [VAPO Seen-3 Users] Booting 3 Qwen users ONLY (0.48/0.26/0.14) on GPU \$COLBENCH_USER_GPU ==="
    COLBENCH_WITH_ASYNC_EVAL=0 \
    COLBENCH_USER_MAX_RUNNING=128 \
    QWEN38_27B_MEM_FRACTION=0.48 \
    QWEN35_4B_MEM_FRACTION=0.26 \
    QWEN3_4B_MEM_FRACTION=0.14 \
      bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start all
    COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" smoke all
  fi
  SEEN_USERS_RUNNING=1
  SEEN_USERS_MODE="\$req_mode"
}
stop_seen_users() {
  COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" stop all || true
  SEEN_USERS_RUNNING=0
  SEEN_USERS_MODE=""
  sleep 5
}

STUDY_ROOT="\$D/ppo-runs/colbench-user-aware-ppo"
mkdir -p "\$STUDY_ROOT"

eval_and_prune_vapo_arm() {
  local arm_root="\$1"
  local arm_users_mode="$USERS_MODE"
  local arm_best_metric="$BEST_METRIC"
  local arm_unseen_pool="$UNSEEN_POOL"
  local -a arm_seen_args=()
  if [[ "\$arm_users_mode" == "1user" ]]; then
    arm_seen_args=(--seen-users qwen38-27b)
  fi
  if [[ "$POST_TRAIN_EVAL_PRUNE" -ne 1 ]]; then
    return 0
  fi
  if [[ -f "\${arm_root}/eval_curve_summary.json" ]] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('require_answer_format', False) is bool($REQUIRE_ANSWER_FORMAT) and (d.get('latest_checkpoint') or {}).get('global_step', -1) >= int(sys.argv[2]) else 1)" "\${arm_root}/eval_curve_summary.json" "$FINAL_GLOBALSTEP" 2>/dev/null; then
    if [[ "$POST_TRAIN_UNSEEN_EVAL" -eq 0 ]]; then
      echo "=== [VAPO Post-Train Eval] SKIP \${arm_root} (Stage-1 Seen summary already complete) ==="
      return 0
    fi
    if [[ -f "\${arm_root}/unseen_eval_summary.json" ]] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('require_answer_format', False) is bool($REQUIRE_ANSWER_FORMAT) and d.get('complete') else 1)" "\${arm_root}/unseen_eval_summary.json" 2>/dev/null; then
      echo "=== [VAPO Post-Train Eval] SKIP \${arm_root} (Stage-1 Seen + Stage-2 Unseen already complete) ==="
      return 0
    fi
  fi
  echo "=== [VAPO Post-Train Fast Eval (mode=\${arm_users_mode}, best_metric=\${arm_best_metric}, unseen_pool=\${arm_unseen_pool})] \${arm_root} ==="
  stop_seen_users
  mkdir -p "\$EVAL_STATE_DIR/cuda-lib" "\$D/sglang-qwen38-serve/workspace" "\${arm_root}/launch"
  ln -sfn "\$STACK/venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13" "\$EVAL_STATE_DIR/cuda-lib/libcudart.so"
  local base_model
  base_model="\$(find "\${arm_root}/checkpoints" -type d -path '*/default/epoch*globalstep*' 2>/dev/null | sort | tail -n 1 || true)"
  if [[ -z "\$base_model" || ! -f "\$base_model/config.json" ]]; then
    base_model="${DEFAULT_EVAL_BASE_MODEL}"
  fi
  local cu13_inc="\$STACK/venv/lib/python3.12/site-packages/nvidia/cu13/include"
  local _port=30091

  (
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
    export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
    export LIBRARY_PATH="\$EVAL_STATE_DIR/cuda-lib:/usr/lib/x86_64-linux-gnu:\$STACK/venv/lib/python3.12/site-packages/nvidia/cu13/lib\${LIBRARY_PATH:+:\$LIBRARY_PATH}"
    export CUDA_HOME="\$STACK/toolchain-nvcc130/nvidia/cu13"
    export PATH="\$STACK/venv/bin:\$CUDA_HOME/bin:\$PATH"
    export NVCC_PREPEND_FLAGS="-Xcompiler -idirafter,\$cu13_inc/cccl -Xcompiler -idirafter,\$cu13_inc"
    export FLASHINFER_CUBIN_DIR="\$STACK/flashinfer-cubins"
    export FLASHINFER_WORKSPACE_BASE="\$D/sglang-qwen38-serve/workspace"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES="\${FREE_ARR[3]}"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
    exec setsid nohup bash -c 'echo \$\$ > "\$1"; shift; exec "\$@"' _ "\$EVAL_STATE_DIR/policy-\${_port}.pid" \
      "\$STACK/venv/bin/python" -m sglang.launch_server \
      --model-path "\$base_model" \
      --served-model-name colbench-eval-policy \
      --host 127.0.0.1 \
      --port "\$_port" \
      --tp-size 1 \
      --context-length 16384 \
      --dtype bfloat16 \
      --kv-cache-dtype auto \
      --mem-fraction-static 0.82 \
      --max-running-requests 192 \
      --cuda-graph-max-bs-decode 192 \
      > "\$EVAL_STATE_DIR/policy-\${_port}.log" 2>&1 < /dev/null
  ) &
  local boot_ok=1
  if [[ "\$arm_users_mode" == "1user" ]]; then
    COLBENCH_WITH_ASYNC_EVAL=0 QWEN38_27B_GPU="\${FREE_ARR[0]}" QWEN38_27B_MEM_FRACTION=0.85 QWEN38_27B_MAX_RUNNING=192 \
      bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start qwen38-27b &
    local pid_u0=\$!
    wait "\$pid_u0" || boot_ok=0
    if (( boot_ok == 0 )); then
      echo "ERROR: Dedicated Seen-1 Qwen3.8-27B user server failed to boot on FREE_ARR[0]" >&2
      stop_seen_users
      stop_post_eval_servers
      return 1
    fi
    SEEN_USERS_RUNNING=1
    SEEN_USERS_MODE="1user"
    COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" smoke qwen38-27b
  else
    COLBENCH_WITH_ASYNC_EVAL=0 QWEN38_27B_GPU="\${FREE_ARR[0]}" QWEN38_27B_MEM_FRACTION=0.82 QWEN38_27B_MAX_RUNNING=128 \
      bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start qwen38-27b &
    local pid_u0=\$!
    COLBENCH_WITH_ASYNC_EVAL=0 QWEN35_4B_GPU="\${FREE_ARR[1]}" QWEN35_4B_MEM_FRACTION=0.82 QWEN35_4B_MAX_RUNNING=128 \
      bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start qwen35-4b &
    local pid_u1=\$!
    COLBENCH_WITH_ASYNC_EVAL=0 QWEN3_4B_GPU="\${FREE_ARR[2]}" QWEN3_4B_MEM_FRACTION=0.82 QWEN3_4B_MAX_RUNNING=128 \
      bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start qwen3-4b &
    local pid_u2=\$!
    wait "\$pid_u0" || boot_ok=0
    wait "\$pid_u1" || boot_ok=0
    wait "\$pid_u2" || boot_ok=0
    if (( boot_ok == 0 )); then
      echo "ERROR: One or more dedicated Seen user servers failed to boot on FREE_ARR[0..2]" >&2
      stop_seen_users
      stop_post_eval_servers
      return 1
    fi
    SEEN_USERS_RUNNING=1
    SEEN_USERS_MODE="3user"
    COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" smoke all
  fi

  local deadline=\$(( SECONDS + 360 ))
  local ready=0
  while (( SECONDS < deadline )); do
    if python3 -I -c "import sys,urllib.request; r=urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:\${_port}/health',timeout=5); sys.exit(0 if r.status==200 else 1)" 2>/dev/null; then
      echo "[vapo post-eval policy-:\${_port} on GPU \${FREE_ARR[3]}] healthy"
      ready=1
      break
    fi
    sleep 3
  done
  if (( ready == 0 )); then
    echo "ERROR: post-eval policy server :\${_port} failed to become healthy within 360s" >&2
    tail -n 40 "\$EVAL_STATE_DIR/policy-\${_port}.log" >&2 || true
    stop_seen_users
    stop_post_eval_servers
    return 1
  fi

  local -a eval_fmt_args=(--no-require-answer-format)
  if [[ "$REQUIRE_ANSWER_FORMAT" -eq 1 ]]; then
    eval_fmt_args=(--require-answer-format)
  fi
  local -a stage1_finalize_args=()
  if [[ "$POST_EVAL_ARCHIVE_MODE" != "none" ]]; then
    stage1_finalize_args=(--finalize-staging)
  fi
  local eval_rc=0
  \$REPO/.venv/bin/python -u \$REPO/scripts/colbench/eval_colbench_arm_ckpts_4gpu.py \
    --run-root "\${arm_root}" \
    --policy-urls "http://127.0.0.1:30091" \
    --per-gpu-concurrency "$PER_GPU_EVAL_CONCURRENCY" \
    --wait-final-globalstep "$FINAL_GLOBALSTEP" \
    --best-metric "\${arm_best_metric}" \
    \${arm_seen_args[@]+"\${arm_seen_args[@]}"} \
    \${eval_fmt_args[@]+"\${eval_fmt_args[@]}"} \
    --prune-non-best-latest \
    \${stage1_finalize_args[@]+"\${stage1_finalize_args[@]}"} \
    --prune-recover \
    2>&1 | tee -a "\${arm_root}/launch/post_train_eval_3gpu.log" || eval_rc=\$?
  stop_seen_users
  if [[ "\$eval_rc" -eq 0 && "$POST_TRAIN_UNSEEN_EVAL" -eq 1 ]]; then
    echo "=== [VAPO Post-Train Stage-2 Unseen Eval (3-User-GPU Parallel, \${arm_unseen_pool}) on best+latest] \${arm_root} ==="
    \$REPO/.venv/bin/python -u \$REPO/scripts/colbench/eval_colbench_arm_unseen.py \
      --run-root "\${arm_root}" \
      --user-gpus "\${FREE_ARR[0]},\${FREE_ARR[1]},\${FREE_ARR[2]}" \
      --policy-urls "http://127.0.0.1:30091" \
      --user-pool "\${arm_unseen_pool}" \
      --per-gpu-concurrency "$STAGE2_EVAL_CONCURRENCY" \
      --archive-mode "$POST_EVAL_ARCHIVE_MODE" \
      \${eval_fmt_args[@]+"\${eval_fmt_args[@]}"} \
      2>&1 | tee -a "\${arm_root}/launch/post_train_unseen_eval.log" || eval_rc=\$?
  fi
  stop_post_eval_servers
  sleep 5
  return "\$eval_rc"
}

VAPO_ENV=(
  CUDA_DEVICE_ORDER=PCI_BUS_ID
  COLBENCH_PPO_ARTIFACT_ROOT="\$D/ppo-runs"
  COLBENCH_STUDY_NAME=colbench-user-aware-ppo
  COLBENCH_ACTOR_MODEL="$COLBENCH_ACTOR_MODEL"
  COLBENCH_TRAIN_GPUS="\$TRAIN_3_GPUS"
  ONLINE_EVAL_ENABLED=0
  WARMUP_STEPS="$WARMUP_STEPS"
  WARMUP_SEED="$WARMUP_SEED"
  MAIN_SEED="$MAIN_SEED"
  TRAIN_STEPS="$TRAIN_STEPS"
  TRAIN_EPOCHS="$TRAIN_EPOCHS"
  CHECKPOINT_EVERY="$CHECKPOINT_EVERY"
  REWARD_MODE="$REWARD_MODE"
  REQUIRE_ANSWER_FORMAT="$REQUIRE_ANSWER_FORMAT"
  VAPO_CRITIC_INPUT="$VAPO_CRITIC_INPUT"
  WARMUP_3USER_ARM="$WARMUP_3USER_ARM"
  WARMUP_1USER_ARM="$WARMUP_1USER_ARM"
  ARM_VAPO_3USER="$ARM_VAPO_3USER"
  ARM_VAPO_1USER="$ARM_VAPO_1USER"
  PRUNE_CRITIC_DURING_TRAIN=1
)
VAPO_WARMUP_ARGS=(${VAPO_WARMUP_ARGS[*]})
VAPO_MAIN_ARGS=(${VAPO_MAIN_ARGS[*]})

(
  flock -n 9 || { echo "ERROR: Lock held for $TARGET_DIR" >&2; exit 1; }
  if [[ "$WARMUP_STEPS" != 0 && -n "$WARMUP_DIR" ]]; then
    if ! find "\$STUDY_ROOT/$WARMUP_DIR/checkpoints" -type d -path "*/critic/*globalstep${WARMUP_FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== [Warmup GDrive Check] Checking Google Drive archive for colbench-user-aware-ppo/$WARMUP_DIR (step=${WARMUP_STEPS}) ==="
      bash "\$REPO/scripts/ailab/ppo_gdrive_restore.sh" --restore-warmup "colbench-user-aware-ppo/$WARMUP_DIR" --step "$WARMUP_STEPS" || true
    fi
  fi
  echo "=== [Precheck] Verifying Stage-A and Stage-B VAPO configs inside GPU pod ==="
  if [[ -z "${REUSE_ONLY}" ]]; then
    env "\${VAPO_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_vapo.sh" "$WARMUP_PRESET" formal --check-config "\${VAPO_WARMUP_ARGS[@]}" >/dev/null
  fi
  env "\${VAPO_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_vapo.sh" "$MAIN_PRESET" formal --check-config "\${VAPO_MAIN_ARGS[@]}" >/dev/null

  if [[ "$WARMUP_STEPS" == 0 ]]; then
    echo "=== Skipping Stage-A, starting from base model with empty memory ==="
  elif [[ -n "${REUSE_ONLY}" ]]; then
    echo "=== Reusing completed Stage-A VAPO Value-Pretraining ($WARMUP_DIR globalstep${WARMUP_FINAL_GLOBALSTEP}) ==="
  elif find "\$STUDY_ROOT/$WARMUP_DIR/checkpoints" -type d -path "*/critic/*globalstep${WARMUP_FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
    if [[ ( "$WARMUP_CRITIC_INPUT" == memory_scenario || "$WARMUP_CRITIC_INPUT" == memory ) && ! -s "\$STUDY_ROOT/$WARMUP_DIR/user_memory_state.json" ]]; then
      echo "ERROR: Restore missing user_memory_state.json from the same $WARMUP_DIR warmup before retrying." >&2
      exit 1
    fi
    echo "=== SKIP Stage-A VAPO Value-Pretraining ($WARMUP_DIR globalstep${WARMUP_FINAL_GLOBALSTEP} already complete) ==="
  else
    wait_for_gpfs_headroom "$MIN_FREE_GIB"
    ensure_seen_users_running "$USERS_MODE"
    echo "=== Stage A (VAPO ${WARMUP_CRITIC_INPUT} Value-Pretraining): $WARMUP_DIR (${WARMUP_STEPS} steps, warmup_seed=${WARMUP_SEED}, users=${USERS_MODE}) ==="
    env "\${VAPO_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_vapo.sh" "$WARMUP_PRESET" formal "\${VAPO_WARMUP_ARGS[@]}"
  fi

  if find "\$STUDY_ROOT/$TARGET_DIR/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
    echo "=== SKIP Stage-B VAPO training ($TARGET_DIR globalstep${FINAL_GLOBALSTEP} already complete) ==="
  else
    wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
    ensure_seen_users_running "$USERS_MODE"
    if [[ "$WARMUP_STEPS" != 0 && -n "$WARMUP_DIR" ]]; then
      if ! find "\$STUDY_ROOT/$WARMUP_DIR/checkpoints" -type d -path "*/critic/*globalstep${WARMUP_FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
        echo "=== [Warmup GDrive Check (Pre-Stage-B)] Restoring colbench-user-aware-ppo/$WARMUP_DIR (step=${WARMUP_STEPS}) ==="
        bash "\$REPO/scripts/ailab/ppo_gdrive_restore.sh" --restore-warmup "colbench-user-aware-ppo/$WARMUP_DIR" --step "$WARMUP_STEPS" || true
      fi
    fi
    echo "=== Stage B (VAPO Main RL): $TARGET_DIR (${TRAIN_STEPS} steps, main_seed=${MAIN_SEED}, users=${USERS_MODE}) ==="
    env "\${VAPO_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_vapo.sh" "$MAIN_PRESET" formal "\${VAPO_MAIN_ARGS[@]}"
  fi

  eval_and_prune_vapo_arm "\$STUDY_ROOT/$TARGET_DIR"
) 9>"\$STUDY_ROOT/.lock-${TARGET_DIR}"

echo "=== ColBench VAPO 4-GPU RJob ($JOB_NAME) finished cleanly ==="
EOF
)

rjob_build_submit_args \
  "$JOB_NAME" "$NUM_GPUS" "$NUM_CPUS" "$MEM_MIB" "$PRIORITY" "$PRIVILEGED" "$NODE_TAG"

rjob_exec_pod "$DO_SUBMIT" "$POD_CMD"
