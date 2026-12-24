#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Unified ColBench-Backend Training + Post-Train Eval + Prune Orchestrator (4 GPUs).
#
# Composes the canonical ColBench primitives into a single repeatable lifecycle:
#   1. Pure RL training on 4 GPUs (GPU 0 = 3 Seen Qwen users rebalanced 0.48/0.26/0.14;
#      GPUs 1..3 = AReaL PPO rollout + FSDP2 Actor/Critic), online eval OFF by default,
#      saving checkpoints every `--checkpoint-every` steps (default: 20).
#   2. Post-train Stage-1 (Seen-3) on 3 User GPUs + 1 Policy GPU (bs=192, conc=160) ->
#      select `best` (Seen-3 macro) & `latest`, delete non-best/latest Actor+Critic+recover,
#      finalize Google Drive staging for `best + latest` ONLY.
#   3. Post-train Stage-2 (Unseen-5) on 3 User GPUs (all 5 Unseen users in 1 parallel wave) +
#      1 Policy GPU (conc=192) on retained `best + latest`.
#
# Default mode is `--dry-run`; pass `--submit` only after approval.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

DO_SUBMIT=0
ARM="${ARM:-}"
ARM_EXPLICIT=0
CUSTOM_FLAG_SET=0
COLBENCH_USERS="${COLBENCH_USERS:-3user}"
COLBENCH_CRITIC_MEM="${COLBENCH_CRITIC_MEM:-1}"
COLBENCH_CRITIC_SCENARIO="${COLBENCH_CRITIC_SCENARIO:-0}"
COLBENCH_ADV_NORM="${COLBENCH_ADV_NORM:-std_only}"
COLBENCH_LOSS_AGG="${COLBENCH_LOSS_AGG:-none}"
WARMUP_KIND="${WARMUP_KIND:-auto}"
COLBENCH_ARM_NAME="${COLBENCH_ARM_NAME:-}"
COLBENCH_ACTOR_MODEL="${COLBENCH_ACTOR_MODEL:-qwen3-4b}"
EXTRA_OVRS=()
CARD="${CARD:-h200}"
BACKEND="${BACKEND:-auto}"
ALGO_OVERRIDE="${ALGO_OVERRIDE:-}"
WANDB_MODE_ARG="${WANDB_MODE_ARG:-auto}"
B300_GPUS="${B300_GPUS:-2}"
GPU_IDS="${GPU_IDS:-}"
PUEUE_GROUP="${PUEUE_GROUP:-}"
WORKSPACE_ROOT="${AREAL_WORKSPACE_ROOT:-/root/phai-data/lgx}"
PPO_RUNS_ROOT_OVERRIDE="${PPO_RUNS_ROOT:-}"
NODE_TAG="${NODE_TAG:-}"
PRIORITY="${PRIORITY:-2}"
JOB_NAME="${JOB_NAME:-}"
PRIVILEGED="${PRIVILEGED:-0}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"
TRAIN_STEPS="${TRAIN_STEPS:-160}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-}"
REQUIRE_ANSWER_FORMAT="${REQUIRE_ANSWER_FORMAT:-1}"
ONLINE_EVAL_ENABLED="${ONLINE_EVAL_ENABLED:-0}"
POST_TRAIN_EVAL_PRUNE="${POST_TRAIN_EVAL_PRUNE:-1}"
POST_TRAIN_UNSEEN_EVAL="${POST_TRAIN_UNSEEN_EVAL:-1}"
POST_TRAIN_UNSEEN_POOL="${POST_TRAIN_UNSEEN_POOL:-auto}"
EVAL_BEST_METRIC="${EVAL_BEST_METRIC:-auto}"
PER_GPU_EVAL_CONCURRENCY="${PER_GPU_EVAL_CONCURRENCY:-160}"
STAGE2_EVAL_CONCURRENCY="${STAGE2_EVAL_CONCURRENCY:-192}"

usage() {
  cat <<'EOF'
Usage: submit_colbench_train.sh [options] [--dry-run|--submit]

Options:
  --arm NAME                   Arm preset or 'custom' (auto-selected when composable flags are given):
                               1user_whiten | 3user_whiten | 3user_whiten_w20 |
                               gigpo_3user_groupmixed | grpo_3user_groupmixed | grpo_3user_promptfixed | grpo_1user_27b |
                               warmup | warmup_blind |
                               uacritic_emalen | uacritic_userseq128 | uacritic_bal |
                               uacritic_turn_mean | uacritic_turn_sqrt |
                               uacritic_userwhiten_bal | uacritic_userwhiten_turn_mean |
                               uacritic_userwhiten_turn_sqrt | *_nowarm | custom | all
  --users 3user|1user          [custom] User simulator pool (default: 3user)
  --critic-mem 0|1             [custom] Enable <user_memory> Critic prefix (default: 1)
  --critic-scenario 0|1        [custom] Enable hidden reference scenario Critic prefix (default: 0)
  --adv-norm MODE              [custom] batch_whiten | std_only | user_whiten (default: std_only)
  --loss-agg MODE              [custom] none | user_bal | turn_mean | turn_sqrt | batch_turn_sqrt | user_seq | user_ema_len
  --warmup MODE                [custom] none (0) | uacritic (1) | blind | auto (default: auto)
  --arm-name DIR_NAME          [custom] Explicit output directory name under study root
  --actor-model MODEL          Actor backbone: qwen3-4b (default) | qwen3-8b
  --ovr KEY=VAL                [custom] Repeatable extra Hydra/CLI override passed to train.py
  --checkpoint-every N         Save cadence in steps (default: 20)
  --train-steps N              Total training steps (default: 160; 3 full epochs ~= 230-234)
  --train-epochs N             Total training epochs (default: 3, auto-scaled if steps > 234)
  --require-answer-format 0|1  Require 'I WANT TO ANSWER:' for training and evaluation (default: 1, appends -fmt)
  --online-eval 0|1            Enable in-training online eval (default: 0)
  --post-train-eval 0|1        Run fast 3+1 Seen-3 eval + prune best+latest (default: 1)
  --unseen-eval 0|1            Run Stage-2 Unseen eval on best+latest (default: 1)
  --unseen-pool POOL           Unseen pool for Stage-2 (default: auto -> unseen7 for 1user, unseen4 for 3user)
  --best-metric KEY            Metric for Stage-1 best selection (default: auto -> eval/qwen38-27b/pass_frac for 1user, eval/reward_mean for 3user)
  --node-tag TAG               Optional RJob node positive-tag
  --card h200|b300|auto        Target GPU family (default: h200; b300 or auto-detected B300 routes to scripts/b300/submit_b300_train.sh via pueue)
  --backend auto|rjob|pueue    Scheduler backend (default: auto -> pueue for b300, rjob for h200)
  --algo ppo|grpo|gigpo|vapo   [b300] Explicit algorithm family override (auto-inferred from --arm when omitted)
  --wandb-mode MODE            [b300] W&B mode: auto|online|offline|disabled (default: auto)
  --gpus N                     [b300] GPU count: 1|2|3|4 (default: 2)
  --gpu-ids CSV                [b300] Physical GPU indices (e.g. 0,1 or 2,3)
  --pueue-group GRP            [b300] pueue queue group (default: auto from --gpu-ids)
  --workspace-root DIR         [b300] Parent workspace dir (default: /root/phai-data/lgx)
  --ppo-runs-root DIR          [b300] Checkpoint parent dir (default: <workspace-root>/ppo-runs)
  --priority N                 RJob priority (default: 2)
  --job-name NAME              Optional RJob name override
  --privileged 0|1|auto        Container privilege mode (default: 0; Volcano GPU isolation)
  --dry-run                    Print plan / run rjob --dry-run True (default)
  --submit                     Submit RJob to cluster
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --submit) DO_SUBMIT=1; shift ;;
    --dry-run) DO_SUBMIT=0; shift ;;
    --arm) ARM="$2"; ARM_EXPLICIT=1; shift 2 ;;
    --users) COLBENCH_USERS="$2"; CUSTOM_FLAG_SET=1; shift 2 ;;
    --critic-mem) COLBENCH_CRITIC_MEM="$2"; CUSTOM_FLAG_SET=1; shift 2 ;;
    --critic-scenario) COLBENCH_CRITIC_SCENARIO="$2"; CUSTOM_FLAG_SET=1; shift 2 ;;
    --adv-norm) COLBENCH_ADV_NORM="$2"; CUSTOM_FLAG_SET=1; shift 2 ;;
    --loss-agg) COLBENCH_LOSS_AGG="$2"; CUSTOM_FLAG_SET=1; shift 2 ;;
    --warmup) WARMUP_KIND="$2"; CUSTOM_FLAG_SET=1; shift 2 ;;
    --arm-name) COLBENCH_ARM_NAME="$2"; CUSTOM_FLAG_SET=1; shift 2 ;;
    --actor-model) COLBENCH_ACTOR_MODEL="$2"; shift 2 ;;
    --ovr) EXTRA_OVRS+=("$2"); CUSTOM_FLAG_SET=1; shift 2 ;;
    --checkpoint-every) CHECKPOINT_EVERY="$2"; shift 2 ;;
    --train-steps) TRAIN_STEPS="$2"; shift 2 ;;
    --train-epochs) TRAIN_EPOCHS="$2"; shift 2 ;;
    --require-answer-format|--format-reward) REQUIRE_ANSWER_FORMAT="$2"; shift 2 ;;
    --online-eval) ONLINE_EVAL_ENABLED="$2"; shift 2 ;;
    --post-train-eval) POST_TRAIN_EVAL_PRUNE="$2"; shift 2 ;;
    --unseen-eval) POST_TRAIN_UNSEEN_EVAL="$2"; shift 2 ;;
    --unseen-pool) POST_TRAIN_UNSEEN_POOL="$2"; shift 2 ;;
    --best-metric) EVAL_BEST_METRIC="$2"; shift 2 ;;
    --node-tag) NODE_TAG="$2"; shift 2 ;;
    --card) CARD="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --algo) ALGO_OVERRIDE="$2"; shift 2 ;;
    --wandb-mode) WANDB_MODE_ARG="$2"; shift 2 ;;
    --gpus) B300_GPUS="$2"; shift 2 ;;
    --gpu-ids) GPU_IDS="$2"; shift 2 ;;
    --pueue-group) PUEUE_GROUP="$2"; shift 2 ;;
    --workspace-root) WORKSPACE_ROOT="$2"; shift 2 ;;
    --ppo-runs-root) PPO_RUNS_ROOT_OVERRIDE="$2"; shift 2 ;;
    --priority) PRIORITY="$2"; shift 2 ;;
    --job-name) JOB_NAME="$2"; shift 2 ;;
    --privileged) PRIVILEGED="$2"; shift 2 ;;
    *) echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "${ARM_EXPLICIT}" -eq 0 ]]; then
  if [[ "${CUSTOM_FLAG_SET}" -eq 1 ]]; then
    ARM="custom"
  else
    ARM="1user_whiten"
  fi
elif [[ "${CUSTOM_FLAG_SET}" -eq 1 && "${ARM}" != "custom" ]]; then
  echo "ERROR: Composable flags (--users/--critic-mem/--adv-norm/--loss-agg/--warmup/--arm-name/--ovr) require --arm custom (or omit --arm)" >&2
  exit 2
fi

BASE_ARM="${ARM%_nowarm}"
if [[ "${ALGO_OVERRIDE}" != "vapo" ]]; then
  case "${BASE_ARM}" in
    all|custom|gigpo_3user_groupmixed|grpo_3user_groupmixed|grpo_3user_promptfixed|grpo_1user_27b|3user_whiten_w20|warmup_blind|uacritic_3arms|uacritic_turn_2arms|uacritic_userwhiten_2arms|1user_whiten|3user_whiten|uacritic_emalen|uacritic_userseq128|uacritic_bal|uacritic_turn_mean|uacritic_turn_sqrt|turn_mean|turn_sqrt|uacritic_userwhiten_bal|uacritic_userwhiten_turn_mean|uacritic_userwhiten_turn_sqrt|userwhiten_bal|userwhiten_turn_mean|userwhiten_turn_sqrt|warmup) ;;
    *) echo "ERROR: Unsupported --arm '${ARM}'" >&2; exit 2 ;;
  esac
fi
if [[ "${ARM}" == *_nowarm && ( "${BASE_ARM}" == "1user_whiten" || "${BASE_ARM}" == "3user_whiten" || "${BASE_ARM}" == "3user_whiten_w20" || "${BASE_ARM}" == grpo_* || "${BASE_ARM}" == gigpo_* || "${BASE_ARM}" == "warmup" || "${BASE_ARM}" == "warmup_blind" || "${BASE_ARM}" == "custom" || "${BASE_ARM}" == "all" ) ]]; then
  echo "ERROR: _nowarm suffix is only valid on uacritic_* presets (got '${ARM}')" >&2
  exit 2
fi

if ! [[ "${TRAIN_STEPS}" =~ ^[0-9]+$ ]] || (( TRAIN_STEPS < 1 )); then
  echo "ERROR: --train-steps must be a positive integer (got '${TRAIN_STEPS}')" >&2
  exit 2
fi
if ! [[ "${CHECKPOINT_EVERY}" =~ ^[0-9]+$ ]] || (( CHECKPOINT_EVERY < 1 )); then
  echo "ERROR: --checkpoint-every must be a positive integer (got '${CHECKPOINT_EVERY}')" >&2
  exit 2
fi
STEPS_PER_EPOCH=78
if [[ "${BASE_ARM}" == grpo_* || "${BASE_ARM}" == gigpo_* ]]; then
  STEPS_PER_EPOCH=625
fi
if [[ -z "${TRAIN_EPOCHS}" ]]; then
  if [[ "${BASE_ARM}" == grpo_* || "${BASE_ARM}" == gigpo_* ]]; then
    TRAIN_EPOCHS=$(( (TRAIN_STEPS + 624) / 625 ))
  elif (( TRAIN_STEPS <= 234 )); then
    TRAIN_EPOCHS=3
  else
    TRAIN_EPOCHS=$(( (TRAIN_STEPS + 77) / 78 ))
  fi
fi
if ! [[ "${TRAIN_EPOCHS}" =~ ^[0-9]+$ ]] || (( TRAIN_EPOCHS < 1 )); then
  echo "ERROR: --train-epochs must be a positive integer (got '${TRAIN_EPOCHS}')" >&2
  exit 2
fi
if (( TRAIN_STEPS > TRAIN_EPOCHS * STEPS_PER_EPOCH )); then
  echo "ERROR: --train-steps (${TRAIN_STEPS}) exceeds --train-epochs (${TRAIN_EPOCHS}) * ${STEPS_PER_EPOCH} steps/epoch = $(( TRAIN_EPOCHS * STEPS_PER_EPOCH ))" >&2
  exit 2
fi

if [[ "${REQUIRE_ANSWER_FORMAT}" != "0" && "${REQUIRE_ANSWER_FORMAT}" != "1" ]]; then
  echo "ERROR: --require-answer-format must be 0|1 (got '${REQUIRE_ANSWER_FORMAT}')" >&2
  exit 2
fi

if [[ "$BASE_ARM" == gigpo_3user_groupmixed ]]; then
  if [[ "$REQUIRE_ANSWER_FORMAT" != 1 || "${REWARD_MODE:-pass_frac}" != pass_frac ]]; then
    echo "ERROR: GiGPO requires format-gated pass_frac" >&2
    exit 2
  fi
  COLBENCH_CRITIC_MEM=0
  COLBENCH_ADV_NORM=none
  WARMUP_KIND=none
fi
EFF_USERS="${COLBENCH_USERS}"
if [[ "${BASE_ARM}" == "1user_whiten" || "${BASE_ARM}" == "grpo_1user_27b" ]]; then
  EFF_USERS="1user"
fi
if [[ "${POST_TRAIN_UNSEEN_POOL}" == "auto" ]]; then
  if [[ "${EFF_USERS}" == "1user" ]]; then
    POST_TRAIN_UNSEEN_POOL="unseen7"
  else
    POST_TRAIN_UNSEEN_POOL="unseen4"
  fi
fi
if [[ "${EVAL_BEST_METRIC}" == "auto" ]]; then
  if [[ "${EFF_USERS}" == "1user" ]]; then
    EVAL_BEST_METRIC="eval/qwen38-27b/pass_frac"
  else
    EVAL_BEST_METRIC="eval/reward_mean"
  fi
fi

EXTRA_OVRS_B64=""
if [[ "${#EXTRA_OVRS[@]}" -gt 0 ]]; then
  EXTRA_OVRS_B64="$(printf '%s\n' "${EXTRA_OVRS[@]}" | base64 -w0)"
fi

SUB_FLAG="--dry-run"
if [[ "${DO_SUBMIT}" -eq 1 ]]; then
  SUB_FLAG="--submit"
fi

case "${COLBENCH_ACTOR_MODEL}" in
  qwen3-4b|4b) COLBENCH_ACTOR_MODEL="qwen3-4b" ;;
  qwen3-8b|8b) COLBENCH_ACTOR_MODEL="qwen3-8b" ;;
  *) echo "ERROR: --actor-model must be qwen3-4b|qwen3-8b (got '${COLBENCH_ACTOR_MODEL}')" >&2; exit 2 ;;
esac

if [[ "${CARD}" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -qE "B300|B200"; then
    CARD="b300"
  else
    CARD="h200"
  fi
fi

if [[ "${CARD}" == "b300" || "${BACKEND}" == "pueue" ]]; then
  B300_ALGO="${ALGO_OVERRIDE:-ppo}"
  if [[ -z "${ALGO_OVERRIDE}" ]]; then
    [[ "${BASE_ARM}" == grpo_* ]] && B300_ALGO="grpo"
    [[ "${BASE_ARM}" == gigpo_* ]] && B300_ALGO="gigpo"
  fi
  B300_ARGS=(
    --benchmark colbench
    --algo "${B300_ALGO}"
    --arm "${ARM}"
    --actor-model "${COLBENCH_ACTOR_MODEL}"
    --card "${CARD}"
    --gpus "${B300_GPUS}"
    --checkpoint-every "${CHECKPOINT_EVERY}"
    --train-steps "${TRAIN_STEPS}"
    --online-eval "${ONLINE_EVAL_ENABLED}"
    --wandb-mode "${WANDB_MODE_ARG}"
    --workspace-root "${WORKSPACE_ROOT}"
  )
  [[ -n "${GPU_IDS}" ]] && B300_ARGS+=(--gpu-ids "${GPU_IDS}")
  [[ -n "${PUEUE_GROUP}" ]] && B300_ARGS+=(--pueue-group "${PUEUE_GROUP}")
  [[ -n "${PRIORITY}" ]] && B300_ARGS+=(--priority "${PRIORITY}")
  [[ -n "${JOB_NAME}" ]] && B300_ARGS+=(--label "${JOB_NAME}")
  [[ -n "${PPO_RUNS_ROOT_OVERRIDE}" ]] && B300_ARGS+=(--ppo-runs-root "${PPO_RUNS_ROOT_OVERRIDE}")
  for ovr in "${EXTRA_OVRS[@]}"; do
    B300_ARGS+=(--ovr "${ovr}")
  done
  exec bash "${REPO_ROOT}/scripts/b300/submit_b300_train.sh" "${B300_ARGS[@]}" "${SUB_FLAG}"
fi

echo "[PLAN] colbench train: arm=${ARM} model=${COLBENCH_ACTOR_MODEL} (users=${EFF_USERS} cmem=${COLBENCH_CRITIC_MEM} adv=${COLBENCH_ADV_NORM} agg=${COLBENCH_LOSS_AGG} warmup=${WARMUP_KIND} fmt_gate=${REQUIRE_ANSWER_FORMAT} name=${COLBENCH_ARM_NAME:-<auto>}) epochs=${TRAIN_EPOCHS} steps=${TRAIN_STEPS} ckpt_every=${CHECKPOINT_EVERY} online_eval=${ONLINE_EVAL_ENABLED} post_eval_prune=${POST_TRAIN_EVAL_PRUNE} best_metric=${EVAL_BEST_METRIC} unseen_eval=${POST_TRAIN_UNSEEN_EVAL} (${POST_TRAIN_UNSEEN_POOL}) priority=${PRIORITY} node_tag=${NODE_TAG:-<any>}"
if [[ "${DO_SUBMIT}" -eq 0 ]] && ! command -v rjob >/dev/null 2>&1; then
  echo "[DRY-RUN] Would invoke scripts/colbench/submit_colbench_4gpu_rjob.sh --arm ${ARM} ${SUB_FLAG}"
  echo "[DRY-RUN] (rjob CLI not installed locally; plan validated successfully)"
  exit 0
fi

exec env \
  PRIORITY="${PRIORITY}" \
  NODE_TAG="${NODE_TAG}" \
  JOB_NAME="${JOB_NAME}" \
  PRIVILEGED="${PRIVILEGED}" \
  TRAIN_EPOCHS="${TRAIN_EPOCHS}" \
  TRAIN_STEPS="${TRAIN_STEPS}" \
  CHECKPOINT_EVERY="${CHECKPOINT_EVERY}" \
  REQUIRE_ANSWER_FORMAT="${REQUIRE_ANSWER_FORMAT}" \
  ONLINE_EVAL_ENABLED="${ONLINE_EVAL_ENABLED}" \
  POST_TRAIN_EVAL_PRUNE="${POST_TRAIN_EVAL_PRUNE}" \
  POST_TRAIN_UNSEEN_EVAL="${POST_TRAIN_UNSEEN_EVAL}" \
  POST_TRAIN_UNSEEN_POOL="${POST_TRAIN_UNSEEN_POOL}" \
  EVAL_BEST_METRIC="${EVAL_BEST_METRIC}" \
  PER_GPU_EVAL_CONCURRENCY="${PER_GPU_EVAL_CONCURRENCY}" \
  STAGE2_EVAL_CONCURRENCY="${STAGE2_EVAL_CONCURRENCY}" \
  COLBENCH_USERS="${COLBENCH_USERS}" \
  COLBENCH_CRITIC_MEM="${COLBENCH_CRITIC_MEM}" \
  COLBENCH_CRITIC_SCENARIO="${COLBENCH_CRITIC_SCENARIO}" \
  COLBENCH_ADV_NORM="${COLBENCH_ADV_NORM}" \
  COLBENCH_LOSS_AGG="${COLBENCH_LOSS_AGG}" \
  WARMUP_KIND="${WARMUP_KIND}" \
  COLBENCH_ARM_NAME="${COLBENCH_ARM_NAME}" \
  COLBENCH_ACTOR_MODEL="${COLBENCH_ACTOR_MODEL}" \
  EXTRA_OVRS_B64="${EXTRA_OVRS_B64}" \
  bash "${REPO_ROOT}/scripts/colbench/submit_colbench_4gpu_rjob.sh" --arm "${ARM}" "${SUB_FLAG}"
