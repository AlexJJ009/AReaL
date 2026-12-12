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
ARM="${ARM:-1user_whiten}"
NODE_TAG="${NODE_TAG:-}"
PRIORITY="${PRIORITY:-2}"
JOB_NAME="${JOB_NAME:-}"
PRIVILEGED="${PRIVILEGED:-auto}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"
TRAIN_STEPS="${TRAIN_STEPS:-160}"
ONLINE_EVAL_ENABLED="${ONLINE_EVAL_ENABLED:-0}"
POST_TRAIN_EVAL_PRUNE="${POST_TRAIN_EVAL_PRUNE:-1}"
POST_TRAIN_UNSEEN_EVAL="${POST_TRAIN_UNSEEN_EVAL:-1}"
POST_TRAIN_UNSEEN_POOL="${POST_TRAIN_UNSEEN_POOL:-unseen5}"
EVAL_BEST_METRIC="${EVAL_BEST_METRIC:-eval/reward_mean}"
PER_GPU_EVAL_CONCURRENCY="${PER_GPU_EVAL_CONCURRENCY:-160}"
STAGE2_EVAL_CONCURRENCY="${STAGE2_EVAL_CONCURRENCY:-192}"

usage() {
  cat <<'EOF'
Usage: submit_colbench_train.sh [options] [--dry-run|--submit]

Options:
  --arm NAME                   Arm preset: 1user_whiten | 3user_whiten | uacritic_emalen |
                               uacritic_userseq128 | uacritic_bal | uacritic_turn_mean |
                               uacritic_turn_sqrt | uacritic_userwhiten_bal |
                               uacritic_userwhiten_turn_mean | uacritic_userwhiten_turn_sqrt |
                               uacritic_userwhiten_2arms | uacritic_turn_2arms | uacritic_3arms |
                               *_nowarm (any uacritic_* preset without warmup) | warmup | all
                               (default: 1user_whiten)
  --checkpoint-every N         Save cadence in steps (default: 20)
  --train-steps N              Total training steps (default: 160)
  --online-eval 0|1            Enable in-training online eval (default: 0)
  --post-train-eval 0|1        Run fast 3+1 Seen-3 eval + prune best+latest (default: 1)
  --unseen-eval 0|1            Run Stage-2 Unseen eval on best+latest (default: 1)
  --unseen-pool POOL           Unseen pool for Stage-2 (default: unseen5)
  --best-metric KEY            Metric for Seen-3 best selection (default: eval/reward_mean)
  --node-tag TAG               Optional RJob node positive-tag
  --priority N                 RJob priority (default: 2)
  --job-name NAME              Optional RJob name override
  --privileged 0|1|auto        Container privilege mode (default: auto)
  --dry-run                    Print plan / run rjob --dry-run True (default)
  --submit                     Submit RJob to cluster
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --submit) DO_SUBMIT=1; shift ;;
    --dry-run) DO_SUBMIT=0; shift ;;
    --arm) ARM="$2"; shift 2 ;;
    --checkpoint-every) CHECKPOINT_EVERY="$2"; shift 2 ;;
    --train-steps) TRAIN_STEPS="$2"; shift 2 ;;
    --online-eval) ONLINE_EVAL_ENABLED="$2"; shift 2 ;;
    --post-train-eval) POST_TRAIN_EVAL_PRUNE="$2"; shift 2 ;;
    --unseen-eval) POST_TRAIN_UNSEEN_EVAL="$2"; shift 2 ;;
    --unseen-pool) POST_TRAIN_UNSEEN_POOL="$2"; shift 2 ;;
    --best-metric) EVAL_BEST_METRIC="$2"; shift 2 ;;
    --node-tag) NODE_TAG="$2"; shift 2 ;;
    --priority) PRIORITY="$2"; shift 2 ;;
    --job-name) JOB_NAME="$2"; shift 2 ;;
    --privileged) PRIVILEGED="$2"; shift 2 ;;
    *) echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

BASE_ARM="${ARM%_nowarm}"
case "${BASE_ARM}" in
  all|uacritic_3arms|uacritic_turn_2arms|uacritic_userwhiten_2arms|1user_whiten|3user_whiten|uacritic_emalen|uacritic_userseq128|uacritic_bal|uacritic_turn_mean|uacritic_turn_sqrt|turn_mean|turn_sqrt|uacritic_userwhiten_bal|uacritic_userwhiten_turn_mean|uacritic_userwhiten_turn_sqrt|userwhiten_bal|userwhiten_turn_mean|userwhiten_turn_sqrt|warmup) ;;
  *) echo "ERROR: Unsupported --arm '${ARM}'" >&2; exit 2 ;;
esac
if [[ "${ARM}" == *_nowarm && ( "${BASE_ARM}" == "1user_whiten" || "${BASE_ARM}" == "3user_whiten" || "${BASE_ARM}" == "warmup" || "${BASE_ARM}" == "all" ) ]]; then
  echo "ERROR: _nowarm suffix is only valid on uacritic_* presets (got '${ARM}')" >&2
  exit 2
fi

SUB_FLAG="--dry-run"
if [[ "${DO_SUBMIT}" -eq 1 ]]; then
  SUB_FLAG="--submit"
fi

echo "[PLAN] colbench train: arm=${ARM} steps=${TRAIN_STEPS} ckpt_every=${CHECKPOINT_EVERY} online_eval=${ONLINE_EVAL_ENABLED} post_eval_prune=${POST_TRAIN_EVAL_PRUNE} unseen_eval=${POST_TRAIN_UNSEEN_EVAL} (${POST_TRAIN_UNSEEN_POOL}) priority=${PRIORITY} node_tag=${NODE_TAG:-<any>}"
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
  TRAIN_STEPS="${TRAIN_STEPS}" \
  CHECKPOINT_EVERY="${CHECKPOINT_EVERY}" \
  ONLINE_EVAL_ENABLED="${ONLINE_EVAL_ENABLED}" \
  POST_TRAIN_EVAL_PRUNE="${POST_TRAIN_EVAL_PRUNE}" \
  POST_TRAIN_UNSEEN_EVAL="${POST_TRAIN_UNSEEN_EVAL}" \
  POST_TRAIN_UNSEEN_POOL="${POST_TRAIN_UNSEEN_POOL}" \
  EVAL_BEST_METRIC="${EVAL_BEST_METRIC}" \
  PER_GPU_EVAL_CONCURRENCY="${PER_GPU_EVAL_CONCURRENCY}" \
  STAGE2_EVAL_CONCURRENCY="${STAGE2_EVAL_CONCURRENCY}" \
  bash "${REPO_ROOT}/scripts/colbench/submit_colbench_4gpu_rjob.sh" --arm "${ARM}" "${SUB_FLAG}"
