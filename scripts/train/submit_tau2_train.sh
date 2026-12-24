#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Unified τ²-bench Training + Post-Train Offline Eval + Prune Orchestrator (4 or 6 GPUs).
#
# Aligns the τ²-bench training lifecycle 100% with ColBench:
#   Phase 1 (Pure Training on 4 GPUs [default] or 6 GPUs):
#     - 4-GPU layout (`--gpus 4`, default):
#         GPU 0    : 3 local Seen Qwen user simulators co-located (0.48 / 0.26 / 0.14)
#         GPU 1..3 : AReaL 3-GPU PPO/GRPO/GiGPO (`sglang:d1p1t1` + `fsdp:d2p1t1`)
#     - 6-GPU layout (`--gpus 6`):
#         GPU 0..1 : 3 local Seen Qwen user simulators (27B-FP8 + 3-4B/3.5-4B)
#         GPU 2..5 : AReaL 4-GPU PPO/GRPO/GiGPO (`sglang:d1p1t1` + `fsdp:d3p1t1`, or `d2+d2`)
#     - Saves checkpoints every `--checkpoint-every` steps (default: 20) with
#       `TAU2_STAGE_TO_GDRIVE=0`, `TAU2_CHECKPOINT_KEEP=99` (Actor), and
#       `TAU2_CRITIC_CHECKPOINT_KEEP=1` (trimming intermediate Critic HF saves during training)
#       so all Actor curve checkpoints stay locally until Seen-3 selection finishes.
#   Phase 2 (Post-Train Seen-3 τ² Curve + Prune across ALL allocated GPUs):
#     - Stops training user servers so all allocated GPUs are clean.
#     - Evaluates ALL saved Actor checkpoints (`step10..step120`) on Seen-3 τ²-bench via
#       `eval_unseen_crossfamily.py --gpus <all GPUs> --arm-run-root <run_root> --skip-nb`
#       (multi-policy parallel pool across dedicated Policy GPUs).
#     - Calls `scripts/eval/prune_tau2_ckpts_best_latest.py --best-metric <retail|all>
#       --prune-non-best-latest --prune-recover --finalize-staging`: picks `best`
#       (`Seen-3 Macro Retail` for Retail-only runs) & `latest`, deletes all other
#       Actor+Critic+recover checkpoints, and queues Drive staging.
#   Phase 3 (Unseen-4 τ² [+ optional NB] on `best + latest` + Google Drive Offload):
#     - Evaluates ONLY the retained `best + latest` checkpoints on all 4 Unseen users
#       (`ministral-3-3b`, `gemma-4-e4b`, `gemma-4-12b`, `glm-4.7-flash mt512`), writing
#       canonical output dirs + `<run_root>/unseen_eval_summary.{json,md}`, then triggers
#       `checkpoint_stage_sweeper.sh finalize-move` so `ppo_gdrive_stage_daemon.sh`
#       verifies on Google Drive and frees the retained GPFS checkpoints.
#
# Supports `--gpus 4|6`, `--actor-model qwen3-4b|qwen3-8b`, `--domain retail|mixed`,
# `gigpo_3user_groupmixed`, `--best-metric auto|retail|airline|all`, per-model
# `--min-free-gib auto|N`, and `--archive-mode move_inplace|copy_only|none`.
# Default mode is `--dry-run`; pass `--submit` only after approval.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../ailab/rjob_primitives.sh
source "${REPO_ROOT}/scripts/ailab/rjob_primitives.sh"

DO_SUBMIT=0
DOMAIN="${DOMAIN:-mixed}"
ARM_KIND="${ARM_KIND:-uacritic_emalen}"
ARM_NAME="${ARM_NAME:-}"
NUM_GPUS="${NUM_GPUS:-4}"
NUM_GPUS_EXPLICIT=0
CARD="${CARD:-h200}"
BACKEND="${BACKEND:-auto}"
ALGO_OVERRIDE="${ALGO_OVERRIDE:-}"
WANDB_MODE_ARG="${WANDB_MODE_ARG:-auto}"
GPU_IDS="${GPU_IDS:-}"
PUEUE_GROUP="${PUEUE_GROUP:-}"
WORKSPACE_ROOT="${AREAL_WORKSPACE_ROOT:-/root/phai-data/lgx}"
PPO_RUNS_ROOT_OVERRIDE="${PPO_RUNS_ROOT:-}"
ACTOR_MODEL="${ACTOR_MODEL:-qwen3-4b}"
NODE_TAG="${NODE_TAG:-}"
PRIORITY="${PRIORITY:-2}"
JOB_NAME="${JOB_NAME:-}"
PRIVILEGED="${PRIVILEGED:-0}"

WARMUP_MODE="${WARMUP_MODE:-auto}"
WARMUP_STEPS="${WARMUP_STEPS:-30}"
WARMUP_BIAS_INIT="${WARMUP_BIAS_INIT:-}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"
BEST_METRIC_ARG="${BEST_METRIC_ARG:-auto}"
ARCHIVE_MODE="${ARCHIVE_MODE:-move_inplace}"
ONLINE_EVAL="${ONLINE_EVAL:-0}"
POST_TRAIN_EVAL="${POST_TRAIN_EVAL:-1}"
UNSEEN_EVAL="${UNSEEN_EVAL:-1}"
TAU2_DOMAINS_ARG="${TAU2_DOMAINS_ARG:-auto}"
RUN_NB="${RUN_NB:-1}"
NB_DOMAINS="${NB_DOMAINS:-retail}"
USER_SEQ_MIN_TOKENS="${USER_SEQ_MIN_TOKENS:-128}"
USER_TURN_MIN_TOKENS="${USER_TURN_MIN_TOKENS:-64}"
USER_EMA_LEN_CLIP_MIN="${USER_EMA_LEN_CLIP_MIN:-0.5}"
USER_EMA_LEN_CLIP_MAX="${USER_EMA_LEN_CLIP_MAX:-2.0}"
GRAD_COS_FREQ="${GRAD_COS_FREQ:-10}"
MIN_FREE_GIB="${MIN_FREE_GIB:-auto}"
GPFS_WAIT_MAX_SEC="${GPFS_WAIT_MAX_SEC:-21600}"

CUSTOM_LOSS_AGG="${CUSTOM_LOSS_AGG:-turn_sqrt}"
CUSTOM_ADV_NORM="${CUSTOM_ADV_NORM:-std_only}"
CUSTOM_CRITIC_MEM="${CUSTOM_CRITIC_MEM:-1}"
CUSTOM_CRITIC_SCENARIO="${CUSTOM_CRITIC_SCENARIO:-1}"
EXTRA_OVRS=()

JUDGE_MODE="${JUDGE_MODE:-external}"
JUDGE_URL="${JUDGE_URL:-http://100.96.66.72:23010/v1}"
JUDGE_MODEL="${JUDGE_MODEL:-}"
JUDGE_PATH="${JUDGE_PATH:-}"
JUDGE_API_KEY_FILE="${JUDGE_API_KEY_FILE:-/root/phai-data/root-config/phai-dev/home/.config/phai-keys/sglang-gateway.key}"

SEEN_OUT="${SEEN_OUT:-/root/phai-data/lgx/eval-runs/20261129-unified-tau2-noisebench}"
BATCH1_OUT="${BATCH1_OUT:-/root/phai-data/lgx/eval-runs/20261208-unseen-crossfamily}"
EXTRA3_OUT="${EXTRA3_OUT:-/root/phai-data/lgx/eval-runs/20261209-unseen-extra3}"
GLM_OUT="${GLM_OUT:-/root/phai-data/lgx/eval-runs/20261210-glm47-mt512}"

usage() {
  cat <<'EOF'
Usage: submit_tau2_train.sh [options] [--dry-run|--submit]

Options:
  --domain retail|mixed            Training task pack: retail (563+69=632) or mixed (Airline+Retail 1982) (default: mixed)
  --card h200|b300|auto            Target GPU family (default: h200; b300 or auto-detected B300 routes to scripts/b300/submit_b300_train.sh via pueue)
  --backend auto|rjob|pueue        Scheduler backend (default: auto -> pueue for b300, rjob for h200)
  --algo ppo|grpo|gigpo|vapo       [b300] Explicit algorithm family override (auto-inferred from --arm when omitted)
  --wandb-mode MODE                [b300] W&B mode: auto|online|offline|disabled (default: auto)
  --gpus 1|2|3|4|6                 Total GPUs (h200: 4|6 default 4; b300: 1|2|3|4 default 2)
  --gpu-ids CSV                    [b300] Physical GPU indices (e.g. 0,1 or 2,3)
  --pueue-group GRP                [b300] pueue queue group (default: auto from --gpu-ids)
  --workspace-root DIR             [b300] Parent workspace dir (default: /root/phai-data/lgx)
  --ppo-runs-root DIR              [b300] Checkpoint parent dir (default: <workspace-root>/ppo-runs)
  --actor-model qwen3-4b|qwen3-8b  Base policy/critic model family (default: qwen3-4b)
  --arm PRESET                     uacritic_emalen[_nowarm] | uacritic_userseq128[_nowarm] | uacritic_bal[_nowarm] |
                                   uacritic_turn_mean[_nowarm] | uacritic_turn_sqrt[_nowarm] |
                                   uacritic_userwhiten_bal[_nowarm] | uacritic_userwhiten_turn_mean[_nowarm] |
                                   uacritic_userwhiten_turn_sqrt[_nowarm] |
                                   base_1user_27b_whiten | base_3user_whiten (or 3user_whiten) |
                                   grpo_3user_groupmixed | gigpo_3user_groupmixed | warmup | custom
                                   (default: uacritic_emalen)
  --arm-name NAME                  Optional run directory name override
  --warmup 0|1|none|uacritic       Enable or disable shared 30-step critic warmup (default: auto by preset)
  --warmup-steps N                 Shared critic warmup steps when warmup is enabled (default: 30)
  --loss-agg MODE                  Custom arm user_loss_agg_mode (none|user_bal|user_seq|turn_mean|turn_sqrt|batch_turn_sqrt|user_ema_len)
  --adv-norm MODE                  Custom arm advantage normalization (std_only|batch_whiten|user_whiten)
  --critic-mem 0|1                 Custom arm critic_user_memory toggle (default: 1)
  --critic-scenario 0|1            Custom arm critic_user_scenario toggle (default: 1)
  --ovr KEY=VAL                    Extra CLI override passed to run_user_aware_ppo.sh (repeatable)
  --checkpoint-every N             Checkpoint save cadence in steps (default: 20)
  --best-metric auto|retail|airline|all  Seen-3 macro metric for BEST selection (default: auto -> retail for retail, all for mixed)
  --archive-mode move_inplace|copy_only|none  Post-eval Google Drive archive mode (default: move_inplace)
  --min-free-gib auto|N            GPFS free-space precheck gate in GiB (default: auto -> 130 for 4B, 230 for 8B)
  --gpfs-wait-sec N                Max wait seconds for GPFS free-space gate (default: 21600)
  --online-eval 0|1                Enable in-training online eval (default: 0 = pure train)
  --post-train-eval 0|1            Run post-train Seen-3 curve eval + prune best+latest (default: 1)
  --unseen-eval 0|1                Run post-train Unseen-4 eval on retained best+latest (default: 1)
  --tau2-domains CSV               τ²-bench eval domains (`auto`|`retail`|`airline,retail`, default: auto -> retail for retail)
  --run-nb 0|1                     Also run AgentNoiseBench ms200 in Phase 3 (default: 1)
  --nb-domains CSV                 AgentNoiseBench domains CSV (`retail` or `airline,retail`, default: retail)
  --judge-mode external|local-fp8|local-8b  Judge backend for post-train eval (default: external)
  --judge-url URL                  External judge gateway URL
  --judge-model NAME               Judge served model override
  --judge-path PATH                Local model snapshot override for local-8b
  --node-tag TAG                   Optional RJob node positive-tag
  --priority N                     RJob priority (default: 2)
  --job-name NAME                  Optional RJob name override
  --privileged 0|1|auto            Container privilege mode (default: 0; Volcano GPU isolation)
  --dry-run                        Print plan / run rjob --dry-run True (default)
  --submit                         Submit RJob to cluster
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --submit) DO_SUBMIT=1; shift ;;
    --dry-run) DO_SUBMIT=0; shift ;;
    --domain) DOMAIN="$2"; shift 2 ;;
    --card) CARD="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --algo) ALGO_OVERRIDE="$2"; shift 2 ;;
    --wandb-mode) WANDB_MODE_ARG="$2"; shift 2 ;;
    --gpus) NUM_GPUS="$2"; NUM_GPUS_EXPLICIT=1; shift 2 ;;
    --gpu-ids) GPU_IDS="$2"; shift 2 ;;
    --pueue-group) PUEUE_GROUP="$2"; shift 2 ;;
    --workspace-root) WORKSPACE_ROOT="$2"; shift 2 ;;
    --ppo-runs-root) PPO_RUNS_ROOT_OVERRIDE="$2"; shift 2 ;;
    --actor-model) ACTOR_MODEL="$2"; shift 2 ;;
    --arm) ARM_KIND="$2"; shift 2 ;;
    --arm-name) ARM_NAME="$2"; shift 2 ;;
    --warmup) WARMUP_MODE="$2"; shift 2 ;;
    --warmup-steps) WARMUP_STEPS="$2"; shift 2 ;;
    --loss-agg) CUSTOM_LOSS_AGG="$2"; shift 2 ;;
    --adv-norm) CUSTOM_ADV_NORM="$2"; shift 2 ;;
    --critic-mem) CUSTOM_CRITIC_MEM="$2"; shift 2 ;;
    --critic-scenario) CUSTOM_CRITIC_SCENARIO="$2"; shift 2 ;;
    --ovr) EXTRA_OVRS+=("$2"); shift 2 ;;
    --checkpoint-every) CHECKPOINT_EVERY="$2"; shift 2 ;;
    --best-metric) BEST_METRIC_ARG="$2"; shift 2 ;;
    --archive-mode) ARCHIVE_MODE="$2"; shift 2 ;;
    --min-free-gib) MIN_FREE_GIB="$2"; shift 2 ;;
    --gpfs-wait-sec) GPFS_WAIT_MAX_SEC="$2"; shift 2 ;;
    --online-eval) ONLINE_EVAL="$2"; shift 2 ;;
    --post-train-eval) POST_TRAIN_EVAL="$2"; shift 2 ;;
    --unseen-eval) UNSEEN_EVAL="$2"; shift 2 ;;
    --tau2-domains) TAU2_DOMAINS_ARG="$2"; shift 2 ;;
    --run-nb) RUN_NB="$2"; shift 2 ;;
    --nb-domains) NB_DOMAINS="$2"; shift 2 ;;
    --judge-mode) JUDGE_MODE="$2"; shift 2 ;;
    --judge-url) JUDGE_URL="$2"; shift 2 ;;
    --judge-model) JUDGE_MODEL="$2"; shift 2 ;;
    --judge-path) JUDGE_PATH="$2"; shift 2 ;;
    --node-tag) NODE_TAG="$2"; shift 2 ;;
    --priority) PRIORITY="$2"; shift 2 ;;
    --job-name) JOB_NAME="$2"; shift 2 ;;
    --privileged) PRIVILEGED="$2"; shift 2 ;;
    *) echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "${CARD}" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -qE "B300|B200"; then
    CARD="b300"
  else
    CARD="h200"
  fi
fi

if [[ "${CARD}" == "b300" || "${BACKEND}" == "pueue" ]]; then
  B300_GPUS="${NUM_GPUS}"
  if [[ "${NUM_GPUS_EXPLICIT}" -eq 0 ]]; then
    B300_GPUS=2
  fi
  B300_ALGO="${ALGO_OVERRIDE:-ppo}"
  if [[ -z "${ALGO_OVERRIDE}" ]]; then
    [[ "${ARM_KIND}" == grpo_* ]] && B300_ALGO="grpo"
    [[ "${ARM_KIND}" == gigpo_* ]] && B300_ALGO="gigpo"
  fi
  B300_SUB_FLAG="--dry-run"
  [[ "${DO_SUBMIT}" -eq 1 ]] && B300_SUB_FLAG="--submit"
  B300_ARGS=(
    --benchmark tau2
    --domain "${DOMAIN}"
    --algo "${B300_ALGO}"
    --arm "${ARM_KIND}"
    --actor-model "${ACTOR_MODEL}"
    --card "${CARD}"
    --gpus "${B300_GPUS}"
    --checkpoint-every "${CHECKPOINT_EVERY}"
    --online-eval "${ONLINE_EVAL}"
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
  exec bash "${REPO_ROOT}/scripts/b300/submit_b300_train.sh" "${B300_ARGS[@]}" "${B300_SUB_FLAG}"
fi

case "${NUM_GPUS}" in
  4)
    AREAL_CLUSTER_GPUS=3
    PPO_ROLLOUT_BACKEND="sglang:d1p1t1"
    PPO_ACTOR_BACKEND="fsdp:d2p1t1"
    GRPO_ROLLOUT_BACKEND="sglang:d1p1t1"
    GRPO_ACTOR_BACKEND="fsdp:d2p1t1"
    ;;
  6)
    AREAL_CLUSTER_GPUS=4
    PPO_ROLLOUT_BACKEND="sglang:d1p1t1"
    PPO_ACTOR_BACKEND="fsdp:d3p1t1"
    GRPO_ROLLOUT_BACKEND="sglang:d2p1t1"
    GRPO_ACTOR_BACKEND="fsdp:d2p1t1"
    ;;
  *) echo "ERROR: --gpus must be 4|6 (got ${NUM_GPUS})" >&2; exit 2 ;;
esac

MODEL_TAG=""
case "${ACTOR_MODEL}" in
  qwen3-4b|4b)
    ACTOR_MODEL="qwen3-4b"
    ACTOR_PATH="Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
    DEFAULT_MIN_FREE_GIB=130
    ;;
  qwen3-8b|8b)
    ACTOR_MODEL="qwen3-8b"
    MODEL_TAG="-qwen3-8b"
    ACTOR_PATH="Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"
    DEFAULT_MIN_FREE_GIB=230
    ;;
  *) echo "ERROR: --actor-model must be qwen3-4b|qwen3-8b (got ${ACTOR_MODEL})" >&2; exit 2 ;;
esac

if [[ "${MIN_FREE_GIB}" == "auto" ]]; then
  MIN_FREE_GIB="${DEFAULT_MIN_FREE_GIB}"
elif [[ ! "${MIN_FREE_GIB}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: --min-free-gib must be auto or a non-negative integer (got ${MIN_FREE_GIB})" >&2
  exit 2
fi

case "${ARCHIVE_MODE}" in
  move_inplace|move) ARCHIVE_MODE="move_inplace"; EVAL_ARCHIVE_MODE="move" ;;
  copy_only) EVAL_ARCHIVE_MODE="copy_only" ;;
  none) EVAL_ARCHIVE_MODE="none" ;;
  *) echo "ERROR: --archive-mode must be move_inplace|move|copy_only|none (got ${ARCHIVE_MODE})" >&2; exit 2 ;;
esac

case "${NODE_TAG}" in
  0111) NODE_TAG="node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn" ;;
  1745) NODE_TAG="node/gpu-lg-cmc-h-h200-1745.host.h.pjlab.org.cn" ;;
esac

case "${DOMAIN}" in
  retail)
    AREAL_PACK="/root/phai-data/lgx/datasets/tau2-packs/areal-retail-563"
    WARMUP_ARM="warmup-uacritic-3user-retail-s${WARMUP_STEPS}${MODEL_TAG}"
    DOMAIN_PREFIX="retail"
    TRAIN_DOMAINS_OVR='domains=[retail]'
    EVAL_DOMAINS_OVR='eval_domains=[airline,retail]'
    ECONFIG_DOMAIN_OVR='econfig.domain=mixed'
    GRPO_DOMAIN_ARG="retail"
    PPO_EPOCHS="24"
    GRPO_EPOCHS="3"
    WARMUP_EPOCHS="$(( (WARMUP_STEPS + 4) / 5 ))"
    WARMUP_BIAS_INIT="${WARMUP_BIAS_INIT:-0.39}"
    DEFAULT_BEST_METRIC="retail"
    ;;
  mixed)
    AREAL_PACK="/root/phai-data/lgx/datasets/tau2-packs/areal-all-1982"
    WARMUP_ARM="mixed-warmup-uacritic-3user-s${WARMUP_STEPS}${MODEL_TAG}"
    DOMAIN_PREFIX="mixed"
    TRAIN_DOMAINS_OVR='domains=[airline,retail]'
    EVAL_DOMAINS_OVR='eval_domains=[airline,retail]'
    ECONFIG_DOMAIN_OVR='econfig.domain=mixed'
    GRPO_DOMAIN_ARG="mixed"
    PPO_EPOCHS="8"
    GRPO_EPOCHS="1"
    WARMUP_EPOCHS="$(( (WARMUP_STEPS + 14) / 15 ))"
    WARMUP_BIAS_INIT="${WARMUP_BIAS_INIT:-0.35}"
    DEFAULT_BEST_METRIC="all"
    ;;
  *) echo "ERROR: --domain must be retail|mixed (got ${DOMAIN})" >&2; exit 2 ;;
esac

if [[ "${BEST_METRIC_ARG}" == "auto" ]]; then
  BEST_METRIC_RESOLVED="${DEFAULT_BEST_METRIC}"
elif [[ "${BEST_METRIC_ARG}" == "retail" || "${BEST_METRIC_ARG}" == "airline" || "${BEST_METRIC_ARG}" == "all" ]]; then
  BEST_METRIC_RESOLVED="${BEST_METRIC_ARG}"
else
  echo "ERROR: --best-metric must be auto|retail|airline|all (got ${BEST_METRIC_ARG})" >&2
  exit 2
fi

if [[ "${TAU2_DOMAINS_ARG}" == "auto" ]]; then
  if [[ "${DOMAIN}" == "retail" ]]; then
    TAU2_DOMAINS_RESOLVED="retail"
  else
    TAU2_DOMAINS_RESOLVED="airline,retail"
  fi
elif [[ "${TAU2_DOMAINS_ARG}" == "retail" || "${TAU2_DOMAINS_ARG}" == "airline" || "${TAU2_DOMAINS_ARG}" == "airline,retail" ]]; then
  TAU2_DOMAINS_RESOLVED="${TAU2_DOMAINS_ARG}"
else
  echo "ERROR: --tau2-domains must be auto|retail|airline|airline,retail (got ${TAU2_DOMAINS_ARG})" >&2
  exit 2
fi

case "${RUN_NB}" in
  0|1) ;;
  *) echo "ERROR: --run-nb must be 0|1 (got ${RUN_NB})" >&2; exit 2 ;;
esac

USE_WARMUP=1
BASE_ARM_KIND="${ARM_KIND}"
if [[ "${BASE_ARM_KIND}" == *_nowarm ]]; then
  USE_WARMUP=0
  BASE_ARM_KIND="${BASE_ARM_KIND%_nowarm}"
fi
case "${WARMUP_MODE}" in
  auto) ;;
  1|true|uacritic) USE_WARMUP=1 ;;
  0|false|none) USE_WARMUP=0 ;;
  *) echo "ERROR: --warmup must be 0|1|none|uacritic|auto (got ${WARMUP_MODE})" >&2; exit 2 ;;
esac
if [[ "${USE_WARMUP}" -eq 1 ]]; then
  WARM_TAG="w${WARMUP_STEPS}mem"
  JOB_WARM_TAG=""
else
  WARM_TAG="nowarm"
  JOB_WARM_TAG="-nw"
fi

case "${JUDGE_MODE}" in
  external|local-fp8|local-8b) ;;
  *) echo "ERROR: --judge-mode must be external|local-fp8|local-8b (got ${JUDGE_MODE})" >&2; exit 2 ;;
esac

if [[ -z "${JUDGE_MODEL}" ]]; then
  case "${JUDGE_MODE}" in
    external) JUDGE_MODEL="Qwen/Qwen3.8-27B-BF16" ;;
    local-fp8) JUDGE_MODEL="Qwen/Qwen3.8-27B-FP8" ;;
    local-8b) JUDGE_MODEL="meta-llama/Llama-3.1-8B-Instruct" ;;
  esac
fi

RUN_FLAVOR="ua_ppo"
UA_AGG_MODE="none"
UA_MIN_TOK="0"
UA_MEAN_LEVEL="null"
UA_STD_LEVEL="batch"
UA_USER_ADV_NORM="false"
UA_CRITIC_MEM="true"
UA_CRITIC_SCENARIO="true"
case "${BASE_ARM_KIND}" in
  uacritic_emalen)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-emalen-${WARM_TAG}${MODEL_TAG}}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-emalen${JOB_WARM_TAG}${MODEL_TAG}-${NUM_GPUS}g"
    UA_AGG_MODE="user_ema_len"
    ;;
  uacritic_userseq128)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-userseq${USER_SEQ_MIN_TOKENS}-${WARM_TAG}${MODEL_TAG}}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-seq128${JOB_WARM_TAG}${MODEL_TAG}-${NUM_GPUS}g"
    UA_AGG_MODE="user_seq"
    UA_MIN_TOK="${USER_SEQ_MIN_TOKENS}"
    ;;
  uacritic_bal)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-bal-${WARM_TAG}${MODEL_TAG}}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-bal${JOB_WARM_TAG}${MODEL_TAG}-${NUM_GPUS}g"
    UA_AGG_MODE="user_bal"
    ;;
  uacritic_turn_mean|turn_mean)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-turnmean${USER_TURN_MIN_TOKENS}-${WARM_TAG}${MODEL_TAG}}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-tmean${JOB_WARM_TAG}${MODEL_TAG}-${NUM_GPUS}g"
    UA_AGG_MODE="turn_mean"
    ;;
  uacritic_turn_sqrt|turn_sqrt)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-turnsqrt${USER_TURN_MIN_TOKENS}-${WARM_TAG}${MODEL_TAG}}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-tsqrt${JOB_WARM_TAG}${MODEL_TAG}-${NUM_GPUS}g"
    UA_AGG_MODE="turn_sqrt"
    ;;
  uacritic_userwhiten_bal|userwhiten_bal)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-userwhiten-bal-${WARM_TAG}${MODEL_TAG}}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-uwbal${JOB_WARM_TAG}${MODEL_TAG}-${NUM_GPUS}g"
    UA_AGG_MODE="user_bal"
    UA_USER_ADV_NORM="true"
    ;;
  uacritic_userwhiten_turn_mean|userwhiten_turn_mean)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-userwhiten-turnmean${USER_TURN_MIN_TOKENS}-${WARM_TAG}${MODEL_TAG}}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-uwtmean${JOB_WARM_TAG}${MODEL_TAG}-${NUM_GPUS}g"
    UA_AGG_MODE="turn_mean"
    UA_USER_ADV_NORM="true"
    ;;
  uacritic_userwhiten_turn_sqrt|userwhiten_turn_sqrt)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-userwhiten-turnsqrt${USER_TURN_MIN_TOKENS}-${WARM_TAG}${MODEL_TAG}}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-uwtsqrt${JOB_WARM_TAG}${MODEL_TAG}-${NUM_GPUS}g"
    UA_AGG_MODE="turn_sqrt"
    UA_USER_ADV_NORM="true"
    ;;
  custom)
    case "${CUSTOM_LOSS_AGG}" in
      none|user_bal|user_seq|turn_mean|turn_sqrt|batch_turn_sqrt|user_ema_len) UA_AGG_MODE="${CUSTOM_LOSS_AGG}" ;;
      *) echo "ERROR: Invalid --loss-agg '${CUSTOM_LOSS_AGG}'" >&2; exit 2 ;;
    esac
    if [[ "${UA_AGG_MODE}" == "user_seq" ]]; then
      UA_MIN_TOK="${USER_SEQ_MIN_TOKENS}"
    fi
    case "${CUSTOM_ADV_NORM}" in
      std_only) UA_MEAN_LEVEL="null"; UA_STD_LEVEL="batch"; UA_USER_ADV_NORM="false" ;;
      batch_whiten) UA_MEAN_LEVEL="batch"; UA_STD_LEVEL="batch"; UA_USER_ADV_NORM="false" ;;
      user_whiten) UA_MEAN_LEVEL="null"; UA_STD_LEVEL="batch"; UA_USER_ADV_NORM="true" ;;
      *) echo "ERROR: Invalid --adv-norm '${CUSTOM_ADV_NORM}' (expected std_only|batch_whiten|user_whiten)" >&2; exit 2 ;;
    esac
    case "${CUSTOM_CRITIC_MEM}" in
      1|true) UA_CRITIC_MEM="true" ;;
      0|false) UA_CRITIC_MEM="false" ;;
      *) echo "ERROR: --critic-mem must be 0|1 (got ${CUSTOM_CRITIC_MEM})" >&2; exit 2 ;;
    esac
    case "${CUSTOM_CRITIC_SCENARIO}" in
      1|true) UA_CRITIC_SCENARIO="true" ;;
      0|false) UA_CRITIC_SCENARIO="false" ;;
      *) echo "ERROR: --critic-scenario must be 0|1 (got ${CUSTOM_CRITIC_SCENARIO})" >&2; exit 2 ;;
    esac
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-custom-${UA_AGG_MODE}-${CUSTOM_ADV_NORM}-${WARM_TAG}${MODEL_TAG}}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-custom${JOB_WARM_TAG}${MODEL_TAG}-${NUM_GPUS}g"
    ;;
  base_1user_27b_whiten|1user_whiten)
    RUN_FLAVOR="1user_whiten"
    USE_WARMUP=0
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-base-1user-27b-whiten${MODEL_TAG}}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-1u-whiten${MODEL_TAG}-${NUM_GPUS}g"
    ;;
  base_3user_whiten|3user_whiten)
    RUN_FLAVOR="3user_whiten"
    USE_WARMUP=0
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-base-3user-whiten${MODEL_TAG}}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-3u-whiten${MODEL_TAG}-${NUM_GPUS}g"
    ;;
  grpo_3user_groupmixed)
    RUN_FLAVOR="grpo"
    USE_WARMUP=0
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-grpo-3user-groupmixed${MODEL_TAG}}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-grpo-gm${MODEL_TAG}-${NUM_GPUS}g"
    ;;
  gigpo_3user_groupmixed)
    RUN_FLAVOR="gigpo"
    USE_WARMUP=0
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-gigpo-3user-groupmixed${MODEL_TAG}}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-gigpo-gm${MODEL_TAG}-${NUM_GPUS}g"
    ;;
  warmup)
    RUN_FLAVOR="warmup_only"
    USE_WARMUP=1
    ARM_NAME="${WARMUP_ARM}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-warmup${MODEL_TAG}-${NUM_GPUS}g"
    POST_TRAIN_EVAL=0
    UNSEEN_EVAL=0
    ;;
  *) echo "ERROR: Unsupported --arm '${ARM_KIND}'" >&2; exit 2 ;;
esac

MODEL_OVRS=()
if [[ "${ACTOR_MODEL}" == "qwen3-8b" ]]; then
  case "${RUN_FLAVOR}" in
    grpo|gigpo)
      MODEL_OVRS=(
        "actor.per_episode_microbatching=true"
        "stats_logger.wandb.tags=[tau2,${RUN_FLAVOR},qwen3-8b,multi-user-${RUN_FLAVOR}]"
      )
      ;;
    *)
      MODEL_OVRS=(
        "enable_offload=true"
        "critic.offload=true"
        "actor.per_episode_microbatching=true"
        "critic.per_episode_microbatching=true"
        "stats_logger.wandb.tags=[tau2,ppo,qwen3-8b,multi-user-ppo]"
      )
      ;;
  esac
fi
MODEL_OVRS_STR=""
if (( ${#MODEL_OVRS[@]} > 0 )); then
  printf -v MODEL_OVRS_STR '%q ' "${MODEL_OVRS[@]}"
fi

EXTRA_OVRS_STR=""
if (( ${#EXTRA_OVRS[@]} > 0 )); then
  printf -v EXTRA_OVRS_STR '%q ' "${EXTRA_OVRS[@]}"
fi

CRITIC_IN_TRAIN_KEEP=99
if [[ "${ONLINE_EVAL}" -eq 0 && "${POST_TRAIN_EVAL}" -eq 1 ]]; then
  CRITIC_IN_TRAIN_KEEP=1
fi

if [[ "${PRIVILEGED}" == "auto" ]]; then
  PRIVILEGED=0
fi

if [[ "${NUM_GPUS}" -eq 4 ]]; then
  DEFAULT_NUM_CPUS=44
  if [[ "${ACTOR_MODEL}" == "qwen3-8b" && "${RUN_FLAVOR}" != "grpo" && "${RUN_FLAVOR}" != "gigpo" ]]; then
    DEFAULT_MEM_MIB=860160
  else
    DEFAULT_MEM_MIB=524288
  fi
else
  DEFAULT_NUM_CPUS=64
  if [[ "${ACTOR_MODEL}" == "qwen3-8b" && "${RUN_FLAVOR}" != "grpo" && "${RUN_FLAVOR}" != "gigpo" ]]; then
    DEFAULT_MEM_MIB=1146880
  else
    DEFAULT_MEM_MIB=786432
  fi
fi
NUM_CPUS="${NUM_CPUS:-${DEFAULT_NUM_CPUS}}"
MEM_MIB="${MEM_MIB:-${DEFAULT_MEM_MIB}}"
OFFLINE_EVAL_BOOL="true"
if [[ "${ONLINE_EVAL}" -eq 1 ]]; then
  OFFLINE_EVAL_BOOL="false"
fi

if [[ -z "${JOB_NAME}" ]]; then
  JOB_NAME="${DEFAULT_JOB_PREFIX}"
fi
JOB_NAME="${JOB_NAME:0:46}"

if [[ "${NUM_GPUS}" -eq 4 ]]; then
  POD_GPU_ROLE_BLOCK=$(cat <<'GPUEOF'
export QWEN38_27B_GPU="${FREE_ARR[0]}"
export QWEN35_4B_GPU="${FREE_ARR[0]}"
export QWEN3_4B_GPU="${FREE_ARR[0]}"
# SGLang 0.5.23 sizes each sequential process against currently-free GPU VRAM:
# 0.45 of 140G (~63G) -> 0.32 of remaining ~75G (~24G) -> 0.55 of remaining ~50G (~27.5G).
export QWEN38_27B_MEM_FRACTION=0.45
export QWEN38_27B_CONTEXT_LENGTH=65536
export QWEN38_27B_MAX_RUNNING=24
export QWEN3_4B_MEM_FRACTION=0.32
export QWEN3_4B_CONTEXT_LENGTH=65536
export QWEN3_4B_MAX_RUNNING=48
export QWEN35_4B_MEM_FRACTION=0.55
export QWEN35_4B_CONTEXT_LENGTH=65536
export QWEN35_4B_MAX_RUNNING=48
export TAU2_TRAIN_GPUS="${FREE_ARR[1]},${FREE_ARR[2]},${FREE_ARR[3]}"
EVAL_GPUS="${FREE_ARR[0]},${FREE_ARR[1]},${FREE_ARR[2]},${FREE_ARR[3]}"
echo "=== Selected 4 GPUs: users_1gpu=$QWEN38_27B_GPU train=$TAU2_TRAIN_GPUS eval_all4=$EVAL_GPUS ==="
GPUEOF
)
else
  POD_GPU_ROLE_BLOCK=$(cat <<'GPUEOF'
export QWEN38_27B_GPU="${FREE_ARR[0]}"
export QWEN3_4B_GPU="${FREE_ARR[1]}"
export QWEN35_4B_GPU="${FREE_ARR[1]}"
export TAU2_TRAIN_GPUS="${FREE_ARR[2]},${FREE_ARR[3]},${FREE_ARR[4]},${FREE_ARR[5]}"
EVAL_GPUS="${FREE_ARR[0]},${FREE_ARR[1]},${FREE_ARR[2]},${FREE_ARR[3]},${FREE_ARR[4]},${FREE_ARR[5]}"
echo "=== Selected 6 GPUs: user_27b=$QWEN38_27B_GPU user_4b=$QWEN3_4B_GPU train=$TAU2_TRAIN_GPUS eval_all6=$EVAL_GPUS ==="
GPUEOF
)
fi

POD_CMD=$(cat <<EOF
set -euo pipefail
$(rjob_emit_pod_prologue --gateway --serve-local-users)

$(rjob_emit_claim_file eval)
cleanup_all() {
  rm -f "\$CLAIM_FILE" || true
  bash "\$SERVE_LOCAL_USERS_SH" stop all || true
}
trap cleanup_all EXIT INT TERM

STUDY_ROOT="\$D/ppo-runs/user-aware-ppo"
RUN_ROOT="\$STUDY_ROOT/${ARM_NAME}"
mkdir -p "\$STUDY_ROOT" "$SEEN_OUT" "$BATCH1_OUT" "$EXTRA3_OUT" "$GLM_OUT"

echo "=== [Precheck] GPFS disk space (>= ${MIN_FREE_GIB} GiB required) ==="
df -h /root/phai-data
$(rjob_emit_gpfs_headroom_fn "${GPFS_WAIT_MAX_SEC}")
wait_for_gpfs_headroom "${MIN_FREE_GIB}"

$(rjob_emit_gpu_select "${NUM_GPUS}" eval "${PRIVILEGED}")
${POD_GPU_ROLE_BLOCK}

echo "=== [Phase 1/3] Booting 3 Seen Qwen user simulators for training (via \$SERVE_LOCAL_USERS_SH) ==="
bash "\$SERVE_LOCAL_USERS_SH" start all
bash "\$SERVE_LOCAL_USERS_SH" smoke all

export TAU2_PPO_ARTIFACT_ROOT="\$D/ppo-runs"
export TAU2_AREAL_PACK="${AREAL_PACK}"
export TAU2_ACTOR_PATH="${ACTOR_PATH}"
export SAO_ARTIFACT_ROOT="\$D/_artifacts/sao"
export HF_HUB_CACHE="\$D/_artifacts/sao/env/hf/hub"
export TAU2_DATA_DIR="\$D/datasets/tau2-data-fixed-v3/data"
export TAU2_USER_ENV_FILE="\$D/home/.config/local-user-gateway.env"
export TAU2_CHECKPOINT_EVERY="${CHECKPOINT_EVERY}"
export TAU2_CHECKPOINT_KEEP=99
export TAU2_CRITIC_CHECKPOINT_KEEP="${CRITIC_IN_TRAIN_KEEP}"
export TAU2_CHECKPOINT_KEEP_MODE=latest
export TAU2_STAGE_TO_GDRIVE=0
export TAU2_ROLLOUT_DISABLE_RADIX_CACHE=false

probe_http_models() {
  local url="\$1" key="\$2"
  python3 -I -c "import sys,urllib.request; req=urllib.request.Request(sys.argv[1].rstrip('/')+'/models', headers={'Authorization':'Bearer '+sys.argv[2]}); r=urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=5); sys.exit(0 if r.status==200 else 1)" "\$url" "\$key" >/dev/null 2>&1
}

TRAIN_JUDGE_OVRS=()
if [[ "${JUDGE_MODE}" == "external" && -n "$JUDGE_URL" ]]; then
  _jkey="\$(tr -d '[:space:]' < "$JUDGE_API_KEY_FILE" 2>/dev/null || echo EMPTY)"
  if probe_http_models "$JUDGE_URL" "\$_jkey"; then
    echo "=== Training NL_ASSERTION judge offloaded to external $JUDGE_URL ($JUDGE_MODEL) ==="
    TRAIN_JUDGE_OVRS=(
      "econfig.nl_judge_llm=openai/$JUDGE_MODEL"
      "econfig.nl_judge_llm_base_url=$JUDGE_URL"
    )
  fi
fi

PPO_TRAIN_OVRS=(
  "offline_eval_only=${OFFLINE_EVAL_BOOL}"
  "cluster.n_gpus_per_node=${AREAL_CLUSTER_GPUS}"
  "rollout.backend=${PPO_ROLLOUT_BACKEND}"
  "actor.backend=${PPO_ACTOR_BACKEND}"
  "${TRAIN_DOMAINS_OVR}"
  "${EVAL_DOMAINS_OVR}"
  "${ECONFIG_DOMAIN_OVR}"
  \${TRAIN_JUDGE_OVRS[@]+"\${TRAIN_JUDGE_OVRS[@]}"}
)
MODEL_CLI_OVRS=(${MODEL_OVRS_STR})
EXTRA_CLI_OVRS=(${EXTRA_OVRS_STR})

case "${RUN_FLAVOR}" in
  warmup_only|ua_ppo)
    WARMUP_OVRS=()
    if [[ "${USE_WARMUP}" -eq 1 ]]; then
      WARMUP_ROOT="\$STUDY_ROOT/${WARMUP_ARM}"
      WARMUP_MEM="\$WARMUP_ROOT/user_memory_state.json"
      (
        flock -x 9
        if [[ -f "\$WARMUP_MEM" ]] && find "\$WARMUP_ROOT/checkpoints" -type d -path '*/critic/epoch*globalstep*' 2>/dev/null | grep -q .; then
          echo "=== [Warmup] SKIP shared warmup (${WARMUP_ARM} already ready) ==="
        else
          echo "=== [Warmup] Running shared ${WARMUP_STEPS}-step critic warmup: ${WARMUP_ARM} (epochs=${WARMUP_EPOCHS}, bias_init=${WARMUP_BIAS_INIT}) ==="
          TAU2_PPO_CONFIG=config_multi_user_ppo.yaml \
          TAU2_TRAIN_EPOCHS="${WARMUP_EPOCHS}" \
          TAU2_CHECKPOINT_EVERY="${WARMUP_STEPS}" \
          TAU2_CHECKPOINT_KEEP=1 \
          TAU2_CRITIC_CHECKPOINT_KEEP=1 \
            bash "\$REPO/scripts/tau2/run_user_aware_ppo.sh" "${WARMUP_ARM}" formal \
              "\${PPO_TRAIN_OVRS[@]}" \
              critic_user_memory=true \
              critic_user_scenario=true \
              user_memory_enabled=true \
              num_critic_only_steps="${WARMUP_STEPS}" \
              total_train_steps="${WARMUP_STEPS}" \
              critic_head_bias_init="${WARMUP_BIAS_INIT}" \
              user_loss_agg_mode=none \
              user_grad_cosine_freq=0 \
              \${MODEL_CLI_OVRS[@]+"\${MODEL_CLI_OVRS[@]}"}
        fi
      ) 9>"\$STUDY_ROOT/.lock-${WARMUP_ARM}"

      if [[ "${RUN_FLAVOR}" != "warmup_only" ]]; then
        WARMUP_CRITIC_CKPT="\$(find "\$WARMUP_ROOT/checkpoints" -type d -path '*/critic/epoch*globalstep*' 2>/dev/null | sed -E 's/.*globalstep([0-9]+)\$/\1 &/' | sort -n | tail -1 | awk '{print \$2}')"
        if [[ -z "\$WARMUP_CRITIC_CKPT" || ! -f "\$WARMUP_MEM" ]]; then
          echo "ERROR: Warmup artifacts missing under \$WARMUP_ROOT" >&2
          exit 1
        fi
        WARMUP_OVRS=(
          "critic.path=\${WARMUP_CRITIC_CKPT}"
          "user_memory_init_path=\${WARMUP_MEM}"
        )
      fi
    fi

    if [[ "${RUN_FLAVOR}" != "warmup_only" ]]; then
      (
        flock -n 9 || { echo "ERROR: Lock held for ${ARM_NAME}" >&2; exit 1; }
        if find "\$RUN_ROOT/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
          echo "=== [Train] SKIP ${ARM_NAME} (globalstep119 already complete) ==="
        else
          echo "=== [Train] ${ARM_NAME} (domain=${DOMAIN}, model=${ACTOR_MODEL}, gpus=${NUM_GPUS}, 120 steps, warmup=${USE_WARMUP}, mode=${UA_AGG_MODE}, ckpt_every=${CHECKPOINT_EVERY}) ==="
          TAU2_PPO_CONFIG=config_multi_user_ppo.yaml \
          TAU2_TRAIN_EPOCHS="${PPO_EPOCHS}" \
            bash "\$REPO/scripts/tau2/run_user_aware_ppo.sh" "${ARM_NAME}" formal \
              "\${PPO_TRAIN_OVRS[@]}" \
              critic_user_memory="${UA_CRITIC_MEM}" \
              critic_user_scenario="${UA_CRITIC_SCENARIO}" \
              user_memory_enabled=true \
              \${WARMUP_OVRS[@]+"\${WARMUP_OVRS[@]}"} \
              num_critic_only_steps=0 \
              actor.adv_norm.mean_level="${UA_MEAN_LEVEL}" \
              actor.adv_norm.std_level="${UA_STD_LEVEL}" \
              actor.user_adv_norm="${UA_USER_ADV_NORM}" \
              user_loss_agg_mode="${UA_AGG_MODE}" \
              user_seq_min_tokens="${UA_MIN_TOK}" \
              user_turn_min_tokens="${USER_TURN_MIN_TOKENS}" \
              user_ema_len_clip_min="${USER_EMA_LEN_CLIP_MIN}" \
              user_ema_len_clip_max="${USER_EMA_LEN_CLIP_MAX}" \
              user_grad_cosine_freq="${GRAD_COS_FREQ}" \
              \${MODEL_CLI_OVRS[@]+"\${MODEL_CLI_OVRS[@]}"} \
              \${EXTRA_CLI_OVRS[@]+"\${EXTRA_CLI_OVRS[@]}"}
        fi
      ) 9>"\$STUDY_ROOT/.lock-${ARM_NAME}"
    fi
    ;;

  1user_whiten)
    (
      flock -n 9 || { echo "ERROR: Lock held for ${ARM_NAME}" >&2; exit 1; }
      if find "\$RUN_ROOT/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
        echo "=== [Train] SKIP ${ARM_NAME} (globalstep119 already complete) ==="
      else
        TAU2_PPO_CONFIG=config_user_aware_ppo.yaml \
        TAU2_TRAIN_EPOCHS="${PPO_EPOCHS}" \
          bash "\$REPO/scripts/tau2/run_user_aware_ppo.sh" "${ARM_NAME}" formal \
            "\${PPO_TRAIN_OVRS[@]}" \
            critic_user_memory=false \
            critic_user_scenario=false \
            user_memory_enabled=true \
            actor.adv_norm.mean_level=batch \
            actor.adv_norm.std_level=batch \
            user_loss_agg_mode=none \
            user_grad_cosine_freq=0 \
            \${MODEL_CLI_OVRS[@]+"\${MODEL_CLI_OVRS[@]}"} \
            \${EXTRA_CLI_OVRS[@]+"\${EXTRA_CLI_OVRS[@]}"}
      fi
    ) 9>"\$STUDY_ROOT/.lock-${ARM_NAME}"
    ;;

  3user_whiten)
    (
      flock -n 9 || { echo "ERROR: Lock held for ${ARM_NAME}" >&2; exit 1; }
      if find "\$RUN_ROOT/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
        echo "=== [Train] SKIP ${ARM_NAME} (globalstep119 already complete) ==="
      else
        TAU2_PPO_CONFIG=config_multi_user_ppo.yaml \
        TAU2_TRAIN_EPOCHS="${PPO_EPOCHS}" \
          bash "\$REPO/scripts/tau2/run_user_aware_ppo.sh" "${ARM_NAME}" formal \
            "\${PPO_TRAIN_OVRS[@]}" \
            critic_user_memory=false \
            critic_user_scenario=false \
            user_memory_enabled=true \
            actor.adv_norm.mean_level=batch \
            actor.adv_norm.std_level=batch \
            user_loss_agg_mode=none \
            user_grad_cosine_freq="${GRAD_COS_FREQ}" \
            \${MODEL_CLI_OVRS[@]+"\${MODEL_CLI_OVRS[@]}"} \
            \${EXTRA_CLI_OVRS[@]+"\${EXTRA_CLI_OVRS[@]}"}
      fi
    ) 9>"\$STUDY_ROOT/.lock-${ARM_NAME}"
    ;;

  grpo|gigpo)
    GRPO_PRESET="3user-groupmixed"
    if [[ "${RUN_FLAVOR}" == "gigpo" ]]; then
      GRPO_PRESET="gigpo-3user-groupmixed"
    fi
    (
      flock -n 9 || { echo "ERROR: Lock held for ${ARM_NAME}" >&2; exit 1; }
      if find "\$RUN_ROOT/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
        echo "=== [Train] SKIP ${ARM_NAME} (globalstep119 already complete) ==="
      else
        TAU2_GRPO_ROLLOUT_BACKEND="${GRPO_ROLLOUT_BACKEND}" \
        TAU2_GRPO_ACTOR_BACKEND="${GRPO_ACTOR_BACKEND}" \
        TAU2_TRAIN_EPOCHS="${GRPO_EPOCHS}" \
          bash "\$REPO/scripts/tau2/run_tau2_grpo.sh" "\$GRPO_PRESET" "${ARM_NAME}" "${GRPO_DOMAIN_ARG}" formal \
            "offline_eval_only=${OFFLINE_EVAL_BOOL}" \
            "cluster.n_gpus_per_node=${AREAL_CLUSTER_GPUS}" \
            user_memory_enabled=true \
            user_grad_cosine_freq="${GRAD_COS_FREQ}" \
            \${TRAIN_JUDGE_OVRS[@]+"\${TRAIN_JUDGE_OVRS[@]}"} \
            \${MODEL_CLI_OVRS[@]+"\${MODEL_CLI_OVRS[@]}"} \
            \${EXTRA_CLI_OVRS[@]+"\${EXTRA_CLI_OVRS[@]}"}
      fi
    ) 9>"\$STUDY_ROOT/.lock-${ARM_NAME}"
    ;;
esac

if [[ "${POST_TRAIN_EVAL}" -eq 0 ]]; then
  echo "=== PURE TRAINING COMPLETE (POST_TRAIN_EVAL=0): ${ARM_NAME} ==="
  exit 0
fi

echo "=== [Phase 2/3] Stopping training user servers before ${NUM_GPUS}-GPU offline Seen-3 eval & prune ==="
bash "\$SERVE_LOCAL_USERS_SH" stop all || true
sleep 5

EVAL_JUDGE_ARGS=()
if [[ "${JUDGE_MODE}" == "external" ]]; then
  _jkey="\$(tr -d '[:space:]' < "$JUDGE_API_KEY_FILE" 2>/dev/null || echo EMPTY)"
  if [[ -n "$JUDGE_URL" ]] && probe_http_models "$JUDGE_URL" "\$_jkey"; then
    EVAL_JUDGE_ARGS=(--judge-mode external --judge-url "$JUDGE_URL" --judge-model "$JUDGE_MODEL" --judge-api-key-file "$JUDGE_API_KEY_FILE")
  else
    EVAL_JUDGE_ARGS=(--judge-mode local-fp8)
  fi
elif [[ "${JUDGE_MODE}" == "local-8b" ]]; then
  EVAL_JUDGE_ARGS=(--judge-mode local-8b --judge-model "$JUDGE_MODEL")
  if [[ -n "$JUDGE_PATH" ]]; then EVAL_JUDGE_ARGS+=(--judge-path "$JUDGE_PATH"); fi
else
  EVAL_JUDGE_ARGS=(--judge-mode local-fp8)
fi

mkdir -p "\$RUN_ROOT/launch"
echo "=== [Phase 2/3] Evaluating ALL saved checkpoints of ${ARM_NAME} on Seen-3 τ²-bench (${TAU2_DOMAINS_RESOLVED}, ALL ${NUM_GPUS} GPUs: \$EVAL_GPUS) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$SEEN_OUT" \
  --arm-run-root "\$RUN_ROOT" \
  --users "qwen3-4b,qwen35-4b,qwen38-27b" \
  --tau2-domains "${TAU2_DOMAINS_RESOLVED}" \
  --gpus "\$EVAL_GPUS" \
  "\${EVAL_JUDGE_ARGS[@]}" \
  --skip-nb \
  2>&1 | tee -a "\$RUN_ROOT/launch/post_train_seen_tau2.log"

STAGE1_FINALIZE_ARGS=()
if [[ "${ARCHIVE_MODE}" != "none" ]]; then
  STAGE1_FINALIZE_ARGS=(--finalize-staging)
fi

echo "=== [Phase 2/3] Selecting Seen-3 best (${BEST_METRIC_RESOLVED}) + latest, pruning intermediate ckpts ==="
SELECTED_CKPTS="\$(
  \$REPO/.venv/bin/python -u \$REPO/scripts/eval/prune_tau2_ckpts_best_latest.py \
    --run-root "\$RUN_ROOT" \
    --tau2-out "$SEEN_OUT/tau2" \
    --best-metric "${BEST_METRIC_RESOLVED}" \
    --prune-non-best-latest \
    --prune-recover \
    \${STAGE1_FINALIZE_ARGS[@]+"\${STAGE1_FINALIZE_ARGS[@]}"} \
    --print-selected-ckpts
)"
echo "=== Selected best+latest checkpoints: \$SELECTED_CKPTS ==="

UNSEEN_NB_ARGS=(--skip-nb)
if [[ "${RUN_NB}" -eq 1 ]]; then
  UNSEEN_NB_ARGS=(--nb-parallel 18 --nb-conc 20 --nb-domains "${NB_DOMAINS}")
  echo "=== [Phase 3a/3] Evaluating retained best+latest on Seen-3 AgentNoiseBench (${NB_DOMAINS}, ms200, ${NUM_GPUS} GPUs: \$EVAL_GPUS) ==="
  \$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
    --out-root "$SEEN_OUT" \
    --arm-run-root "\$RUN_ROOT" \
    --ckpts "\$SELECTED_CKPTS" \
    --users "qwen3-4b,qwen35-4b,qwen38-27b" \
    --gpus "\$EVAL_GPUS" \
    "\${EVAL_JUDGE_ARGS[@]}" \
    --skip-tau2 \
    --nb-parallel 18 \
    --nb-conc 20 \
    --nb-domains "${NB_DOMAINS}" \
    2>&1 | tee -a "\$RUN_ROOT/launch/post_train_seen_nb.log"
fi

if [[ "${UNSEEN_EVAL}" -eq 1 ]]; then
  echo "=== [Phase 3/3] Evaluating retained best+latest on ALL 4 Unseen users in 1 pass (${TAU2_DOMAINS_RESOLVED}, ALL ${NUM_GPUS} GPUs: \$EVAL_GPUS, run_nb=${RUN_NB}) ==="
  \$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
    --out-root "$BATCH1_OUT" \
    --arm-run-root "\$RUN_ROOT" \
    --ckpts "\$SELECTED_CKPTS" \
    --users "ministral-3-3b,gemma-4-e4b,gemma-4-12b,glm-4.7-flash" \
    --tau2-domains "${TAU2_DOMAINS_RESOLVED}" \
    --user-max-tokens-map "glm-4.7-flash:512" \
    --user-out-roots "ministral-3-3b=$BATCH1_OUT,gemma-4-e4b=$BATCH1_OUT,gemma-4-12b=$EXTRA3_OUT,glm-4.7-flash=$GLM_OUT" \
    --summary-json "\$RUN_ROOT/unseen_eval_summary.json" \
    --archive-mode "${EVAL_ARCHIVE_MODE}" \
    --gpus "\$EVAL_GPUS" \
    "\${EVAL_JUDGE_ARGS[@]}" \
    "\${UNSEEN_NB_ARGS[@]}" \
    2>&1 | tee -a "\$RUN_ROOT/launch/post_train_unseen4_${NUM_GPUS}gpu.log"
elif [[ "${ARCHIVE_MODE}" == "move_inplace" && -f "\$REPO/scripts/ailab/checkpoint_stage_sweeper.sh" ]]; then
  echo "=== [Archive] Queueing Google Drive MOVE_INPLACE offload for retained best+latest checkpoints ==="
  PPO_RUNS_ROOT="\$D/ppo-runs" \
  STAGING_ROOT="\$D/ppo-runs/_gdrive_staging" \
  CHECKPOINT_KEEP=2 \
  CHECKPOINT_KEEP_MODE=best_latest \
  REQUIRE_EVAL_EVIDENCE=0 \
    bash "\$REPO/scripts/ailab/checkpoint_stage_sweeper.sh" finalize-move "\$RUN_ROOT" || true
fi

echo "=== ALL τ² TRAIN + SEEN-3 PRUNE + UNSEEN-4 ${NUM_GPUS}-GPU EVAL STAGES COMPLETE: ${ARM_NAME} ==="
EOF
)

rjob_build_submit_args \
  "$JOB_NAME" "$NUM_GPUS" "$NUM_CPUS" "$MEM_MIB" "$PRIORITY" "$PRIVILEGED" "$NODE_TAG"

echo "[PLAN] tau2 train: domain=${DOMAIN} model=${ACTOR_MODEL} gpus=${NUM_GPUS} arm=${ARM_KIND} (${ARM_NAME}) warmup=${USE_WARMUP} ckpt_every=${CHECKPOINT_EVERY} best_metric=${BEST_METRIC_RESOLVED} min_free_gib=${MIN_FREE_GIB} archive=${ARCHIVE_MODE} online_eval=${ONLINE_EVAL} post_eval_prune=${POST_TRAIN_EVAL} unseen_eval=${UNSEEN_EVAL} run_nb=${RUN_NB} judge_mode=${JUDGE_MODE} priority=${PRIORITY} node_tag=${NODE_TAG:-<any>}"
rjob_exec_pod "$DO_SUBMIT" "$POD_CMD"
