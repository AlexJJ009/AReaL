#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Submit 4-GPU H200 ColBench-Backend Online PPO / UA-PPO RJobs at priority=2.
#
# Physical 4-GPU layout inside each pod (no --privileged by default so TWO 4-GPU P2 jobs
# can run side-by-side in parallel on a single 8xH200 node over the weekend!):
#   GPU 0 (FREE_ARR[0])       : 3 Qwen user simulators (:23000/:23001/:23002) +
#                               dedicated Async Eval Policy SGLang server (:30090, mem=0.16)
#                               -> evaluates ALL 3 Seen users x 1,000 test tasks every 10 steps
#                                  in the background with 0% pause on GPUs 1..3!
#   GPU 1..3 (FREE_ARR[1..3]) : AReaL 3-GPU PPO (1 SGLang rollout w/ L1 RadixCache +
#                               2 colocated FSDP2 Actor/Critic)
#
# Modes:
#   # Submit 3 independent P2 4-GPU RJobs (can run 2-at-a-time on 8xH200!):
#   ./scripts/colbench/submit_colbench_4gpu_rjob.sh --submit-3jobs [--submit]
#
#   # Submit a single specific arm as its own P2 4-GPU RJob:
#   ./scripts/colbench/submit_colbench_4gpu_rjob.sh --arm uacritic_userseq128 [--submit]
#   ./scripts/colbench/submit_colbench_4gpu_rjob.sh --arm 3user_whiten [--submit]
#   ./scripts/colbench/submit_colbench_4gpu_rjob.sh --arm 1user_whiten [--submit]
#
#   # Or pack all 3 arms sequentially into one 4-GPU RJob (default --arm all):
#   ./scripts/colbench/submit_colbench_4gpu_rjob.sh [--arm all] [--submit]
#
# Default mode runs `rjob submit --dry-run True`; pass `--submit` only after user approval.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../ailab/rjob_primitives.sh
source "${REPO_ROOT}/scripts/ailab/rjob_primitives.sh"

DO_SUBMIT=0
TARGET_ARM="all"
SUBMIT_3JOBS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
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
    --priority)
      PRIORITY="$2"
      shift 2
      ;;
    --node-tag)
      NODE_TAG="$2"
      shift 2
      ;;
    --checkpoint-every)
      CHECKPOINT_EVERY="$2"
      shift 2
      ;;
    --checkpoint-keep)
      CHECKPOINT_KEEP="$2"
      shift 2
      ;;
    --job-name)
      JOB_NAME="$2"
      shift 2
      ;;
    --submit-3jobs)
      SUBMIT_3JOBS=1
      shift
      ;;
    --post-eval-archive-mode)
      POST_EVAL_ARCHIVE_MODE="$2"
      shift 2
      ;;
    *)
      echo "Usage: $0 [--arm all|custom|gigpo_3user_groupmixed|grpo_3user_groupmixed|grpo_3user_promptfixed|grpo_1user_27b|3user_whiten_w20|warmup_blind|uacritic_3arms|uacritic_turn_2arms|uacritic_userwhiten_2arms|1user_whiten|uacritic_userseq128|uacritic_emalen|uacritic_bal|uacritic_turn_mean|uacritic_turn_sqrt|uacritic_userwhiten_bal|uacritic_userwhiten_turn_mean|uacritic_userwhiten_turn_sqrt|3user_whiten|warmup|*_nowarm] [--submit-3jobs] [--dry-run|--submit]" >&2
      exit 2
      ;;
  esac
done

if [[ "${SUBMIT_3JOBS}" -eq 1 ]]; then
  SUB_FLAG="--dry-run"
  if [[ "${DO_SUBMIT}" -eq 1 ]]; then
    SUB_FLAG="--submit"
  fi
  for arm_choice in uacritic_userseq128 3user_whiten 1user_whiten; do
    echo ">>> Dispatching independent P2 4-GPU RJob for arm=${arm_choice} (${SUB_FLAG}) <<<"
    bash "$0" --arm "${arm_choice}" "${SUB_FLAG}"
  done
  exit 0
fi

COLBENCH_ACTOR_MODEL="${COLBENCH_ACTOR_MODEL:-qwen3-4b}"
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
    echo "ERROR: --actor-model / COLBENCH_ACTOR_MODEL must be qwen3-4b|qwen3-8b (got ${COLBENCH_ACTOR_MODEL})" >&2
    exit 2
    ;;
esac

PRIORITY="${PRIORITY:-2}"
NODE_TAG="${NODE_TAG:-}"
case "${NODE_TAG}" in
  auto) NODE_TAG="" ;;
  0111) NODE_TAG="node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn" ;;
  1745) NODE_TAG="node/gpu-lg-cmc-h-h200-1745.host.h.pjlab.org.cn" ;;
esac
NUM_GPUS=4
NUM_CPUS="${NUM_CPUS:-32}"
if [[ "${COLBENCH_ACTOR_MODEL}" == "qwen3-8b" ]]; then
  MEM_MIB="${MEM_MIB:-524288}"
else
  MEM_MIB="${MEM_MIB:-393216}"
fi
PRIVILEGED="${PRIVILEGED:-0}"
if [[ "${PRIVILEGED}" == "auto" ]]; then
  # Default to non-privileged (Volcano device-plugin GPU isolation) so pods never
  # expose all 8 host GPUs or collide with sibling jobs on shared nodes.
  PRIVILEGED=0
fi

WARMUP_STEPS="${WARMUP_STEPS:-20}"
USE_WARMUP="${USE_WARMUP:-1}"
BASE_TARGET_ARM="${TARGET_ARM}"
if [[ "${TARGET_ARM}" == *_nowarm ]]; then
  USE_WARMUP=0
  BASE_TARGET_ARM="${TARGET_ARM%_nowarm}"
fi
if [[ "${USE_WARMUP}" -eq 1 ]]; then
  WARM_TAG="w${WARMUP_STEPS}mem"
else
  WARM_TAG="nowarm"
fi
TRAIN_STEPS="${TRAIN_STEPS:-160}"
if [[ -z "${TRAIN_EPOCHS:-}" ]]; then
  if [[ "${BASE_TARGET_ARM}" == grpo_* || "${BASE_TARGET_ARM}" == gigpo_* ]]; then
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
  1|true|True) REQUIRE_ANSWER_FORMAT=1; FMT_TAG="-fmt" ;;
  0|false|False) REQUIRE_ANSWER_FORMAT=0; FMT_TAG="" ;;
  *) echo "ERROR: REQUIRE_ANSWER_FORMAT must be 0|1 (got ${REQUIRE_ANSWER_FORMAT})" >&2; exit 2 ;;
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
ONLINE_EVAL_ENABLED="${ONLINE_EVAL_ENABLED:-0}"
POST_TRAIN_EVAL_PRUNE="${POST_TRAIN_EVAL_PRUNE:-1}"
POST_TRAIN_UNSEEN_EVAL="${POST_TRAIN_UNSEEN_EVAL:-1}"
POST_EVAL_ARCHIVE_MODE="${POST_EVAL_ARCHIVE_MODE:-move}"
case "${POST_EVAL_ARCHIVE_MODE}" in
  move|copy_only|none) ;;
  *)
    echo "ERROR: --post-eval-archive-mode must be move|copy_only|none (got ${POST_EVAL_ARCHIVE_MODE})" >&2
    exit 2
    ;;
esac
POST_TRAIN_UNSEEN_POOL="${POST_TRAIN_UNSEEN_POOL:-auto}"
EVAL_BEST_METRIC="${EVAL_BEST_METRIC:-auto}"
PER_GPU_EVAL_CONCURRENCY="${PER_GPU_EVAL_CONCURRENCY:-160}"
STAGE2_EVAL_CONCURRENCY="${STAGE2_EVAL_CONCURRENCY:-192}"
MIN_FREE_GIB="${MIN_FREE_GIB:-45}"
EXPECTED_CKPTS=$(( (TRAIN_STEPS + CHECKPOINT_EVERY - 1) / CHECKPOINT_EVERY ))
if [[ "${BASE_TARGET_ARM}" == grpo_* || "${BASE_TARGET_ARM}" == gigpo_* ]]; then
  # GRPO has no Critic checkpoint saves.
  AUTO_BETWEEN_GIB=$(( EXPECTED_CKPTS * CKPT_GIB_EST + 16 ))
  if (( AUTO_BETWEEN_GIB < 75 )); then
    AUTO_BETWEEN_GIB=75
  fi
else
  AUTO_BETWEEN_GIB=$(( EXPECTED_CKPTS * CKPT_GIB_EST + 26 ))
  if [[ "${COLBENCH_ACTOR_MODEL}" != "qwen3-8b" ]] && (( AUTO_BETWEEN_GIB < 140 )); then
    AUTO_BETWEEN_GIB=140
  elif (( AUTO_BETWEEN_GIB < 90 )); then
    AUTO_BETWEEN_GIB=90
  fi
fi
BETWEEN_ARM_MIN_FREE_GIB="${BETWEEN_ARM_MIN_FREE_GIB:-${AUTO_BETWEEN_GIB}}"
GPFS_WAIT_MAX_SEC="${GPFS_WAIT_MAX_SEC:-14400}"
FINAL_GLOBALSTEP="$(( TRAIN_STEPS - 1 ))"

WARMUP_ARM="${WARMUP_ARM:-warmup-uacritic-3user-colbench-s${WARMUP_STEPS}${FMT_TAG}${MODEL_TAG}}"
BLIND_WARMUP_ARM="${BLIND_WARMUP_ARM:-warmup-blind-3user-colbench-s${WARMUP_STEPS}${FMT_TAG}${MODEL_TAG}}"
ARM_1USER="${ARM_1USER:-colbench-base-1user-27b-whiten${SUFFIX_TAG}}"
ARM_UASEQ="${ARM_UASEQ:-colbench-m1-uacritic-userseq${USER_SEQ_MIN_TOKENS}-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UABAL="${ARM_UABAL:-colbench-m1-uacritic-bal-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UAEMA="${ARM_UAEMA:-colbench-m1-uacritic-emalen-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UATURNMEAN="${ARM_UATURNMEAN:-colbench-m1-uacritic-turnmean${USER_TURN_MIN_TOKENS}-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UATURNSQRT="${ARM_UATURNSQRT:-colbench-m1-uacritic-turnsqrt${USER_TURN_MIN_TOKENS}-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UAUSERWHITENBAL="${ARM_UAUSERWHITENBAL:-colbench-m1-uacritic-userwhiten-bal-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UAUSERWHITENTURNMEAN="${ARM_UAUSERWHITENTURNMEAN:-colbench-m1-uacritic-userwhiten-turnmean${USER_TURN_MIN_TOKENS}-${WARM_TAG}${SUFFIX_TAG}}"
ARM_UAUSERWHITENTURNSQRT="${ARM_UAUSERWHITENTURNSQRT:-colbench-m1-uacritic-userwhiten-turnsqrt${USER_TURN_MIN_TOKENS}-${WARM_TAG}${SUFFIX_TAG}}"
ARM_3USER="${ARM_3USER:-colbench-base-3user-whiten${SUFFIX_TAG}}"
ARM_3USER_W20="${ARM_3USER_W20:-colbench-base-3user-whiten-w${WARMUP_STEPS}${SUFFIX_TAG}}"
ARM_GRPO_3USER_GM="${ARM_GRPO_3USER_GM:-colbench-grpo-3user-groupmixed${SUFFIX_TAG}}"
ARM_GRPO_3USER_PF="${ARM_GRPO_3USER_PF:-colbench-grpo-3user-promptfixed${SUFFIX_TAG}}"
ARM_GRPO_1USER="${ARM_GRPO_1USER:-colbench-grpo-1user-27b${SUFFIX_TAG}}"
ARM_CUSTOM="${ARM_CUSTOM:-}"

COLBENCH_USERS="${COLBENCH_USERS:-3user}"
COLBENCH_CRITIC_MEM="${COLBENCH_CRITIC_MEM:-1}"
COLBENCH_CRITIC_SCENARIO="${COLBENCH_CRITIC_SCENARIO:-0}"
COLBENCH_ADV_NORM="${COLBENCH_ADV_NORM:-std_only}"
COLBENCH_LOSS_AGG="${COLBENCH_LOSS_AGG:-none}"
WARMUP_KIND="${WARMUP_KIND:-auto}"
COLBENCH_ARM_NAME="${COLBENCH_ARM_NAME:-}"
EXTRA_OVRS_B64="${EXTRA_OVRS_B64:-}"

RUN_WARMUP_ONLY=0
RUN_BLIND_WARMUP_ONLY=0
RUN_NEEDS_BLIND_WARMUP=0
RUN_NEEDS_UACRITIC_WARMUP=0
RUN_3USER_WHITEN_W20=0
RUN_GRPO_3USER_GM=0
GM_PRESET=3user-groupmixed
GM_ARM="$ARM_GRPO_3USER_GM"
RUN_GRPO_3USER_PF=0
RUN_GRPO_1USER=0
RUN_CUSTOM=0
RUN_UACRITIC_BAL=0
RUN_UACRITIC_EMALEN=0
RUN_UACRITIC_TURNMEAN=0
RUN_UACRITIC_TURNSQRT=0
RUN_UACRITIC_USERWHITEN_BAL=0
RUN_UACRITIC_USERWHITEN_TURNMEAN=0
RUN_UACRITIC_USERWHITEN_TURNSQRT=0
case "${BASE_TARGET_ARM}" in
  all)
    RUN_1USER_WHITEN="${RUN_1USER_WHITEN:-1}"
    RUN_UACRITIC_USERSEQ="${RUN_UACRITIC_USERSEQ:-1}"
    RUN_3USER_WHITEN="${RUN_3USER_WHITEN:-1}"
    DEFAULT_JOB_NAME="lgx-colbench-ppo-suite-4gpu"
    ;;
  uacritic_3arms)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_EMALEN=1
    RUN_UACRITIC_USERSEQ=1
    RUN_UACRITIC_BAL=1
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-uacritic-3arms-4gpu"
    ;;
  uacritic_userseq128|user_seq)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=1
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-uacritic-4gpu"
    ;;
  uacritic_emalen|user_ema_len)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_UACRITIC_EMALEN=1
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-uacritic-emalen-4gpu"
    ;;
  uacritic_bal|bal)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_UACRITIC_BAL=1
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-uacritic-bal-4gpu"
    ;;
  uacritic_turn_mean|turn_mean)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_UACRITIC_TURNMEAN=1
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-uacritic-turnmean-4gpu"
    ;;
  uacritic_turn_sqrt|turn_sqrt)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_UACRITIC_TURNSQRT=1
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-uacritic-turnsqrt-4gpu"
    ;;
  uacritic_turn_2arms)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_UACRITIC_TURNMEAN=1
    RUN_UACRITIC_TURNSQRT=1
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-uacritic-turn2arms-4gpu"
    ;;
  uacritic_userwhiten_bal|userwhiten_bal)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_UACRITIC_USERWHITEN_BAL=1
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-uacritic-uwbal-4gpu"
    ;;
  uacritic_userwhiten_turn_mean|userwhiten_turn_mean)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_UACRITIC_USERWHITEN_TURNMEAN=1
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-uacritic-uwtmean-4gpu"
    ;;
  uacritic_userwhiten_turn_sqrt|userwhiten_turn_sqrt)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_UACRITIC_USERWHITEN_TURNSQRT=1
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-uacritic-uwtsqrt-4gpu"
    ;;
  uacritic_userwhiten_2arms)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_UACRITIC_USERWHITEN_BAL=1
    RUN_UACRITIC_USERWHITEN_TURNMEAN=1
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-uacritic-uw2arms-4gpu"
    ;;
  3user_whiten)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_3USER_WHITEN=1
    DEFAULT_JOB_NAME="lgx-colbench-3user-whiten-4gpu"
    ;;
  3user_whiten_w20)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_3USER_WHITEN=0
    RUN_3USER_WHITEN_W20=1
    RUN_NEEDS_BLIND_WARMUP=1
    USE_WARMUP=1
    DEFAULT_JOB_NAME="lgx-colbench-3user-whiten-w20-4gpu"
    ;;
  gigpo_3user_groupmixed|grpo_3user_groupmixed|3user_groupmixed)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_3USER_WHITEN=0
    RUN_GRPO_3USER_GM=1
    USE_WARMUP=0
    DEFAULT_JOB_NAME="lgx-colbench-grpo-3user-gm-4gpu"
    if [[ "$BASE_TARGET_ARM" == gigpo_3user_groupmixed ]]; then
      if [[ "$REQUIRE_ANSWER_FORMAT" != 1 || "$REWARD_MODE" != pass_frac ]]; then
        echo "ERROR: GiGPO requires format-gated pass_frac" >&2
        exit 2
      fi
      GM_PRESET=gigpo_3user_groupmixed
      GM_ARM="colbench-gigpo-3user-groupmixed${SUFFIX_TAG}"
      DEFAULT_JOB_NAME="lgx-colbench-gigpo-3user-gm-4gpu"
    fi
    ;;
  grpo_3user_promptfixed|3user_promptfixed)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_3USER_WHITEN=0
    RUN_GRPO_3USER_PF=1
    USE_WARMUP=0
    DEFAULT_JOB_NAME="lgx-colbench-grpo-3user-pf-4gpu"
    ;;
  grpo_1user_27b)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_3USER_WHITEN=0
    RUN_GRPO_1USER=1
    USE_WARMUP=0
    DEFAULT_JOB_NAME="lgx-colbench-grpo-1user-27b-4gpu"
    ;;
  warmup_blind)
    RUN_BLIND_WARMUP_ONLY=1
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-warmup-blind-4gpu"
    ;;
  custom)
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_3USER_WHITEN=0
    RUN_CUSTOM=1
    case "${COLBENCH_CRITIC_MEM}" in
      1|true) _C_CTAG="uacritic"; _C_CMEM_BOOL="true" ;;
      0|false) _C_CTAG="blind"; _C_CMEM_BOOL="false" ;;
      *) echo "ERROR: COLBENCH_CRITIC_MEM must be 0|1" >&2; exit 2 ;;
    esac
    if [[ "${COLBENCH_CRITIC_SCENARIO}" == "1" || "${COLBENCH_CRITIC_SCENARIO}" == "true" ]]; then
      _C_CTAG="${_C_CTAG}scen"
    fi
    case "${COLBENCH_ADV_NORM}" in
      batch_whiten|whiten) _C_ATAG="whiten" ;;
      std_only|uncentered) _C_ATAG="stdonly" ;;
      user_whiten|user_center|per_user) _C_ATAG="userwhiten" ;;
      *) echo "ERROR: COLBENCH_ADV_NORM must be batch_whiten|std_only|user_whiten" >&2; exit 2 ;;
    esac
    _EFF_WKIND="${WARMUP_KIND}"
    if [[ "${_EFF_WKIND}" == "auto" ]]; then
      if [[ "${USE_WARMUP}" -eq 0 ]]; then
        _EFF_WKIND="none"
      elif [[ "${_C_CMEM_BOOL}" == "true" ]]; then
        _EFF_WKIND="uacritic"
      else
        _EFF_WKIND="blind"
      fi
    fi
    case "${_EFF_WKIND}" in
      none|0) USE_WARMUP=0; _C_WTAG="nowarm" ;;
      uacritic|1) USE_WARMUP=1; RUN_NEEDS_UACRITIC_WARMUP=1; _C_WTAG="w${WARMUP_STEPS}mem" ;;
      blind) USE_WARMUP=1; RUN_NEEDS_BLIND_WARMUP=1; _C_WTAG="w${WARMUP_STEPS}" ;;
      *) echo "ERROR: WARMUP_KIND must be none|uacritic|blind|auto" >&2; exit 2 ;;
    esac
    WARMUP_KIND="${_EFF_WKIND}"
    ARM_CUSTOM="${COLBENCH_ARM_NAME:-colbench-${COLBENCH_USERS}-${_C_CTAG}-${_C_ATAG}-${COLBENCH_LOSS_AGG//_/}-${_C_WTAG}${SUFFIX_TAG}}"
    COLBENCH_ARM_NAME="${ARM_CUSTOM}"
    DEFAULT_JOB_NAME="lgx-cb-${_C_CTAG:0:4}-${_C_ATAG:0:4}-${COLBENCH_LOSS_AGG//_/}-${_C_WTAG}${SUFFIX_TAG}-4gpu"
    DEFAULT_JOB_NAME="${DEFAULT_JOB_NAME:0:46}"
    DEFAULT_JOB_NAME="${DEFAULT_JOB_NAME%-}"
    ;;
  1user_whiten)
    RUN_1USER_WHITEN=1
    RUN_UACRITIC_USERSEQ=0
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-1user-whiten-4gpu"
    ;;
  warmup)
    RUN_WARMUP_ONLY=1
    RUN_1USER_WHITEN=0
    RUN_UACRITIC_USERSEQ=0
    RUN_3USER_WHITEN=0
    DEFAULT_JOB_NAME="lgx-colbench-warmup-4gpu"
    ;;
  *)
    echo "Unknown --arm '${TARGET_ARM}' (expected all|custom|3user_whiten_w20|warmup_blind|uacritic_3arms|uacritic_turn_2arms|uacritic_userwhiten_2arms|1user_whiten|uacritic_userseq128|uacritic_emalen|uacritic_bal|uacritic_turn_mean|uacritic_turn_sqrt|uacritic_userwhiten_bal|uacritic_userwhiten_turn_mean|uacritic_userwhiten_turn_sqrt|3user_whiten|warmup|*_nowarm)" >&2
    exit 2
    ;;
esac

if [[ "${USE_WARMUP}" -eq 0 && "${RUN_WARMUP_ONLY}" -eq 0 && "${RUN_BLIND_WARMUP_ONLY}" -eq 0 && "${RUN_CUSTOM}" -eq 0 && "${RUN_GRPO_3USER_GM}" -eq 0 && "${RUN_GRPO_3USER_PF}" -eq 0 && "${RUN_GRPO_1USER}" -eq 0 ]]; then
  DEFAULT_JOB_NAME="${DEFAULT_JOB_NAME%-4gpu}-nw-4gpu"
fi
if [[ -n "${SUFFIX_TAG}" && "${RUN_WARMUP_ONLY}" -eq 0 && "${RUN_BLIND_WARMUP_ONLY}" -eq 0 && "${RUN_CUSTOM}" -eq 0 ]]; then
  DEFAULT_JOB_NAME="${DEFAULT_JOB_NAME%-4gpu}${SUFFIX_TAG}-4gpu"
fi
DEFAULT_JOB_NAME="${DEFAULT_JOB_NAME:0:46}"
DEFAULT_JOB_NAME="${DEFAULT_JOB_NAME%-}"
JOB_NAME="${JOB_NAME:-${DEFAULT_JOB_NAME}}"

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
  COLBENCH_WITH_ASYNC_EVAL="${ONLINE_EVAL_ENABLED}" bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" stop all || true
}
trap cleanup_users EXIT INT TERM

$(rjob_emit_gpu_select "${NUM_GPUS}" colbench "${PRIVILEGED}")
export COLBENCH_USER_GPU="\${FREE_ARR[0]}"
TRAIN_3_GPUS="\${FREE_ARR[1]},\${FREE_ARR[2]},\${FREE_ARR[3]}"
echo "=== Selected 4 GPUs: gpu0_users_and_async_eval=\$COLBENCH_USER_GPU areal_3gpus=\$TRAIN_3_GPUS ==="

echo "=== [Precheck] GPFS disk space ==="
df -h /root/phai-data
# Fast-fail before booting the user servers: the first arm's
# wait_for_gpfs_headroom runs after they are up and would otherwise hold a
# 4-GPU pod for up to GPFS_WAIT_MAX_SEC on a disk that is already full.
_avail_gib="\$(df -BG --output=avail /root/phai-data | tail -n 1 | tr -dc '0-9')"
if [[ "\$_avail_gib" =~ ^[0-9]+$ ]] && (( _avail_gib < $MIN_FREE_GIB )); then
  echo "ERROR: GPFS /root/phai-data only has \${_avail_gib} GiB free (< ${MIN_FREE_GIB} GiB required)." >&2
  exit 1
fi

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
    if [[ "$ONLINE_EVAL_ENABLED" -eq 1 ]]; then
      echo "=== [Seen-1 User] Booting dedicated Qwen3.8-27B (mem=0.58) + Async Eval Policy on GPU \$COLBENCH_USER_GPU ==="
      COLBENCH_WITH_ASYNC_EVAL=0 \
      QWEN38_27B_GPU="\$COLBENCH_USER_GPU" \
      QWEN38_27B_MEM_FRACTION=0.58 \
      QWEN38_27B_MAX_RUNNING=128 \
        bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start qwen38-27b
      COLBENCH_WITH_ASYNC_EVAL=1 \
        bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start eval-policy
      COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" smoke qwen38-27b
      COLBENCH_WITH_ASYNC_EVAL=1 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" smoke eval-policy
    else
      echo "=== [Seen-1 User] Booting dedicated Qwen3.8-27B SOLO (mem=0.85, max_running=192) on GPU \$COLBENCH_USER_GPU ==="
      COLBENCH_WITH_ASYNC_EVAL=0 \
      QWEN38_27B_GPU="\$COLBENCH_USER_GPU" \
      QWEN38_27B_MEM_FRACTION=0.85 \
      QWEN38_27B_MAX_RUNNING=192 \
        bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start qwen38-27b
      COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" smoke qwen38-27b
    fi
  else
    if [[ "$ONLINE_EVAL_ENABLED" -eq 1 ]]; then
      echo "=== [Seen Users] Booting 3 Qwen users + Dedicated Async Eval Policy Server on GPU \$COLBENCH_USER_GPU ==="
      COLBENCH_WITH_ASYNC_EVAL=1 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start all
      COLBENCH_WITH_ASYNC_EVAL=1 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" smoke all
    else
      echo "=== [Seen Users] Booting 3 Qwen users ONLY (rebalanced 0.48/0.26/0.14 for Mamba pool) on GPU \$COLBENCH_USER_GPU ==="
      COLBENCH_WITH_ASYNC_EVAL=0 \
      COLBENCH_USER_MAX_RUNNING=128 \
      QWEN38_27B_MEM_FRACTION=0.48 \
      QWEN35_4B_MEM_FRACTION=0.26 \
      QWEN3_4B_MEM_FRACTION=0.14 \
        bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start all
      COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" smoke all
    fi
  fi
  SEEN_USERS_RUNNING=1
  SEEN_USERS_MODE="\$req_mode"
}
stop_seen_users() {
  COLBENCH_WITH_ASYNC_EVAL="${ONLINE_EVAL_ENABLED}" bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" stop all || true
  SEEN_USERS_RUNNING=0
  SEEN_USERS_MODE=""
  sleep 5
}

STUDY_ROOT="\$D/ppo-runs/colbench-user-aware-ppo"
mkdir -p "\$STUDY_ROOT"

$(rjob_emit_gpfs_headroom_fn "$GPFS_WAIT_MAX_SEC" "GDrive offload")

eval_and_prune_arm() {
  local arm_root="\$1"
  local arm_users_mode="\${2:-3user}"
  local arm_best_metric="$EVAL_BEST_METRIC"
  local arm_unseen_pool="$POST_TRAIN_UNSEEN_POOL"
  local -a arm_seen_args=()
  if [[ "\$arm_users_mode" == "1user" ]]; then
    arm_seen_args=(--seen-users qwen38-27b)
    if [[ -z "\$arm_best_metric" || "\$arm_best_metric" == "auto" ]]; then
      arm_best_metric="eval/qwen38-27b/pass_frac"
    fi
    if [[ -z "\$arm_unseen_pool" || "\$arm_unseen_pool" == "auto" ]]; then
      arm_unseen_pool="unseen7"
    fi
  else
    if [[ -z "\$arm_best_metric" || "\$arm_best_metric" == "auto" ]]; then
      arm_best_metric="eval/reward_mean"
    fi
    if [[ -z "\$arm_unseen_pool" || "\$arm_unseen_pool" == "auto" ]]; then
      arm_unseen_pool="unseen5"
    fi
  fi
  if [[ "$POST_TRAIN_EVAL_PRUNE" -ne 1 ]]; then
    return 0
  fi
  if [[ -f "\${arm_root}/eval_curve_summary.json" ]] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('require_answer_format', False) is bool($REQUIRE_ANSWER_FORMAT) and (d.get('latest_checkpoint') or {}).get('global_step', -1) >= int(sys.argv[2]) else 1)" "\${arm_root}/eval_curve_summary.json" "$FINAL_GLOBALSTEP" 2>/dev/null; then
    if [[ "$POST_TRAIN_UNSEEN_EVAL" -eq 0 ]]; then
      echo "=== [Post-Train Eval] SKIP \${arm_root} (Stage-1 Seen summary already complete) ==="
      return 0
    fi
    if [[ -f "\${arm_root}/unseen_eval_summary.json" ]] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('require_answer_format', False) is bool($REQUIRE_ANSWER_FORMAT) and d.get('complete') else 1)" "\${arm_root}/unseen_eval_summary.json" 2>/dev/null; then
      echo "=== [Post-Train Eval] SKIP \${arm_root} (Stage-1 Seen + Stage-2 Unseen already complete) ==="
      return 0
    fi
  fi
  echo "=== [Post-Train Fast Eval (mode=\${arm_users_mode}, best_metric=\${arm_best_metric}, unseen_pool=\${arm_unseen_pool})] \${arm_root} ==="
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

  # Boot 1 dedicated full-GPU Policy server on FREE_ARR[3] (:30091, mem=0.82, bs=192)
  # AND Seen user server(s) (1user -> dedicated Qwen3.8-27B on FREE_ARR[0]; 3user -> 3 dedicated GPUs FREE_ARR[0..2]).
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
      echo "[post-eval policy-:\${_port} on GPU \${FREE_ARR[3]}] healthy"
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
    echo "=== [Post-Train Stage-2 Unseen Eval (3-User-GPU Parallel, \${arm_unseen_pool}) on best+latest] \${arm_root} ==="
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

TRAIN_STAGE_TO_GDRIVE=1
PRUNE_CRITIC_DURING_TRAIN="${PRUNE_CRITIC_DURING_TRAIN:-0}"
if [[ "$POST_TRAIN_EVAL_PRUNE" -eq 1 && "$ONLINE_EVAL_ENABLED" -eq 0 ]]; then
  TRAIN_STAGE_TO_GDRIVE=0
  PRUNE_CRITIC_DURING_TRAIN="${PRUNE_CRITIC_DURING_TRAIN_OVERRIDE:-1}"
fi

COMMON_ENV=(
  CUDA_DEVICE_ORDER=PCI_BUS_ID
  COLBENCH_PPO_ARTIFACT_ROOT="\$D/ppo-runs"
  COLBENCH_STUDY_NAME=colbench-user-aware-ppo
  COLBENCH_ACTOR_MODEL="$COLBENCH_ACTOR_MODEL"
  COLBENCH_TRAIN_GPUS="\$TRAIN_3_GPUS"
  ONLINE_EVAL_ENABLED="$ONLINE_EVAL_ENABLED"
  USE_WARMUP="$USE_WARMUP"
  WARMUP_STEPS="$WARMUP_STEPS"
  TRAIN_STEPS="$TRAIN_STEPS"
  TRAIN_EPOCHS="$TRAIN_EPOCHS"
  REWARD_MODE="$REWARD_MODE"
  REQUIRE_ANSWER_FORMAT="$REQUIRE_ANSWER_FORMAT"
  USER_SEQ_MIN_TOKENS="$USER_SEQ_MIN_TOKENS"
  USER_TURN_MIN_TOKENS="$USER_TURN_MIN_TOKENS"
  USER_EMA_LEN_CLIP_MIN="$USER_EMA_LEN_CLIP_MIN"
  USER_EMA_LEN_CLIP_MAX="$USER_EMA_LEN_CLIP_MAX"
  GRAD_COS_FREQ="$GRAD_COS_FREQ"
  CHECKPOINT_EVERY="$CHECKPOINT_EVERY"
  EVAL_EVERY="$EVAL_EVERY"
  CHECKPOINT_KEEP="$CHECKPOINT_KEEP"
  WARMUP_ARM="$WARMUP_ARM"
  BLIND_WARMUP_ARM="$BLIND_WARMUP_ARM"
  ARM_1USER="$ARM_1USER"
  ARM_UASEQ="$ARM_UASEQ"
  ARM_UABAL="$ARM_UABAL"
  ARM_UAEMA="$ARM_UAEMA"
  ARM_UATURNMEAN="$ARM_UATURNMEAN"
  ARM_UATURNSQRT="$ARM_UATURNSQRT"
  ARM_UAUSERWHITENBAL="$ARM_UAUSERWHITENBAL"
  ARM_UAUSERWHITENTURNMEAN="$ARM_UAUSERWHITENTURNMEAN"
  ARM_UAUSERWHITENTURNSQRT="$ARM_UAUSERWHITENTURNSQRT"
  ARM_3USER="$ARM_3USER"
  ARM_3USER_W20="$ARM_3USER_W20"
  ARM_GRPO_3USER_GM="$ARM_GRPO_3USER_GM"
  ARM_GRPO_3USER_PF="$ARM_GRPO_3USER_PF"
  ARM_GRPO_1USER="$ARM_GRPO_1USER"
  COLBENCH_USERS="$COLBENCH_USERS"
  COLBENCH_CRITIC_MEM="$COLBENCH_CRITIC_MEM"
  COLBENCH_CRITIC_SCENARIO="$COLBENCH_CRITIC_SCENARIO"
  COLBENCH_ADV_NORM="$COLBENCH_ADV_NORM"
  COLBENCH_LOSS_AGG="$COLBENCH_LOSS_AGG"
  WARMUP_KIND="$WARMUP_KIND"
  STAGE_TO_GDRIVE="\$TRAIN_STAGE_TO_GDRIVE"
  PRUNE_CRITIC_DURING_TRAIN="\$PRUNE_CRITIC_DURING_TRAIN"
)
if [[ "$ONLINE_EVAL_ENABLED" -eq 1 ]]; then
  COMMON_ENV+=(COLBENCH_ASYNC_EVAL_URL=http://127.0.0.1:30090)
fi

if [[ "$RUN_WARMUP_ONLY" -eq 1 || "$RUN_NEEDS_UACRITIC_WARMUP" -eq 1 || ( "$USE_WARMUP" -eq 1 && ( "$RUN_UACRITIC_USERSEQ" -eq 1 || "$RUN_UACRITIC_EMALEN" -eq 1 || "$RUN_UACRITIC_BAL" -eq 1 || "$RUN_UACRITIC_TURNMEAN" -eq 1 || "$RUN_UACRITIC_TURNSQRT" -eq 1 || "$RUN_UACRITIC_USERWHITEN_BAL" -eq 1 || "$RUN_UACRITIC_USERWHITEN_TURNMEAN" -eq 1 || "$RUN_UACRITIC_USERWHITEN_TURNSQRT" -eq 1 ) ) ]]; then
  WARMUP_MEM="\$STUDY_ROOT/$WARMUP_ARM/user_memory_state.json"
  (
    flock -x 9
    if [[ -f "\$WARMUP_MEM" ]] && find "\$STUDY_ROOT/$WARMUP_ARM/checkpoints" -type d -path '*/critic/epoch*globalstep*' 2>/dev/null | grep -q .; then
      echo "=== SKIP warmup ($WARMUP_ARM already complete) ==="
    else
      ensure_seen_users_running
      echo "=== Warmup: $WARMUP_ARM (${WARMUP_STEPS} pure critic + OnlineUserMemory steps) ==="
      env "\${COMMON_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" warmup formal
    fi
  ) 9>"\$STUDY_ROOT/.lock-${WARMUP_ARM}"
fi

if [[ "$RUN_BLIND_WARMUP_ONLY" -eq 1 || "$RUN_NEEDS_BLIND_WARMUP" -eq 1 ]]; then
  (
    flock -x 9
    if find "\$STUDY_ROOT/$BLIND_WARMUP_ARM/checkpoints" -type d -path '*/critic/epoch*globalstep*' 2>/dev/null | grep -q .; then
      echo "=== SKIP blind warmup ($BLIND_WARMUP_ARM already complete) ==="
    else
      wait_for_gpfs_headroom "$MIN_FREE_GIB"
      ensure_seen_users_running
      echo "=== Blind Warmup: $BLIND_WARMUP_ARM (${WARMUP_STEPS} pure blind-critic steps, critic_user_memory=false) ==="
      env "\${COMMON_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" warmup_blind formal
    fi
  ) 9>"\$STUDY_ROOT/.lock-${BLIND_WARMUP_ARM}"
fi

if [[ "$RUN_1USER_WHITEN" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $ARM_1USER" >&2; exit 1; }
    if find "\$STUDY_ROOT/$ARM_1USER/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $ARM_1USER (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running "1user"
      echo "=== Arm 1 (1user_whiten): $ARM_1USER (${TRAIN_STEPS} steps, dedicated 27B user GPU, online_eval=$ONLINE_EVAL_ENABLED) ==="
      env "\${COMMON_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" 1user_whiten formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$ARM_1USER" "1user"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_1USER}"
fi

if [[ "$RUN_UACRITIC_EMALEN" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $ARM_UAEMA" >&2; exit 1; }
    if find "\$STUDY_ROOT/$ARM_UAEMA/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $ARM_UAEMA (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running
      echo "=== Arm 2 (UA-PPO user_ema_len): $ARM_UAEMA (${TRAIN_STEPS} steps, online_eval=$ONLINE_EVAL_ENABLED) ==="
      env "\${COMMON_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" uacritic_emalen formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$ARM_UAEMA"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_UAEMA}"
fi

if [[ "$RUN_UACRITIC_USERSEQ" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $ARM_UASEQ" >&2; exit 1; }
    if find "\$STUDY_ROOT/$ARM_UASEQ/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $ARM_UASEQ (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running
      echo "=== Arm 3 (UA-PPO user_seq128): $ARM_UASEQ (${TRAIN_STEPS} steps, online_eval=$ONLINE_EVAL_ENABLED) ==="
      env "\${COMMON_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" uacritic_userseq128 formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$ARM_UASEQ"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_UASEQ}"
fi

if [[ "$RUN_UACRITIC_BAL" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $ARM_UABAL" >&2; exit 1; }
    if find "\$STUDY_ROOT/$ARM_UABAL/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $ARM_UABAL (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running
      echo "=== Arm 4 (UA-PPO user_bal): $ARM_UABAL (${TRAIN_STEPS} steps, online_eval=$ONLINE_EVAL_ENABLED) ==="
      env "\${COMMON_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" uacritic_bal formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$ARM_UABAL"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_UABAL}"
fi

if [[ "$RUN_UACRITIC_TURNMEAN" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $ARM_UATURNMEAN" >&2; exit 1; }
    if find "\$STUDY_ROOT/$ARM_UATURNMEAN/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $ARM_UATURNMEAN (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running
      echo "=== Arm (UA-PPO turn_mean): $ARM_UATURNMEAN (${TRAIN_STEPS} steps, online_eval=$ONLINE_EVAL_ENABLED) ==="
      env "\${COMMON_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" uacritic_turn_mean formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$ARM_UATURNMEAN"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_UATURNMEAN}"
fi

if [[ "$RUN_UACRITIC_TURNSQRT" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $ARM_UATURNSQRT" >&2; exit 1; }
    if find "\$STUDY_ROOT/$ARM_UATURNSQRT/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $ARM_UATURNSQRT (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running
      echo "=== Arm (UA-PPO turn_sqrt): $ARM_UATURNSQRT (${TRAIN_STEPS} steps, online_eval=$ONLINE_EVAL_ENABLED) ==="
      env "\${COMMON_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" uacritic_turn_sqrt formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$ARM_UATURNSQRT"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_UATURNSQRT}"
fi

if [[ "$RUN_UACRITIC_USERWHITEN_BAL" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $ARM_UAUSERWHITENBAL" >&2; exit 1; }
    if find "\$STUDY_ROOT/$ARM_UAUSERWHITENBAL/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $ARM_UAUSERWHITENBAL (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running
      echo "=== Arm (UA-PPO userwhiten_bal): $ARM_UAUSERWHITENBAL (${TRAIN_STEPS} steps, online_eval=$ONLINE_EVAL_ENABLED) ==="
      env "\${COMMON_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" uacritic_userwhiten_bal formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$ARM_UAUSERWHITENBAL"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_UAUSERWHITENBAL}"
fi

if [[ "$RUN_UACRITIC_USERWHITEN_TURNMEAN" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $ARM_UAUSERWHITENTURNMEAN" >&2; exit 1; }
    if find "\$STUDY_ROOT/$ARM_UAUSERWHITENTURNMEAN/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $ARM_UAUSERWHITENTURNMEAN (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running
      echo "=== Arm (UA-PPO userwhiten_turn_mean): $ARM_UAUSERWHITENTURNMEAN (${TRAIN_STEPS} steps, online_eval=$ONLINE_EVAL_ENABLED) ==="
      env "\${COMMON_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" uacritic_userwhiten_turn_mean formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$ARM_UAUSERWHITENTURNMEAN"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_UAUSERWHITENTURNMEAN}"
fi

if [[ "$RUN_UACRITIC_USERWHITEN_TURNSQRT" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $ARM_UAUSERWHITENTURNSQRT" >&2; exit 1; }
    if find "\$STUDY_ROOT/$ARM_UAUSERWHITENTURNSQRT/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $ARM_UAUSERWHITENTURNSQRT (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running
      echo "=== Arm (UA-PPO userwhiten_turn_sqrt): $ARM_UAUSERWHITENTURNSQRT (${TRAIN_STEPS} steps, online_eval=$ONLINE_EVAL_ENABLED) ==="
      env "\${COMMON_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" uacritic_userwhiten_turn_sqrt formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$ARM_UAUSERWHITENTURNSQRT"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_UAUSERWHITENTURNSQRT}"
fi

if [[ "$RUN_3USER_WHITEN" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $ARM_3USER" >&2; exit 1; }
    if find "\$STUDY_ROOT/$ARM_3USER/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $ARM_3USER (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running
      echo "=== Arm 3 (3user_whiten): $ARM_3USER (${TRAIN_STEPS} steps, online_eval=$ONLINE_EVAL_ENABLED) ==="
      env "\${COMMON_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" 3user_whiten formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$ARM_3USER"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_3USER}"
fi

if [[ "$RUN_3USER_WHITEN_W20" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $ARM_3USER_W20" >&2; exit 1; }
    if find "\$STUDY_ROOT/$ARM_3USER_W20/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $ARM_3USER_W20 (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running
      echo "=== Arm (3user_whiten_w20): $ARM_3USER_W20 (${TRAIN_STEPS} steps, blind w${WARMUP_STEPS} critic) ==="
      env "\${COMMON_ENV[@]}" bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" 3user_whiten_w20 formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$ARM_3USER_W20"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_3USER_W20}"
fi

if [[ "$RUN_GRPO_3USER_GM" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $GM_ARM" >&2; exit 1; }
    if find "\$STUDY_ROOT/$GM_ARM/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $GM_ARM (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running "3user"
      echo "=== Arm ($BASE_TARGET_ARM): $GM_ARM (${TRAIN_STEPS} steps, 16x8=128 group_mixed, online_eval=$ONLINE_EVAL_ENABLED) ==="
      env "\${COMMON_ENV[@]}" PRUNE_CRITIC_DURING_TRAIN=0 \
        bash "\$REPO/scripts/colbench/run_colbench_grpo.sh" "$GM_PRESET" "$GM_ARM" formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$GM_ARM" "3user"
  ) 9>"\$STUDY_ROOT/.lock-${GM_ARM}"
fi

if [[ "$RUN_GRPO_3USER_PF" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $ARM_GRPO_3USER_PF" >&2; exit 1; }
    if find "\$STUDY_ROOT/$ARM_GRPO_3USER_PF/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $ARM_GRPO_3USER_PF (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running "3user"
      echo "=== Arm (grpo_3user_promptfixed): $ARM_GRPO_3USER_PF (${TRAIN_STEPS} steps, 16x8=128 stratified, online_eval=$ONLINE_EVAL_ENABLED) ==="
      env "\${COMMON_ENV[@]}" PRUNE_CRITIC_DURING_TRAIN=0 \
        bash "\$REPO/scripts/colbench/run_colbench_grpo.sh" 3user-promptfixed "$ARM_GRPO_3USER_PF" formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$ARM_GRPO_3USER_PF" "3user"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_GRPO_3USER_PF}"
fi

if [[ "$RUN_GRPO_1USER" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Lock held for $ARM_GRPO_1USER" >&2; exit 1; }
    if find "\$STUDY_ROOT/$ARM_GRPO_1USER/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training $ARM_GRPO_1USER (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running "1user"
      echo "=== Arm (grpo_1user_27b): $ARM_GRPO_1USER (${TRAIN_STEPS} steps, dedicated 27B user GPU, online_eval=$ONLINE_EVAL_ENABLED) ==="
      env "\${COMMON_ENV[@]}" PRUNE_CRITIC_DURING_TRAIN=0 \
        bash "\$REPO/scripts/colbench/run_colbench_grpo.sh" single-27b "$ARM_GRPO_1USER" formal
    fi
    eval_and_prune_arm "\$STUDY_ROOT/$ARM_GRPO_1USER" "1user"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_GRPO_1USER}"
fi

if [[ "$RUN_CUSTOM" -eq 1 ]]; then
  CUSTOM_OVRS=()
  if [[ -n "$EXTRA_OVRS_B64" ]]; then
    while IFS= read -r _line; do
      [[ -n "\$_line" ]] && CUSTOM_OVRS+=("\$_line")
    done < <(printf '%s' "$EXTRA_OVRS_B64" | base64 -d)
  fi
  (
    flock -n 9 || { echo "ERROR: Lock held for ${ARM_CUSTOM:-custom}" >&2; exit 1; }
    if find "\$STUDY_ROOT/${ARM_CUSTOM}/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
      echo "=== SKIP training ${ARM_CUSTOM} (globalstep${FINAL_GLOBALSTEP} already complete) ==="
    else
      wait_for_gpfs_headroom "$BETWEEN_ARM_MIN_FREE_GIB"
      ensure_seen_users_running "${COLBENCH_USERS}"
      echo "=== Arm (custom): ${ARM_CUSTOM} (${TRAIN_STEPS} steps, users=${COLBENCH_USERS}, cmem=${COLBENCH_CRITIC_MEM}, adv=${COLBENCH_ADV_NORM}, agg=${COLBENCH_LOSS_AGG}, warmup=${WARMUP_KIND}) ==="
      env "\${COMMON_ENV[@]}" COLBENCH_ARM_NAME="${ARM_CUSTOM}" \
        bash "\$REPO/scripts/colbench/run_colbench_ppo.sh" custom formal "\${CUSTOM_OVRS[@]}"
    fi
    eval_and_prune_arm "\$STUDY_ROOT/${ARM_CUSTOM}" "${COLBENCH_USERS}"
  ) 9>"\$STUDY_ROOT/.lock-${ARM_CUSTOM}"
fi

echo "=== ColBench 4-GPU RJob ($JOB_NAME) finished cleanly ==="
EOF
)

rjob_build_submit_args \
  "$JOB_NAME" "$NUM_GPUS" "$NUM_CPUS" "$MEM_MIB" "$PRIORITY" "$PRIVILEGED" "$NODE_TAG"

rjob_exec_pod "$DO_SUBMIT" "$POD_CMD"
