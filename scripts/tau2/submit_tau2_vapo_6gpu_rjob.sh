#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standalone 6-GPU H200 RJob submitter for τ²-Bench VAPO + Ensemble Users (arXiv:2504.05118).
#
# Kept 100% separate from scripts/train/submit_tau2_train.sh and scripts/tau2/run_user_aware_ppo.sh
# so VAPO never touches UA-PPO / PPO presets.
#
# End-to-end 6-GPU non-privileged pod lifecycle:
#   Phase 1a (Stage-A Blind Value-Pretraining, 6 GPUs):
#     - GPU 0     : Qwen3.8-27B-FP8 (:23000)
#     - GPU 1     : Qwen3-4B-Instruct-2507 (:23001) + Qwen3.5-4B (:23002)
#     - GPU 2..5  : AReaL 4-GPU (`sglang:d1p1t1` + `fsdp:d3p1t1`)
#     - 30 pure blind-Critic steps (`WARMUP_SEED=10042`, `critic_head_bias_init=0.39` on Retail)
#       -> saves `warmup-vapo-3user-retail-s30` Critic HF weights, removes frozen-Actor copy.
#   Phase 1b (Stage-B Main VAPO RL, 6 GPUs):
#     - 120 full Actor+Critic steps (24 complete epochs on Retail, `MAIN_SEED=42`, `ckpt_every=20`)
#       initialized from Stage-A Critic weights -> saves `retail-vapo-3user-w30` (`Step 20..120`).
#   Phase 2 (Post-Train 6-GPU Seen-3 τ² Curve Eval + Prune):
#     - Evaluates all 6 saved checkpoints on Seen-3 (`qwen3-4b,qwen35-4b,qwen38-27b`, `--skip-nb`),
#       picks `best + latest` by Seen-3 macro score, prunes intermediate checkpoints, finalizes Drive.
#   Phase 3 (Post-Train 6-GPU Unseen-4 τ² Eval):
#     - Evaluates retained `best + latest` across all 4 Unseen users (`ministral-3-3b,gemma-4-e4b,
#       gemma-4-12b,glm-4.7-flash mt512`) in 1 pass across all 6 GPUs.
#
# Default mode runs `--dry-run`; pass `--submit` only after user approval.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../ailab/rjob_primitives.sh
source "${REPO_ROOT}/scripts/ailab/rjob_primitives.sh"

usage() {
  cat <<'EOF'
Usage:
  submit_tau2_vapo_6gpu_rjob.sh [options] [--dry-run|--submit]

Options:
  --domain <retail|mixed>        Training task pack domain [default: retail]
  --gpus <4|6>                   Total GPUs for training + post-train Seen-3/Unseen-4 eval [default: 6]
  --arm <3user_ensemble>         VAPO arm [default: 3user_ensemble]
  --actor-model <name>           Actor backbone: qwen3-4b (default) | qwen3-8b
  --critic-input <mode>          Stage-A & Stage-B critic input: blind (default) | memory | memory_scenario | scenario
  --no-adv-center                Keep uncentered batch-std advantage A/sigma [Stage B]
  --loss-agg <mode>              Stage-B loss agg: none (default) | batch_turn_sqrt | turn_sqrt | turn_mean | user_bal
  --turn-min-tokens <int>        Actor-turn token floor for turn-level loss agg [default: 64]
  --warmup-steps <int>           Stage-A Value-Pretraining steps [default: 30]
  --warmup-seed <int>            Stage-A randomized shuffle seed [default: 10042] (must != --seed)
  --seed <int>                   Stage-B main RL task seed [default: 42]
  --checkpoint-every <int>       Checkpoint save cadence in steps [default: 10]
  --best-metric <m>              Seen-3 macro metric for BEST selection (auto|retail|airline|all) [default: auto]
  --min-free-gib <auto|int>      GPFS free-space precheck gate in GiB [default: auto -> 130 (4B) / 230 (8B)]
  --post-train-eval <0|1>        Run Phase 2 Seen-3 curve eval + prune [default: 1]
  --unseen-eval <0|1>            Run Phase 3 Unseen-4 eval on best+latest [default: 1]
  --tau2-domains <domains>       τ²-bench eval domains (`auto`|`retail`|`airline,retail`) [default: auto]
  --run-nb <0|1>                 Also run AgentNoiseBench ms200 in Phase 3 [default: 1]
  --nb-domains <domains>         AgentNoiseBench domains CSV (`retail` or `airline,retail`) [default: retail]
  --judge-mode <mode>            external | local-fp8 | local-8b [default: external]
  --judge-url <url>              External Judge base URL [default: http://100.96.66.72:23010/v1]
  --priority <int>               Volcano RJob priority [default: 2]
  --node-tag <tag>               Host tag (`0111`, `1745`, or `node/gpu-lg-cmc-h-h200-...`) [default: empty]
  --post-eval-archive-mode <m>   Post-eval GDrive archive mode (`move`|`copy_only`|`none`) [default: move]
  --job-name <name>              Optional explicit RJob name prefix
  --dry-run                      Validate CLI + render RJob command without submitting (default)
  --submit                       Submit non-privileged 6-GPU RJob to cluster
EOF
}

DO_SUBMIT=0
DOMAIN="${DOMAIN:-retail}"
NUM_GPUS="${NUM_GPUS:-6}"
TARGET_ARM="3user_ensemble"
TAU2_ACTOR_MODEL="${TAU2_ACTOR_MODEL:-qwen3-4b}"
TAU2_VAPO_CRITIC_INPUT="${TAU2_VAPO_CRITIC_INPUT:-blind}"
TAU2_VAPO_NO_CENTER="${TAU2_VAPO_NO_CENTER:-0}"
TAU2_VAPO_LOSS_AGG="${TAU2_VAPO_LOSS_AGG:-none}"
TAU2_VAPO_TURN_MIN_TOKENS="${TAU2_VAPO_TURN_MIN_TOKENS:-64}"
WARMUP_STEPS="${WARMUP_STEPS:-30}"
WARMUP_SEED="${WARMUP_SEED:-10042}"
MAIN_SEED="${MAIN_SEED:-42}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-10}"
BEST_METRIC_ARG="${BEST_METRIC_ARG:-auto}"
POST_TRAIN_EVAL="${POST_TRAIN_EVAL:-1}"
UNSEEN_EVAL="${UNSEEN_EVAL:-1}"
TAU2_DOMAINS_ARG="${TAU2_DOMAINS_ARG:-auto}"
POST_EVAL_ARCHIVE_MODE="${POST_EVAL_ARCHIVE_MODE:-move}"
RUN_NB="${RUN_NB:-1}"
NB_DOMAINS="${NB_DOMAINS:-retail}"
JUDGE_MODE="${JUDGE_MODE:-external}"
JUDGE_URL="${JUDGE_URL:-http://100.96.66.72:23010/v1}"
JUDGE_MODEL="${JUDGE_MODEL:-}"
JUDGE_PATH="${JUDGE_PATH:-}"
JUDGE_API_KEY_FILE="${JUDGE_API_KEY_FILE:-/root/phai-data/root-config/phai-dev/home/.config/phai-keys/sglang-gateway.key}"
PRIORITY="${PRIORITY:-2}"
NODE_TAG="${NODE_TAG:-}"
JOB_NAME="${JOB_NAME:-}"
MIN_FREE_GIB_EXPLICIT="${MIN_FREE_GIB:-auto}"
GPFS_WAIT_MAX_SEC="${GPFS_WAIT_MAX_SEC:-21600}"

SEEN_OUT="${SEEN_OUT:-/root/phai-data/lgx/eval-runs/20261129-unified-tau2-noisebench}"
BATCH1_OUT="${BATCH1_OUT:-/root/phai-data/lgx/eval-runs/20261208-unseen-crossfamily}"
EXTRA3_OUT="${EXTRA3_OUT:-/root/phai-data/lgx/eval-runs/20261209-unseen-extra3}"
GLM_OUT="${GLM_OUT:-/root/phai-data/lgx/eval-runs/20261210-glm47-mt512}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --submit) DO_SUBMIT=1; shift ;;
    --dry-run) DO_SUBMIT=0; shift ;;
    --domain) DOMAIN="$2"; shift 2 ;;
    --gpus) NUM_GPUS="$2"; shift 2 ;;
    --arm) TARGET_ARM="$2"; shift 2 ;;
    --actor-model) TAU2_ACTOR_MODEL="$2"; shift 2 ;;
    --critic-input) TAU2_VAPO_CRITIC_INPUT="$2"; shift 2 ;;
    --no-adv-center) TAU2_VAPO_NO_CENTER=1; shift ;;
    --loss-agg) TAU2_VAPO_LOSS_AGG="$2"; shift 2 ;;
    --turn-min-tokens) TAU2_VAPO_TURN_MIN_TOKENS="$2"; shift 2 ;;
    --warmup-steps) WARMUP_STEPS="$2"; shift 2 ;;
    --warmup-seed) WARMUP_SEED="$2"; shift 2 ;;
    --seed) MAIN_SEED="$2"; shift 2 ;;
    --checkpoint-every) CHECKPOINT_EVERY="$2"; shift 2 ;;
    --best-metric) BEST_METRIC_ARG="$2"; shift 2 ;;
    --min-free-gib) MIN_FREE_GIB_EXPLICIT="$2"; shift 2 ;;
    --post-train-eval) POST_TRAIN_EVAL="$2"; shift 2 ;;
    --unseen-eval) UNSEEN_EVAL="$2"; shift 2 ;;
    --tau2-domains) TAU2_DOMAINS_ARG="$2"; shift 2 ;;
    --run-nb) RUN_NB="$2"; shift 2 ;;
    --nb-domains) NB_DOMAINS="$2"; shift 2 ;;
    --judge-mode) JUDGE_MODE="$2"; shift 2 ;;
    --judge-url) JUDGE_URL="$2"; shift 2 ;;
    --judge-model) JUDGE_MODEL="$2"; shift 2 ;;
    --judge-path) JUDGE_PATH="$2"; shift 2 ;;
    --priority) PRIORITY="$2"; shift 2 ;;
    --node-tag) NODE_TAG="$2"; shift 2 ;;
    --post-eval-archive-mode) POST_EVAL_ARCHIVE_MODE="$2"; shift 2 ;;
    --job-name) JOB_NAME="$2"; shift 2 ;;
    *) echo "ERROR: Unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

case "${TARGET_ARM}" in
  3user_ensemble|3user-ensemble|vapo_3user|vapo-3user)
    CANON_ARM="3user_ensemble"
    ;;
  *)
    echo "ERROR: Unsupported τ² VAPO --arm '${TARGET_ARM}' (expected 3user_ensemble)" >&2
    exit 2
    ;;
esac

if ! [[ "${WARMUP_STEPS}" =~ ^[1-9][0-9]*$ ]] || ! [[ "${CHECKPOINT_EVERY}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --warmup-steps and --checkpoint-every must be positive integers" >&2
  exit 2
fi
if [[ "${WARMUP_SEED}" == "${MAIN_SEED}" ]]; then
  echo "ERROR: --warmup-seed (${WARMUP_SEED}) must differ from --seed (${MAIN_SEED})" >&2
  exit 2
fi

case "${NUM_GPUS}" in
  4)
    VAPO_AREAL_GPUS=3
    VAPO_ACTOR_BACKEND="fsdp:d2p1t1"
    ;;
  6)
    VAPO_AREAL_GPUS=4
    VAPO_ACTOR_BACKEND="fsdp:d3p1t1"
    ;;
  *)
    echo "ERROR: --gpus must be 4|6 (got ${NUM_GPUS})" >&2
    exit 2
    ;;
esac

MODEL_TAG=""
DEFAULT_MIN_FREE_GIB=130
case "${TAU2_ACTOR_MODEL}" in
  qwen3-4b|4b)
    TAU2_ACTOR_MODEL="qwen3-4b"
    ;;
  qwen3-8b|8b)
    TAU2_ACTOR_MODEL="qwen3-8b"
    MODEL_TAG="-qwen3-8b"
    DEFAULT_MIN_FREE_GIB=230
    ;;
  *)
    echo "ERROR: --actor-model must be qwen3-4b|qwen3-8b (got ${TAU2_ACTOR_MODEL})" >&2
    exit 2
    ;;
esac
if [[ -z "${MIN_FREE_GIB_EXPLICIT}" || "${MIN_FREE_GIB_EXPLICIT}" == "auto" ]]; then
  MIN_FREE_GIB="${DEFAULT_MIN_FREE_GIB}"
elif [[ "${MIN_FREE_GIB_EXPLICIT}" =~ ^[0-9]+$ ]]; then
  MIN_FREE_GIB="${MIN_FREE_GIB_EXPLICIT}"
else
  echo "ERROR: --min-free-gib must be auto or integer (got ${MIN_FREE_GIB_EXPLICIT})" >&2
  exit 2
fi

CRITIC_TAG=""
JOB_CRITIC_TAG=""
case "${TAU2_VAPO_CRITIC_INPUT}" in
  blind) ;;
  memory)
    CRITIC_TAG="-memory"
    JOB_CRITIC_TAG="-mem"
    ;;
  memory_scenario)
    CRITIC_TAG="-ms"
    JOB_CRITIC_TAG="-ms"
    ;;
  scenario)
    CRITIC_TAG="-scenario"
    JOB_CRITIC_TAG="-scen"
    ;;
  *)
    echo "ERROR: --critic-input must be blind|memory|memory_scenario|scenario (got ${TAU2_VAPO_CRITIC_INPUT})" >&2
    exit 2
    ;;
esac

NO_CENTER_TAG=""
case "${TAU2_VAPO_NO_CENTER}" in
  0|false|False) TAU2_VAPO_NO_CENTER=0 ;;
  1|true|True) TAU2_VAPO_NO_CENTER=1; NO_CENTER_TAG="-nocenter" ;;
  *) echo "ERROR: --no-adv-center must be boolean" >&2; exit 2 ;;
esac

if ! [[ "${TAU2_VAPO_TURN_MIN_TOKENS}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: --turn-min-tokens must be a non-negative integer (got ${TAU2_VAPO_TURN_MIN_TOKENS})" >&2
  exit 2
fi
LOSS_AGG_TAG=""
case "${TAU2_VAPO_LOSS_AGG}" in
  none) ;;
  batch_turn_sqrt) LOSS_AGG_TAG="-btsqrt${TAU2_VAPO_TURN_MIN_TOKENS}" ;;
  turn_sqrt) LOSS_AGG_TAG="-tsqrt${TAU2_VAPO_TURN_MIN_TOKENS}" ;;
  turn_mean) LOSS_AGG_TAG="-tmean${TAU2_VAPO_TURN_MIN_TOKENS}" ;;
  user_bal) LOSS_AGG_TAG="-ubal" ;;
  *)
    echo "ERROR: --loss-agg must be none|batch_turn_sqrt|turn_sqrt|turn_mean|user_bal (got ${TAU2_VAPO_LOSS_AGG})" >&2
    exit 2
    ;;
esac
MAIN_TAG="${NO_CENTER_TAG}${LOSS_AGG_TAG}"

VAPO_WARMUP_FLAGS=(--critic-input "${TAU2_VAPO_CRITIC_INPUT}")
VAPO_MAIN_FLAGS=(--critic-input "${TAU2_VAPO_CRITIC_INPUT}")
if [[ "${TAU2_VAPO_NO_CENTER}" -eq 1 ]]; then
  VAPO_MAIN_FLAGS+=(--no-adv-center)
fi
if [[ "${TAU2_VAPO_LOSS_AGG}" != "none" ]]; then
  VAPO_MAIN_FLAGS+=(--loss-agg "${TAU2_VAPO_LOSS_AGG}" --turn-min-tokens "${TAU2_VAPO_TURN_MIN_TOKENS}")
fi

case "${DOMAIN}" in
  retail)
    AREAL_PACK="/root/phai-data/lgx/datasets/tau2-packs/areal-retail-563"
    WARMUP_DIR="warmup-vapo-3user${CRITIC_TAG}-retail-s${WARMUP_STEPS}${MODEL_TAG}"
    TARGET_DIR="retail-vapo-3user${CRITIC_TAG}-w${WARMUP_STEPS}${MODEL_TAG}${MAIN_TAG}"
    MAIN_EPOCHS="24"
    STEPS_PER_EPOCH=5
    WARMUP_BIAS_INIT="0.39"
    DEFAULT_JOB_BASE="lgx-retail-vapo-3u${JOB_CRITIC_TAG}-w${WARMUP_STEPS}${MODEL_TAG}${MAIN_TAG}-${NUM_GPUS}g"
    DEFAULT_BEST_METRIC="retail"
    ;;
  mixed)
    AREAL_PACK="/root/phai-data/lgx/datasets/tau2-packs/areal-all-1982"
    WARMUP_DIR="mixed-warmup-vapo-3user${CRITIC_TAG}-s${WARMUP_STEPS}${MODEL_TAG}"
    TARGET_DIR="mixed-vapo-3user${CRITIC_TAG}-w${WARMUP_STEPS}${MODEL_TAG}${MAIN_TAG}"
    MAIN_EPOCHS="8"
    STEPS_PER_EPOCH=15
    WARMUP_BIAS_INIT="0.35"
    DEFAULT_JOB_BASE="lgx-mixed-vapo-3u${JOB_CRITIC_TAG}-w${WARMUP_STEPS}${MODEL_TAG}${MAIN_TAG}-${NUM_GPUS}g"
    DEFAULT_BEST_METRIC="all"
    ;;
  *)
    echo "ERROR: --domain must be retail|mixed (got ${DOMAIN})" >&2
    exit 2
    ;;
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
case "${POST_EVAL_ARCHIVE_MODE}" in
  move|copy_only|none) ;;
  *) echo "ERROR: --post-eval-archive-mode must be move|copy_only|none (got ${POST_EVAL_ARCHIVE_MODE})" >&2; exit 2 ;;
esac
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

case "${NODE_TAG}" in
  0111) NODE_TAG="node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn" ;;
  1745) NODE_TAG="node/gpu-lg-cmc-h-h200-1745.host.h.pjlab.org.cn" ;;
esac

if [[ "${NUM_GPUS}" -eq 4 ]]; then
  NUM_CPUS="${NUM_CPUS:-44}"
  if [[ "${TAU2_ACTOR_MODEL}" == "qwen3-8b" ]]; then
    MEM_MIB="${MEM_MIB:-655360}"
  else
    MEM_MIB="${MEM_MIB:-524288}"
  fi
else
  NUM_CPUS="${NUM_CPUS:-64}"
  if [[ "${TAU2_ACTOR_MODEL}" == "qwen3-8b" ]]; then
    MEM_MIB="${MEM_MIB:-1146880}"
  else
    MEM_MIB="${MEM_MIB:-786432}"
  fi
fi
PRIVILEGED=0

TOTAL_MAIN_STEPS=$(( MAIN_EPOCHS * STEPS_PER_EPOCH ))
WARMUP_FINAL_GLOBALSTEP=$(( WARMUP_STEPS - 1 ))
FINAL_GLOBALSTEP=$(( TOTAL_MAIN_STEPS - 1 ))

DEFAULT_JOB_NAME="${DEFAULT_JOB_BASE:0:46}"
DEFAULT_JOB_NAME="${DEFAULT_JOB_NAME%-}"
JOB_NAME="${JOB_NAME:-${DEFAULT_JOB_NAME}}"

# Optional host-side Python `--check-config` (OFF by default so RJob dry-run/submit on the
# 3-core/6GiB shared AiLab dev host stays pure-Bash <0.2s; `POD_CMD` always executes
# Stage-A and Stage-B `--check-config` on the 64-CPU 6-GPU worker at pod startup).
if [[ "${CHECK_CONFIG_ON_SUBMIT:-0}" == "1" ]]; then
  TAU2_ACTOR_MODEL="${TAU2_ACTOR_MODEL}" WARMUP_STEPS="${WARMUP_STEPS}" WARMUP_SEED="${WARMUP_SEED}" MAIN_SEED="${MAIN_SEED}" \
  TAU2_CHECKPOINT_EVERY="${CHECKPOINT_EVERY}" TAU2_AREAL_PACK="${AREAL_PACK}" \
    bash "${REPO_ROOT}/scripts/tau2/run_tau2_vapo.sh" warmup_3user "${DOMAIN}" formal "${VAPO_WARMUP_FLAGS[@]}" --check-config >/dev/null
  TAU2_ACTOR_MODEL="${TAU2_ACTOR_MODEL}" WARMUP_STEPS="${WARMUP_STEPS}" WARMUP_SEED="${WARMUP_SEED}" MAIN_SEED="${MAIN_SEED}" \
  TAU2_CHECKPOINT_EVERY="${CHECKPOINT_EVERY}" TAU2_AREAL_PACK="${AREAL_PACK}" \
    bash "${REPO_ROOT}/scripts/tau2/run_tau2_vapo.sh" 3user_ensemble "${DOMAIN}" formal "${VAPO_MAIN_FLAGS[@]}" --check-config >/dev/null
fi

echo "=== [τ²-Bench VAPO ${NUM_GPUS}-GPU Plan] ==="
echo "  domain / arm    : ${DOMAIN} / ${CANON_ARM} (actor_model=${TAU2_ACTOR_MODEL}, 3 Seen Qwen users stratified)"
echo "  stage_a_warmup  : ${WARMUP_DIR} (steps=${WARMUP_STEPS}, warmup_seed=${WARMUP_SEED}, bias_init=${WARMUP_BIAS_INIT}, ${TAU2_VAPO_CRITIC_INPUT} critic)"
echo "  stage_b_vapo    : ${TARGET_DIR} (epochs=${MAIN_EPOCHS}, steps=${TOTAL_MAIN_STEPS}, main_seed=${MAIN_SEED}, ckpt_every=${CHECKPOINT_EVERY}, loss_agg=${TAU2_VAPO_LOSS_AGG})"
echo "  phase_2_seen3   : enabled=${POST_TRAIN_EVAL} (tau2_domains=${TAU2_DOMAINS_RESOLVED}, judge_mode=${JUDGE_MODE}, url=${JUDGE_URL}) -> prune best+latest"
echo "  phase_3_unseen4 : enabled=${UNSEEN_EVAL} (tau2_domains=${TAU2_DOMAINS_RESOLVED}, run_nb=${RUN_NB}, nb_domains=${NB_DOMAINS}, archive_mode=${POST_EVAL_ARCHIVE_MODE})"
echo "  rjob_spec       : job=${JOB_NAME} gpu=${NUM_GPUS} priority=${PRIORITY} privileged=${PRIVILEGED} node_tag=${NODE_TAG:-<any>}"

if [[ "${NUM_GPUS}" -eq 4 ]]; then
  POD_GPU_ROLE_BLOCK=$(cat <<'GPUEOF'
export QWEN38_27B_GPU="${FREE_ARR[0]}"
export QWEN35_4B_GPU="${FREE_ARR[0]}"
export QWEN3_4B_GPU="${FREE_ARR[0]}"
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
echo "=== Selected 4 GPUs for τ² VAPO: users_1gpu=$QWEN38_27B_GPU train=$TAU2_TRAIN_GPUS eval_all4=$EVAL_GPUS ==="
GPUEOF
)
else
  POD_GPU_ROLE_BLOCK=$(cat <<'GPUEOF'
export QWEN38_27B_GPU="${FREE_ARR[0]}"
export QWEN3_4B_GPU="${FREE_ARR[1]}"
export QWEN35_4B_GPU="${FREE_ARR[1]}"
export TAU2_TRAIN_GPUS="${FREE_ARR[2]},${FREE_ARR[3]},${FREE_ARR[4]},${FREE_ARR[5]}"
EVAL_GPUS="${FREE_ARR[0]},${FREE_ARR[1]},${FREE_ARR[2]},${FREE_ARR[3]},${FREE_ARR[4]},${FREE_ARR[5]}"
echo "=== Selected 6 GPUs for τ² VAPO: user_27b=$QWEN38_27B_GPU user_4b=$QWEN3_4B_GPU train=$TAU2_TRAIN_GPUS eval_all6=$EVAL_GPUS ==="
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
WARMUP_ROOT="\$STUDY_ROOT/${WARMUP_DIR}"
RUN_ROOT="\$STUDY_ROOT/${TARGET_DIR}"
mkdir -p "\$STUDY_ROOT" "$SEEN_OUT" "$BATCH1_OUT" "$EXTRA3_OUT" "$GLM_OUT"

echo "=== [Precheck] GPFS disk space (>= ${MIN_FREE_GIB} GiB required) ==="
df -h /root/phai-data
$(rjob_emit_gpfs_headroom_fn "${GPFS_WAIT_MAX_SEC}")
wait_for_gpfs_headroom "${MIN_FREE_GIB}"

$(rjob_emit_gpu_select "${NUM_GPUS}" eval "${PRIVILEGED}")
${POD_GPU_ROLE_BLOCK}
export TAU2_AREAL_GPUS="${VAPO_AREAL_GPUS}"
export TAU2_VAPO_ACTOR_BACKEND="${VAPO_ACTOR_BACKEND}"

export TAU2_PPO_ARTIFACT_ROOT="\$D/ppo-runs"
export TAU2_AREAL_PACK="${AREAL_PACK}"
export SAO_ARTIFACT_ROOT="\$D/_artifacts/sao"
export HF_HUB_CACHE="\$D/_artifacts/sao/env/hf/hub"
export TAU2_DATA_DIR="\$D/datasets/tau2-data-fixed-v3/data"
export TAU2_USER_ENV_FILE="\$D/home/.config/local-user-gateway.env"
export TAU2_ACTOR_MODEL="${TAU2_ACTOR_MODEL}"
export TAU2_CHECKPOINT_EVERY="${CHECKPOINT_EVERY}"
export TAU2_CHECKPOINT_KEEP=99
export TAU2_CRITIC_CHECKPOINT_KEEP=1
export TAU2_ROLLOUT_DISABLE_RADIX_CACHE=false
export WARMUP_STEPS="${WARMUP_STEPS}"
export WARMUP_SEED="${WARMUP_SEED}"
export MAIN_SEED="${MAIN_SEED}"
export WARMUP_BIAS_INIT="${WARMUP_BIAS_INIT}"
export WARMUP_ARM="${WARMUP_DIR}"
export MAIN_ARM="${TARGET_DIR}"
VAPO_WARMUP_FLAGS=(${VAPO_WARMUP_FLAGS[*]})
VAPO_MAIN_FLAGS=(${VAPO_MAIN_FLAGS[*]})

echo "=== [Precheck] Verifying Stage-A and Stage-B τ² VAPO configs inside GPU pod ==="
bash "\$REPO/scripts/tau2/run_tau2_vapo.sh" warmup_3user "${DOMAIN}" formal "\${VAPO_WARMUP_FLAGS[@]}" --check-config >/dev/null
bash "\$REPO/scripts/tau2/run_tau2_vapo.sh" 3user_ensemble "${DOMAIN}" formal "\${VAPO_MAIN_FLAGS[@]}" --check-config >/dev/null

echo "=== [Phase 1/3] Booting 3 Seen Qwen user simulators for training (via \$SERVE_LOCAL_USERS_SH) ==="
bash "\$SERVE_LOCAL_USERS_SH" start all
bash "\$SERVE_LOCAL_USERS_SH" smoke all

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

(
  flock -n 9 || { echo "ERROR: Lock held for ${TARGET_DIR}" >&2; exit 1; }
  if ! find "\$WARMUP_ROOT/checkpoints" -type d -path "*/critic/*globalstep${WARMUP_FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
    echo "=== [Warmup GDrive Check] Checking Google Drive archive for user-aware-ppo/${WARMUP_DIR} (step=${WARMUP_STEPS}) ==="
    bash "\$REPO/scripts/ailab/ppo_gdrive_restore.sh" --restore-warmup "user-aware-ppo/${WARMUP_DIR}" --step "${WARMUP_STEPS}" || true
  fi
  if find "\$WARMUP_ROOT/checkpoints" -type d -path "*/critic/*globalstep${WARMUP_FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
    echo "=== [Stage A] SKIP τ² VAPO Value-Pretraining (${WARMUP_DIR} globalstep${WARMUP_FINAL_GLOBALSTEP} already complete) ==="
  else
    wait_for_gpfs_headroom "${MIN_FREE_GIB}"
    echo "=== [Stage A] Running ${WARMUP_STEPS}-step ${TAU2_VAPO_CRITIC_INPUT} Value-Pretraining: ${WARMUP_DIR} (warmup_seed=${WARMUP_SEED}, bias_init=${WARMUP_BIAS_INIT}) ==="
    bash "\$REPO/scripts/tau2/run_tau2_vapo.sh" warmup_3user "${DOMAIN}" formal \
      "\${VAPO_WARMUP_FLAGS[@]}" \
      \${TRAIN_JUDGE_OVRS[@]+"\${TRAIN_JUDGE_OVRS[@]}"}
  fi

  if find "\$RUN_ROOT/checkpoints" -type d -name "*globalstep${FINAL_GLOBALSTEP}" 2>/dev/null | grep -q .; then
    echo "=== [Stage B] SKIP τ² VAPO training (${TARGET_DIR} globalstep${FINAL_GLOBALSTEP} already complete) ==="
  else
    wait_for_gpfs_headroom "${MIN_FREE_GIB}"
    echo "=== [Stage B] Running ${TOTAL_MAIN_STEPS}-step τ² VAPO + Ensemble Users: ${TARGET_DIR} (main_seed=${MAIN_SEED}, ckpt_every=${CHECKPOINT_EVERY}) ==="
    bash "\$REPO/scripts/tau2/run_tau2_vapo.sh" 3user_ensemble "${DOMAIN}" formal \
      "\${VAPO_MAIN_FLAGS[@]}" \
      \${TRAIN_JUDGE_OVRS[@]+"\${TRAIN_JUDGE_OVRS[@]}"}
  fi
) 9>"\$STUDY_ROOT/.lock-${TARGET_DIR}"

if [[ "${POST_TRAIN_EVAL}" -eq 0 ]]; then
  echo "=== PURE TRAINING COMPLETE (POST_TRAIN_EVAL=0): ${TARGET_DIR} ==="
  exit 0
fi

echo "=== [Phase 2/3] Stopping training user servers before 6-GPU offline Seen-3 eval & prune ==="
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
echo "=== [Phase 2/3] Evaluating ALL saved checkpoints of ${TARGET_DIR} on Seen-3 τ²-bench (${TAU2_DOMAINS_RESOLVED}, ALL ${NUM_GPUS} GPUs: \$EVAL_GPUS) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$SEEN_OUT" \
  --arm-run-root "\$RUN_ROOT" \
  --users "qwen3-4b,qwen35-4b,qwen38-27b" \
  --tau2-domains "${TAU2_DOMAINS_RESOLVED}" \
  --gpus "\$EVAL_GPUS" \
  "\${EVAL_JUDGE_ARGS[@]}" \
  --skip-nb \
  2>&1 | tee -a "\$RUN_ROOT/launch/post_train_seen_tau2.log"

echo "=== [Phase 2/3] Selecting Seen-3 best (${BEST_METRIC_RESOLVED}) + latest, pruning intermediate ckpts, finalizing Drive staging ==="
STAGE1_FINALIZE_ARGS=()
if [[ "${POST_EVAL_ARCHIVE_MODE}" != "none" ]]; then
  STAGE1_FINALIZE_ARGS=(--finalize-staging)
fi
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
    --archive-mode "${POST_EVAL_ARCHIVE_MODE}" \
    --gpus "\$EVAL_GPUS" \
    "\${EVAL_JUDGE_ARGS[@]}" \
    "\${UNSEEN_NB_ARGS[@]}" \
    2>&1 | tee -a "\$RUN_ROOT/launch/post_train_unseen4_${NUM_GPUS}gpu.log"
fi

echo "=== ALL τ² VAPO TRAIN + SEEN-3 PRUNE + UNSEEN-4 ${NUM_GPUS}-GPU EVAL STAGES COMPLETE: ${TARGET_DIR} ==="
EOF
)

rjob_build_submit_args \
  "$JOB_NAME" "$NUM_GPUS" "$NUM_CPUS" "$MEM_MIB" "$PRIORITY" "$PRIVILEGED" "$NODE_TAG"

rjob_exec_pod "$DO_SUBMIT" "$POD_CMD"
