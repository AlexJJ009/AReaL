#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Unified τ²-bench Training + Post-Train Offline Eval + Prune Orchestrator (6 GPUs).
#
# Aligns the τ²-bench training lifecycle 100% with ColBench:
#   Phase 1 (Pure Training on 6 GPUs):
#     - GPU 0..1 : 3 local Seen Qwen user simulators (27B-FP8 + 3-4B/3.5-4B)
#     - GPU 2..5 : AReaL 4-GPU PPO/GRPO (`offline_eval_only=true` by default, zero online eval)
#     - Saves checkpoints every `--checkpoint-every` steps (default: 20) with
#       `TAU2_STAGE_TO_GDRIVE=0` and `TAU2_CHECKPOINT_KEEP=99` so all curve checkpoints
#       stay locally until Seen-3 selection finishes (no wasted Drive uploads of dropped steps!).
#   Phase 2 (Post-Train Seen-3 τ² Curve + Prune on 4 GPUs):
#     - Stops training user servers so all 6 GPUs are clean.
#     - Evaluates ALL saved Actor checkpoints (`step20..step120`) on Seen-3 τ²-bench via
#       `eval_unseen_crossfamily.py --gpus <4 GPUs> --arm-run-root <run_root> --skip-nb`.
#     - Calls `scripts/eval/prune_tau2_ckpts_best_latest.py --prune-non-best-latest
#       --prune-recover --finalize-staging`: picks `best` (Seen-3 macro) & `latest`,
#       deletes all other Actor+Critic+recover checkpoints, and archives ONLY `best+latest`
#       to Google Drive.
#   Phase 3 (Full Seen-3 NB + Unseen-4 τ²/NB on `best + latest` only):
#     - Evaluates ONLY the retained `best + latest` checkpoints on Seen-3 AgentNoiseBench
#       (`ms200`) and (when `--unseen-eval 1`) the 4 Unseen users (`ministral-3-3b`,
#       `gemma-4-e4b`, `gemma-4-12b`, `glm-4.7-flash mt512`).
#
# Supports `--domain retail|mixed` and `--judge-mode external|local-fp8|local-8b`.
# Default mode is `--dry-run`; pass `--submit` only after approval.
set -euo pipefail

DO_SUBMIT=0
DOMAIN="${DOMAIN:-mixed}"
ARM_KIND="${ARM_KIND:-uacritic_emalen}"
ARM_NAME="${ARM_NAME:-}"
NUM_GPUS=6
NODE_TAG="${NODE_TAG:-}"
PRIORITY="${PRIORITY:-2}"
JOB_NAME="${JOB_NAME:-}"
PRIVILEGED="${PRIVILEGED:-0}"

WARMUP_STEPS="${WARMUP_STEPS:-30}"
WARMUP_BIAS_INIT="${WARMUP_BIAS_INIT:-0.35}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20}"
ONLINE_EVAL="${ONLINE_EVAL:-0}"
POST_TRAIN_EVAL="${POST_TRAIN_EVAL:-1}"
UNSEEN_EVAL="${UNSEEN_EVAL:-1}"
USER_SEQ_MIN_TOKENS="${USER_SEQ_MIN_TOKENS:-128}"
USER_TURN_MIN_TOKENS="${USER_TURN_MIN_TOKENS:-64}"
USER_EMA_LEN_CLIP_MIN="${USER_EMA_LEN_CLIP_MIN:-0.5}"
USER_EMA_LEN_CLIP_MAX="${USER_EMA_LEN_CLIP_MAX:-2.0}"
GRAD_COS_FREQ="${GRAD_COS_FREQ:-10}"
MIN_FREE_GIB="${MIN_FREE_GIB:-80}"

JUDGE_MODE="${JUDGE_MODE:-external}"
JUDGE_URL="${JUDGE_URL:-http://100.96.66.33:23010/v1}"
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
  --domain retail|mixed            Training task pack: retail (632) or mixed (Airline+Retail 1982) (default: mixed)
  --arm PRESET                     uacritic_emalen | uacritic_userseq128 | uacritic_bal |
                                   uacritic_turn_mean | uacritic_turn_sqrt |
                                   uacritic_userwhiten_bal | uacritic_userwhiten_turn_mean |
                                   uacritic_userwhiten_turn_sqrt |
                                   base_1user_27b_whiten | base_3user_whiten | grpo_3user_groupmixed | warmup
                                   (default: uacritic_emalen)
  --arm-name NAME                  Optional run directory name override
  --checkpoint-every N             Checkpoint save cadence in steps (default: 20)
  --warmup-steps N                 Shared critic warmup steps for UA-PPO arms (default: 30)
  --online-eval 0|1                Enable in-training online eval (default: 0 = pure train)
  --post-train-eval 0|1            Run post-train 4-GPU Seen-3 curve eval + prune best+latest (default: 1)
  --unseen-eval 0|1                Also run Unseen-4 τ²+NB on retained best+latest (default: 1)
  --judge-mode external|local-fp8|local-8b  Judge backend for post-train eval (default: external)
  --judge-url URL                  External judge gateway URL
  --judge-model NAME               Judge served model override
  --judge-path PATH                Local model snapshot override for local-8b
  --node-tag TAG                   Optional RJob node positive-tag (recommended to pin 0111 or 1745)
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
    --arm) ARM_KIND="$2"; shift 2 ;;
    --arm-name) ARM_NAME="$2"; shift 2 ;;
    --checkpoint-every) CHECKPOINT_EVERY="$2"; shift 2 ;;
    --warmup-steps) WARMUP_STEPS="$2"; shift 2 ;;
    --online-eval) ONLINE_EVAL="$2"; shift 2 ;;
    --post-train-eval) POST_TRAIN_EVAL="$2"; shift 2 ;;
    --unseen-eval) UNSEEN_EVAL="$2"; shift 2 ;;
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

case "${DOMAIN}" in
  retail)
    AREAL_PACK="/root/phai-data/lgx/datasets/tau2-packs/areal-retail-632"
    WARMUP_ARM="warmup-uacritic-3user-retail-s${WARMUP_STEPS}"
    DOMAIN_PREFIX="retail"
    TRAIN_DOMAINS_OVR='domains=[retail]'
    EVAL_DOMAINS_OVR='eval_domains=[retail]'
    ECONFIG_DOMAIN_OVR='econfig.domain=retail'
    GRPO_DOMAIN_ARG="retail"
    PPO_EPOCHS="24"
    GRPO_EPOCHS="3"
    ;;
  mixed)
    AREAL_PACK="/root/phai-data/lgx/datasets/tau2-packs/areal-all-1982"
    WARMUP_ARM="mixed-warmup-uacritic-3user-s${WARMUP_STEPS}"
    DOMAIN_PREFIX="mixed"
    TRAIN_DOMAINS_OVR='domains=[airline,retail]'
    EVAL_DOMAINS_OVR='eval_domains=[airline,retail]'
    ECONFIG_DOMAIN_OVR='econfig.domain=mixed'
    GRPO_DOMAIN_ARG="mixed"
    PPO_EPOCHS="8"
    GRPO_EPOCHS="1"
    ;;
  *) echo "ERROR: --domain must be retail|mixed (got ${DOMAIN})" >&2; exit 2 ;;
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

UA_AGG_MODE=""
UA_MIN_TOK="0"
UA_USER_ADV_NORM="false"
case "${ARM_KIND}" in
  uacritic_emalen)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-emalen-w${WARMUP_STEPS}mem}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-emalen-6g"
    UA_AGG_MODE="user_ema_len"
    ;;
  uacritic_userseq128)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-userseq${USER_SEQ_MIN_TOKENS}-w${WARMUP_STEPS}mem}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-seq128-6g"
    UA_AGG_MODE="user_seq"
    UA_MIN_TOK="${USER_SEQ_MIN_TOKENS}"
    ;;
  uacritic_bal)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-bal-w${WARMUP_STEPS}mem}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-bal-6g"
    UA_AGG_MODE="user_bal"
    ;;
  uacritic_turn_mean|turn_mean)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-turnmean${USER_TURN_MIN_TOKENS}-w${WARMUP_STEPS}mem}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-tmean-6g"
    UA_AGG_MODE="turn_mean"
    ;;
  uacritic_turn_sqrt|turn_sqrt)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-turnsqrt${USER_TURN_MIN_TOKENS}-w${WARMUP_STEPS}mem}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-tsqrt-6g"
    UA_AGG_MODE="turn_sqrt"
    ;;
  uacritic_userwhiten_bal|userwhiten_bal)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-userwhiten-bal-w${WARMUP_STEPS}mem}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-uwbal-6g"
    UA_AGG_MODE="user_bal"
    UA_USER_ADV_NORM="true"
    ;;
  uacritic_userwhiten_turn_mean|userwhiten_turn_mean)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-userwhiten-turnmean${USER_TURN_MIN_TOKENS}-w${WARMUP_STEPS}mem}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-uwtmean-6g"
    UA_AGG_MODE="turn_mean"
    UA_USER_ADV_NORM="true"
    ;;
  uacritic_userwhiten_turn_sqrt|userwhiten_turn_sqrt)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-m1-uacritic-userwhiten-turnsqrt${USER_TURN_MIN_TOKENS}-w${WARMUP_STEPS}mem}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-ua-uwtsqrt-6g"
    UA_AGG_MODE="turn_sqrt"
    UA_USER_ADV_NORM="true"
    ;;
  base_1user_27b_whiten)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-base-1user-27b-whiten}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-1u-whiten-6g"
    ;;
  base_3user_whiten)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-base-3user-whiten}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-3u-whiten-6g"
    ;;
  grpo_3user_groupmixed)
    ARM_NAME="${ARM_NAME:-${DOMAIN_PREFIX}-grpo-3user-groupmixed}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-grpo-gm-6g"
    ;;
  warmup)
    ARM_NAME="${WARMUP_ARM}"
    DEFAULT_JOB_PREFIX="lgx-${DOMAIN_PREFIX}-warmup-6g"
    POST_TRAIN_EVAL=0
    UNSEEN_EVAL=0
    ;;
  *) echo "ERROR: Unsupported --arm '${ARM_KIND}'" >&2; exit 2 ;;
esac

if [[ "${PRIVILEGED}" == "auto" ]]; then
  PRIVILEGED=0
fi

NUM_CPUS="${NUM_CPUS:-64}"
MEM_MIB="${MEM_MIB:-786432}"
OFFLINE_EVAL_BOOL="true"
if [[ "${ONLINE_EVAL}" -eq 1 ]]; then
  OFFLINE_EVAL_BOOL="false"
fi

if [[ -z "${JOB_NAME}" ]]; then
  JOB_NAME="${DEFAULT_JOB_PREFIX}"
fi
JOB_NAME="${JOB_NAME:0:46}"

POD_CMD=$(cat <<EOF
set -euo pipefail
ln -sfn /mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs /root/phai-data
ln -sfn /root/phai-data/root-config/phai-dev /root/phai-dev
mkdir -p /root/.local/share/uv
ln -sfn /root/phai-data/lgx/.uv-python /root/.local/share/uv/python
D=/root/phai-data/lgx
REPO=\$D/Areal
if [[ -f \$D/bin/lib.sh ]]; then source \$D/bin/lib.sh; fi
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:\${LD_LIBRARY_PATH:-}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export AREAL_PORT_RANGE=10000:29999
export PYTHONPATH=\$REPO
export SGLANG_GATEWAY_PY=/root/phai-dev/bin/sglang-serve/gateway.py
export SGLANG_API_KEY_FILE=/root/phai-dev/home/.config/phai-keys/sglang-gateway.key
cd \$REPO

CLAIM_FILE="/dev/shm/eval-gpu-claim-\$(hostname -s)-\$\$"
cleanup_all() {
  rm -f "\$CLAIM_FILE" || true
  bash "\$D/bin/serve-local-users.sh" stop all || true
}
trap cleanup_all EXIT INT TERM

STUDY_ROOT="\$D/ppo-runs/user-aware-ppo"
RUN_ROOT="\$STUDY_ROOT/${ARM_NAME}"
mkdir -p "\$STUDY_ROOT" "$SEEN_OUT" "$BATCH1_OUT" "$EXTRA3_OUT" "$GLM_OUT"

echo "=== [Precheck] GPFS disk space (>= ${MIN_FREE_GIB} GiB required) ==="
df -h /root/phai-data
_avail_gib="\$(df -BG --output=avail /root/phai-data | tail -n 1 | tr -dc '0-9')"
if [[ "\$_avail_gib" =~ ^[0-9]+$ ]] && (( _avail_gib < ${MIN_FREE_GIB} )); then
  echo "ERROR: GPFS only has \${_avail_gib} GiB free (< ${MIN_FREE_GIB} GiB)." >&2
  exit 1
fi

if [[ "${PRIVILEGED}" -eq 0 ]]; then
  echo "=== [Precheck] Verifying 6 Volcano-isolated container GPUs (<2048 MiB used) ==="
  FREE_CSV=""
  for _g in \$(seq 1 13); do
    _smi="\$(/usr/bin/nvidia-smi --query-gpu=index,uuid,memory.used,memory.total --format=csv,noheader,nounits 2>&1 || true)"
    echo "[\$(date +%T)] nvidia-smi (\$_g/13):"
    echo "\$_smi"
    FREE_CSV="\$(echo "\$_smi" | awk -F',' '{gsub(/ /,"",\$1); gsub(/ /,"",\$3); if(\$3+0 < 2048) printf "%s%s", (n++?",":""), \$1}')"
    _nfree="\$(echo "\$FREE_CSV" | awk -F',' '{print (\$0==""?0:NF)}')"
    if (( _nfree >= 6 )); then break; fi
    if (( _g < 13 )); then sleep 10; fi
  done
  IFS=',' read -r -a FREE_ARR <<< "\$FREE_CSV"
  if (( \${#FREE_ARR[@]} < 6 )); then
    echo "ERROR: Need 6 clean Volcano-assigned GPUs (<2048 MiB used)." >&2
    exit 1
  fi
else
  echo "=== [Precheck] Privileged atomic 6-GPU selection (<2048 MiB used & unclaimed) ==="
  mkdir -p /dev/shm
  (
    flock -x 8
    for cf in /dev/shm/eval-gpu-claim-* /dev/shm/colbench-gpu-claim-*; do
      [[ -f "\$cf" ]] || continue
      age=\$(( \$(date +%s) - \$(stat -c %Y "\$cf" 2>/dev/null || echo 0) ))
      if (( age > 900 )); then rm -f "\$cf" || true; fi
    done
    CLAIMED_CSV="\$(cat /dev/shm/eval-gpu-claim-* /dev/shm/colbench-gpu-claim-* 2>/dev/null | tr '\n' ',' || true)"
    ALLOWED_UUIDS="\${NVIDIA_VISIBLE_DEVICES:-}"
    for _g in \$(seq 1 13); do
      _smi="\$(/usr/bin/nvidia-smi --query-gpu=index,uuid,memory.used,memory.total --format=csv,noheader,nounits 2>&1 || true)"
      echo "[\$(date +%T)] nvidia-smi (\$_g/13):"
      echo "\$_smi"
      FREE_CSV="\$(echo "\$_smi" | awk -F',' -v claimed=",\$CLAIMED_CSV," -v allowed=",\$ALLOWED_UUIDS," '{gsub(/ /,"",\$1); gsub(/ /,"",\$2); gsub(/ /,"",\$3); ok_uuid=(allowed==",," || allowed==",all," || index(allowed, ","\$2",")>0); if(ok_uuid && \$3+0 < 2048 && index(claimed, ","\$1",") == 0) printf "%s%s", (n++?",":""), \$1}')"
      _nfree="\$(echo "\$FREE_CSV" | awk -F',' '{print (\$0==""?0:NF)}')"
      if (( _nfree >= 6 )); then
        IFS=',' read -r -a _TMP <<< "\$FREE_CSV"
        : > "\$CLAIM_FILE"
        for _i in 0 1 2 3 4 5; do
          printf '%s\n' "\${_TMP[\$_i]}" >> "\$CLAIM_FILE"
        done
        break
      fi
      if (( _g < 13 )); then sleep 10; fi
    done
  ) 8>/dev/shm/.eval-gpu-claim.lock

  if [[ ! -s "\$CLAIM_FILE" ]]; then
    echo "ERROR: Need 6 clean GPUs (<2048 MiB used & unclaimed)." >&2
    exit 1
  fi
  mapfile -t FREE_ARR < "\$CLAIM_FILE"
fi
export QWEN38_27B_GPU="\${FREE_ARR[0]}"
export QWEN3_4B_GPU="\${FREE_ARR[1]}"
export QWEN35_4B_GPU="\${FREE_ARR[1]}"
export TAU2_TRAIN_GPUS="\${FREE_ARR[2]},\${FREE_ARR[3]},\${FREE_ARR[4]},\${FREE_ARR[5]}"
EVAL_4_GPUS="\${FREE_ARR[0]},\${FREE_ARR[1]},\${FREE_ARR[2]},\${FREE_ARR[3]}"
echo "=== Selected 6 GPUs: user_27b=\$QWEN38_27B_GPU user_4b=\$QWEN3_4B_GPU train=\$TAU2_TRAIN_GPUS ==="

echo "=== [Phase 1/3] Booting 3 Seen Qwen user simulators for training ==="
bash "\$D/bin/serve-local-users.sh" start all
bash "\$D/bin/serve-local-users.sh" smoke all

export TAU2_PPO_ARTIFACT_ROOT="\$D/ppo-runs"
export TAU2_AREAL_PACK="${AREAL_PACK}"
export SAO_ARTIFACT_ROOT="\$D/_artifacts/sao"
export HF_HUB_CACHE="\$D/_artifacts/sao/env/hf/hub"
export TAU2_DATA_DIR="\$D/datasets/tau2-data-fixed-v3/data"
export TAU2_USER_ENV_FILE="\$D/home/.config/local-user-gateway.env"
export TAU2_CHECKPOINT_EVERY="${CHECKPOINT_EVERY}"
export TAU2_CHECKPOINT_KEEP=99
export TAU2_CHECKPOINT_KEEP_MODE=latest
export TAU2_STAGE_TO_GDRIVE=0
export TAU2_ROLLOUT_DISABLE_RADIX_CACHE=false

TRAIN_JUDGE_OVRS=()
if [[ "${JUDGE_MODE}" == "external" && -n "$JUDGE_URL" ]]; then
  _jkey="\$(cat "$JUDGE_API_KEY_FILE" 2>/dev/null || echo EMPTY)"
  if curl -fsS --max-time 5 -H "Authorization: Bearer \${_jkey}" "${JUDGE_URL%/}/models" >/dev/null 2>&1; then
    echo "=== Training NL_ASSERTION judge offloaded to external $JUDGE_URL ($JUDGE_MODEL) ==="
    TRAIN_JUDGE_OVRS=(
      "econfig.nl_judge_llm=openai/$JUDGE_MODEL"
      "econfig.nl_judge_llm_base_url=$JUDGE_URL"
    )
  fi
fi

PPO_4GPU_OVRS=(
  "offline_eval_only=${OFFLINE_EVAL_BOOL}"
  "cluster.n_gpus_per_node=4"
  "rollout.backend=sglang:d1p1t1"
  "actor.backend=fsdp:d3p1t1"
  "${TRAIN_DOMAINS_OVR}"
  "${EVAL_DOMAINS_OVR}"
  "${ECONFIG_DOMAIN_OVR}"
  "\${TRAIN_JUDGE_OVRS[@]}"
)

case "${ARM_KIND}" in
  warmup|uacritic_emalen|uacritic_userseq128|uacritic_bal|uacritic_turn_mean|uacritic_turn_sqrt|turn_mean|turn_sqrt|uacritic_userwhiten_bal|uacritic_userwhiten_turn_mean|uacritic_userwhiten_turn_sqrt|userwhiten_bal|userwhiten_turn_mean|userwhiten_turn_sqrt)
    WARMUP_ROOT="\$STUDY_ROOT/${WARMUP_ARM}"
    WARMUP_MEM="\$WARMUP_ROOT/user_memory_state.json"
    (
      flock -x 9
      if [[ -f "\$WARMUP_MEM" ]] && find "\$WARMUP_ROOT/checkpoints" -type d -path '*/critic/epoch*globalstep*' 2>/dev/null | grep -q .; then
        echo "=== [Warmup] SKIP shared warmup (${WARMUP_ARM} already ready) ==="
      else
        echo "=== [Warmup] Running shared ${WARMUP_STEPS}-step critic warmup: ${WARMUP_ARM} ==="
        TAU2_PPO_CONFIG=config_multi_user_ppo.yaml \
        TAU2_TRAIN_EPOCHS=2 \
        TAU2_CHECKPOINT_EVERY="${WARMUP_STEPS}" \
        TAU2_CHECKPOINT_KEEP=1 \
          bash "\$REPO/scripts/tau2/run_user_aware_ppo.sh" "${WARMUP_ARM}" formal \
            "\${PPO_4GPU_OVRS[@]}" \
            critic_user_memory=true \
            critic_user_scenario=true \
            user_memory_enabled=true \
            num_critic_only_steps="${WARMUP_STEPS}" \
            total_train_steps="${WARMUP_STEPS}" \
            critic_head_bias_init="${WARMUP_BIAS_INIT}" \
            user_loss_agg_mode=none \
            user_grad_cosine_freq=0
      fi
    ) 9>"\$STUDY_ROOT/.lock-${WARMUP_ARM}"

    if [[ "${ARM_KIND}" != "warmup" ]]; then
      WARMUP_CRITIC_CKPT="\$(find "\$WARMUP_ROOT/checkpoints" -type d -path '*/critic/epoch*globalstep*' 2>/dev/null | sed -E 's/.*globalstep([0-9]+)\$/\1 &/' | sort -n | tail -1 | awk '{print \$2}')"
      if [[ -z "\$WARMUP_CRITIC_CKPT" || ! -f "\$WARMUP_MEM" ]]; then
        echo "ERROR: Warmup artifacts missing under \$WARMUP_ROOT" >&2
        exit 1
      fi
      (
        flock -n 9 || { echo "ERROR: Lock held for ${ARM_NAME}" >&2; exit 1; }
        if find "\$RUN_ROOT/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
          echo "=== [Train] SKIP ${ARM_NAME} (globalstep119 already complete) ==="
        else
          echo "=== [Train] ${ARM_NAME} (domain=${DOMAIN}, 120 steps, mode=${UA_AGG_MODE}, ckpt_every=${CHECKPOINT_EVERY}) ==="
          TAU2_PPO_CONFIG=config_multi_user_ppo.yaml \
          TAU2_TRAIN_EPOCHS="${PPO_EPOCHS}" \
            bash "\$REPO/scripts/tau2/run_user_aware_ppo.sh" "${ARM_NAME}" formal \
              "\${PPO_4GPU_OVRS[@]}" \
              critic_user_memory=true \
              critic_user_scenario=true \
              user_memory_enabled=true \
              "critic.path=\${WARMUP_CRITIC_CKPT}" \
              "user_memory_init_path=\${WARMUP_MEM}" \
              num_critic_only_steps=0 \
              actor.user_adv_norm="${UA_USER_ADV_NORM}" \
              user_loss_agg_mode="${UA_AGG_MODE}" \
              user_seq_min_tokens="${UA_MIN_TOK}" \
              user_turn_min_tokens="${USER_TURN_MIN_TOKENS}" \
              user_ema_len_clip_min="${USER_EMA_LEN_CLIP_MIN}" \
              user_ema_len_clip_max="${USER_EMA_LEN_CLIP_MAX}" \
              user_grad_cosine_freq="${GRAD_COS_FREQ}"
        fi
      ) 9>"\$STUDY_ROOT/.lock-${ARM_NAME}"
    fi
    ;;

  base_1user_27b_whiten)
    (
      flock -n 9 || { echo "ERROR: Lock held for ${ARM_NAME}" >&2; exit 1; }
      if find "\$RUN_ROOT/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
        echo "=== [Train] SKIP ${ARM_NAME} (globalstep119 already complete) ==="
      else
        TAU2_PPO_CONFIG=config_user_aware_ppo.yaml \
        TAU2_TRAIN_EPOCHS="${PPO_EPOCHS}" \
          bash "\$REPO/scripts/tau2/run_user_aware_ppo.sh" "${ARM_NAME}" formal \
            "\${PPO_4GPU_OVRS[@]}" \
            critic_user_memory=false \
            critic_user_scenario=false \
            user_memory_enabled=true \
            actor.adv_norm.mean_level=batch \
            actor.adv_norm.std_level=batch \
            user_loss_agg_mode=none \
            user_grad_cosine_freq=0
      fi
    ) 9>"\$STUDY_ROOT/.lock-${ARM_NAME}"
    ;;

  base_3user_whiten)
    (
      flock -n 9 || { echo "ERROR: Lock held for ${ARM_NAME}" >&2; exit 1; }
      if find "\$RUN_ROOT/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
        echo "=== [Train] SKIP ${ARM_NAME} (globalstep119 already complete) ==="
      else
        TAU2_PPO_CONFIG=config_multi_user_ppo.yaml \
        TAU2_TRAIN_EPOCHS="${PPO_EPOCHS}" \
          bash "\$REPO/scripts/tau2/run_user_aware_ppo.sh" "${ARM_NAME}" formal \
            "\${PPO_4GPU_OVRS[@]}" \
            critic_user_memory=false \
            critic_user_scenario=false \
            user_memory_enabled=true \
            actor.adv_norm.mean_level=batch \
            actor.adv_norm.std_level=batch \
            user_loss_agg_mode=none \
            user_grad_cosine_freq="${GRAD_COS_FREQ}"
      fi
    ) 9>"\$STUDY_ROOT/.lock-${ARM_NAME}"
    ;;

  grpo_3user_groupmixed)
    (
      flock -n 9 || { echo "ERROR: Lock held for ${ARM_NAME}" >&2; exit 1; }
      if find "\$RUN_ROOT/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
        echo "=== [Train] SKIP ${ARM_NAME} (globalstep119 already complete) ==="
      else
        TAU2_GRPO_ROLLOUT_BACKEND=sglang:d2p1t1 \
        TAU2_GRPO_ACTOR_BACKEND=fsdp:d2p1t1 \
        TAU2_TRAIN_EPOCHS="${GRPO_EPOCHS}" \
          bash "\$REPO/scripts/tau2/run_tau2_grpo.sh" 3user-groupmixed "${ARM_NAME}" "${GRPO_DOMAIN_ARG}" formal \
            "offline_eval_only=${OFFLINE_EVAL_BOOL}" \
            cluster.n_gpus_per_node=4 \
            "saver.freq_steps=${CHECKPOINT_EVERY}" \
            "recover.freq_steps=${CHECKPOINT_EVERY}" \
            user_memory_enabled=true \
            user_grad_cosine_freq="${GRAD_COS_FREQ}" \
            "\${TRAIN_JUDGE_OVRS[@]}"
      fi
    ) 9>"\$STUDY_ROOT/.lock-${ARM_NAME}"
    ;;
esac

if [[ "${POST_TRAIN_EVAL}" -eq 0 ]]; then
  echo "=== PURE TRAINING COMPLETE (POST_TRAIN_EVAL=0): ${ARM_NAME} ==="
  exit 0
fi

echo "=== [Phase 2/3] Stopping training user servers before 4-GPU offline Seen-3 eval & prune ==="
bash "\$D/bin/serve-local-users.sh" stop all || true
sleep 5

EVAL_JUDGE_ARGS=()
if [[ "${JUDGE_MODE}" == "external" ]]; then
  _jkey="\$(cat "$JUDGE_API_KEY_FILE" 2>/dev/null || echo EMPTY)"
  if [[ -n "$JUDGE_URL" ]] && curl -fsS --max-time 5 -H "Authorization: Bearer \${_jkey}" "${JUDGE_URL%/}/models" >/dev/null 2>&1; then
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

echo "=== [Phase 2/3] Evaluating ALL saved checkpoints of ${ARM_NAME} on Seen-3 τ²-bench (GPUs \$EVAL_4_GPUS) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$SEEN_OUT" \
  --arm-run-root "\$RUN_ROOT" \
  --users "qwen3-4b,qwen35-4b,qwen38-27b" \
  --gpus "\$EVAL_4_GPUS" \
  "\${EVAL_JUDGE_ARGS[@]}" \
  --skip-nb \
  2>&1 | tee -a "\$RUN_ROOT/launch/post_train_seen_tau2.log"

echo "=== [Phase 2/3] Selecting Seen-3 best + latest, pruning intermediate ckpts, finalizing Drive staging ==="
SELECTED_CKPTS="\$(
  \$REPO/.venv/bin/python -u \$REPO/scripts/eval/prune_tau2_ckpts_best_latest.py \
    --run-root "\$RUN_ROOT" \
    --tau2-out "$SEEN_OUT/tau2" \
    --prune-non-best-latest \
    --prune-recover \
    --finalize-staging \
    --print-selected-ckpts
)"
echo "=== Selected best+latest checkpoints: \$SELECTED_CKPTS ==="

echo "=== [Phase 3/3] Evaluating retained best+latest on Seen-3 AgentNoiseBench (ms200) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$SEEN_OUT" \
  --ckpts "\$SELECTED_CKPTS" \
  --users "qwen3-4b,qwen35-4b,qwen38-27b" \
  --gpus "\$EVAL_4_GPUS" \
  "\${EVAL_JUDGE_ARGS[@]}" \
  --skip-tau2 \
  --nb-parallel 14 \
  --nb-conc 16 \
  2>&1 | tee -a "\$RUN_ROOT/launch/post_train_seen_nb.log"

if [[ "${UNSEEN_EVAL}" -eq 1 ]]; then
  echo "=== [Phase 3/3] Evaluating retained best+latest on Unseen-4 (τ² + NB ms200) ==="
  \$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
    --out-root "$BATCH1_OUT" \
    --ckpts "\$SELECTED_CKPTS" \
    --users "ministral-3-3b,gemma-4-e4b" \
    --gpus "\$EVAL_4_GPUS" \
    "\${EVAL_JUDGE_ARGS[@]}" \
    --nb-parallel 14 \
    --nb-conc 16 \
    2>&1 | tee -a "\$RUN_ROOT/launch/post_train_unseen_batch1.log"

  \$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
    --out-root "$EXTRA3_OUT" \
    --ckpts "\$SELECTED_CKPTS" \
    --users "gemma-4-12b" \
    --gpus "\$EVAL_4_GPUS" \
    "\${EVAL_JUDGE_ARGS[@]}" \
    --nb-parallel 14 \
    --nb-conc 16 \
    2>&1 | tee -a "\$RUN_ROOT/launch/post_train_unseen_gemma12b.log"

  \$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
    --out-root "$GLM_OUT" \
    --ckpts "\$SELECTED_CKPTS" \
    --users "glm-4.7-flash" \
    --user-max-tokens 512 \
    --gpus "\$EVAL_4_GPUS" \
    "\${EVAL_JUDGE_ARGS[@]}" \
    --nb-parallel 14 \
    --nb-conc 16 \
    2>&1 | tee -a "\$RUN_ROOT/launch/post_train_unseen_glm47.log"
fi

echo "=== ALL τ² TRAIN + SEEN-3 PRUNE + UNSEEN EVAL STAGES COMPLETE: ${ARM_NAME} ==="
EOF
)

RJOB_ARGS=(
  submit
  --name "$JOB_NAME"
  --namespace ailab-llmagent
  --charged-group llmagent_sle_gpu
  --private-machine group
  --priority "$PRIORITY"
  --gpu "$NUM_GPUS"
  --cpu "$NUM_CPUS"
  --memory "$MEM_MIB"
  -P 1
)
if [[ "$PRIVILEGED" == "1" ]]; then
  RJOB_ARGS+=(--privileged true)
fi
if [[ -n "$NODE_TAG" ]]; then
  RJOB_ARGS+=(--positive-tags "$NODE_TAG")
fi
RJOB_ARGS+=(
  --enable-sshd
  --share-host-shm True
  --mount
  gpfs://gpfs2/gpfs2-agent-sle/phai-labs:/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs
  gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public
  --image registry.h.pjlab.org.cn/library/ml-base:22.04-pjlab
)

echo "[PLAN] tau2 train: domain=${DOMAIN} arm=${ARM_KIND} (${ARM_NAME}) ckpt_every=${CHECKPOINT_EVERY} online_eval=${ONLINE_EVAL} post_eval_prune=${POST_TRAIN_EVAL} unseen_eval=${UNSEEN_EVAL} judge_mode=${JUDGE_MODE} priority=${PRIORITY} node_tag=${NODE_TAG:-<any>}"
if [[ "$DO_SUBMIT" -eq 0 ]]; then
  RJOB_ARGS+=(--dry-run True)
  echo "[DRY-RUN] rjob ${RJOB_ARGS[*]} -- bash -lc <POD_CMD>"
  if ! command -v rjob >/dev/null 2>&1; then
    echo "[DRY-RUN] (rjob CLI not installed locally; plan validated successfully)"
    exit 0
  fi
else
  echo "[SUBMIT] rjob ${RJOB_ARGS[*]} -- bash -lc <POD_CMD>"
fi

if [[ -f /etc/profile.d/ssh-init.sh ]]; then
  # shellcheck disable=SC1091
  source /etc/profile.d/ssh-init.sh 2>/dev/null || true
fi
exec rjob "${RJOB_ARGS[@]}" -- bash -lc "$POD_CMD"
