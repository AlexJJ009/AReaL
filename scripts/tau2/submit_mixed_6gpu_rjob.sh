#!/usr/bin/env bash
# Submit a decoupled 6-GPU Dual-Domain (Airline + Retail, 1,920 tasks) pure-training
# RJob (SKIP_OFFLINE_EVAL=1, priority=2 by default, pinned explicitly to NODE_TAG).
#
# Supported ARM_KIND values:
#   - uacritic_emalen       : shared 30-step critic warmup (`mixed-warmup-uacritic-3user-s30`,
#                             flock-protected) + 120-step full UA-PPO (`user_ema_len`, clip [0.5, 2.0])
#   - uacritic_userseq128   : shared 30-step critic warmup (`mixed-warmup-uacritic-3user-s30`,
#                             flock-protected) + 120-step full UA-PPO (`user_seq`, L_min=128)
#   - uacritic_bal          : shared 30-step critic warmup + 120-step UA-PPO (`user_bal`)
#   - base_1user_27b_whiten : 120-step single-27B standard batch-whitened PPO
#   - base_3user_whiten     : 120-step 3-user blind-critic standard batch-whitened PPO
#   - grpo_3user_groupmixed : 120-step 3-user group_mixed GRPO (16 prompts x 8 samples)
#
# All arms enable full training-dynamics logging (`user_memory_enabled=true`, plus
# `user_grad_cosine_freq=10` on multi-user arms) and exit cleanly after Step-120
# checkpointing so decoupled 2-GPU evaluation can run independently.
#
# Default mode runs `rjob submit --dry-run True`; pass `--submit` to actually submit.
set -euo pipefail

DO_SUBMIT=0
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
    *)
      echo "Usage: $0 [--dry-run|--submit]" >&2
      exit 2
      ;;
  esac
done

ARM_KIND="${ARM_KIND:-uacritic_userseq128}"
NODE_TAG="${NODE_TAG:?Must explicitly pin NODE_TAG (e.g. node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn)}"
PRIORITY="${PRIORITY:-2}"
NUM_CPUS="${NUM_CPUS:-64}"
MEM_MIB="${MEM_MIB:-786432}"

WARMUP_STEPS="${WARMUP_STEPS:-30}"
WARMUP_ARM="${WARMUP_ARM:-mixed-warmup-uacritic-3user-s${WARMUP_STEPS}}"
WARMUP_BIAS_INIT="${WARMUP_BIAS_INIT:-0.35}"
USER_SEQ_MIN_TOKENS="${USER_SEQ_MIN_TOKENS:-128}"
USER_EMA_LEN_CLIP_MIN="${USER_EMA_LEN_CLIP_MIN:-0.5}"
USER_EMA_LEN_CLIP_MAX="${USER_EMA_LEN_CLIP_MAX:-2.0}"
GRAD_COS_FREQ="${GRAD_COS_FREQ:-10}"
CHECKPOINT_KEEP="${CHECKPOINT_KEEP:-2}"
MIN_FREE_GIB="${MIN_FREE_GIB:-40}"
EXTERNAL_JUDGE_URL="${EXTERNAL_JUDGE_URL:-http://100.96.66.174:23010/v1}"
EXTERNAL_JUDGE_MODEL="${EXTERNAL_JUDGE_MODEL:-Qwen/Qwen3.8-27B-BF16}"

case "$ARM_KIND" in
  uacritic_emalen)
    ARM_NAME="${ARM_NAME:-mixed-m1-uacritic-emalen-w${WARMUP_STEPS}mem}"
    DEFAULT_JOB_PREFIX="lgx-mixed-uacritic-emalen-w${WARMUP_STEPS}-6gpu"
    UA_AGG_MODE="user_ema_len"
    UA_MIN_TOK="0"
    ;;
  uacritic_userseq128)
    ARM_NAME="${ARM_NAME:-mixed-m1-uacritic-userseq128-w${WARMUP_STEPS}mem}"
    DEFAULT_JOB_PREFIX="lgx-mixed-uacritic-userseq128-w${WARMUP_STEPS}-6gpu"
    UA_AGG_MODE="user_seq"
    UA_MIN_TOK="${USER_SEQ_MIN_TOKENS}"
    ;;
  uacritic_bal)
    ARM_NAME="${ARM_NAME:-mixed-m1-uacritic-bal-w${WARMUP_STEPS}mem}"
    DEFAULT_JOB_PREFIX="lgx-mixed-uacritic-bal-w${WARMUP_STEPS}-6gpu"
    UA_AGG_MODE="user_bal"
    UA_MIN_TOK="0"
    ;;
  base_1user_27b_whiten)
    ARM_NAME="${ARM_NAME:-mixed-base-1user-27b-whiten}"
    DEFAULT_JOB_PREFIX="lgx-mixed-base-1user-27b-whiten-6gpu"
    UA_AGG_MODE=""
    UA_MIN_TOK="0"
    ;;
  base_3user_whiten)
    ARM_NAME="${ARM_NAME:-mixed-base-3user-whiten}"
    DEFAULT_JOB_PREFIX="lgx-mixed-base-3user-whiten-6gpu"
    UA_AGG_MODE=""
    UA_MIN_TOK="0"
    ;;
  grpo_3user_groupmixed)
    ARM_NAME="${ARM_NAME:-mixed-grpo-3user-groupmixed}"
    DEFAULT_JOB_PREFIX="lgx-mixed-grpo-3user-groupmixed-6gpu"
    UA_AGG_MODE=""
    UA_MIN_TOK="0"
    ;;
  *)
    echo "ERROR: Unsupported ARM_KIND=$ARM_KIND" >&2
    exit 2
    ;;
esac

HOST_SHORT="host"
if [[ "$NODE_TAG" == *0111* ]]; then
  HOST_SHORT="0111"
elif [[ "$NODE_TAG" == *1745* ]]; then
  HOST_SHORT="1745"
fi
JOB_NAME="${JOB_NAME:-${DEFAULT_JOB_PREFIX}-${HOST_SHORT}}"

POD_CMD=$(cat <<EOF
set -euo pipefail
ln -sfn /mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs /root/phai-data
ln -sfn /root/phai-data/root-config/phai-dev /root/phai-dev
mkdir -p /root/.local/share/uv
ln -sfn /root/phai-data/lgx/.uv-python /root/.local/share/uv/python
D=/root/phai-data/lgx
REPO=\$D/Areal
if [[ -f \$REPO/scripts/ailab/lib.sh ]]; then
  source \$REPO/scripts/ailab/lib.sh
elif [[ -f \$D/bin/lib.sh ]]; then
  source \$D/bin/lib.sh
fi
SERVE_LOCAL_USERS_SH="\$REPO/scripts/ailab/serve-local-users.sh"
if [[ ! -r "\$SERVE_LOCAL_USERS_SH" && -r "\$D/bin/serve-local-users.sh" ]]; then
  SERVE_LOCAL_USERS_SH="\$D/bin/serve-local-users.sh"
fi
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:\${LD_LIBRARY_PATH:-}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export AREAL_PORT_RANGE=10000:29999
export PYTHONPATH=\$REPO
export SGLANG_GATEWAY_PY=/root/phai-dev/bin/sglang-serve/gateway.py
export SGLANG_API_KEY_FILE=/root/phai-dev/home/.config/phai-keys/sglang-gateway.key
cd \$REPO

cleanup_users() {
  bash "\$SERVE_LOCAL_USERS_SH" stop all || true
}
trap cleanup_users EXIT INT TERM

STUDY_ROOT="\$D/ppo-runs/user-aware-ppo"
mkdir -p "\$STUDY_ROOT"
echo "=== [Precheck] GPFS disk space ==="
df -h /root/phai-data
_avail_gib="\$(df -BG --output=avail /root/phai-data | tail -n 1 | tr -dc '0-9')"
if [[ "\$_avail_gib" =~ ^[0-9]+$ ]] && (( _avail_gib < $MIN_FREE_GIB )); then
  echo "ERROR: GPFS /root/phai-data only has \${_avail_gib} GiB free (< ${MIN_FREE_GIB} GiB required). Clean space before training." >&2
  exit 1
fi

echo "=== [Precheck] Selecting 6 clean physical GPUs (<2048 MiB used; avoids privileged resident GPUs) ==="
ls -la /dev/nvidia* 2>/dev/null || true
FREE_GPUS_CSV=""
for _g in \$(seq 1 13); do
  _smi="\$(/usr/bin/nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits 2>&1 || true)"
  echo "[\$(date +%T)] nvidia-smi (\$_g/13):"
  echo "\$_smi"
  FREE_GPUS_CSV="\$(echo "\$_smi" | awk -F',' '{gsub(/ /,"",\$1); gsub(/ /,"",\$2); if(\$1 ~ /^[0-9]+\$/ && \$2 ~ /^[0-9]+\$/ && (\$2+0) < 2048) printf "%s%s", (n++?",":""), \$1}')"
  _nfree="\$(echo "\$FREE_GPUS_CSV" | awk -F',' '{print (\$0==""?0:NF)}')"
  if (( _nfree >= 6 )); then
    break
  fi
  if (( _g < 13 )); then
    sleep 10
  fi
done
IFS=',' read -r -a FREE_ARR <<< "\$FREE_GPUS_CSV"
if (( \${#FREE_ARR[@]} < 6 )); then
  echo "ERROR: Need 6 clean GPUs (<2048 MiB used), only found \${#FREE_ARR[@]} (\$FREE_GPUS_CSV)" >&2
  exit 1
fi
export QWEN38_27B_GPU="\${FREE_ARR[0]}"
export QWEN3_4B_GPU="\${FREE_ARR[1]}"
export QWEN35_4B_GPU="\${FREE_ARR[1]}"
export TAU2_TRAIN_GPUS="\${FREE_ARR[2]},\${FREE_ARR[3]},\${FREE_ARR[4]},\${FREE_ARR[5]}"
echo "=== Selected 6 clean GPUs: user_27b=\$QWEN38_27B_GPU user_4b=\$QWEN3_4B_GPU train=\$TAU2_TRAIN_GPUS ==="

echo "=== [0/2] Starting 3 local Qwen user simulators on GPUs \$QWEN38_27B_GPU & \$QWEN3_4B_GPU (via \$SERVE_LOCAL_USERS_SH) ==="
bash "\$SERVE_LOCAL_USERS_SH" start all
bash "\$SERVE_LOCAL_USERS_SH" smoke all

export TAU2_PPO_ARTIFACT_ROOT="\$D/ppo-runs"
export TAU2_AREAL_PACK="\$D/datasets/tau2-packs/areal-all-1982"
export SAO_ARTIFACT_ROOT="\$D/_artifacts/sao"
export HF_HUB_CACHE="\$D/_artifacts/sao/env/hf/hub"
export TAU2_DATA_DIR="\$D/datasets/tau2-data-fixed-v3/data"
export TAU2_USER_ENV_FILE="\$D/home/.config/local-user-gateway.env"
export TAU2_CHECKPOINT_EVERY=10
export TAU2_CHECKPOINT_KEEP="$CHECKPOINT_KEEP"
export TAU2_CHECKPOINT_KEEP_MODE=latest
export TAU2_ROLLOUT_DISABLE_RADIX_CACHE=false

JUDGE_OVRS=()
if [[ -n "$EXTERNAL_JUDGE_URL" ]]; then
  _jkey="\$(cat "\$SGLANG_API_KEY_FILE" 2>/dev/null || echo EMPTY)"
  if curl -fsS --max-time 5 -H "Authorization: Bearer \${_jkey}" "${EXTERNAL_JUDGE_URL%/}/models" >/dev/null 2>&1; then
    echo "=== Offloading training NL_ASSERTION judge to external $EXTERNAL_JUDGE_URL ($EXTERNAL_JUDGE_MODEL) ==="
    JUDGE_OVRS=(
      "econfig.nl_judge_llm=openai/$EXTERNAL_JUDGE_MODEL"
      "econfig.nl_judge_llm_base_url=$EXTERNAL_JUDGE_URL"
    )
  else
    echo "=== External judge unreachable at $EXTERNAL_JUDGE_URL; keeping local GPU 0 FP8 judge ==="
  fi
fi

PPO_4GPU_OVRS=(
  offline_eval_only=true
  cluster.n_gpus_per_node=4
  rollout.backend=sglang:d1p1t1
  actor.backend=fsdp:d3p1t1
  "domains=[airline,retail]"
  "eval_domains=[airline,retail]"
  "econfig.domain=mixed"
  "\${JUDGE_OVRS[@]}"
)

case "$ARM_KIND" in
  uacritic_emalen|uacritic_userseq128|uacritic_bal)
    WARMUP_ROOT="\$STUDY_ROOT/$WARMUP_ARM"
    WARMUP_MEM="\$WARMUP_ROOT/user_memory_state.json"
    (
      flock -x 9
      if [[ -f "\$WARMUP_MEM" ]] && find "\$WARMUP_ROOT/checkpoints" -type d -path '*/critic/epoch*globalstep*' 2>/dev/null | grep -q .; then
        echo "=== [1/2] SKIP shared dual-domain warmup ($WARMUP_ARM already ready) ==="
      else
        echo "=== [1/2] Shared Dual-Domain Warmup: $WARMUP_ARM (${WARMUP_STEPS} pure critic steps, bias_init=${WARMUP_BIAS_INIT}) ==="
        TAU2_PPO_CONFIG=config_multi_user_ppo.yaml \
        TAU2_TRAIN_EPOCHS=2 \
        TAU2_CHECKPOINT_EVERY="${WARMUP_STEPS}" \
        TAU2_CHECKPOINT_KEEP=1 \
          bash "\$REPO/scripts/tau2/run_user_aware_ppo.sh" "$WARMUP_ARM" formal \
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

    WARMUP_CRITIC_CKPT="\$(find "\$WARMUP_ROOT/checkpoints" -type d -path '*/critic/epoch*globalstep*' 2>/dev/null | sed -E 's/.*globalstep([0-9]+)\$/\1 &/' | sort -n | tail -1 | awk '{print \$2}')"
    if [[ -z "\$WARMUP_CRITIC_CKPT" || ! -f "\$WARMUP_MEM" ]]; then
      echo "ERROR: Dual-domain warmup artifacts missing under \$WARMUP_ROOT" >&2
      exit 1
    fi

    (
      flock -n 9 || { echo "ERROR: Another job already holds lock for $ARM_NAME" >&2; exit 1; }
      if find "\$STUDY_ROOT/$ARM_NAME/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
        echo "=== [2/2] SKIP $ARM_NAME (globalstep119 already complete) ==="
      else
        echo "=== [2/2] Train Dual-Domain UA-PPO: $ARM_NAME (120 steps, mode=${UA_AGG_MODE} min_tok=${UA_MIN_TOK} ema_clip=[${USER_EMA_LEN_CLIP_MIN},${USER_EMA_LEN_CLIP_MAX}]) ==="
        TAU2_PPO_CONFIG=config_multi_user_ppo.yaml \
        TAU2_TRAIN_EPOCHS=8 \
          bash "\$REPO/scripts/tau2/run_user_aware_ppo.sh" "$ARM_NAME" formal \
            "\${PPO_4GPU_OVRS[@]}" \
            critic_user_memory=true \
            critic_user_scenario=true \
            user_memory_enabled=true \
            "critic.path=\${WARMUP_CRITIC_CKPT}" \
            "user_memory_init_path=\${WARMUP_MEM}" \
            num_critic_only_steps=0 \
            user_loss_agg_mode="${UA_AGG_MODE}" \
            user_seq_min_tokens="${UA_MIN_TOK}" \
            user_ema_len_clip_min="${USER_EMA_LEN_CLIP_MIN}" \
            user_ema_len_clip_max="${USER_EMA_LEN_CLIP_MAX}" \
            user_grad_cosine_freq="${GRAD_COS_FREQ}"
      fi
    ) 9>"\$STUDY_ROOT/.lock-${ARM_NAME}"
    ;;

  base_1user_27b_whiten)
    (
      flock -n 9 || { echo "ERROR: Another job already holds lock for $ARM_NAME" >&2; exit 1; }
      if find "\$STUDY_ROOT/$ARM_NAME/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
        echo "=== [1/1] SKIP $ARM_NAME (globalstep119 already complete) ==="
      else
        echo "=== [1/1] Train Dual-Domain Single-27B Whitened PPO: $ARM_NAME (120 steps) ==="
        TAU2_PPO_CONFIG=config_user_aware_ppo.yaml \
        TAU2_TRAIN_EPOCHS=8 \
          bash "\$REPO/scripts/tau2/run_user_aware_ppo.sh" "$ARM_NAME" formal \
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
      flock -n 9 || { echo "ERROR: Another job already holds lock for $ARM_NAME" >&2; exit 1; }
      if find "\$STUDY_ROOT/$ARM_NAME/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
        echo "=== [1/1] SKIP $ARM_NAME (globalstep119 already complete) ==="
      else
        echo "=== [1/1] Train Dual-Domain 3-User Whitened PPO: $ARM_NAME (120 steps, full dynamics) ==="
        TAU2_PPO_CONFIG=config_multi_user_ppo.yaml \
        TAU2_TRAIN_EPOCHS=8 \
          bash "\$REPO/scripts/tau2/run_user_aware_ppo.sh" "$ARM_NAME" formal \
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
      flock -n 9 || { echo "ERROR: Another job already holds lock for $ARM_NAME" >&2; exit 1; }
      if find "\$STUDY_ROOT/$ARM_NAME/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
        echo "=== [1/1] SKIP $ARM_NAME (globalstep119 already complete) ==="
      else
        echo "=== [1/1] Train Dual-Domain 3-User GroupMixed GRPO: $ARM_NAME (120 steps, full dynamics) ==="
        TAU2_GRPO_ROLLOUT_BACKEND=sglang:d2p1t1 \
        TAU2_GRPO_ACTOR_BACKEND=fsdp:d2p1t1 \
        TAU2_TRAIN_EPOCHS=1 \
          bash "\$REPO/scripts/tau2/run_tau2_grpo.sh" 3user-groupmixed "$ARM_NAME" mixed formal \
            offline_eval_only=true \
            cluster.n_gpus_per_node=4 \
            user_memory_enabled=true \
            user_grad_cosine_freq="${GRAD_COS_FREQ}" \
            "\${JUDGE_OVRS[@]}"
      fi
    ) 9>"\$STUDY_ROOT/.lock-${ARM_NAME}"
    ;;
esac

echo "=== PURE TRAINING COMPLETE (decoupled 2-GPU eval handled externally): $ARM_NAME ==="
EOF
)

RJOB_ARGS=(
  submit
  --name "$JOB_NAME"
  --namespace ailab-llmagent
  --charged-group llmagent_sle_gpu
  --private-machine group
  --positive-tags "$NODE_TAG"
  --priority "$PRIORITY"
  --gpu 6
  --cpu "$NUM_CPUS"
  --memory "$MEM_MIB"
  -P 1
  --enable-sshd
  --share-host-shm True
  --mount
  gpfs://gpfs2/gpfs2-agent-sle/phai-labs:/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs
  gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public
  --image registry.h.pjlab.org.cn/library/ml-base:22.04-pjlab
)
if [[ "${PRIVILEGED:-0}" == "1" ]]; then
  RJOB_ARGS+=(--privileged true)
fi

if [[ "$DO_SUBMIT" -eq 0 ]]; then
  RJOB_ARGS+=(--dry-run True)
  echo "[DRY-RUN] rjob ${RJOB_ARGS[*]} -- bash -lc <POD_CMD>"
else
  echo "[SUBMIT] rjob ${RJOB_ARGS[*]} -- bash -lc <POD_CMD>"
fi

if [[ -f /etc/profile.d/ssh-init.sh ]]; then
  # shellcheck disable=SC1091
  source /etc/profile.d/ssh-init.sh 2>/dev/null || true
fi
exec rjob "${RJOB_ARGS[@]}" -- bash -lc "$POD_CMD"
