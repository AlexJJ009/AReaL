#!/usr/bin/env bash
# Submit the 6-GPU Retail-632 PPO warmup (30 steps) + training (120 steps) + step-120
# offline evaluation (τ²-bench + AgentNoiseBench ms200) RJob on host 0111 (priority=6).
#
# Why 6 GPUs on 0111:
#   gpu-27b-bf16 (priority=7) permanently holds 2 GPUs on 0111, leaving 6 GPUs max.
# Inside the 6-GPU pod (GPU 0..5):
#   GPU 0     : Qwen/Qwen3.8-27B-FP8          :23000 (strong user + unified NL judge)
#   GPU 1     : Qwen/Qwen3-4B-Instruct-2507   :23001 + Qwen/Qwen3.5-4B :23002
#   GPU 2..5  : AReaL PPO (4 GPUs: offline_eval_only=true, rollout sglang:d1p1t1 with
#               L1 RadixCache ON + actor/critic fsdp:d3p1t1 matching prior DP=3 runs)
#   After training completes, GPU 2..5 run step-120 offline τ²-bench + AgentNoiseBench
#   ms200 via eval_unified_matrix.py reusing GPU 0..1 local user simulators.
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

JOB_NAME="${JOB_NAME:-lgx-uacritic-w30-6gpu-0111}"
NODE_TAG="${NODE_TAG:-node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn}"
PRIORITY="${PRIORITY:-6}"
NUM_CPUS="${NUM_CPUS:-64}"
MEM_MIB="${MEM_MIB:-786432}"

WARMUP_STEPS="${WARMUP_STEPS:-30}"
WARMUP_ARM="${WARMUP_ARM:-warmup-uacritic-3user-retail-s${WARMUP_STEPS}}"
USER_SEQ_ARM="${USER_SEQ_ARM:-retail-m1-uacritic-userseq128-w${WARMUP_STEPS}mem}"
BAL_ARM="${BAL_ARM:-retail-m1-uacritic-bal-w${WARMUP_STEPS}mem}"
USER_SEQ_MIN_TOKENS="${USER_SEQ_MIN_TOKENS:-128}"
GRAD_COS_FREQ="${GRAD_COS_FREQ:-10}"
CHECKPOINT_KEEP="${CHECKPOINT_KEEP:-2}"
RUN_USER_SEQ="${RUN_USER_SEQ:-1}"
RUN_BAL_CONTROL="${RUN_BAL_CONTROL:-1}"
SKIP_OFFLINE_EVAL="${SKIP_OFFLINE_EVAL:-0}"
MIN_FREE_GIB="${MIN_FREE_GIB:-40}"
EXTERNAL_JUDGE_URL="${EXTERNAL_JUDGE_URL:-http://100.96.66.174:23010/v1}"
EXTERNAL_JUDGE_MODEL="${EXTERNAL_JUDGE_MODEL:-Qwen/Qwen3.8-27B-BF16}"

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
TRAIN_4_GPUS="\${FREE_ARR[2]},\${FREE_ARR[3]},\${FREE_ARR[4]},\${FREE_ARR[5]}"
echo "=== Selected 6 clean GPUs: user_27b=\$QWEN38_27B_GPU user_4b=\$QWEN3_4B_GPU train=\$TRAIN_4_GPUS ==="

echo "=== [0/4] Starting 3 local Qwen user simulators on GPUs \$QWEN38_27B_GPU & \$QWEN3_4B_GPU (via \$SERVE_LOCAL_USERS_SH) ==="
bash "\$SERVE_LOCAL_USERS_SH" start all
bash "\$SERVE_LOCAL_USERS_SH" smoke all

TRAIN_COMMON_ENV=(
  CUDA_DEVICE_ORDER=PCI_BUS_ID
  TAU2_TRAIN_GPUS="\$TRAIN_4_GPUS"
  TAU2_CHECKPOINT_KEEP="$CHECKPOINT_KEEP"
  TAU2_CHECKPOINT_KEEP_MODE=latest
  TAU2_ROLLOUT_DISABLE_RADIX_CACHE=false
  WARMUP_STEPS="$WARMUP_STEPS"
  WARMUP_ARM="$WARMUP_ARM"
  USER_SEQ_ARM="$USER_SEQ_ARM"
  BAL_ARM="$BAL_ARM"
  USER_SEQ_MIN_TOKENS="$USER_SEQ_MIN_TOKENS"
  GRAD_COS_FREQ="$GRAD_COS_FREQ"
)
TRAIN_4GPU_OVRS=(
  offline_eval_only=true
  cluster.n_gpus_per_node=4
  rollout.backend=sglang:d1p1t1
  actor.backend=fsdp:d3p1t1
)

if [[ -n "$EXTERNAL_JUDGE_URL" ]]; then
  _jkey="\$(cat "\$SGLANG_API_KEY_FILE" 2>/dev/null || echo EMPTY)"
  if curl -fsS --max-time 5 -H "Authorization: Bearer \${_jkey}" "${EXTERNAL_JUDGE_URL%/}/models" >/dev/null 2>&1; then
    echo "=== Offloading training NL_ASSERTION judge to external $EXTERNAL_JUDGE_URL ($EXTERNAL_JUDGE_MODEL) ==="
    TRAIN_4GPU_OVRS+=(
      "econfig.nl_judge_llm=openai/$EXTERNAL_JUDGE_MODEL"
      "econfig.nl_judge_llm_base_url=$EXTERNAL_JUDGE_URL"
    )
  else
    echo "=== External judge unreachable at $EXTERNAL_JUDGE_URL; keeping local GPU 0 FP8 judge ==="
  fi
fi

STUDY_ROOT="\$D/ppo-runs/user-aware-ppo"
mkdir -p "\$STUDY_ROOT"
echo "=== [Precheck] GPFS disk space ==="
df -h /root/phai-data
_avail_gib="\$(df -BG --output=avail /root/phai-data | tail -n 1 | tr -dc '0-9')"
if [[ "\$_avail_gib" =~ ^[0-9]+$ ]] && (( _avail_gib < $MIN_FREE_GIB )); then
  echo "ERROR: GPFS /root/phai-data only has \${_avail_gib} GiB free (< ${MIN_FREE_GIB} GiB required). Clean space before training." >&2
  exit 1
fi

WARMUP_MEM="\$STUDY_ROOT/$WARMUP_ARM/user_memory_state.json"
(
  flock -x 9
  if [[ -f "\$WARMUP_MEM" ]] && find "\$STUDY_ROOT/$WARMUP_ARM/checkpoints" -type d -path '*/critic/epoch*globalstep*' 2>/dev/null | grep -q .; then
    echo "=== [1/4] SKIP warmup ($WARMUP_ARM already has critic ckpt + user_memory_state.json) ==="
  else
    echo "=== [1/4] Warmup: $WARMUP_ARM (${WARMUP_STEPS} pure critic steps, 0 actor updates) ==="
    env "\${TRAIN_COMMON_ENV[@]}" bash "\$REPO/scripts/tau2/run_uacritic_user_seq_suite.sh" \
      warmup formal "\${TRAIN_4GPU_OVRS[@]}"
  fi
) 9>"\$STUDY_ROOT/.lock-${WARMUP_ARM}"

EVAL_CKPTS=""
if [[ "$RUN_USER_SEQ" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Another job already holds lock for $USER_SEQ_ARM" >&2; exit 1; }
    if find "\$STUDY_ROOT/$USER_SEQ_ARM/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
      echo "=== [2/4] SKIP $USER_SEQ_ARM (globalstep119 already complete) ==="
    else
      echo "=== [2/4] Train Method: $USER_SEQ_ARM (120 steps, user_seq + min_tok=${USER_SEQ_MIN_TOKENS}) ==="
      env "\${TRAIN_COMMON_ENV[@]}" bash "\$REPO/scripts/tau2/run_uacritic_user_seq_suite.sh" \
        user_seq formal "\${TRAIN_4GPU_OVRS[@]}"
    fi
  ) 9>"\$STUDY_ROOT/.lock-${USER_SEQ_ARM}"
  EVAL_CKPTS="${USER_SEQ_ARM}-step120"
fi

if [[ "$RUN_BAL_CONTROL" -eq 1 ]]; then
  (
    flock -n 9 || { echo "ERROR: Another job already holds lock for $BAL_ARM" >&2; exit 1; }
    if find "\$STUDY_ROOT/$BAL_ARM/checkpoints" -type d -name '*globalstep119' 2>/dev/null | grep -q .; then
      echo "=== [3/4] SKIP $BAL_ARM (globalstep119 already complete) ==="
    else
      echo "=== [3/4] Train Control: $BAL_ARM (120 steps, user_bal + w${WARMUP_STEPS}mem) ==="
      env "\${TRAIN_COMMON_ENV[@]}" bash "\$REPO/scripts/tau2/run_uacritic_user_seq_suite.sh" \
        bal formal "\${TRAIN_4GPU_OVRS[@]}"
    fi
  ) 9>"\$STUDY_ROOT/.lock-${BAL_ARM}"
  if [[ -n "\$EVAL_CKPTS" ]]; then
    EVAL_CKPTS="\${EVAL_CKPTS},${BAL_ARM}-step120"
  else
    EVAL_CKPTS="${BAL_ARM}-step120"
  fi
fi

if [[ -z "\$EVAL_CKPTS" ]]; then
  echo "ERROR: Both RUN_USER_SEQ=0 and RUN_BAL_CONTROL=0; nothing to train or evaluate." >&2
  exit 1
fi

if [[ "$SKIP_OFFLINE_EVAL" -eq 1 ]]; then
  echo "=== [4/4] SKIP offline eval (SKIP_OFFLINE_EVAL=1; decoupled 2-GPU eval mode). Trained checkpoints: \$EVAL_CKPTS ==="
else
  echo "=== [4/4] Offline Step-120 Eval (3-User τ²-bench + AgentNoiseBench ms200): \$EVAL_CKPTS ==="
  \$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unified_matrix.py \
    --gpus "\$TRAIN_4_GPUS" \
    --extra-27b-gpus "\${FREE_ARR[2]},\${FREE_ARR[3]}" \
    --policy-gpus "\${FREE_ARR[4]},\${FREE_ARR[5]}" \
    --ckpt-prefix "\$EVAL_CKPTS" \
    --nb-max-priority 9 \
    --max-steps 200 \
    --policy-hicache-gb 0
fi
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
  source /etc/profile.d/ssh-init.sh
fi
exec rjob "${RJOB_ARGS[@]}" -- bash -lc "$POD_CMD"
