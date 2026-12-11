#!/usr/bin/env bash
# Decoupled 2-GPU offline evaluation RJob launcher (priority=2 by default).
#
# GPU layout inside the 2-GPU pod:
#   GPU 0: User simulator (dedicated 78% VRAM w/ external 27B-BF16 judge,
#          or user + local 27B-FP8 judge fallback <= 88% VRAM).
#   GPU 1: 4B Policy checkpoint (dedicated 80% VRAM, L1 RadixCache ON, HiCache OFF).
#
# Supports two modes via EVAL_MODE:
#   - `pending` (default): completes all missing paper evaluations across
#       unseen users (3user-whiten + 3user-naive + glm-4.7-flash mt512 + gemma-4-12b NB)
#       AND auto-evaluates newly trained step-120 checkpoints if already present on disk.
#   - `ckpt`: evaluates explicit comma-separated `CKPTS` on BOTH the 3 seen Qwen users
#       (into 20261129-unified-tau2-noisebench) and the 4 kept/candidate unseen users
#       (ministral-3-3b, gemma-4-e4b, gemma-4-12b, glm-4.7-flash mt512).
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

JOB_NAME="${JOB_NAME:-lgx-eval-2gpu-1745}"
NODE_TAG="${NODE_TAG:-node/gpu-lg-cmc-h-h200-1745.host.h.pjlab.org.cn}"
PRIORITY="${PRIORITY:-2}"
NUM_CPUS="${NUM_CPUS:-24}"
MEM_MIB="${MEM_MIB:-262144}"
USE_PRIVILEGED="${USE_PRIVILEGED:-auto}"
if [[ "$USE_PRIVILEGED" == "auto" ]]; then
  if [[ "$NODE_TAG" == *0111* ]]; then
    USE_PRIVILEGED="1"
  else
    USE_PRIVILEGED="0"
  fi
fi

EVAL_MODE="${EVAL_MODE:-pending}"
CKPTS="${CKPTS:-}"
CUSTOM_OUT_ROOT="${CUSTOM_OUT_ROOT:-}"
CUSTOM_USERS="${CUSTOM_USERS:-}"
CUSTOM_EXTRA_ARGS="${CUSTOM_EXTRA_ARGS:-}"
UNSEEN_CKPTS="${UNSEEN_CKPTS:-base-sft-step0,retail-base-1user-27b-whiten-step120,retail-base-3user-whiten-step120,retail-base-3user-naive-step120,retail-m1-uacritic-bal-step120,retail-grpo-3user-groupmixed-step120}"
USER_MAX_TOKENS="${USER_MAX_TOKENS:-512}"
NB_PARALLEL="${NB_PARALLEL:-10}"
NB_CONC="${NB_CONC:-14}"

SEEN_OUT="${SEEN_OUT:-/root/phai-data/lgx/eval-runs/20261129-unified-tau2-noisebench}"
BATCH1_OUT="${BATCH1_OUT:-/root/phai-data/lgx/eval-runs/20261208-unseen-crossfamily}"
EXTRA3_OUT="${EXTRA3_OUT:-/root/phai-data/lgx/eval-runs/20261209-unseen-extra3}"
GLM_OUT="${GLM_OUT:-/root/phai-data/lgx/eval-runs/20261210-glm47-mt512}"

JUDGE_MODE="${JUDGE_MODE:-external}"
JUDGE_URL="${JUDGE_URL:-http://100.96.66.33:23010/v1}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen3.8-27B-BF16}"
JUDGE_API_KEY_FILE="${JUDGE_API_KEY_FILE:-/root/phai-data/root-config/phai-dev/home/.config/phai-keys/sglang-gateway.key}"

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
mkdir -p "$SEEN_OUT" "$BATCH1_OUT" "$EXTRA3_OUT" "$GLM_OUT"
cd \$REPO

echo "=== [Precheck] Selecting 2 clean GPUs (<2048 MiB used; avoids privileged resident GPUs on 0111) ==="
ls -la /dev/nvidia* 2>/dev/null || true
FREE_GPUS_CSV=""
for _g in \$(seq 1 13); do
  _smi="\$(/usr/bin/nvidia-smi --query-gpu=index,pci.bus_id,memory.used,memory.free,memory.total --format=csv,noheader,nounits 2>&1 || true)"
  echo "[\$(date +%T)] nvidia-smi (\$_g/13):"
  echo "\$_smi"
  FREE_GPUS_CSV="\$(echo "\$_smi" | awk -F',' '{gsub(/ /,"",\$1); gsub(/ /,"",\$3); if(\$3+0 < 2048) printf "%s%s", (n++?",":""), \$1}')"
  _nfree="\$(echo "\$FREE_GPUS_CSV" | awk -F',' '{print (\$0==""?0:NF)}')"
  if (( _nfree >= 2 )); then
    break
  fi
  /usr/bin/nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv 2>&1 || true
  if (( _g < 13 )); then
    sleep 10
  fi
done
IFS=',' read -r -a FREE_ARR <<< "\$FREE_GPUS_CSV"
if (( \${#FREE_ARR[@]} < 2 )); then
  echo "ERROR: Need 2 clean GPUs (<2048 MiB used), only found \${#FREE_ARR[@]} (\$FREE_GPUS_CSV)." >&2
  exit 1
fi
EVAL_GPUS="\${FREE_ARR[0]},\${FREE_ARR[1]}"
echo "=== Selected 2 clean GPUs for eval: EVAL_GPUS=\$EVAL_GPUS (from free: \$FREE_GPUS_CSV) ==="

JUDGE_ARGS=(--judge-mode local-fp8)
if [[ "$JUDGE_MODE" == "external" && -n "$JUDGE_URL" ]]; then
  _jkey="\$(cat "$JUDGE_API_KEY_FILE" 2>/dev/null || echo EMPTY)"
  if curl -fsS --max-time 5 -H "Authorization: Bearer \${_jkey}" "${JUDGE_URL%/}/models" >/dev/null 2>&1; then
    echo "=== External 27B-BF16 Judge healthy at $JUDGE_URL ($JUDGE_MODEL) ==="
    JUDGE_ARGS=(
      --judge-mode external
      --judge-url "$JUDGE_URL"
      --judge-model "$JUDGE_MODEL"
      --judge-api-key-file "$JUDGE_API_KEY_FILE"
    )
  else
    echo "=== WARNING: External judge unreachable at $JUDGE_URL; falling back to local-fp8 ==="
  fi
fi

run_eval_stage() {
  local out_root="\$1"
  local ckpts="\$2"
  local users="\$3"
  shift 3
  \$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
    --out-root "\$out_root" \
    --ckpts "\$ckpts" \
    --users "\$users" \
    --gpus "\$EVAL_GPUS" \
    "\${JUDGE_ARGS[@]}" \
    --policy-hicache-gb 0 \
    --nb-parallel "$NB_PARALLEL" \
    --nb-conc "$NB_CONC" \
    "\$@"
}

if [[ "$EVAL_MODE" == "custom" ]]; then
  if [[ -z "$CUSTOM_OUT_ROOT" || -z "$CUSTOM_USERS" || -z "$CKPTS" ]]; then
    echo "ERROR: EVAL_MODE=custom requires CUSTOM_OUT_ROOT, CUSTOM_USERS, and CKPTS." >&2
    exit 1
  fi
  echo "=== [2-GPU custom] out=$CUSTOM_OUT_ROOT users=$CUSTOM_USERS ckpts=$CKPTS extra=$CUSTOM_EXTRA_ARGS ==="
  # shellcheck disable=SC2086
  run_eval_stage "$CUSTOM_OUT_ROOT" "$CKPTS" "$CUSTOM_USERS" $CUSTOM_EXTRA_ARGS \
    2>&1 | tee -a "$CUSTOM_OUT_ROOT/rjob_2gpu_custom.log"
elif [[ "$EVAL_MODE" == "ckpt" ]]; then
  if [[ -z "$CKPTS" ]]; then
    echo "ERROR: EVAL_MODE=ckpt requires CKPTS=<comma-separated-ckpt-names>." >&2
    exit 1
  fi
  echo "=== [2-GPU ckpt 1/4] Seen 3-user (τ² + NB ms200): $CKPTS ==="
  run_eval_stage "$SEEN_OUT" "$CKPTS" "qwen3-4b,qwen35-4b,qwen38-27b" \
    2>&1 | tee -a "$SEEN_OUT/rjob_2gpu.log"

  echo "=== [2-GPU ckpt 2/4] Unseen ministral-3-3b,gemma-4-e4b (τ² + NB ms200): $CKPTS ==="
  run_eval_stage "$BATCH1_OUT" "$CKPTS" "ministral-3-3b,gemma-4-e4b" \
    2>&1 | tee -a "$BATCH1_OUT/rjob_2gpu.log"

  echo "=== [2-GPU ckpt 3/4] Unseen gemma-4-12b (τ² + NB ms200): $CKPTS ==="
  run_eval_stage "$EXTRA3_OUT" "$CKPTS" "gemma-4-12b" \
    2>&1 | tee -a "$EXTRA3_OUT/rjob_2gpu.log"

  echo "=== [2-GPU ckpt 4/4] Unseen glm-4.7-flash mt${USER_MAX_TOKENS} (τ² + NB ms200): $CKPTS ==="
  run_eval_stage "$GLM_OUT" "$CKPTS" "glm-4.7-flash" --user-max-tokens "$USER_MAX_TOKENS" \
    2>&1 | tee -a "$GLM_OUT/rjob_2gpu.log"
else
  echo "=== [2-GPU pending 1/5] τ²: ministral-3-3b,gemma-4-e4b (fills 3user-whiten & 3user-naive) ==="
  run_eval_stage "$BATCH1_OUT" "$UNSEEN_CKPTS" "ministral-3-3b,gemma-4-e4b" --skip-nb \
    2>&1 | tee -a "$BATCH1_OUT/rjob_2gpu.log"

  echo "=== [2-GPU pending 2/5] τ²: gemma-4-12b ==="
  run_eval_stage "$EXTRA3_OUT" "$UNSEEN_CKPTS" "gemma-4-12b" --skip-nb \
    2>&1 | tee -a "$EXTRA3_OUT/rjob_2gpu.log"

  echo "=== [2-GPU pending 3/5] τ² + NB: glm-4.7-flash (max_tokens=${USER_MAX_TOKENS}) ==="
  run_eval_stage "$GLM_OUT" "$UNSEEN_CKPTS" "glm-4.7-flash" --user-max-tokens "$USER_MAX_TOKENS" \
    2>&1 | tee -a "$GLM_OUT/rjob_2gpu.log"

  echo "=== [2-GPU pending 4/5] NB: ministral-3-3b,gemma-4-e4b (fills 3user-whiten & 3user-naive) ==="
  run_eval_stage "$BATCH1_OUT" "$UNSEEN_CKPTS" "ministral-3-3b,gemma-4-e4b" --skip-tau2 \
    2>&1 | tee -a "$BATCH1_OUT/rjob_2gpu.log"

  echo "=== [2-GPU pending 5/5] NB: gemma-4-12b ==="
  run_eval_stage "$EXTRA3_OUT" "$UNSEEN_CKPTS" "gemma-4-12b" --skip-tau2 \
    2>&1 | tee -a "$EXTRA3_OUT/rjob_2gpu.log"
fi

echo "=== ALL 2-GPU EVAL STAGES COMPLETE ==="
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
  --gpu 2
  --cpu "$NUM_CPUS"
  --memory "$MEM_MIB"
  -P 1
)
if [[ "$USE_PRIVILEGED" == "1" ]]; then
  RJOB_ARGS+=(--privileged true)
fi
RJOB_ARGS+=(
  --enable-sshd
  --share-host-shm True
  --mount
  gpfs://gpfs2/gpfs2-agent-sle/phai-labs:/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs
  gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public
  --image registry.h.pjlab.org.cn/library/ml-base:22.04-pjlab
)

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
