#!/usr/bin/env bash
# Submit the 3-GPU (or 2-GPU with external strong user) ColBench-Backend offline eval RJob on 0111.
# Default mode runs `rjob submit --dry-run True`; pass `--submit` to actually submit.
#
# Examples:
#   # 1) Dry-run (default), pre-training base actor x 3 unseen cross-family users (3 GPUs, priority=2):
#   ./scripts/benchmark/eval/submit_colbench_backend_rjob.sh
#
#   # 2) Submit pre-training base actor x 3 Qwen users (3 GPUs, ~20-30 min):
#   USER_POOL=qwen ./scripts/benchmark/eval/submit_colbench_backend_rjob.sh --submit
#
#   # 3) Submit 2-GPU mode using external 27B strong user:
#   USER_POOL=qwen NUM_GPUS=2 EXTERNAL_STRONG_URL=http://100.x.x.x:23010/v1 \
#     ./scripts/benchmark/eval/submit_colbench_backend_rjob.sh --submit
set -euo pipefail

DO_SUBMIT=0
EXTRA_EVAL_ARGS=()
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
    --)
      shift
      EXTRA_EVAL_ARGS+=("$@")
      break
      ;;
    *)
      EXTRA_EVAL_ARGS+=("$1")
      shift
      ;;
  esac
done

JOB_NAME="${JOB_NAME:-lgx-colbench-backend-eval}"
NODE_TAG="${NODE_TAG:-node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn}"
PRIORITY="${PRIORITY:-2}"
USER_POOL="${USER_POOL:-unseen}"
CKPTS="${CKPTS:-base-sft-step0}"
NUM_TASKS="${NUM_TASKS:-1000}"
CONCURRENCY="${CONCURRENCY:-64}"
EXTERNAL_STRONG_URL="${EXTERNAL_STRONG_URL:-}"
EXTERNAL_STRONG_MODEL="${EXTERNAL_STRONG_MODEL:-}"
OUT_ROOT="${OUT_ROOT:-/root/phai-data/lgx/eval-runs/20261209-colbench-backend-${USER_POOL}}"

if [[ -n "$EXTERNAL_STRONG_URL" ]]; then
  NUM_GPUS="${NUM_GPUS:-2}"
  GPU_LIST="${GPU_LIST:-0,1}"
  NUM_CPUS="${NUM_CPUS:-24}"
  MEM_MIB="${MEM_MIB:-262144}"
else
  NUM_GPUS="${NUM_GPUS:-3}"
  GPU_LIST="${GPU_LIST:-0,1,2}"
  NUM_CPUS="${NUM_CPUS:-32}"
  MEM_MIB="${MEM_MIB:-393216}"
fi

EVAL_CMD_ARGS=(
  --out-root "$OUT_ROOT"
  --ckpts "$CKPTS"
  --user-pool "$USER_POOL"
  --gpus "$GPU_LIST"
  --num-tasks "$NUM_TASKS"
  --concurrency "$CONCURRENCY"
)
if [[ -n "$EXTERNAL_STRONG_URL" ]]; then
  EVAL_CMD_ARGS+=(--external-strong-url "$EXTERNAL_STRONG_URL")
fi
if [[ -n "$EXTERNAL_STRONG_MODEL" ]]; then
  EVAL_CMD_ARGS+=(--external-strong-model "$EXTERNAL_STRONG_MODEL")
fi
if [[ ${#EXTRA_EVAL_ARGS[@]} -gt 0 ]]; then
  EVAL_CMD_ARGS+=("${EXTRA_EVAL_ARGS[@]}")
fi

printf -v QUOTED_EVAL_ARGS '%q ' "${EVAL_CMD_ARGS[@]}"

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
export AREAL_PORT_RANGE=10000:29999
export PYTHONPATH=\$REPO
mkdir -p $OUT_ROOT
cd \$REPO
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_colbench_backend.py $QUOTED_EVAL_ARGS 2>&1 | tee -a $OUT_ROOT/rjob.log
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
  --gpu "$NUM_GPUS"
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
