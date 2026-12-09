#!/usr/bin/env bash
# Submit a 1-GPU serial offline evaluation RJob on host 0111 (priority=6) so it can
# immediately claim the single free H200 slot (~247 GiB free RAM) on 0111.
#
# Execution order (all checkpointed & resumable; strictly L1 RadixCache ON, HiCache OFF
# across all SGLang 0.5.23 servers for consistent evaluation configuration):
#   Phase 1: ColBench-Backend (n=1000, T=0, max_steps=10) on base-sft-step0 x 6 users
#            (3 unseen cross-family + 3 Qwen with local FP8 strong user).
#   Phase 2: Unseen cross-family τ²-bench (mean@4) on 4 core checkpoints:
#            base-sft-step0, retail-base-1user-27b-whiten-step120,
#            retail-m1-uacritic-bal-step120, retail-grpo-3user-groupmixed-step120.
#   Phase 3: Unseen cross-family AgentNoiseBench (ms200) on the same 4 checkpoints.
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

JOB_NAME="${JOB_NAME:-lgx-eval-1gpu-0111}"
NODE_TAG="${NODE_TAG:-node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn}"
PRIORITY="${PRIORITY:-6}"
NUM_CPUS="${NUM_CPUS:-16}"
MEM_MIB="${MEM_MIB:-131072}"

COLBENCH_OUT="${COLBENCH_OUT:-/root/phai-data/lgx/eval-runs/20261209-colbench-backend-all}"
COLBENCH_CKPTS="${COLBENCH_CKPTS:-base-sft-step0}"
COLBENCH_TASKS="${COLBENCH_TASKS:-1000}"
COLBENCH_CONC="${COLBENCH_CONC:-64}"

UNSEEN_OUT="${UNSEEN_OUT:-/root/phai-data/lgx/eval-runs/20261208-unseen-crossfamily}"
UNSEEN_CKPTS="${UNSEEN_CKPTS:-base-sft-step0,retail-base-1user-27b-whiten-step120,retail-m1-uacritic-bal-step120,retail-grpo-3user-groupmixed-step120}"
POLICY_HICACHE_GB="${POLICY_HICACHE_GB:-0}"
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
export AREAL_PORT_RANGE=10000:29999
export PYTHONPATH=\$REPO
mkdir -p "$COLBENCH_OUT" "$UNSEEN_OUT"
cd \$REPO

echo "=== [Phase 1/3] ColBench-Backend 1-GPU serial (all 6 users, FP8 strong) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_colbench_backend.py \
  --out-root "$COLBENCH_OUT" \
  --ckpts "$COLBENCH_CKPTS" \
  --user-pool all \
  --gpus 0 \
  --num-tasks "$COLBENCH_TASKS" \
  --concurrency "$COLBENCH_CONC" \
  --policy-hicache-gb 0 \
  2>&1 | tee -a "$COLBENCH_OUT/rjob.log"

JUDGE_ARGS=(--judge-mode local-fp8)
if [[ "$JUDGE_MODE" == "external" && -n "$JUDGE_URL" ]]; then
  _jkey="\$(cat "$JUDGE_API_KEY_FILE" 2>/dev/null || echo EMPTY)"
  if curl -fsS --max-time 5 -H "Authorization: Bearer \${_jkey}" "${JUDGE_URL%/}/models" >/dev/null 2>&1; then
    echo "=== External 27B-BF16 Judge healthy at $JUDGE_URL ($JUDGE_MODEL); offloading judge off GPU 0 ==="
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

echo "=== [Phase 2/3] Unseen Cross-Family τ²-bench (4 ckpts x 3 unseen users, 1-GPU serial) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$UNSEEN_OUT" \
  --ckpts "$UNSEEN_CKPTS" \
  --gpus 0 \
  "\${JUDGE_ARGS[@]}" \
  --policy-hicache-gb "$POLICY_HICACHE_GB" \
  --skip-nb \
  2>&1 | tee -a "$UNSEEN_OUT/rjob.log"

echo "=== [Phase 3/3] Unseen Cross-Family AgentNoiseBench ms200 (4 ckpts x 3 unseen users, 1-GPU serial) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$UNSEEN_OUT" \
  --ckpts "$UNSEEN_CKPTS" \
  --gpus 0 \
  "\${JUDGE_ARGS[@]}" \
  --policy-hicache-gb "$POLICY_HICACHE_GB" \
  --skip-tau2 \
  2>&1 | tee -a "$UNSEEN_OUT/rjob.log"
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
  --gpu 1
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
