#!/usr/bin/env bash
# Submit the 3-GPU unseen cross-family evaluation RJob on host 0111 (priority=2).
# Default mode runs `rjob submit --dry-run True`; pass `--submit` to actually submit.
#
# Examples:
#   # 1) Step-1 heterogeneity gate (~25-30 min, pre-training base actor only, τ² only):
#   CKPTS=base-sft-step0 ./scripts/benchmark/eval/submit_unseen_crossfamily_rjob.sh --skip-nb --submit
#
#   # 2) Dry-run (default) full matrix with self-contained local 27B-FP8 judge:
#   ./scripts/benchmark/eval/submit_unseen_crossfamily_rjob.sh
#
#   # 3) Submit full matrix pointing at the movable 27B-BF16 service once restarted:
#   JUDGE_MODE=external JUDGE_URL=http://100.x.x.x:23010/v1 \
#     ./scripts/benchmark/eval/submit_unseen_crossfamily_rjob.sh --submit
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

JOB_NAME="${JOB_NAME:-lgx-unseen-xfam-eval}"
NODE_TAG="${NODE_TAG:-node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn}"
PRIORITY="${PRIORITY:-2}"
JUDGE_MODE="${JUDGE_MODE:-local-fp8}"
JUDGE_URL="${JUDGE_URL:-}"
JUDGE_ENDPOINT_JSON="${JUDGE_ENDPOINT_JSON:-}"
JUDGE_MODEL="${JUDGE_MODEL:-}"
JUDGE_API_KEY_FILE="${JUDGE_API_KEY_FILE:-/root/phai-data/root-config/phai-dev/home/.config/phai-keys/sglang-gateway.key}"
OUT_ROOT="${OUT_ROOT:-/root/phai-data/lgx/eval-runs/20261208-unseen-crossfamily}"
CKPTS="${CKPTS:-base-sft-step0,retail-base-1user-27b-whiten-step120,retail-m1-uacritic-bal-step120,retail-grpo-3user-groupmixed-step120}"

EVAL_CMD_ARGS=(
  --out-root "$OUT_ROOT"
  --ckpts "$CKPTS"
  --judge-mode "$JUDGE_MODE"
  --judge-api-key-file "$JUDGE_API_KEY_FILE"
)
if [[ -n "$JUDGE_URL" ]]; then
  EVAL_CMD_ARGS+=(--judge-url "$JUDGE_URL")
fi
if [[ -n "$JUDGE_ENDPOINT_JSON" ]]; then
  EVAL_CMD_ARGS+=(--judge-endpoint-json "$JUDGE_ENDPOINT_JSON")
fi
if [[ -n "$JUDGE_MODEL" ]]; then
  EVAL_CMD_ARGS+=(--judge-model "$JUDGE_MODEL")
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
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py $QUOTED_EVAL_ARGS 2>&1 | tee -a $OUT_ROOT/rjob.log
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
  --gpu 3
  --cpu 32
  --memory 393216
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
