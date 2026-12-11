#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Submit a 1-GPU (priority=2) ColBench-Backend offline evaluation RJob across the 5
# cross-family unseen users (`unseen5`: ministral-3-3b, gemma-4-e4b, glm-4.7-flash,
# glm-4.6v-flash, gemma-4-12b; gpt-oss-20b excluded).
#
# Evaluates ONLY `base-sft-step0` plus the GPFS-resident `best` and `latest` checkpoints
# of each completed ColBench arm by default (deduplicated automatically when best == latest).
# If intermediate curve checkpoints archived on Google Drive are passed via CKPTS=...,
# `--auto-restore-gdrive --cleanup-restored` pulls each checkpoint temporarily and cleans
# it up right after evaluating.
#
# Default mode runs `rjob submit --dry-run True`; pass `--submit` after user approval.
set -euo pipefail

DO_SUBMIT=0
EXTRA_ARGS=()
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
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

JOB_NAME="${JOB_NAME:-lgx-colbench-eval-unseen5-1gpu}"
PRIORITY="${PRIORITY:-2}"
NODE_TAG="${NODE_TAG:-}"
USER_POOL="${USER_POOL:-unseen5}"
PROMPT_FORMAT="${PROMPT_FORMAT:-chat}"
NUM_TASKS="${NUM_TASKS:-1000}"
CONCURRENCY="${CONCURRENCY:-64}"
OUT_ROOT="${OUT_ROOT:-/root/phai-data/lgx/eval-runs/20261212-colbench-${USER_POOL}-${PROMPT_FORMAT}}"
DEFAULT_CKPTS="base-sft-step0,colbench-base-1user-27b-whiten-best,colbench-base-1user-27b-whiten-latest,colbench-base-3user-whiten-best,colbench-base-3user-whiten-latest,colbench-m1-uacritic-userseq128-w20mem-best,colbench-m1-uacritic-userseq128-w20mem-latest"
CKPTS="${CKPTS:-${DEFAULT_CKPTS}}"

NUM_CPUS="${NUM_CPUS:-16}"
MEM_MIB="${MEM_MIB:-196608}"
PRIVILEGED="${PRIVILEGED:-auto}"
if [[ "${PRIVILEGED}" == "auto" ]]; then
  if [[ "${NODE_TAG}" == *0111* ]]; then
    PRIVILEGED=1
  else
    PRIVILEGED=0
  fi
fi

QUOTED_EXTRA=""
if (( ${#EXTRA_ARGS[@]} > 0 )); then
  printf -v QUOTED_EXTRA '%q ' "${EXTRA_ARGS[@]}"
fi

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
mkdir -p "$OUT_ROOT"
cd \$REPO

\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_colbench_backend.py \
  --out-root "$OUT_ROOT" \
  --ckpts "$CKPTS" \
  --user-pool "$USER_POOL" \
  --gpus 0 \
  --prompt-format "$PROMPT_FORMAT" \
  --num-tasks "$NUM_TASKS" \
  --concurrency "$CONCURRENCY" \
  --auto-restore-gdrive \
  --cleanup-restored \
  $QUOTED_EXTRA 2>&1 | tee -a "$OUT_ROOT/rjob.log"
EOF
)

RJOB_ARGS=(
  submit
  --name "$JOB_NAME"
  --namespace ailab-llmagent
  --charged-group llmagent_sle_gpu
  --private-machine group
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
if [[ "${PRIVILEGED}" -eq 1 ]]; then
  RJOB_ARGS+=(--privileged true)
fi
if [[ -n "$NODE_TAG" ]]; then
  RJOB_ARGS+=(--positive-tags "$NODE_TAG")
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
