#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Unified ColBench-Backend Evaluation Primitive (1 / 2 / 3 / 4 GPUs).
#
# Built-in GPU topologies:
#   --gpus 4 (default, fastest):
#     - Stage 1 (Seen-3): 3 dedicated User GPUs (mem=0.82 each) + 1 Policy GPU (bs=192, conc=160)
#                         -> ~2.5-5 min per ckpt; prunes non-best/latest & finalizes Drive staging
#     - Stage 2 (Unseen-5): 3 User GPUs (all 5 Unseen users in 1 wave!) + 1 Policy GPU (conc=192)
#   --gpus 3 (2+1 fast layout):
#     - Stage 1 (Seen-3): GPU 0 = 27B (0.82), GPU 1 = 3.5-4B (0.54) + 3-4B (0.28), GPU 2 = Policy (0.82, conc=160)
#     - Stage 2 (Unseen-5): 2 User GPUs (2 parallel waves) + 1 Policy GPU (conc=192)
#   --gpus 2 (1+1 split layout):
#     - Stage 1 (Seen-3): GPU 0 = 3 Seen users (0.48/0.26/0.14), GPU 1 = Policy (0.82, conc=128)
#     - Stage 2 (Unseen-5): GPU 0 = serial Unseen users (0.78), GPU 1 = Policy (0.82, conc=128)
#   --gpus 1 (standalone serial via eval_colbench_backend.py):
#     - GPU 0 = 4B Policy (0.26, bs=128) + 1 user at a time (0.40-0.62, optimized Mamba budgets)
#
# Default mode is `--dry-run`; pass `--submit` only after approval.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

DO_SUBMIT=0
NUM_GPUS="${NUM_GPUS:-4}"
STAGE="${STAGE:-both}"
ARM_NAME="${ARM_NAME:-}"
CKPTS="${CKPTS:-}"
USER_POOL="${USER_POOL:-all}"
UNSEEN_POOL="${UNSEEN_POOL:-unseen5}"
OUT_ROOT="${OUT_ROOT:-/root/phai-data/lgx/eval-runs/20261211-colbench-backend}"
PRUNE_NON_BEST_LATEST="${PRUNE_NON_BEST_LATEST:-1}"
BEST_METRIC="${BEST_METRIC:-eval/reward_mean}"
WAIT_FINAL_GLOBALSTEP="${WAIT_FINAL_GLOBALSTEP:-159}"
PER_GPU_CONCURRENCY="${PER_GPU_CONCURRENCY:-auto}"
NODE_TAG="${NODE_TAG:-}"
PRIORITY="${PRIORITY:-5}"
JOB_NAME="${JOB_NAME:-}"
PRIVILEGED="${PRIVILEGED:-0}"
AUTO_RESTORE_GDRIVE="${AUTO_RESTORE_GDRIVE:-0}"

usage() {
  cat <<'EOF'
Usage: submit_colbench_eval.sh [options] [--dry-run|--submit]

Options:
  --gpus 1|2|3|4                   Number of H200 GPUs (default: 4)
  --stage both|seen|unseen         For arm eval (2-4 GPUs): both | seen | unseen (default: both)
  --arm ARM_DIR                    ColBench training arm dir under colbench-user-aware-ppo/
  --ckpts CSV                      Standalone checkpoint names/specs (1-GPU or standalone mode)
  --user-pool POOL                 Standalone user pool: qwen|unseen|unseen5|unseen7|all|all_clean (default: all)
  --unseen-pool POOL               Stage-2 unseen pool for arm eval: unseen5|unseen7 (default: unseen5)
  --out-root PATH                  Output root for standalone (--ckpts / 1-GPU) mode
  --prune-non-best-latest 0|1      Prune non-best/latest ckpts after Stage-1 Seen-3 (default: 1)
  --best-metric KEY                Selection metric on Seen-3 macro (default: eval/reward_mean)
  --wait-final-globalstep N        Wait for final globalstep before finalizing (default: 159)
  --per-gpu-concurrency N|auto     Episode concurrency (default: auto -> 160 for 3-4G, 128 for 2G, 64 for 1G)
  --auto-restore-gdrive            Auto-restore archived ckpts from Google Drive (standalone mode)
  --node-tag TAG                   Optional RJob node positive-tag
  --priority N                     RJob priority (default: 5)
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
    --gpus) NUM_GPUS="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --arm) ARM_NAME="$2"; shift 2 ;;
    --ckpts) CKPTS="$2"; shift 2 ;;
    --user-pool) USER_POOL="$2"; shift 2 ;;
    --unseen-pool) UNSEEN_POOL="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --prune-non-best-latest) PRUNE_NON_BEST_LATEST="$2"; shift 2 ;;
    --best-metric) BEST_METRIC="$2"; shift 2 ;;
    --wait-final-globalstep) WAIT_FINAL_GLOBALSTEP="$2"; shift 2 ;;
    --per-gpu-concurrency) PER_GPU_CONCURRENCY="$2"; shift 2 ;;
    --auto-restore-gdrive) AUTO_RESTORE_GDRIVE=1; shift ;;
    --node-tag) NODE_TAG="$2"; shift 2 ;;
    --priority) PRIORITY="$2"; shift 2 ;;
    --job-name) JOB_NAME="$2"; shift 2 ;;
    --privileged) PRIVILEGED="$2"; shift 2 ;;
    *) echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${NUM_GPUS}" in
  1|2|3|4) ;;
  *) echo "ERROR: --gpus must be 1, 2, 3, or 4 (got ${NUM_GPUS})" >&2; exit 2 ;;
esac

case "${STAGE}" in
  both|seen|unseen) ;;
  *) echo "ERROR: --stage must be both|seen|unseen (got ${STAGE})" >&2; exit 2 ;;
esac

# Arm-based 2/3/4-GPU pipeline delegates directly to the canonical fast two-stage runner.
if [[ -n "${ARM_NAME}" && "${NUM_GPUS}" -ge 2 && -z "${CKPTS}" ]]; then
  SUB_ARGS=(--arm "${ARM_NAME}" --gpus "${NUM_GPUS}" --priority "${PRIORITY}" --wait-final-globalstep "${WAIT_FINAL_GLOBALSTEP}" --unseen-pool "${UNSEEN_POOL}")
  if [[ -n "${NODE_TAG}" ]]; then SUB_ARGS+=(--node-tag "${NODE_TAG}"); fi
  if [[ "${STAGE}" == "seen" ]]; then SUB_ARGS+=(--skip-unseen); fi
  if [[ "${STAGE}" == "unseen" ]]; then SUB_ARGS+=(--unseen-only); fi
  if [[ "${DO_SUBMIT}" -eq 1 ]]; then SUB_ARGS+=(--submit); else SUB_ARGS+=(--dry-run); fi

  echo "[PLAN] colbench arm eval: arm=${ARM_NAME} gpus=${NUM_GPUS} stage=${STAGE} unseen_pool=${UNSEEN_POOL} prune=${PRUNE_NON_BEST_LATEST} conc=${PER_GPU_CONCURRENCY}"
  if [[ "${DO_SUBMIT}" -eq 0 ]] && ! command -v rjob >/dev/null 2>&1; then
    echo "[DRY-RUN] Would invoke scripts/colbench/submit_colbench_ckpt_eval_4gpu_rjob.sh ${SUB_ARGS[*]}"
    echo "[DRY-RUN] (rjob CLI not installed locally; plan validated successfully)"
    exit 0
  fi
  exec env \
    PRUNE_NON_BEST_LATEST="${PRUNE_NON_BEST_LATEST}" \
    BEST_METRIC="${BEST_METRIC}" \
    PER_GPU_CONCURRENCY="${PER_GPU_CONCURRENCY}" \
    PRIVILEGED="${PRIVILEGED}" \
    JOB_NAME="${JOB_NAME}" \
    bash "${REPO_ROOT}/scripts/colbench/submit_colbench_ckpt_eval_4gpu_rjob.sh" "${SUB_ARGS[@]}"
fi

# Standalone / 1-GPU ColBench evaluation via eval_colbench_backend.py
if [[ -z "${CKPTS}" ]]; then
  if [[ -n "${ARM_NAME}" ]]; then
    CKPTS="${ARM_NAME}-latest"
  else
    CKPTS="base-sft-step0"
  fi
fi
if [[ "${NUM_GPUS}" -eq 2 ]]; then
  echo "ERROR: Standalone --ckpts mode via eval_colbench_backend.py uses --gpus 1 (serial) or --gpus 3 (parallel). For 2-GPU arm eval, pass --arm <arm>." >&2
  exit 2
fi
CONC="${PER_GPU_CONCURRENCY}"
if [[ "${CONC}" == "auto" ]]; then
  if (( NUM_GPUS == 1 )); then CONC=64; else CONC=96; fi
fi
NUM_CPUS="${NUM_CPUS:-$(( NUM_GPUS * 12 ))}"
MEM_MIB="${MEM_MIB:-$(( NUM_GPUS * 131072 ))}"
if [[ "${PRIVILEGED}" == "auto" ]]; then
  PRIVILEGED=0
fi
if [[ -z "${JOB_NAME}" ]]; then
  JOB_NAME="lgx-colbench-eval-${NUM_GPUS}g-${USER_POOL}"
fi
JOB_NAME="${JOB_NAME:0:46}"

RESTORE_FLAG=""
if [[ "${AUTO_RESTORE_GDRIVE}" -eq 1 ]]; then
  RESTORE_FLAG="--auto-restore-gdrive"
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
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export AREAL_PORT_RANGE=10000:29999
export PYTHONPATH=\$REPO
mkdir -p "$OUT_ROOT"
cd \$REPO

CLAIM_FILE="/dev/shm/eval-gpu-claim-\$(hostname -s)-\$\$"
cleanup_claim() { rm -f "\$CLAIM_FILE" || true; }
trap cleanup_claim EXIT INT TERM

if [[ "${PRIVILEGED}" == "0" ]]; then
  FREE_CSV=""
  for _g in \$(seq 1 13); do
    _smi="\$(/usr/bin/nvidia-smi --query-gpu=index,uuid,memory.used,memory.total --format=csv,noheader,nounits 2>&1 || true)"
    FREE_CSV="\$(echo "\$_smi" | awk -F',' '{gsub(/ /,"",\$1); gsub(/ /,"",\$3); if(\$3+0 < 2048) printf "%s%s", (n++?",":""), \$1}')"
    _nfree="\$(echo "\$FREE_CSV" | awk -F',' '{print (\$0==""?0:NF)}')"
    if (( _nfree >= ${NUM_GPUS} )); then break; fi
    if (( _g < 13 )); then sleep 10; fi
  done
  IFS=',' read -r -a FREE_ARR <<< "\$FREE_CSV"
  if (( \${#FREE_ARR[@]} < ${NUM_GPUS} )); then
    echo "ERROR: Need ${NUM_GPUS} clean Volcano-assigned GPU(s) (<2048 MiB used)." >&2
    exit 1
  fi
  FREE_ARR=("\${FREE_ARR[@]:0:${NUM_GPUS}}")
else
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
      FREE_CSV="\$(echo "\$_smi" | awk -F',' -v claimed=",\$CLAIMED_CSV," -v allowed=",\$ALLOWED_UUIDS," '{gsub(/ /,"",\$1); gsub(/ /,"",\$2); gsub(/ /,"",\$3); ok_uuid=(allowed==",," || allowed==",all," || index(allowed, ","\$2",")>0); if(ok_uuid && \$3+0 < 2048 && index(claimed, ","\$1",") == 0) printf "%s%s", (n++?",":""), \$1}')"
      _nfree="\$(echo "\$FREE_CSV" | awk -F',' '{print (\$0==""?0:NF)}')"
      if (( _nfree >= ${NUM_GPUS} )); then
        IFS=',' read -r -a _TMP <<< "\$FREE_CSV"
        : > "\$CLAIM_FILE"
        for _i in \$(seq 0 $(( NUM_GPUS - 1 ))); do
          printf '%s\n' "\${_TMP[\$_i]}" >> "\$CLAIM_FILE"
        done
        break
      fi
      if (( _g < 13 )); then sleep 10; fi
    done
  ) 8>/dev/shm/.eval-gpu-claim.lock

  if [[ ! -s "\$CLAIM_FILE" ]]; then
    echo "ERROR: Need ${NUM_GPUS} clean GPU(s) (<2048 MiB used & unclaimed)." >&2
    exit 1
  fi
  mapfile -t FREE_ARR < "\$CLAIM_FILE"
fi
EVAL_GPUS="\$(IFS=','; echo "\${FREE_ARR[*]}")"
echo "=== Running standalone ColBench eval on GPU(s) \$EVAL_GPUS (pool=${USER_POOL}, ckpts=${CKPTS}, conc=${CONC}) ==="

\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_colbench_backend.py \
  --out-root "$OUT_ROOT" \
  --user-pool "$USER_POOL" \
  --ckpts "$CKPTS" \
  --gpus "\$EVAL_GPUS" \
  --concurrency "$CONC" \
  ${RESTORE_FLAG} \
  2>&1 | tee -a "$OUT_ROOT/rjob_${NUM_GPUS}gpu.log"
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

echo "[PLAN] colbench standalone eval: gpus=${NUM_GPUS} pool=${USER_POOL} ckpts=${CKPTS} conc=${CONC} out=${OUT_ROOT}"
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
