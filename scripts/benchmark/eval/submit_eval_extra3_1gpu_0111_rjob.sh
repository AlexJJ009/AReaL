#!/usr/bin/env bash
# Submit a 1-GPU serial offline evaluation RJob on host 0111 (priority=6) for the 3
# additional candidate heterogeneous user simulators:
#   - zai-org/GLM-4.6V-Flash    (shared GPFS, 9B dense VLM, BF16 ~20G, thinking OFF)
#   - openai/gpt-oss-20b        (shared GPFS, 21B/3.6B MoE MXFP4 ~14G, reasoning_effort=low)
#   - google/gemma-4-12B-it     ($D/models/gemma-4-12B-it, 12B encoder-free, BF16 ~22G, thinking OFF)
#
# Runs all 3 benchmarks sequentially with unified L1 RadixCache (HiCache OFF) and
# external 27B-BF16 Judge (http://100.96.66.33:23010/v1, auto-fallback to local-fp8):
#   Phase 1: ColBench-Backend (base-sft-step0 x 3 models, n=1000, T=0, max_steps=10)
#   Phase 2: τ²-bench (4 core ckpts x 3 models, mean@4 + heterogeneity profile)
#   Phase 3: AgentNoiseBench ms200 (same 4 core ckpts x 3 models)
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

JOB_NAME="${JOB_NAME:-lgx-eval-extra3-1gpu-0111}"
NODE_TAG="${NODE_TAG:-node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn}"
PRIORITY="${PRIORITY:-6}"
NUM_CPUS="${NUM_CPUS:-16}"
MEM_MIB="${MEM_MIB:-131072}"

COLBENCH_OUT="${COLBENCH_OUT:-/root/phai-data/lgx/eval-runs/20261209-colbench-backend-extra3}"
COLBENCH_CKPTS="${COLBENCH_CKPTS:-base-sft-step0}"
COLBENCH_TASKS="${COLBENCH_TASKS:-1000}"
COLBENCH_CONC="${COLBENCH_CONC:-64}"

UNSEEN_OUT="${UNSEEN_OUT:-/root/phai-data/lgx/eval-runs/20261209-unseen-extra3}"
UNSEEN_USERS="${UNSEEN_USERS:-glm-4.6v-flash,gpt-oss-20b,gemma-4-12b}"
UNSEEN_CKPTS="${UNSEEN_CKPTS:-base-sft-step0,retail-base-1user-27b-whiten-step120,retail-m1-uacritic-bal-step120,retail-grpo-3user-groupmixed-step120}"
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

echo "=== [Precheck] Pod GPU devices & VRAM cleanliness ==="
ls -la /dev/nvidia* 2>/dev/null || true
_gpu_clean=0
for _g in \$(seq 1 13); do
  _smi="\$(/usr/bin/nvidia-smi --query-gpu=index,pci.bus_id,uuid,memory.used,memory.free,memory.total --format=csv,noheader,nounits 2>&1 || true)"
  echo "[\$(date +%T)] nvidia-smi (\$_g/13): \$_smi"
  _used="\$(echo "\$_smi" | head -n 1 | awk -F',' '{gsub(/ /,"",\$4); print \$4}')"
  if [[ "\$_used" =~ ^[0-9]+$ ]] && (( _used < 2048 )); then
    _gpu_clean=1
    break
  fi
  /usr/bin/nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv 2>&1 || true
  if (( _g < 13 )); then
    sleep 10
  fi
done
if (( _gpu_clean == 0 )); then
  echo "ERROR: Assigned GPU still has >=2048 MiB VRAM occupied after 120s wait; aborting before SGLang startup." >&2
  exit 1
fi

# Verify gemma-4-12B-it finished downloading if selected (wait up to 30 min if .part exists)
if [[ ",$UNSEEN_USERS," == *",gemma-4-12b,"* ]]; then
  for _w in \$(seq 1 60); do
    if [[ -f "\$D/models/gemma-4-12B-it/model.safetensors" && ! -f "\$D/models/gemma-4-12B-it/model.safetensors.part" ]]; then
      echo "=== gemma-4-12B-it weights verified ready ==="
      break
    fi
    echo "=== Waiting for gemma-4-12B-it download (\$_w/60)... ==="
    sleep 30
  done
  if [[ ! -f "\$D/models/gemma-4-12B-it/model.safetensors" ]]; then
    echo "ERROR: \$D/models/gemma-4-12B-it/model.safetensors missing after wait" >&2
    exit 1
  fi
fi

echo "=== [Phase 1/3] ColBench-Backend 1-GPU serial (extra3: $UNSEEN_USERS) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_colbench_backend.py \
  --out-root "$COLBENCH_OUT" \
  --ckpts "$COLBENCH_CKPTS" \
  --user-pool extra3 \
  --gpus 0 \
  --num-tasks "$COLBENCH_TASKS" \
  --concurrency "$COLBENCH_CONC" \
  --policy-hicache-gb 0 \
  2>&1 | tee -a "$COLBENCH_OUT/rjob.log"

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

echo "=== [Phase 2/3] Extra-3 τ²-bench (4 ckpts x $UNSEEN_USERS, 1-GPU serial, L1 RadixCache) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$UNSEEN_OUT" \
  --ckpts "$UNSEEN_CKPTS" \
  --users "$UNSEEN_USERS" \
  --gpus 0 \
  "\${JUDGE_ARGS[@]}" \
  --policy-hicache-gb 0 \
  --skip-nb \
  2>&1 | tee -a "$UNSEEN_OUT/rjob.log"

echo "=== [Phase 3/3] Extra-3 AgentNoiseBench ms200 (4 ckpts x $UNSEEN_USERS, 1-GPU serial, L1 RadixCache) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$UNSEEN_OUT" \
  --ckpts "$UNSEEN_CKPTS" \
  --users "$UNSEEN_USERS" \
  --gpus 0 \
  "\${JUDGE_ARGS[@]}" \
  --policy-hicache-gb 0 \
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
