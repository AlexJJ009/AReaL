#!/usr/bin/env bash
# Submit a 1-GPU serial evaluation RJob on host 0111 (priority=7) covering:
#   1. All 5 core checkpoints (adding `retail-base-3user-whiten-step120` = PPO + Ensemble Users)
#      across all 6 unseen cross-family users on τ²-bench (auto-skipping already-completed cells),
#      with `glm-4.7-flash` re-evaluated under `--user-max-tokens 512` (default) into a clean dir.
#   2. AgentNoiseBench ms200 on the 4 kept/candidate unseen users:
#      `ministral-3-3b`, `gemma-4-e4b`, `gemma-4-12b`, and `glm-4.7-flash (max_tokens=512)`.
#
# Unified L1 RadixCache ON (HiCache OFF), external 27B-BF16 Judge (fallback local-fp8).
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

JOB_NAME="${JOB_NAME:-lgx-eval-glm47-mt512-1gpu-0111}"
NODE_TAG="${NODE_TAG:-node/gpu-lg-cmc-h-h200-0111.host.h.pjlab.org.cn}"
PRIORITY="${PRIORITY:-7}"
NUM_CPUS="${NUM_CPUS:-16}"
MEM_MIB="${MEM_MIB:-131072}"

BATCH1_OUT="${BATCH1_OUT:-/root/phai-data/lgx/eval-runs/20261208-unseen-crossfamily}"
EXTRA3_OUT="${EXTRA3_OUT:-/root/phai-data/lgx/eval-runs/20261209-unseen-extra3}"
GLM_OUT="${GLM_OUT:-/root/phai-data/lgx/eval-runs/20261210-glm47-mt512}"
USER_MAX_TOKENS="${USER_MAX_TOKENS:-512}"
UNSEEN_CKPTS="${UNSEEN_CKPTS:-base-sft-step0,retail-base-1user-27b-whiten-step120,retail-base-3user-whiten-step120,retail-m1-uacritic-bal-step120,retail-grpo-3user-groupmixed-step120}"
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
mkdir -p "$BATCH1_OUT" "$EXTRA3_OUT" "$GLM_OUT"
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

echo "=== [Phase 1/7] τ²-bench: ministral-3-3b,gemma-4-e4b (5 ckpts; fills 3user-whiten) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$BATCH1_OUT" \
  --ckpts "$UNSEEN_CKPTS" \
  --users ministral-3-3b,gemma-4-e4b \
  --gpus 0 \
  "\${JUDGE_ARGS[@]}" \
  --policy-hicache-gb 0 \
  --skip-nb \
  2>&1 | tee -a "$BATCH1_OUT/rjob.log"

echo "=== [Phase 2/7] τ²-bench: gemma-4-12b (5 ckpts; fills 3user-whiten) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$EXTRA3_OUT" \
  --ckpts "$UNSEEN_CKPTS" \
  --users gemma-4-12b \
  --gpus 0 \
  "\${JUDGE_ARGS[@]}" \
  --policy-hicache-gb 0 \
  --skip-nb \
  2>&1 | tee -a "$EXTRA3_OUT/rjob.log"

echo "=== [Phase 3/7] τ²-bench: glm-4.7-flash (max_tokens=$USER_MAX_TOKENS, all 5 ckpts) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$GLM_OUT" \
  --ckpts "$UNSEEN_CKPTS" \
  --users glm-4.7-flash \
  --user-max-tokens "$USER_MAX_TOKENS" \
  --gpus 0 \
  "\${JUDGE_ARGS[@]}" \
  --policy-hicache-gb 0 \
  --skip-nb \
  2>&1 | tee -a "$GLM_OUT/rjob.log"

echo "=== [Phase 4/7] τ²-bench: glm-4.6v-flash,gpt-oss-20b (5 ckpts; fills 3user-whiten) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$EXTRA3_OUT" \
  --ckpts "$UNSEEN_CKPTS" \
  --users glm-4.6v-flash,gpt-oss-20b \
  --gpus 0 \
  "\${JUDGE_ARGS[@]}" \
  --policy-hicache-gb 0 \
  --skip-nb \
  2>&1 | tee -a "$EXTRA3_OUT/rjob.log"

echo "=== [Phase 5/7] AgentNoiseBench ms200: ministral-3-3b,gemma-4-e4b (5 ckpts; fills 3user-whiten) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$BATCH1_OUT" \
  --ckpts "$UNSEEN_CKPTS" \
  --users ministral-3-3b,gemma-4-e4b \
  --gpus 0 \
  "\${JUDGE_ARGS[@]}" \
  --policy-hicache-gb 0 \
  --skip-tau2 \
  2>&1 | tee -a "$BATCH1_OUT/rjob.log"

echo "=== [Phase 6/7] AgentNoiseBench ms200: gemma-4-12b (all 5 ckpts) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$EXTRA3_OUT" \
  --ckpts "$UNSEEN_CKPTS" \
  --users gemma-4-12b \
  --gpus 0 \
  "\${JUDGE_ARGS[@]}" \
  --policy-hicache-gb 0 \
  --skip-tau2 \
  2>&1 | tee -a "$EXTRA3_OUT/rjob.log"

echo "=== [Phase 7/7] AgentNoiseBench ms200: glm-4.7-flash (max_tokens=$USER_MAX_TOKENS, all 5 ckpts) ==="
\$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
  --out-root "$GLM_OUT" \
  --ckpts "$UNSEEN_CKPTS" \
  --users glm-4.7-flash \
  --user-max-tokens "$USER_MAX_TOKENS" \
  --gpus 0 \
  "\${JUDGE_ARGS[@]}" \
  --policy-hicache-gb 0 \
  --skip-tau2 \
  2>&1 | tee -a "$GLM_OUT/rjob.log"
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
