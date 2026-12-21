#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Submit a high-priority (default priority=5) 4-GPU H200 RJob to evaluate ALL saved
# checkpoints (`Step 10 .. Step 160`) of a ColBench-Backend training arm in parallel:
#   Card 0 (FREE_ARR[0])       : 3 Seen Qwen user simulators (:23000/:23001/:23002, dedicated full card)
#   Cards 1..3 (FREE_ARR[1..3]): 3 full-GPU Policy SGLang servers (:30091/:30092/:30093, mem=0.80 each)
#                                evaluating 3 checkpoints concurrently via /update_weights_from_disk!
#
# Finishes ~13 remaining checkpoints (39,000 test episodes) in ~22-25 minutes instead of
# a 4.5-hour single-server tail drain, writes `evidence/online-eval/globalstepXXXXX.json`
# + `eval_curve_summary.{json,md}`, runs `checkpoint_stage_sweeper.sh finalize` so `best`
# & `latest` stay on GPFS while intermediate checkpoints stream to Google Drive, and frees
# `recover_checkpoint` (~32 GiB).
#
# Usage:
#   ./scripts/colbench/submit_colbench_ckpt_eval_4gpu_rjob.sh [--arm colbench-base-3user-whiten] [--priority 5] [--dry-run|--submit]
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../ailab/rjob_primitives.sh
source "${REPO_ROOT}/scripts/ailab/rjob_primitives.sh"

DO_SUBMIT=0
REQUIRE_ANSWER_FORMAT="${REQUIRE_ANSWER_FORMAT:-1}"
ARM_NAME="${ARM_NAME:-}"
PRIORITY="${PRIORITY:-5}"
NODE_TAG="${NODE_TAG:-}"
NUM_GPUS="${NUM_GPUS:-4}"
WAIT_FINAL_GLOBALSTEP="${WAIT_FINAL_GLOBALSTEP:-159}"
PER_GPU_CONCURRENCY="${PER_GPU_CONCURRENCY:-auto}"
BEST_METRIC="${BEST_METRIC:-eval/reward_mean}"
PRUNE_NON_BEST_LATEST="${PRUNE_NON_BEST_LATEST:-1}"
RUN_UNSEEN_EVAL="${RUN_UNSEEN_EVAL:-1}"
UNSEEN_POOL="${UNSEEN_POOL:-unseen4}"
UNSEEN_ONLY="${UNSEEN_ONLY:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --require-answer-format) REQUIRE_ANSWER_FORMAT="$2"; shift 2 ;;
    --submit)
      DO_SUBMIT=1
      shift
      ;;
    --dry-run)
      DO_SUBMIT=0
      shift
      ;;
    --arm)
      ARM_NAME="$2"
      shift 2
      ;;
    --priority)
      PRIORITY="$2"
      shift 2
      ;;
    --node-tag)
      NODE_TAG="$2"
      shift 2
      ;;
    --gpus)
      NUM_GPUS="$2"
      shift 2
      ;;
    --wait-final-globalstep)
      WAIT_FINAL_GLOBALSTEP="$2"
      shift 2
      ;;
    --unseen-only)
      UNSEEN_ONLY=1
      RUN_UNSEEN_EVAL=1
      shift
      ;;
    --unseen-pool)
      UNSEEN_POOL="$2"
      shift 2
      ;;
    --skip-unseen)
      RUN_UNSEEN_EVAL=0
      shift
      ;;
    *)
      echo "Usage: $0 [--arm <arm_dir_name>] [--require-answer-format 0|1] [--gpus 2|4] [--priority 5] [--node-tag <tag>] [--wait-final-globalstep 159] [--dry-run|--submit]" >&2
      exit 2
      ;;
  esac
done

case "$REQUIRE_ANSWER_FORMAT" in
  1) FORMAT_FLAG=--require-answer-format; ARM_NAME="${ARM_NAME:-colbench-base-3user-whiten-fmt}" ;;
  0) FORMAT_FLAG=--no-require-answer-format; ARM_NAME="${ARM_NAME:-colbench-base-3user-whiten}" ;;
  *) echo "ERROR: --require-answer-format must be 0 or 1" >&2; exit 2 ;;
esac

if (( NUM_GPUS < 2 || NUM_GPUS > 4 )); then
  echo "ERROR: --gpus must be between 2 and 4 (got ${NUM_GPUS})" >&2
  exit 2
fi
if [[ "${PER_GPU_CONCURRENCY}" == "auto" ]]; then
  if (( NUM_GPUS >= 3 )); then
    PER_GPU_CONCURRENCY=160
  else
    PER_GPU_CONCURRENCY=128
  fi
fi
NUM_POLICY_GPUS=1
NUM_CPUS="${NUM_CPUS:-$(( NUM_GPUS * 8 ))}"
MEM_MIB="${MEM_MIB:-$(( NUM_GPUS * 98304 ))}"
PRIVILEGED="${PRIVILEGED:-0}"
if [[ "${PRIVILEGED}" == "auto" ]]; then
  PRIVILEGED=0
fi
STUDY_NAME="${COLBENCH_STUDY_NAME:-colbench-user-aware-ppo}"
RUN_ROOT="${RUN_ROOT:-/root/phai-data/lgx/ppo-runs/${STUDY_NAME}/${ARM_NAME}}"
JOB_NAME="${JOB_NAME:-lgx-colbench-ckpt-eval-${ARM_NAME#colbench-}}"
JOB_NAME="${JOB_NAME:0:46}"

POD_CMD=$(cat <<EOF
set -euo pipefail
$(rjob_emit_pod_prologue --local-user-key)

STACK="/root/phai-data/zjy/sglang-qwen38"
EVAL_STATE_DIR="\$D/sglang-local-users/run/\$(hostname -s)/ckpt-eval-4gpu"
mkdir -p "\$EVAL_STATE_DIR/cuda-lib" "\$D/sglang-qwen38-serve/workspace"
ln -sfn "\$STACK/venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13" "\$EVAL_STATE_DIR/cuda-lib/libcudart.so"
$(rjob_emit_claim_file colbench)

cleanup_all() {
  rm -f "\$CLAIM_FILE" || true
  for port in 30091 30092 30093; do
    pf="\$EVAL_STATE_DIR/policy-\${port}.pid"
    if [[ -f "\$pf" ]]; then
      pid="\$(cat "\$pf" 2>/dev/null || true)"
      if [[ -n "\$pid" ]]; then
        kill -TERM -- "-\${pid}" 2>/dev/null || kill -TERM "\$pid" 2>/dev/null || true
      fi
      rm -f "\$pf"
    fi
  done
  COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" stop all || true
}
trap cleanup_all EXIT INT TERM

$(rjob_emit_gpu_select "${NUM_GPUS}" colbench "${PRIVILEGED}")
export COLBENCH_USER_GPU="\${FREE_ARR[0]}"
POLICY_GPUS=()
POLICY_PORTS=()
POLICY_URLS_LIST=()
USER_GPUS_CSV="\${FREE_ARR[0]}"
if (( ${NUM_GPUS} >= 4 )); then
  # 3+1 Fast Eval Layout: 3 dedicated User GPUs + 1 dedicated full-GPU Policy server (bs=192)
  USER_GPUS_CSV="\${FREE_ARR[0]},\${FREE_ARR[1]},\${FREE_ARR[2]}"
  POLICY_GPUS+=("\${FREE_ARR[3]}")
  POLICY_PORTS+=(30091)
  POLICY_URLS_LIST+=("http://127.0.0.1:30091")
elif (( ${NUM_GPUS} == 3 )); then
  # 2+1 Fast Eval Layout: 2 User GPUs (27B solo + 3.5-4B/3-4B) + 1 dedicated Policy GPU (bs=192)
  USER_GPUS_CSV="\${FREE_ARR[0]},\${FREE_ARR[1]}"
  POLICY_GPUS+=("\${FREE_ARR[2]}")
  POLICY_PORTS+=(30091)
  POLICY_URLS_LIST+=("http://127.0.0.1:30091")
else
  # 1+1 Layout: 1 User GPU (rebalanced 0.48/0.26/0.14) + 1 dedicated Policy GPU (bs=192)
  USER_GPUS_CSV="\${FREE_ARR[0]}"
  POLICY_GPUS+=("\${FREE_ARR[1]}")
  POLICY_PORTS+=(30091)
  POLICY_URLS_LIST+=("http://127.0.0.1:30091")
fi
POLICY_URLS_CSV="\$(IFS=','; echo "\${POLICY_URLS_LIST[*]}")"
echo "=== Selected ${NUM_GPUS} GPUs: user_gpus=\$USER_GPUS_CSV policy_gpus=\${POLICY_GPUS[*]} ==="

if [[ "${UNSEEN_ONLY}" -eq 0 ]]; then
  if (( ${NUM_GPUS} >= 4 )); then
    echo "=== [1/3] Booting 3 Seen Qwen users on 3 dedicated GPUs (\$USER_GPUS_CSV, mem=0.82 each) in parallel ==="
    COLBENCH_WITH_ASYNC_EVAL=0 QWEN38_27B_GPU="\${FREE_ARR[0]}" QWEN38_27B_MEM_FRACTION=0.82 QWEN38_27B_MAX_RUNNING=128 \
      bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start qwen38-27b &
    pid_u0=\$!
    COLBENCH_WITH_ASYNC_EVAL=0 QWEN35_4B_GPU="\${FREE_ARR[1]}" QWEN35_4B_MEM_FRACTION=0.82 QWEN35_4B_MAX_RUNNING=128 \
      bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start qwen35-4b &
    pid_u1=\$!
    COLBENCH_WITH_ASYNC_EVAL=0 QWEN3_4B_GPU="\${FREE_ARR[2]}" QWEN3_4B_MEM_FRACTION=0.82 QWEN3_4B_MAX_RUNNING=128 \
      bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start qwen3-4b &
    pid_u2=\$!
    wait "\$pid_u0" && wait "\$pid_u1" && wait "\$pid_u2"
    COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" smoke all
  elif (( ${NUM_GPUS} == 3 )); then
    echo "=== [1/3] Booting 3 Seen Qwen users on 2 User GPUs (\$USER_GPUS_CSV: 27B=0.82 solo, 3.5-4B=0.54 + 3-4B=0.28) ==="
    COLBENCH_WITH_ASYNC_EVAL=0 QWEN38_27B_GPU="\${FREE_ARR[0]}" QWEN38_27B_MEM_FRACTION=0.82 QWEN38_27B_MAX_RUNNING=128 \
      bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start qwen38-27b &
    pid_u0=\$!
    (
      COLBENCH_WITH_ASYNC_EVAL=0 QWEN35_4B_GPU="\${FREE_ARR[1]}" QWEN35_4B_MEM_FRACTION=0.54 QWEN35_4B_MAX_RUNNING=128 \
        bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start qwen35-4b
      COLBENCH_WITH_ASYNC_EVAL=0 QWEN3_4B_GPU="\${FREE_ARR[1]}" QWEN3_4B_MEM_FRACTION=0.28 QWEN3_4B_MAX_RUNNING=128 \
        bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start qwen3-4b
    ) &
    pid_u1=\$!
    wait "\$pid_u0" && wait "\$pid_u1"
    COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" smoke all
  else
    echo "=== [1/3] Booting 3 Seen Qwen users on GPU \$COLBENCH_USER_GPU (rebalanced 0.48/0.26/0.14) ==="
    COLBENCH_WITH_ASYNC_EVAL=0 \
    COLBENCH_USER_MAX_RUNNING=128 \
    QWEN38_27B_MEM_FRACTION=0.48 \
    QWEN35_4B_MEM_FRACTION=0.26 \
    QWEN3_4B_MEM_FRACTION=0.14 \
      bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" start all
    COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" smoke all
  fi
else
  echo "=== [1/3] UNSEEN_ONLY=1: skipping Seen-3 user boot; GPU(s) \$USER_GPUS_CSV reserved for Unseen users ==="
fi

echo "=== [2/3] Booting \${#POLICY_GPUS[@]} full-GPU Policy SGLang server(s) (\${POLICY_URLS_CSV}) ==="
BASE_MODEL="\$(find "$RUN_ROOT/checkpoints" -type d -path '*/default/epoch*globalstep*' 2>/dev/null | sort | tail -n 1 || true)"
if [[ -z "\$BASE_MODEL" || ! -f "\$BASE_MODEL/config.json" ]]; then
  if [[ "$ARM_NAME" == *-qwen3-8b* ]]; then
    BASE_MODEL="/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
  else
    BASE_MODEL="/root/phai-data/lgx/models/Qwen3-4B-Instruct-2507"
  fi
fi
CU13_INC="\$STACK/venv/lib/python3.12/site-packages/nvidia/cu13/include"
start_policy_srv() {
  local gpu="\$1" port="\$2"
  (
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
    export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
    export LIBRARY_PATH="\$EVAL_STATE_DIR/cuda-lib:/usr/lib/x86_64-linux-gnu:\$STACK/venv/lib/python3.12/site-packages/nvidia/cu13/lib\${LIBRARY_PATH:+:\$LIBRARY_PATH}"
    export CUDA_HOME="\$STACK/toolchain-nvcc130/nvidia/cu13"
    export PATH="\$STACK/venv/bin:\$CUDA_HOME/bin:\$PATH"
    export NVCC_PREPEND_FLAGS="-Xcompiler -idirafter,\$CU13_INC/cccl -Xcompiler -idirafter,\$CU13_INC"
    export FLASHINFER_CUBIN_DIR="\$STACK/flashinfer-cubins"
    export FLASHINFER_WORKSPACE_BASE="\$D/sglang-qwen38-serve/workspace"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES="\$gpu"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
    exec setsid nohup bash -c 'echo \$\$ > "\$1"; shift; exec "\$@"' _ "\$EVAL_STATE_DIR/policy-\${port}.pid" \
      "\$STACK/venv/bin/python" -m sglang.launch_server \
      --model-path "\$BASE_MODEL" \
      --served-model-name colbench-eval-policy \
      --host 127.0.0.1 \
      --port "\$port" \
      --tp-size 1 \
      --context-length 16384 \
      --dtype bfloat16 \
      --kv-cache-dtype auto \
      --mem-fraction-static 0.82 \
      --max-running-requests 192 \
      --cuda-graph-max-bs-decode 192 \
      > "\$EVAL_STATE_DIR/policy-\${port}.log" 2>&1 < /dev/null
  ) &
}
for _i in "\${!POLICY_GPUS[@]}"; do
  start_policy_srv "\${POLICY_GPUS[\$_i]}" "\${POLICY_PORTS[\$_i]}"
done

for port in "\${POLICY_PORTS[@]}"; do
  deadline=\$(( SECONDS + 360 ))
  while (( SECONDS < deadline )); do
    if python3 -I -c "import sys,urllib.request; r=urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:\${port}/health',timeout=5); sys.exit(0 if r.status==200 else 1)" 2>/dev/null; then
      echo "[policy-:\${port}] healthy"
      break
    fi
    sleep 3
  done
done
rm -f "\$CLAIM_FILE" || true

mkdir -p "$RUN_ROOT/launch"
if [[ "${UNSEEN_ONLY}" -eq 0 ]]; then
  echo "=== [3/3 Stage-1] Evaluating all checkpoints on 3 Seen users under $RUN_ROOT ==="
  PRUNE_FLAG=()
  if [[ "${PRUNE_NON_BEST_LATEST}" -eq 1 ]]; then
    PRUNE_FLAG+=(--prune-non-best-latest)
  fi
  \$REPO/.venv/bin/python -u \$REPO/scripts/colbench/eval_colbench_arm_ckpts_4gpu.py \
    "$FORMAT_FLAG" --run-root "$RUN_ROOT" \
    --policy-urls "\$POLICY_URLS_CSV" \
    --per-gpu-concurrency "$PER_GPU_CONCURRENCY" \
    --wait-final-globalstep "$WAIT_FINAL_GLOBALSTEP" \
    --best-metric "$BEST_METRIC" \
    \${PRUNE_FLAG[@]+"\${PRUNE_FLAG[@]}"} \
    --finalize-staging \
    --prune-recover \
    2>&1 | tee -a "$RUN_ROOT/launch/ckpt_eval_${NUM_GPUS}gpu.log"
fi

if [[ "${RUN_UNSEEN_EVAL}" -eq 1 ]]; then
  if [[ "${UNSEEN_ONLY}" -eq 0 ]]; then
    echo "=== [3/3 Stage-2] Stopping Seen-3 users on GPU(s) \$USER_GPUS_CSV before Unseen eval ==="
    COLBENCH_WITH_ASYNC_EVAL=0 bash "\$REPO/scripts/colbench/serve_colbench_users_1gpu.sh" stop all || true
    sleep 5
  fi
  STAGE2_CONC="$PER_GPU_CONCURRENCY"
  if (( ${NUM_GPUS} >= 3 && STAGE2_CONC < 192 )); then
    STAGE2_CONC=192
  fi
  echo "=== [3/3 Stage-2] Evaluating best+latest on Unseen pool (${UNSEEN_POOL}) under $RUN_ROOT (user_gpus=\$USER_GPUS_CSV, conc=\$STAGE2_CONC) ==="
  \$REPO/.venv/bin/python -u \$REPO/scripts/colbench/eval_colbench_arm_unseen.py \
    "$FORMAT_FLAG" --run-root "$RUN_ROOT" \
    --user-gpus "\$USER_GPUS_CSV" \
    --policy-urls "\$POLICY_URLS_CSV" \
    --user-pool "$UNSEEN_POOL" \
    --per-gpu-concurrency "\$STAGE2_CONC" \
    2>&1 | tee -a "$RUN_ROOT/launch/unseen_eval_${NUM_GPUS}gpu.log"
fi
EOF
)

rjob_build_submit_args \
  "$JOB_NAME" "$NUM_GPUS" "$NUM_CPUS" "$MEM_MIB" "$PRIORITY" "$PRIVILEGED" "$NODE_TAG"

rjob_exec_pod "$DO_SUBMIT" "$POD_CMD"
