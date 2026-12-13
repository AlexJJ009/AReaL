#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Unified τ²-bench + AgentNoiseBench Evaluation Primitive (1 / 2 / 3 / 4 / 8 GPUs).
#
# Built-in GPU topologies (all atomic-claimed via /dev/shm/.eval-gpu-claim.lock):
#   --gpus 1 : 1-GPU serial by user (User + optional local Judge + 4B Policy on 1 H200)
#   --gpus 2 : 2-GPU split (GPU 0 = User [+ local Judge], GPU 1 = 4B Policy; GLM-4.7 puts local Judge on GPU 1)
#   --gpus 3 : 3-GPU parallel (GPU 0..1 = Users [+ local Judge], GPU 2 = 4B Policy)
#   --gpus 4 : 4-GPU parallel
#              - external judge : 3 User GPUs (g0..g2) + 1 Policy GPU (g3)
#              - local judge    : 2 User GPUs (g0..g1) + 1 dedicated Judge GPU (g2) + 1 Policy GPU (g3)
#   --gpus 6 : 6-GPU multi-policy parallel (saturates all 6 GPUs from a τ² training pod):
#              - Seen-3   : 2-3 User GPUs + optional dedicated Judge GPU + 3 concurrent Policy GPUs
#              - Unseen-4 : 3-4 User GPUs + optional dedicated Judge GPU + 2 concurrent Policy GPUs
#   --gpus 8 : 2x 4-GPU concurrent shards (g0..g3 @ port-offset 0, g4..g7 @ port-offset 4000);
#              shards by checkpoints when >=2 ckpts, otherwise by users.
#
# Selectable Judge backend (`--judge-mode`, applies to BOTH τ²-bench and AgentNoiseBench):
#   - external  : remote 27B-BF16 gateway (`--judge-url`, auto-falls back to local-fp8 unless --no-judge-fallback)
#   - local-fp8 : self-contained local Qwen/Qwen3.8-27B-FP8
#   - local-8b  : self-contained lightweight local meta-llama/Llama-3.1-8B-Instruct (`--judge-path` optional)
#
# Modes (`--mode`):
#   - ckpt    : evaluate `--ckpts` (or `--arm-run-root`) on Seen-3 + Unseen-4 canonical output dirs
#   - custom  : evaluate `--ckpts` (or `--arm-run-root`) on explicit `--users` into `--out-root`
#   - pending : resume all pending paper unseen evals across canonical output dirs
#
# Default mode is `--dry-run`; pass `--submit` only after approval.
set -euo pipefail

DO_SUBMIT=0
NUM_GPUS="${NUM_GPUS:-2}"
JUDGE_MODE="${JUDGE_MODE:-external}"
JUDGE_URL="${JUDGE_URL:-http://100.96.66.174:23010/v1}"
JUDGE_MODEL="${JUDGE_MODEL:-}"
JUDGE_PATH="${JUDGE_PATH:-}"
JUDGE_API_KEY_FILE="${JUDGE_API_KEY_FILE:-/root/phai-data/root-config/phai-dev/home/.config/phai-keys/sglang-gateway.key}"
JUDGE_FALLBACK="${JUDGE_FALLBACK:-1}"

EVAL_MODE="${EVAL_MODE:-}"
CKPTS="${CKPTS:-}"
ARM_RUN_ROOT="${ARM_RUN_ROOT:-}"
USERS="${USERS:-}"
OUT_ROOT="${OUT_ROOT:-}"
USER_MAX_TOKENS="${USER_MAX_TOKENS:-}"
SKIP_TAU2="${SKIP_TAU2:-0}"
SKIP_NB="${SKIP_NB:-0}"
NB_PARALLEL="${NB_PARALLEL:-auto}"
NB_CONC="${NB_CONC:-auto}"
MAX_STEPS="${MAX_STEPS:-200}"
TAU2_REPEATS="${TAU2_REPEATS:-4}"

NODE_TAG="${NODE_TAG:-}"
PRIORITY="${PRIORITY:-2}"
JOB_NAME="${JOB_NAME:-}"
PRIVILEGED="${PRIVILEGED:-0}"

SEEN_OUT="${SEEN_OUT:-/root/phai-data/lgx/eval-runs/20261129-unified-tau2-noisebench}"
BATCH1_OUT="${BATCH1_OUT:-/root/phai-data/lgx/eval-runs/20261208-unseen-crossfamily}"
EXTRA3_OUT="${EXTRA3_OUT:-/root/phai-data/lgx/eval-runs/20261209-unseen-extra3}"
GLM_OUT="${GLM_OUT:-/root/phai-data/lgx/eval-runs/20261210-glm47-mt512}"
UNSEEN_CKPTS="${UNSEEN_CKPTS:-base-sft-step0,retail-base-1user-27b-whiten-step120,retail-base-3user-whiten-step120,retail-base-3user-naive-step120,retail-m1-uacritic-bal-step120,retail-grpo-3user-groupmixed-step120}"

usage() {
  cat <<'EOF'
Usage: submit_tau2_nb_eval.sh [options] [--dry-run|--submit]

Options:
  --gpus 1|2|3|4|6|8               Number of H200 GPUs (default: 2)
  --judge-mode external|local-fp8|local-8b  Judge backend (default: external)
  --judge-url URL                  External judge base URL
  --judge-model NAME               Served judge model name override
  --judge-path PATH                Local model snapshot override for local-8b
  --judge-api-key-file PATH        Bearer key file for external judge
  --no-judge-fallback              Fail instead of falling back if external judge is down
  --mode ckpt|custom|pending       Evaluation mode (default: ckpt if --ckpts/--arm-run-root else pending)
  --ckpts CSV                      Comma-separated checkpoint names
  --arm-run-root PATH              Evaluate ALL saved checkpoints under a τ² arm run root
  --users CSV                      User simulators (required for --mode custom)
  --out-root PATH                  Output root (required for --mode custom)
  --user-max-tokens N              Optional per-turn user max_tokens cap
  --skip-tau2                      Skip τ²-bench (run AgentNoiseBench only)
  --skip-nb                        Skip AgentNoiseBench (run τ²-bench only)
  --max-steps N                    AgentNoiseBench max_steps (default: 200)
  --tau2-repeats N                 τ²-bench repeats per task (default: 4)
  --nb-parallel N                  AgentNoiseBench parallel subprocesses
  --nb-conc N                      AgentNoiseBench per-run concurrency
  --node-tag TAG                   Optional RJob node positive-tag
  --priority N                     RJob priority (default: 2)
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
    --judge-mode) JUDGE_MODE="$2"; shift 2 ;;
    --judge-url) JUDGE_URL="$2"; shift 2 ;;
    --judge-model) JUDGE_MODEL="$2"; shift 2 ;;
    --judge-path) JUDGE_PATH="$2"; shift 2 ;;
    --judge-api-key-file) JUDGE_API_KEY_FILE="$2"; shift 2 ;;
    --no-judge-fallback) JUDGE_FALLBACK=0; shift ;;
    --mode) EVAL_MODE="$2"; shift 2 ;;
    --ckpts) CKPTS="$2"; shift 2 ;;
    --arm-run-root) ARM_RUN_ROOT="$2"; shift 2 ;;
    --users) USERS="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --user-max-tokens) USER_MAX_TOKENS="$2"; shift 2 ;;
    --skip-tau2) SKIP_TAU2=1; shift ;;
    --skip-nb) SKIP_NB=1; shift ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --tau2-repeats) TAU2_REPEATS="$2"; shift 2 ;;
    --nb-parallel) NB_PARALLEL="$2"; shift 2 ;;
    --nb-conc) NB_CONC="$2"; shift 2 ;;
    --node-tag) NODE_TAG="$2"; shift 2 ;;
    --priority) PRIORITY="$2"; shift 2 ;;
    --job-name) JOB_NAME="$2"; shift 2 ;;
    --privileged) PRIVILEGED="$2"; shift 2 ;;
    *) echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${NUM_GPUS}" in
  1|2|3|4|6|8) ;;
  *) echo "ERROR: --gpus must be one of 1, 2, 3, 4, 6, 8 (got ${NUM_GPUS})" >&2; exit 2 ;;
esac

case "${JUDGE_MODE}" in
  external|local-fp8|local-8b) ;;
  *) echo "ERROR: --judge-mode must be external|local-fp8|local-8b (got ${JUDGE_MODE})" >&2; exit 2 ;;
esac

if [[ -z "${EVAL_MODE}" ]]; then
  if [[ -n "${OUT_ROOT}" && -n "${USERS}" ]]; then
    EVAL_MODE="custom"
  elif [[ -n "${CKPTS}" || -n "${ARM_RUN_ROOT}" ]]; then
    EVAL_MODE="ckpt"
  else
    EVAL_MODE="pending"
  fi
fi

case "${EVAL_MODE}" in
  ckpt)
    if [[ -z "${CKPTS}" && -z "${ARM_RUN_ROOT}" ]]; then
      echo "ERROR: --mode ckpt requires --ckpts or --arm-run-root" >&2
      exit 2
    fi
    ;;
  custom)
    if [[ -z "${OUT_ROOT}" || -z "${USERS}" || ( -z "${CKPTS}" && -z "${ARM_RUN_ROOT}" ) ]]; then
      echo "ERROR: --mode custom requires --out-root, --users, and (--ckpts or --arm-run-root)" >&2
      exit 2
    fi
    ;;
  pending) ;;
  *) echo "ERROR: --mode must be ckpt|custom|pending (got ${EVAL_MODE})" >&2; exit 2 ;;
esac

if [[ "${NB_PARALLEL}" == "auto" ]]; then
  case "${NUM_GPUS}" in
    1) NB_PARALLEL=4 ;;
    2) NB_PARALLEL=10 ;;
    3) NB_PARALLEL=12 ;;
    4|6|8) NB_PARALLEL=14 ;;
  esac
fi
if [[ "${NB_CONC}" == "auto" ]]; then
  case "${NUM_GPUS}" in
    1) NB_CONC=10 ;;
    2|3) NB_CONC=14 ;;
    4|6|8) NB_CONC=16 ;;
  esac
fi

NUM_CPUS="${NUM_CPUS:-$(( NUM_GPUS * 10 ))}"
if (( NUM_CPUS > 96 )); then NUM_CPUS=96; fi
MEM_MIB="${MEM_MIB:-$(( NUM_GPUS * 114688 ))}"
if (( MEM_MIB > 983040 )); then MEM_MIB=983040; fi

if [[ "${PRIVILEGED}" == "auto" ]]; then
  PRIVILEGED=0
fi

if [[ -z "${JUDGE_MODEL}" ]]; then
  case "${JUDGE_MODE}" in
    external) JUDGE_MODEL="Qwen/Qwen3.8-27B-BF16" ;;
    local-fp8) JUDGE_MODEL="Qwen/Qwen3.8-27B-FP8" ;;
    local-8b) JUDGE_MODEL="meta-llama/Llama-3.1-8B-Instruct" ;;
  esac
fi

if [[ -z "${JOB_NAME}" ]]; then
  JOB_NAME="lgx-tau2nb-${EVAL_MODE}-${NUM_GPUS}g-${JUDGE_MODE}"
fi
JOB_NAME="${JOB_NAME:0:46}"

EXTRA_FLAGS=()
if [[ "${SKIP_TAU2}" -eq 1 ]]; then EXTRA_FLAGS+=(--skip-tau2); fi
if [[ "${SKIP_NB}" -eq 1 ]]; then EXTRA_FLAGS+=(--skip-nb); fi
if [[ -n "${ARM_RUN_ROOT}" ]]; then EXTRA_FLAGS+=(--arm-run-root "${ARM_RUN_ROOT}"); fi
EXTRA_FLAGS_STR="${EXTRA_FLAGS[*]:-}"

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
if [[ -n "$OUT_ROOT" ]]; then mkdir -p "$OUT_ROOT"; fi
cd \$REPO

CLAIM_FILE="/dev/shm/eval-gpu-claim-\$(hostname -s)-\$\$"
cleanup_claim() { rm -f "\$CLAIM_FILE" || true; }
trap cleanup_claim EXIT INT TERM

if [[ "${PRIVILEGED}" == "0" ]]; then
  echo "=== [Precheck] Verifying ${NUM_GPUS} Volcano-isolated container GPUs (<2048 MiB used) ==="
  FREE_CSV=""
  for _g in \$(seq 1 13); do
    _smi="\$(/usr/bin/nvidia-smi --query-gpu=index,uuid,memory.used,memory.total --format=csv,noheader,nounits 2>&1 || true)"
    echo "[\$(date +%T)] nvidia-smi (\$_g/13):"
    echo "\$_smi"
    FREE_CSV="\$(echo "\$_smi" | awk -F',' '{gsub(/ /,"",\$1); gsub(/ /,"",\$3); if(\$3+0 < 2048) printf "%s%s", (n++?",":""), \$1}')"
    _nfree="\$(echo "\$FREE_CSV" | awk -F',' '{print (\$0==""?0:NF)}')"
    if (( _nfree >= ${NUM_GPUS} )); then break; fi
    if (( _g < 13 )); then sleep 10; fi
  done
  IFS=',' read -r -a FREE_ARR <<< "\$FREE_CSV"
  if (( \${#FREE_ARR[@]} < ${NUM_GPUS} )); then
    echo "ERROR: Need ${NUM_GPUS} clean Volcano-assigned GPUs (<2048 MiB used)." >&2
    exit 1
  fi
  FREE_ARR=("\${FREE_ARR[@]:0:${NUM_GPUS}}")
else
  echo "=== [Precheck] Privileged atomic ${NUM_GPUS}-GPU selection (<2048 MiB used & unclaimed) ==="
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
      echo "[\$(date +%T)] nvidia-smi (\$_g/13):"
      echo "\$_smi"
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
    echo "ERROR: Need ${NUM_GPUS} clean GPUs (<2048 MiB used & unclaimed)." >&2
    exit 1
  fi
  mapfile -t FREE_ARR < "\$CLAIM_FILE"
fi
EVAL_GPUS="\$(IFS=','; echo "\${FREE_ARR[*]}")"
echo "=== Selected ${NUM_GPUS} GPUs: \$EVAL_GPUS (judge_mode=${JUDGE_MODE}, model=${JUDGE_MODEL}) ==="

JUDGE_ARGS=()
if [[ "${JUDGE_MODE}" == "external" ]]; then
  _jkey="\$(cat "$JUDGE_API_KEY_FILE" 2>/dev/null || echo EMPTY)"
  if [[ -n "$JUDGE_URL" ]] && curl -fsS --max-time 5 -H "Authorization: Bearer \${_jkey}" "${JUDGE_URL%/}/models" >/dev/null 2>&1; then
    echo "=== External Judge healthy at $JUDGE_URL ($JUDGE_MODEL) ==="
    JUDGE_ARGS=(
      --judge-mode external
      --judge-url "$JUDGE_URL"
      --judge-model "$JUDGE_MODEL"
      --judge-api-key-file "$JUDGE_API_KEY_FILE"
    )
  elif [[ "${JUDGE_FALLBACK}" -eq 1 ]]; then
    echo "=== WARNING: External judge unreachable at $JUDGE_URL; falling back to local-fp8 ==="
    JUDGE_ARGS=(--judge-mode local-fp8)
  else
    echo "ERROR: External judge unreachable at $JUDGE_URL and --no-judge-fallback is set." >&2
    exit 1
  fi
elif [[ "${JUDGE_MODE}" == "local-8b" ]]; then
  JUDGE_ARGS=(--judge-mode local-8b --judge-model "$JUDGE_MODEL")
  if [[ -n "$JUDGE_PATH" ]]; then
    JUDGE_ARGS+=(--judge-path "$JUDGE_PATH")
  fi
else
  JUDGE_ARGS=(--judge-mode local-fp8)
fi

run_eval_one() {
  local gpus="\$1" port_off="\$2" out_root="\$3" ckpts="\$4" users="\$5"
  shift 5
  local ckpt_args=()
  if [[ -n "\$ckpts" ]]; then
    ckpt_args=(--ckpts "\$ckpts")
  fi
  \$REPO/.venv/bin/python -u \$REPO/scripts/benchmark/eval/eval_unseen_crossfamily.py \
    --out-root "\$out_root" \
    "\${ckpt_args[@]}" \
    --users "\$users" \
    --gpus "\$gpus" \
    --port-offset "\$port_off" \
    "\${JUDGE_ARGS[@]}" \
    --policy-hicache-gb 0 \
    --tau2-repeats "${TAU2_REPEATS}" \
    --max-steps "${MAX_STEPS}" \
    --nb-parallel "${NB_PARALLEL}" \
    --nb-conc "${NB_CONC}" \
    ${EXTRA_FLAGS_STR} \
    "\$@"
}

run_eval_stage() {
  local out_root="\$1" ckpts="\$2" users="\$3"
  shift 3
  if (( ${NUM_GPUS} == 8 )); then
    local g_a="\${FREE_ARR[0]},\${FREE_ARR[1]},\${FREE_ARR[2]},\${FREE_ARR[3]}"
    local g_b="\${FREE_ARR[4]},\${FREE_ARR[5]},\${FREE_ARR[6]},\${FREE_ARR[7]}"
    IFS=',' read -r -a _c_arr <<< "\$ckpts"
    IFS=',' read -r -a _u_arr <<< "\$users"
    if (( \${#_c_arr[@]} >= 2 )); then
      local c_a=() c_b=()
      for _i in "\${!_c_arr[@]}"; do
        if (( _i % 2 == 0 )); then c_a+=("\${_c_arr[\$_i]}"); else c_b+=("\${_c_arr[\$_i]}"); fi
      done
      local csv_a="\$(IFS=','; echo "\${c_a[*]}")"
      local csv_b="\$(IFS=','; echo "\${c_b[*]}")"
      echo "=== [8-GPU Sharded-by-Ckpt] Shard-A (\$g_a): \$csv_a | Shard-B (\$g_b): \$csv_b ==="
      run_eval_one "\$g_a" 0 "\$out_root" "\$csv_a" "\$users" "\$@" &
      local pid_a=\$!
      run_eval_one "\$g_b" 4000 "\$out_root" "\$csv_b" "\$users" "\$@" &
      local pid_b=\$!
      wait "\$pid_a" && wait "\$pid_b"
    elif (( \${#_u_arr[@]} >= 2 )); then
      local mid=\$(( (\${#_u_arr[@]} + 1) / 2 ))
      local u_a="\$(IFS=','; echo "\${_u_arr[*]:0:\$mid}")"
      local u_b="\$(IFS=','; echo "\${_u_arr[*]:\$mid}")"
      echo "=== [8-GPU Sharded-by-User] Shard-A (\$g_a): \$u_a | Shard-B (\$g_b): \$u_b ==="
      run_eval_one "\$g_a" 0 "\$out_root" "\$ckpts" "\$u_a" "\$@" &
      local pid_a=\$!
      run_eval_one "\$g_b" 4000 "\$out_root" "\$ckpts" "\$u_b" "\$@" &
      local pid_b=\$!
      wait "\$pid_a" && wait "\$pid_b"
    else
      run_eval_one "\$g_a" 0 "\$out_root" "\$ckpts" "\$users" "\$@"
    fi
  else
    run_eval_one "\$EVAL_GPUS" 0 "\$out_root" "\$ckpts" "\$users" "\$@"
  fi
}

UMT_ARGS=()
if [[ -n "$USER_MAX_TOKENS" ]]; then
  UMT_ARGS=(--user-max-tokens "$USER_MAX_TOKENS")
fi

if [[ "${EVAL_MODE}" == "custom" ]]; then
  echo "=== [${NUM_GPUS}-GPU custom] out=$OUT_ROOT users=$USERS ckpts=${CKPTS:-<arm-run-root>} ==="
  run_eval_stage "$OUT_ROOT" "$CKPTS" "$USERS" "\${UMT_ARGS[@]}" \
    2>&1 | tee -a "$OUT_ROOT/rjob_${NUM_GPUS}gpu_custom.log"
elif [[ "${EVAL_MODE}" == "ckpt" ]]; then
  GLM_MT="${USER_MAX_TOKENS:-512}"
  echo "=== [${NUM_GPUS}-GPU ckpt] Seen-3 (τ² + NB ms${MAX_STEPS}) ==="
  run_eval_stage "$SEEN_OUT" "$CKPTS" "qwen3-4b,qwen35-4b,qwen38-27b" \
    2>&1 | tee -a "$SEEN_OUT/rjob_${NUM_GPUS}gpu.log"

  if (( ${NUM_GPUS} == 6 )); then
    echo "=== [6-GPU single-pass ckpt] Unseen-4 (ministral-3-3b, gemma-4-e4b, gemma-4-12b, glm-4.7-flash mt=\${GLM_MT}) ==="
    run_eval_stage "$BATCH1_OUT" "$CKPTS" "ministral-3-3b,gemma-4-e4b,gemma-4-12b,glm-4.7-flash" \
      --user-max-tokens-map "glm-4.7-flash:\${GLM_MT}" \
      --user-out-roots "ministral-3-3b=$BATCH1_OUT,gemma-4-e4b=$BATCH1_OUT,gemma-4-12b=$EXTRA3_OUT,glm-4.7-flash=$GLM_OUT" \
      2>&1 | tee -a "$BATCH1_OUT/rjob_6gpu_unseen4.log"
  else
    echo "=== [${NUM_GPUS}-GPU ckpt 2/4] Unseen ministral-3-3b,gemma-4-e4b ==="
    run_eval_stage "$BATCH1_OUT" "$CKPTS" "ministral-3-3b,gemma-4-e4b" \
      2>&1 | tee -a "$BATCH1_OUT/rjob_${NUM_GPUS}gpu.log"

    echo "=== [${NUM_GPUS}-GPU ckpt 3/4] Unseen gemma-4-12b ==="
    run_eval_stage "$EXTRA3_OUT" "$CKPTS" "gemma-4-12b" \
      2>&1 | tee -a "$EXTRA3_OUT/rjob_${NUM_GPUS}gpu.log"

    echo "=== [${NUM_GPUS}-GPU ckpt 4/4] Unseen glm-4.7-flash (max_tokens=\${GLM_MT}) ==="
    run_eval_stage "$GLM_OUT" "$CKPTS" "glm-4.7-flash" --user-max-tokens "\${GLM_MT}" \
      2>&1 | tee -a "$GLM_OUT/rjob_${NUM_GPUS}gpu.log"
  fi
else
  GLM_MT="${USER_MAX_TOKENS:-512}"
  echo "=== [${NUM_GPUS}-GPU pending] Resuming canonical unseen evaluations ==="
  run_eval_stage "$BATCH1_OUT" "$UNSEEN_CKPTS" "ministral-3-3b,gemma-4-e4b" --skip-nb \
    2>&1 | tee -a "$BATCH1_OUT/rjob_${NUM_GPUS}gpu.log"
  run_eval_stage "$EXTRA3_OUT" "$UNSEEN_CKPTS" "gemma-4-12b" --skip-nb \
    2>&1 | tee -a "$EXTRA3_OUT/rjob_${NUM_GPUS}gpu.log"
  run_eval_stage "$GLM_OUT" "$UNSEEN_CKPTS" "glm-4.7-flash" --user-max-tokens "\${GLM_MT}" \
    2>&1 | tee -a "$GLM_OUT/rjob_${NUM_GPUS}gpu.log"
  run_eval_stage "$BATCH1_OUT" "$UNSEEN_CKPTS" "ministral-3-3b,gemma-4-e4b" --skip-tau2 \
    2>&1 | tee -a "$BATCH1_OUT/rjob_${NUM_GPUS}gpu.log"
  run_eval_stage "$EXTRA3_OUT" "$UNSEEN_CKPTS" "gemma-4-12b" --skip-tau2 \
    2>&1 | tee -a "$EXTRA3_OUT/rjob_${NUM_GPUS}gpu.log"
fi

echo "=== ALL ${NUM_GPUS}-GPU τ² / AGENTNOISEBENCH EVAL STAGES COMPLETE ==="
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

echo "[PLAN] tau2/nb eval: gpus=${NUM_GPUS} judge_mode=${JUDGE_MODE} judge_model=${JUDGE_MODEL} mode=${EVAL_MODE} nb_parallel=${NB_PARALLEL} nb_conc=${NB_CONC}"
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
