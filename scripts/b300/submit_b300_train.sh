#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Unified B300 + pueue Training CLI Entrypoint for ColBench-Backend & τ²-bench.
#
# Replaces AiLab `rjob` submission with direct local `pueue` queue dispatch and
# B300-optimized 1/2/3/4-GPU layouts leveraging 268.6 GiB HBM3e per GPU:
#
#   --gpus 1 (Smoke / Single-GPU Dev):
#     GPU 0 : Local user simulator(s) (reduced mem_frac) + AReaL colocated SGLang+FSDP
#   --gpus 2 (Recommended B300 Sweet Spot — replaces 4xH200!):
#     GPU 0 : 3 Seen Qwen Users (27B-FP8 0.28 + 3-4B 0.09 + 3.5-4B 0.09 = 0.46)
#             + AReaL Policy SGLang rollout (sglang:d1p1t1, mem=0.38) -> ~84% of 268 GiB
#     GPU 1 : Dedicated FSDP2 Trainer (fsdp:d1p1t1) -> zero inter-GPU FSDP comm!
#             (4x independent 2-GPU jobs fit simultaneously on one 8xB300 node!)
#   --gpus 3 (Isolated Users + Dedicated Rollout + Dedicated FSDP):
#     GPU 0 : 3 Seen Qwen Users (27B-FP8 0.42 + 3-4B 0.16 + 3.5-4B 0.16)
#     GPU 1 : Dedicated Policy SGLang rollout (sglang:d1p1t1, mem=0.82)
#     GPU 2 : Dedicated FSDP2 Trainer (fsdp:d1p1t1)
#   --gpus 4 (Max Single-Job Throughput / 8B Heavy Batch):
#     GPU 0 : 3 Seen Qwen Users
#     GPU 1 : Dedicated Policy SGLang rollout (sglang:d1p1t1, mem=0.85)
#     GPU 2..3 : FSDP2 Trainer (fsdp:d2p1t1)
#
# Default mode is `--dry-run`; pass `--submit` to enqueue in `pueue` (or `--run-now`
# to execute directly in the current shell).
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=./b300_primitives.sh
source "${REPO_ROOT}/scripts/b300/b300_primitives.sh"

BENCHMARK="colbench"
ALGO="ppo"
ARM=""
DOMAIN="retail"
ACTOR_MODEL="qwen3-4b"
MODE="formal"
CARD="b300"
NUM_GPUS=2
GPU_IDS=""
PUEUE_GROUP=""
JOB_LABEL=""
AFTER_IDS=()
WORKSPACE_ROOT="${B300_WORKSPACE_ROOT}"
PPO_RUNS_DIR=""
CHECKPOINT_EVERY=20
TRAIN_STEPS=""
ONLINE_EVAL=0
USERS_TARGET="auto"
STAGE_TO_GDRIVE=0
CHECK_CONFIG=0
ACTION="dry-run"
EXTRA_OVRS=()
VAPO_ARGS=()

usage() {
  cat <<'EOF'
Usage: submit_b300_train.sh [options] [--dry-run|--submit|--run-now]

Options:
  --benchmark colbench|tau2    Benchmark suite (default: colbench)
  --algo ppo|grpo|gigpo|vapo   Algorithm launcher family (default: ppo)
  --arm PRESET                 Arm preset passed to the underlying run_*.sh launcher
                               (e.g. colbench: 3user_whiten, uacritic_emalen, grpo_3user_groupmixed,
                                gigpo_3user_groupmixed, 3user_ensemble [vapo], warmup;
                                tau2: retail-vapo / 3user_ensemble / uacritic_emalen / grpo_3user_groupmixed)
  --domain retail|mixed        τ²-bench domain pack (default: retail)
  --actor-model qwen3-4b|qwen3-8b  Actor/Critic backbone (default: qwen3-4b)
  --mode formal|smoke          Training mode (default: formal)
  --card auto|b300|h200        Hardware card guard via nvidia-smi (default: b300)
  --gpus 1|2|3|4               Number of B300 GPUs (default: 2; recommended sweet spot)
  --gpu-ids CSV                Physical GPU indices (e.g. 1, 0,1, 2,3, 4,5,6,7)
  --pueue-group GRP            pueue queue group (default: auto from --gpu-ids, e.g. g01)
  --label NAME                 pueue task label
  --after TASK_ID              Wait for pueue TASK_ID before starting (repeatable; e.g. g01 after g0)
  --workspace-root DIR         Parent workspace root (default: /root/phai-data/lgx)
  --ppo-runs-root DIR          Checkpoint/run parent dir (default: <workspace-root>/ppo-runs)
  --checkpoint-every N         Checkpoint save cadence (default: 20)
  --train-steps N              Override total training steps
  --online-eval 0|1            Enable in-training online eval (default: 0)
  --users TARGET               Local user sims to start: auto|all|qwen38-27b|qwen3-4b|none (default: auto)
  --stage-to-gdrive 0|1        Stage evicted checkpoints for GDrive daemon (default: 0)
  --vapo-arg ARG               Extra flag passed to run_*_vapo.sh (repeatable)
  --ovr KEY=VAL                Extra Hydra override passed to train.py (repeatable)
  --check-config               Run CPU-only Hydra config validation
  --dry-run                    Print resolved script & pueue command (default)
  --submit                     Enqueue job into pueue
  --run-now                    Execute immediately in foreground (bypassing pueue)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --benchmark) BENCHMARK="$2"; shift 2 ;;
    --algo) ALGO="$2"; shift 2 ;;
    --arm) ARM="$2"; shift 2 ;;
    --domain) DOMAIN="$2"; shift 2 ;;
    --actor-model) ACTOR_MODEL="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --card) CARD="$2"; shift 2 ;;
    --gpus) NUM_GPUS="$2"; shift 2 ;;
    --gpu-ids) GPU_IDS="$2"; shift 2 ;;
    --pueue-group) PUEUE_GROUP="$2"; shift 2 ;;
    --label) JOB_LABEL="$2"; shift 2 ;;
    --after) AFTER_IDS+=("$2"); shift 2 ;;
    --workspace-root) WORKSPACE_ROOT="$2"; shift 2 ;;
    --ppo-runs-root) PPO_RUNS_DIR="$2"; shift 2 ;;
    --checkpoint-every) CHECKPOINT_EVERY="$2"; shift 2 ;;
    --train-steps) TRAIN_STEPS="$2"; shift 2 ;;
    --online-eval) ONLINE_EVAL="$2"; shift 2 ;;
    --users) USERS_TARGET="$2"; shift 2 ;;
    --stage-to-gdrive) STAGE_TO_GDRIVE="$2"; shift 2 ;;
    --vapo-arg) VAPO_ARGS+=("$2"); shift 2 ;;
    --ovr) EXTRA_OVRS+=("$2"); shift 2 ;;
    --check-config) CHECK_CONFIG=1; shift ;;
    --dry-run) ACTION="dry-run"; shift ;;
    --submit) ACTION="submit"; shift ;;
    --run-now) ACTION="run-now"; shift ;;
    *) echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

export AREAL_WORKSPACE_ROOT="${WORKSPACE_ROOT%/}"
B300_WORKSPACE_ROOT="${AREAL_WORKSPACE_ROOT}"
B300_MODELS_ROOT="${AREAL_MODELS_ROOT:-${B300_WORKSPACE_ROOT}/models}"
B300_DATASETS_ROOT="${AREAL_DATASETS_ROOT:-${B300_WORKSPACE_ROOT}/datasets}"
B300_SGLANG_STACK="${SGLANG_B300_STACK:-${B300_WORKSPACE_ROOT}/sglang-b300}"
PPO_RUNS_DIR="${PPO_RUNS_DIR:-${B300_WORKSPACE_ROOT}/ppo-runs}"

if [[ -z "${ARM}" ]]; then
  case "${BENCHMARK}:${ALGO}" in
    colbench:vapo) ARM="3user_ensemble" ;;
    colbench:grpo) ARM="grpo_3user_groupmixed" ;;
    colbench:gigpo) ARM="gigpo_3user_groupmixed" ;;
    colbench:*) ARM="3user_whiten" ;;
    tau2:vapo) ARM="3user_ensemble" ;;
    tau2:grpo) ARM="grpo_3user_groupmixed" ;;
    tau2:*) ARM="uacritic_emalen" ;;
  esac
fi

if [[ -z "${GPU_IDS}" ]]; then
  case "${NUM_GPUS}" in
    1) GPU_IDS="1" ;;
    2) GPU_IDS="0,1" ;;
    3) GPU_IDS="0,1,2" ;;
    4) GPU_IDS="0,1,2,3" ;;
    *) echo "ERROR: --gpus must be 1|2|3|4 (got '${NUM_GPUS}')" >&2; exit 2 ;;
  esac
fi

IFS=',' read -r -a GPU_ARR <<< "${GPU_IDS}"
if [[ "${#GPU_ARR[@]}" -ne "${NUM_GPUS}" ]]; then
  echo "ERROR: --gpus ${NUM_GPUS} does not match --gpu-ids '${GPU_IDS}' (${#GPU_ARR[@]} GPUs)" >&2
  exit 2
fi

if [[ "${ACTION}" != "dry-run" && "${CHECK_CONFIG}" -eq 0 ]]; then
  DETECTED_CARD="$(b300_verify_card "${CARD}" "${GPU_IDS}")"
  echo "[b300-guard] Verified GPUs (${GPU_IDS}) match card=${DETECTED_CARD}"
fi

[[ -n "${PUEUE_GROUP}" ]] || PUEUE_GROUP="$(b300_default_pueue_group "${GPU_IDS}")"
b300_compute_ports "${GPU_IDS}"

IS_CRITIC_ALGO=1
if [[ "${ALGO}" == "grpo" || "${ALGO}" == "gigpo" || "${ARM}" == grpo_* || "${ARM}" == gigpo_* ]]; then
  IS_CRITIC_ALGO=0
fi

ACTOR_PATH="$(b300_resolve_actor_path "${ACTOR_MODEL}")"
if [[ "${ACTOR_MODEL}" == "qwen3-8b" || "${ACTOR_MODEL}" == "8b" ]]; then
  TAU2_ACTOR_PIN="Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"
  B300_MB_TOKENS="${B300_MB_TOKENS:-32768}"
  B300_GRAD_CKPT_DEFAULT="true"
  B300_SKIP_EMPTY_CACHE_DEFAULT="0"
else
  TAU2_ACTOR_PIN="Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
  # On B300 (268.6 GiB HBM3e), disabling gradient_checkpointing on dedicated 4B trainer
  # eliminates ~33% backward recompute. With PPO (Actor+Critic colocated on 268 GiB GPU 1),
  # mb=8192 keeps both roles' warm CUDA allocators simultaneously resident (~115+110=225 GiB < 268 GiB),
  # eliminating ~2.5s/step of inter-role empty_cache() + re-allocation stalls and halving padding waste.
  if [[ "${NUM_GPUS}" -ge 2 ]]; then
    B300_GRAD_CKPT_DEFAULT="false"
    B300_SKIP_EMPTY_CACHE_DEFAULT="1"
    if [[ "${IS_CRITIC_ALGO}" -eq 1 ]]; then
      B300_MB_TOKENS="${B300_MB_TOKENS:-8192}"
    else
      B300_MB_TOKENS="${B300_MB_TOKENS:-16384}"
    fi
  else
    B300_GRAD_CKPT_DEFAULT="true"
    B300_SKIP_EMPTY_CACHE_DEFAULT="0"
    B300_MB_TOKENS="${B300_MB_TOKENS:-65536}"
  fi
fi
B300_GRAD_CKPT="${B300_GRAD_CKPT:-${B300_GRAD_CKPT_DEFAULT}}"
B300_SKIP_EMPTY_CACHE="${B300_SKIP_EMPTY_CACHE:-${B300_SKIP_EMPTY_CACHE_DEFAULT}}"

# Compute B300 GPU role assignment & SGLang memory fractions (268.6 GiB HBM3e/GPU!)
USER_GPU="${GPU_ARR[0]}"
ROLLOUT_BACKEND="sglang:d1p1t1"
case "${NUM_GPUS}" in
  1)
    TRAIN_GPUS="${GPU_ARR[0]}"
    NUM_TRAIN_GPUS=1
    ACTOR_BACKEND="fsdp:d1p1t1"
    POLICY_SGLANG_MEM="0.28"
    SGLANG_MAX_RUNNING=128
    U27B_MEM="0.22"; U4B_MEM="0.07"; U35_MEM="0.07"
    USER_MAX_RUN=64
    ;;
  2)
    # 2x B300 sweet spot: LocalScheduler places actor(+critic) on CUDA_VISIBLE_DEVICES[0]
    # and rollout on CUDA_VISIBLE_DEVICES[1]. Order TRAIN_GPUS as (GPU 1, GPU 0) so
    # FSDP2 Actor+Critic gets dedicated GPU 1 (268 GiB) while Policy SGLang (38%) shares
    # GPU 0 alongside the 3 Seen Qwen Users (52%) -> ~90% total on GPU 0, zero offload!
    TRAIN_GPUS="${GPU_ARR[1]},${GPU_ARR[0]}"
    NUM_TRAIN_GPUS=2
    ACTOR_BACKEND="fsdp:d1p1t1"
    POLICY_SGLANG_MEM="0.38"
    SGLANG_MAX_RUNNING=192
    U27B_MEM="0.32"; U4B_MEM="0.10"; U35_MEM="0.10"
    USER_MAX_RUN=128
    ;;
  3)
    TRAIN_GPUS="${GPU_ARR[1]},${GPU_ARR[2]}"
    NUM_TRAIN_GPUS=2
    ACTOR_BACKEND="fsdp:d1p1t1"
    POLICY_SGLANG_MEM="0.82"
    SGLANG_MAX_RUNNING=256
    U27B_MEM="0.42"; U4B_MEM="0.16"; U35_MEM="0.16"
    USER_MAX_RUN=128
    ;;
  4)
    TRAIN_GPUS="${GPU_ARR[1]},${GPU_ARR[2]},${GPU_ARR[3]}"
    NUM_TRAIN_GPUS=3
    ACTOR_BACKEND="fsdp:d2p1t1"
    POLICY_SGLANG_MEM="0.85"
    SGLANG_MAX_RUNNING=256
    U27B_MEM="0.42"; U4B_MEM="0.16"; U35_MEM="0.16"
    USER_MAX_RUN=128
    ;;
esac

if [[ -z "${JOB_LABEL}" ]]; then
  JOB_LABEL="b300-${BENCHMARK}-${ALGO}-${ARM}-${ACTOR_MODEL}-g${NUM_GPUS}"
fi

# Build launch wrapper script under $PPO_RUNS_DIR/_b300_jobs/
JOB_DIR="${PPO_RUNS_DIR}/_b300_jobs"
mkdir -p "${JOB_DIR}"
JOB_SCRIPT="${JOB_DIR}/${JOB_LABEL}-$(date -u +%Y%m%dT%H%M%SZ).sh"

# Compose extra Hydra overrides for B300 allocation + throughput optimization
# Default to native Blackwell CuTeDSL FlashAttention-4 (exact varlen cu_seqlens packing)
# and TensorRT-LLM MHA for Policy SGLang on sm_103.
B300_ATTN_IMPL="${B300_ATTN_IMPL:-flash_attention_4}"
B300_SGLANG_ATTN_BACKEND="${B300_SGLANG_ATTN_BACKEND:-trtllm_mha}"
B300_OVRS=(
  "cluster.n_gpus_per_node=${NUM_TRAIN_GPUS}"
  "rollout.backend=${ROLLOUT_BACKEND}"
  "actor.backend=${ACTOR_BACKEND}"
  "actor.attn_impl=${B300_ATTN_IMPL}"
  "actor.gradient_checkpointing=${B300_GRAD_CKPT}"
  "sglang.attention_backend=${B300_SGLANG_ATTN_BACKEND}"
  "sglang.mem_fraction_static=${POLICY_SGLANG_MEM}"
  "sglang.max_running_requests=${SGLANG_MAX_RUNNING}"
  "actor.mb_spec.max_tokens_per_mb=${B300_MB_TOKENS}"
)
# Pad packed microbatches to fixed max_tokens_per_mb for FlashAttention-4 (CuTeDSL)
# so kernels compile once on step 0 and never re-JIT on variable sequence lengths.
if [[ "${B300_ATTN_IMPL}" == "flash_attention_4" ]]; then
  B300_OVRS+=("++actor.pad_to_maximum=true")
fi
# On B300 (268.6 GiB HBM3e), expandable_segments causes ~2.5s cuMemUnmap stalls on
# every empty_cache() handoff between actor and critic; default caching allocator is ~20x faster.
# Also allow 16 CPU threads (on 192-core B300 host) for faster GAE/packing/DataBP prep.
if [[ "${BENCHMARK}" == "colbench" ]]; then
  B300_OVRS+=(
    "~actor.scheduling_spec.0.env_vars.PYTORCH_CUDA_ALLOC_CONF"
    "actor.scheduling_spec.0.cpu=16"
  )
fi
if [[ "${NUM_GPUS}" -eq 1 ]]; then
  B300_OVRS+=(
    "++rollout.scheduling_strategy.type=colocation"
    "++rollout.scheduling_strategy.target=actor"
    "enable_offload=true"
    "actor.weight_update_mode=disk"
  )
fi
if [[ "${BENCHMARK}" == "colbench" && "${ONLINE_EVAL}" -eq 0 ]]; then
  B300_OVRS+=("online_eval_enabled=false" "async_eval_policy_url=null")
fi
if [[ "${BENCHMARK}" == "tau2" && "${ONLINE_EVAL}" -eq 0 ]]; then
  B300_OVRS+=("offline_eval_only=true")
fi
if [[ "${ALGO}" != "grpo" && "${ALGO}" != "gigpo" && "${ARM}" != grpo_* && "${ARM}" != gigpo_* ]]; then
  B300_OVRS+=(
    "critic.attn_impl=${B300_ATTN_IMPL}"
    "critic.gradient_checkpointing=${B300_GRAD_CKPT}"
    "critic.mb_spec.max_tokens_per_mb=${B300_MB_TOKENS}"
  )
  if [[ "${B300_ATTN_IMPL}" == "flash_attention_4" ]]; then
    B300_OVRS+=("++critic.pad_to_maximum=true")
  fi
fi
if [[ "${USERS_TARGET}" == "auto" ]]; then
  if [[ "${ARM}" == *1user* ]]; then
    USERS_TARGET="qwen38-27b"
  else
    USERS_TARGET="all"
  fi
fi
if [[ "${#EXTRA_OVRS[@]}" -gt 0 ]]; then
  B300_OVRS+=("${EXTRA_OVRS[@]}")
fi

# Select underlying launcher command
LAUNCHER_CMD=()
case "${BENCHMARK}:${ALGO}" in
  colbench:vapo)
    LAUNCHER_CMD=(bash "${REPO_ROOT}/scripts/colbench/run_colbench_vapo.sh" "${ARM}" "${MODE}" --actor-model "${ACTOR_MODEL}")
    [[ "${#VAPO_ARGS[@]}" -gt 0 ]] && LAUNCHER_CMD+=("${VAPO_ARGS[@]}")
    ;;
  colbench:*)
    LAUNCHER_CMD=(bash "${REPO_ROOT}/scripts/colbench/run_colbench_ppo.sh" "${ARM}" "${MODE}")
    ;;
  tau2:vapo)
    LAUNCHER_CMD=(bash "${REPO_ROOT}/scripts/tau2/run_tau2_vapo.sh" "${ARM}" "${DOMAIN}" "${MODE}" --actor-model "${ACTOR_MODEL}")
    [[ "${#VAPO_ARGS[@]}" -gt 0 ]] && LAUNCHER_CMD+=("${VAPO_ARGS[@]}")
    ;;
  tau2:*)
    LAUNCHER_CMD=(bash "${REPO_ROOT}/scripts/tau2/run_user_aware_ppo.sh" "${ARM}" "${MODE}")
    ;;
  *)
    echo "ERROR: Unsupported benchmark/algo '${BENCHMARK}:${ALGO}'" >&2
    exit 2
    ;;
esac
[[ "${CHECK_CONFIG}" -eq 1 ]] && LAUNCHER_CMD+=(--check-config)
LAUNCHER_CMD+=("${B300_OVRS[@]}")

# Quote command arrays safely for emission into the job script
printf -v QUOTED_LAUNCHER '%q ' "${LAUNCHER_CMD[@]}"

cat > "${JOB_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export AREAL_WORKSPACE_ROOT=${B300_WORKSPACE_ROOT@Q}
export AREAL_MODELS_ROOT=${B300_MODELS_ROOT@Q}
export AREAL_DATASETS_ROOT=${B300_DATASETS_ROOT@Q}
export SGLANG_STACK=${B300_SGLANG_STACK@Q}
export SGLANG_GATEWAY_PY="\${AREAL_WORKSPACE_ROOT}/bin/gateway.py"
export SGLANG_API_KEY_FILE="\${AREAL_WORKSPACE_ROOT}/home/.config/local-user-gateway.key"
export TAU2_USER_ENV_FILE="\${AREAL_WORKSPACE_ROOT}/home/.config/local-user-gateway.env"
export SGLANG_LOCAL_USERS_STATE_ROOT="\${AREAL_WORKSPACE_ROOT}/sglang-local-users/slice-${GPU_ARR[0]}"
export FLASHINFER_CUBIN_DIR="\${SGLANG_STACK}/flashinfer-cubins"
export FLASHINFER_WORKSPACE_BASE="\${AREAL_WORKSPACE_ROOT}/sglang-qwen38-serve/workspace"
export SGLANG_ADMIN_API_KEY="\${SGLANG_ADMIN_API_KEY:-\$(openssl rand -hex 24)}"
# Match SGLang >=0.5.24 NCCL transport on PyTorch 2.15+ (classic ProcessGroupNCCL + P2P IPC)
# so cross-GPU xccl weight broadcast between FSDP2 Actor and SGLang never mismatches NCCL2/CUMEM.
export TORCH_DIST_USE_NCCL2="\${TORCH_DIST_USE_NCCL2:-0}"
export NCCL_CUMEM_ENABLE="\${NCCL_CUMEM_ENABLE:-0}"
export AREAL_SKIP_INTER_ROLE_EMPTY_CACHE="\${AREAL_SKIP_INTER_ROLE_EMPTY_CACHE:-${B300_SKIP_EMPTY_CACHE}}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export AREAL_PORT_RANGE=${B300_AREAL_PORT_RANGE@Q}
export PYTHONPATH=${REPO_ROOT@Q}
export HF_HOME="\${AREAL_WORKSPACE_ROOT}/home/.cache/huggingface"
export HF_HUB_CACHE="\${HF_HOME}/hub"
export SAO_ARTIFACT_ROOT="\${AREAL_WORKSPACE_ROOT}/_artifacts/sao"
export TAU2_DATA_DIR="\${AREAL_DATASETS_ROOT}/tau2-data-fixed-v3/data"
export TAU2_AREAL_PACK="\${AREAL_DATASETS_ROOT}/tau2-packs/$( [[ "${DOMAIN}" == "mixed" ]] && echo "areal-all-1982" || echo "areal-retail-563" )"
export COLBENCH_PPO_ARTIFACT_ROOT=${PPO_RUNS_DIR@Q}
export TAU2_PPO_ARTIFACT_ROOT=${PPO_RUNS_DIR@Q}
export COLBENCH_ACTOR_MODEL=${ACTOR_MODEL@Q}
export TAU2_ACTOR_MODEL=${ACTOR_MODEL@Q}
export COLBENCH_ACTOR_PATH=${ACTOR_PATH@Q}
export TAU2_ACTOR_PATH=${TAU2_ACTOR_PIN@Q}
export COLBENCH_TRAIN_GPUS=${TRAIN_GPUS@Q}
export TAU2_TRAIN_GPUS=${TRAIN_GPUS@Q}
export CHECKPOINT_EVERY=${CHECKPOINT_EVERY@Q}
export TAU2_CHECKPOINT_EVERY=${CHECKPOINT_EVERY@Q}
export ONLINE_EVAL_ENABLED=${ONLINE_EVAL@Q}
export STAGE_TO_GDRIVE=${STAGE_TO_GDRIVE@Q}
export TAU2_STAGE_TO_GDRIVE=${STAGE_TO_GDRIVE@Q}
$( [[ -n "${TRAIN_STEPS}" ]] && printf 'export TRAIN_STEPS=%q\n' "${TRAIN_STEPS}" )

# Slice-isolated local user simulator ports & B300 VRAM shares
export COLBENCH_USER_GPU=${USER_GPU@Q}
export QWEN38_27B_GPU=${USER_GPU@Q}
export QWEN3_4B_GPU=${USER_GPU@Q}
export QWEN35_4B_GPU=${USER_GPU@Q}
export QWEN38_27B_MEM_FRACTION=${U27B_MEM@Q}
export QWEN3_4B_MEM_FRACTION=${U4B_MEM@Q}
export QWEN35_4B_MEM_FRACTION=${U35_MEM@Q}
$( [[ "${BENCHMARK}" == "colbench" ]] && printf 'export QWEN38_27B_CONTEXT_LENGTH=16384\nexport QWEN3_4B_CONTEXT_LENGTH=16384\nexport QWEN35_4B_CONTEXT_LENGTH=16384\n' )
export QWEN38_27B_MAX_RUNNING=${USER_MAX_RUN@Q}
export QWEN3_4B_MAX_RUNNING=${USER_MAX_RUN@Q}
export QWEN35_4B_MAX_RUNNING=${USER_MAX_RUN@Q}
export QWEN38_27B_SGLANG_PORT=${B300_SGL_27B_PORT@Q}
export QWEN3_4B_SGLANG_PORT=${B300_SGL_3_4B_PORT@Q}
export QWEN35_4B_SGLANG_PORT=${B300_SGL_35_4B_PORT@Q}
export QWEN38_27B_GATEWAY_PORT=${B300_GW_27B_PORT@Q}
export QWEN3_4B_GATEWAY_PORT=${B300_GW_3_4B_PORT@Q}
export QWEN35_4B_GATEWAY_PORT=${B300_GW_35_4B_PORT@Q}
export COLBENCH_USER_27B_URL="http://127.0.0.1:${B300_GW_27B_PORT}/v1"
export COLBENCH_USER_3_4B_URL="http://127.0.0.1:${B300_GW_3_4B_PORT}/v1"
export COLBENCH_USER_35_4B_URL="http://127.0.0.1:${B300_GW_35_4B_PORT}/v1"
export COLBENCH_USER_LLM_BASE_URL="http://127.0.0.1:${B300_GW_27B_PORT}/v1"
export COLBENCH_EVAL_USER_BASE_URL="http://127.0.0.1:${B300_GW_27B_PORT}/v1"
export TAU2_USER_27B_URL="http://127.0.0.1:${B300_GW_27B_PORT}/v1"
export TAU2_USER_3_4B_URL="http://127.0.0.1:${B300_GW_3_4B_PORT}/v1"
export TAU2_USER_35_4B_URL="http://127.0.0.1:${B300_GW_35_4B_PORT}/v1"
export TAU2_EVAL_USER_BASE_URL="http://127.0.0.1:${B300_GW_27B_PORT}/v1"
export TAU2_NL_JUDGE_BASE_URL="http://127.0.0.1:${B300_GW_27B_PORT}/v1"
export COLBENCH_WITH_ASYNC_EVAL=0
if [[ -r "\${TAU2_USER_ENV_FILE}" ]]; then
  set -a
  source "\${TAU2_USER_ENV_FILE}"
  set +a
fi

# Activate cu13 headers/libs from B300 venv for FlashInfer JIT (matches sglang-b300/activate.sh)
_cu13="\${SGLANG_STACK}/venv/lib/python3.12/site-packages/nvidia/cu13"
if [[ -d "\${_cu13}" ]]; then
  export CUDA_HOME="\${_cu13}"
  export PATH="\${_cu13}/bin:\${PATH}"
  export CPATH="\${_cu13}/include:\${_cu13}/cccl\${CPATH:+:\${CPATH}}"
  export CPLUS_INCLUDE_PATH="/usr/local/cuda/include\${CPLUS_INCLUDE_PATH:+:\${CPLUS_INCLUDE_PATH}}"
  export LIBRARY_PATH="\${_cu13}/lib:/usr/local/cuda/lib64\${LIBRARY_PATH:+:\${LIBRARY_PATH}}"
  export LD_LIBRARY_PATH="\${_cu13}/lib:/usr/local/cuda/lib64\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"
fi

if [[ "${CHECK_CONFIG}" -eq 0 ]]; then
  source "${REPO_ROOT}/scripts/b300/b300_primitives.sh"
  b300_require_gpus_idle ${GPU_IDS@Q}
fi

cleanup_users() {
  if [[ "${CHECK_CONFIG}" -eq 0 && "${USERS_TARGET}" != "none" ]]; then
    bash "${REPO_ROOT}/scripts/ailab/serve-local-users.sh" stop "${USERS_TARGET}" || true
  fi
}
trap cleanup_users EXIT INT TERM

if [[ "${CHECK_CONFIG}" -eq 0 && "${USERS_TARGET}" != "none" ]]; then
  echo "=== [B300] Starting local user simulators (${USERS_TARGET}) on GPU ${USER_GPU} (ports ${B300_GW_27B_PORT}/${B300_GW_3_4B_PORT}/${B300_GW_35_4B_PORT}) ==="
  bash "${REPO_ROOT}/scripts/ailab/serve-local-users.sh" start "${USERS_TARGET}"
fi

cd ${REPO_ROOT@Q}
echo "=== [B300] Launching ${BENCHMARK}:${ALGO} arm=${ARM} gpus=${GPU_IDS} rollout=${ROLLOUT_BACKEND} actor=${ACTOR_BACKEND} ==="
${QUOTED_LAUNCHER}
EOF
chmod +x "${JOB_SCRIPT}"

cat <<SUMMARY
=== B300 Training Plan ===
  benchmark   : ${BENCHMARK} (domain=${DOMAIN})
  algo / arm  : ${ALGO} / ${ARM} (mode=${MODE})
  actor_model : ${ACTOR_MODEL} -> ${ACTOR_PATH}
  gpus        : ${NUM_GPUS}x B300 (gpu_ids=${GPU_IDS}, pueue_group=${PUEUE_GROUP})
  layout      : user_gpu=${USER_GPU} (mem ${U27B_MEM}/${U4B_MEM}/${U35_MEM}) | train_gpus=${TRAIN_GPUS} | rollout=${ROLLOUT_BACKEND} actor=${ACTOR_BACKEND} | policy_sglang_mem=${POLICY_SGLANG_MEM}
  mb_tokens   : ${B300_MB_TOKENS}
  ports       : gw=${B300_GW_27B_PORT}/${B300_GW_3_4B_PORT}/${B300_GW_35_4B_PORT} | areal=${B300_AREAL_PORT_RANGE}
  ckpt_root   : ${PPO_RUNS_DIR}
  job_script  : ${JOB_SCRIPT}
SUMMARY

PUEUE_AFTER_ARGS=()
for _aid in "${AFTER_IDS[@]}"; do
  PUEUE_AFTER_ARGS+=(--after "${_aid}")
done

case "${ACTION}" in
  dry-run)
    echo "[dry-run] Would enqueue: pueue add -g ${PUEUE_GROUP} ${PUEUE_AFTER_ARGS[*]} --label ${JOB_LABEL} -- bash ${JOB_SCRIPT}"
    ;;
  submit)
    b300_ensure_pueue_group "${PUEUE_GROUP}"
    pueue add -g "${PUEUE_GROUP}" "${PUEUE_AFTER_ARGS[@]}" --label "${JOB_LABEL}" -- bash "${JOB_SCRIPT}"
    ;;
  run-now)
    exec bash "${JOB_SCRIPT}"
    ;;
esac
