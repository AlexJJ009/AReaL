#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standalone τ²-Bench 6-GPU VAPO + Ensemble Users baseline launcher (arXiv:2504.05118).
#
# Kept 100% separate from scripts/tau2/run_user_aware_ppo.sh and scripts/tau2/run.sh
# so VAPO never modifies or couples with UA-PPO / PPO presets.
#
# Two-stage execution (aligned with ColBench VAPO):
#   Stage A (Blind Value-Pretraining):
#     - warmup_3user   : 30 pure blind-Critic steps (`num_critic_only_steps=30`,
#                        6 complete epochs on Retail) using distinct `WARMUP_SEED=10042`
#   Stage B (Main VAPO Actor+Critic RL):
#     - 3user_ensemble : 120 full Actor+Critic steps (24 complete epochs on Retail)
#                        using canonical `MAIN_SEED=42` and Stage-A Critic weights
#
# Usage:
#   run_tau2_vapo.sh <warmup_3user|3user_ensemble> [retail|mixed] [formal|smoke] [--check-config] [overrides...]
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  run_tau2_vapo.sh <warmup_3user|3user_ensemble> [retail|mixed] [formal|smoke] [--actor-model qwen3-4b|qwen3-8b] [options] [--check-config] [overrides...]

Presets:
  warmup_3user     Stage A: 30-step pure Critic Value-Pretraining on 3 Qwen users (WARMUP_SEED=10042)
  3user_ensemble   Stage B: 120-step VAPO + Ensemble Users (MAIN_SEED=42, initialized from warmup_3user Critic)

Method options:
  --critic-input <blind|memory|memory_scenario|scenario>
                                        Stage-A & Stage-B critic input [default: blind]
  --no-adv-center                       Keep uncentered batch-std advantage A/sigma [Stage B]
  --loss-agg <mode>                     Stage-B loss agg: none (default) | batch_turn_sqrt | turn_sqrt | turn_mean | user_bal
  --turn-min-tokens <int>               Actor-turn token floor for turn-level loss agg [default: 64]

Required env for formal/smoke training (not required for --check-config unless pack check runs):
  TAU2_PPO_ARTIFACT_ROOT   run output root (default: /root/phai-data/lgx/ppo-runs)
  TAU2_AREAL_PACK          absolute path to AReaL v2 task pack
  SAO_ARTIFACT_ROOT, HF_HUB_CACHE, TAU2_DATA_DIR, TAU2_USER_ENV_FILE

Optional env:
  TAU2_ACTOR_MODEL         qwen3-4b (default) | qwen3-8b
  WARMUP_STEPS             [default: 30]
  WARMUP_SEED              [default: 10042] (must != MAIN_SEED)
  MAIN_SEED                [default: 42]
  TAU2_CHECKPOINT_EVERY    [default: 20]
  TAU2_TRAIN_GPUS          [default: 1,2,3 (4-GPU) or 2,3,4,5 (6-GPU)]
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

RAW_PRESET="$1"
shift
case "${RAW_PRESET}" in
  -h|--help|help)
    usage
    exit 0
    ;;
  warmup_3user|warmup-3user)
    PRESET="warmup_3user"
    ;;
  3user_ensemble|3user-ensemble|vapo_3user|vapo-3user)
    PRESET="3user_ensemble"
    ;;
  *)
    echo "ERROR: Unknown τ² VAPO preset '${RAW_PRESET}'" >&2
    usage >&2
    exit 2
    ;;
esac

DOMAIN="${TAU2_VAPO_DOMAIN:-retail}"
if [[ $# -gt 0 ]]; then
  case "$1" in
    retail|mixed)
      DOMAIN="$1"
      shift
      ;;
  esac
fi

MODE="formal"
if [[ $# -gt 0 ]]; then
  case "$1" in
    formal|smoke)
      MODE="$1"
      shift
      ;;
  esac
fi

IS_CHECK_CONFIG=0
TAU2_ACTOR_MODEL="${TAU2_ACTOR_MODEL:-qwen3-4b}"
TAU2_VAPO_CRITIC_INPUT="${TAU2_VAPO_CRITIC_INPUT:-blind}"
TAU2_VAPO_NO_CENTER="${TAU2_VAPO_NO_CENTER:-0}"
TAU2_VAPO_LOSS_AGG="${TAU2_VAPO_LOSS_AGG:-none}"
TAU2_VAPO_TURN_MIN_TOKENS="${TAU2_VAPO_TURN_MIN_TOKENS:-64}"
PASSTHROUGH=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --actor-model)
      if [[ -z "${2:-}" ]]; then
        echo "ERROR: --actor-model requires qwen3-4b|qwen3-8b" >&2
        exit 2
      fi
      TAU2_ACTOR_MODEL="$2"
      shift 2
      ;;
    --critic-input)
      if [[ -z "${2:-}" ]]; then
        echo "ERROR: --critic-input requires blind|memory|memory_scenario|scenario" >&2
        exit 2
      fi
      TAU2_VAPO_CRITIC_INPUT="$2"
      shift 2
      ;;
    --no-adv-center)
      TAU2_VAPO_NO_CENTER=1
      shift
      ;;
    --loss-agg)
      if [[ -z "${2:-}" ]]; then
        echo "ERROR: --loss-agg requires none|batch_turn_sqrt|turn_sqrt|turn_mean|user_bal" >&2
        exit 2
      fi
      TAU2_VAPO_LOSS_AGG="$2"
      shift 2
      ;;
    --turn-min-tokens)
      if ! [[ "${2:-}" =~ ^[0-9]+$ ]]; then
        echo "ERROR: --turn-min-tokens requires a non-negative integer" >&2
        exit 2
      fi
      TAU2_VAPO_TURN_MIN_TOKENS="$2"
      shift 2
      ;;
    --check-config)
      IS_CHECK_CONFIG=1
      PASSTHROUGH+=("$1")
      shift
      ;;
    *)
      PASSTHROUGH+=("$1")
      shift
      ;;
  esac
done

CRITIC_TAG=""
case "${TAU2_VAPO_CRITIC_INPUT}" in
  blind) ;;
  memory) CRITIC_TAG="-memory" ;;
  memory_scenario) CRITIC_TAG="-ms" ;;
  scenario) CRITIC_TAG="-scenario" ;;
  *)
    echo "ERROR: --critic-input must be blind|memory|memory_scenario|scenario (got ${TAU2_VAPO_CRITIC_INPUT})" >&2
    exit 2
    ;;
esac

NO_CENTER_TAG=""
case "${TAU2_VAPO_NO_CENTER}" in
  0|false|False) TAU2_VAPO_NO_CENTER=0 ;;
  1|true|True) TAU2_VAPO_NO_CENTER=1; NO_CENTER_TAG="-nocenter" ;;
  *) echo "ERROR: TAU2_VAPO_NO_CENTER must be 0|1 (got ${TAU2_VAPO_NO_CENTER})" >&2; exit 2 ;;
esac

LOSS_AGG_TAG=""
case "${TAU2_VAPO_LOSS_AGG}" in
  none) ;;
  batch_turn_sqrt) LOSS_AGG_TAG="-btsqrt${TAU2_VAPO_TURN_MIN_TOKENS}" ;;
  turn_sqrt) LOSS_AGG_TAG="-tsqrt${TAU2_VAPO_TURN_MIN_TOKENS}" ;;
  turn_mean) LOSS_AGG_TAG="-tmean${TAU2_VAPO_TURN_MIN_TOKENS}" ;;
  user_bal) LOSS_AGG_TAG="-ubal" ;;
  *)
    echo "ERROR: --loss-agg must be none|batch_turn_sqrt|turn_sqrt|turn_mean|user_bal (got ${TAU2_VAPO_LOSS_AGG})" >&2
    exit 2
    ;;
esac
if [[ "${PRESET}" == "warmup_3user" && "${TAU2_VAPO_LOSS_AGG}" != "none" ]]; then
  echo "ERROR: --loss-agg must not be set on warmup_3user (Stage A has frozen Actor)" >&2
  exit 2
fi
MAIN_TAG="${NO_CENTER_TAG}${LOSS_AGG_TAG}"

MODEL_TAG=""
MODEL_OVRS=()
case "${TAU2_ACTOR_MODEL}" in
  qwen3-4b|4b)
    TAU2_ACTOR_MODEL="qwen3-4b"
    DEFAULT_ACTOR_PATH="Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
    ;;
  qwen3-8b|8b)
    TAU2_ACTOR_MODEL="qwen3-8b"
    MODEL_TAG="-qwen3-8b"
    DEFAULT_ACTOR_PATH="Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"
    MODEL_OVRS=(
      "enable_offload=true"
      "critic.offload=true"
      "actor.per_episode_microbatching=true"
      "critic.per_episode_microbatching=true"
      "stats_logger.wandb.tags=[tau2,vapo,qwen3-8b,multi-user-vapo]"
    )
    ;;
  *)
    echo "ERROR: TAU2_ACTOR_MODEL / --actor-model must be qwen3-4b|qwen3-8b (got ${TAU2_ACTOR_MODEL})" >&2
    exit 2
    ;;
esac

WARMUP_STEPS="${WARMUP_STEPS:-30}"
WARMUP_SEED="${WARMUP_SEED:-10042}"
MAIN_SEED="${MAIN_SEED:-42}"
if [[ "${WARMUP_SEED}" == "${MAIN_SEED}" && "${ALLOW_SAME_WARMUP_SEED:-0}" != "1" ]]; then
  echo "ERROR: WARMUP_SEED (${WARMUP_SEED}) must differ from MAIN_SEED (${MAIN_SEED}) so Stage A Value-Pretraining does not memorize Stage B's initial epochs." >&2
  exit 2
fi

case "${DOMAIN}" in
  retail)
    DEFAULT_PACK="/root/phai-data/lgx/datasets/tau2-packs/areal-retail-563"
    DEFAULT_WARMUP_ARM="warmup-vapo-3user${CRITIC_TAG}-retail-s${WARMUP_STEPS}${MODEL_TAG}"
    DEFAULT_MAIN_ARM="retail-vapo-3user${CRITIC_TAG}-w${WARMUP_STEPS}${MODEL_TAG}${MAIN_TAG}"
    TRAIN_DOMAINS_OVR="domains=[retail]"
    EVAL_DOMAINS_OVR="eval_domains=[airline,retail]"
    ECONFIG_DOMAIN_OVR="econfig.domain=mixed"
    MAIN_EPOCHS="${TAU2_TRAIN_EPOCHS:-24}"
    WARMUP_EPOCHS="$(( (WARMUP_STEPS + 4) / 5 ))"
    DEFAULT_WARMUP_BIAS="0.39"
    ;;
  mixed)
    DEFAULT_PACK="/root/phai-data/lgx/datasets/tau2-packs/areal-all-1982"
    DEFAULT_WARMUP_ARM="mixed-warmup-vapo-3user${CRITIC_TAG}-s${WARMUP_STEPS}${MODEL_TAG}"
    DEFAULT_MAIN_ARM="mixed-vapo-3user${CRITIC_TAG}-w${WARMUP_STEPS}${MODEL_TAG}${MAIN_TAG}"
    TRAIN_DOMAINS_OVR="domains=[airline,retail]"
    EVAL_DOMAINS_OVR="eval_domains=[airline,retail]"
    ECONFIG_DOMAIN_OVR="econfig.domain=mixed"
    MAIN_EPOCHS="${TAU2_TRAIN_EPOCHS:-8}"
    WARMUP_EPOCHS="$(( (WARMUP_STEPS + 14) / 15 ))"
    DEFAULT_WARMUP_BIAS="0.35"
    ;;
  *)
    echo "ERROR: Unsupported domain '${DOMAIN}' (expected retail|mixed)" >&2
    exit 2
    ;;
esac

WARMUP_BIAS_INIT="${WARMUP_BIAS_INIT:-${DEFAULT_WARMUP_BIAS}}"
TAU2_AREAL_PACK="${TAU2_AREAL_PACK:-${DEFAULT_PACK}}"
ARTIFACT_ROOT="${TAU2_PPO_ARTIFACT_ROOT:-/root/phai-data/lgx/ppo-runs}"
if [[ "${IS_CHECK_CONFIG}" -eq 1 ]] && ! mkdir -p "${ARTIFACT_ROOT}" 2>/dev/null; then
  ARTIFACT_ROOT="${TMPDIR:-/tmp}/tau2-vapo-check"
fi
STUDY_ROOT="${ARTIFACT_ROOT%/}/user-aware-ppo"
mkdir -p "${STUDY_ROOT}"

WARMUP_ARM="${WARMUP_ARM:-${DEFAULT_WARMUP_ARM}}"
MAIN_ARM="${MAIN_ARM:-${DEFAULT_MAIN_ARM}}"
CHECKPOINT_EVERY="${TAU2_CHECKPOINT_EVERY:-20}"
CHECKPOINT_KEEP="${TAU2_CHECKPOINT_KEEP:-99}"
CRITIC_CHECKPOINT_KEEP="${TAU2_CRITIC_CHECKPOINT_KEEP:-1}"
GRAD_COS_FREQ="${GRAD_COS_FREQ:-10}"
OFFLINE_EVAL_ONLY="${OFFLINE_EVAL_ONLY:-true}"

resolve_latest_critic_ckpt() {
  local warmup_root="$1"
  local ckpt=""
  if [[ -d "${warmup_root}/checkpoints" ]]; then
    ckpt="$(
      find "${warmup_root}/checkpoints" -type d -path '*/critic/epoch*globalstep*' -printf '%p\n' 2>/dev/null \
        | sed -E 's/.*globalstep([0-9]+)$/\1 &/' \
        | sort -n \
        | tail -n 1 \
        | cut -d' ' -f2-
    )"
  fi
  printf '%s' "${ckpt}"
}

IS_WARMUP_STAGE=0
PRESET_OVRS=()
case "${PRESET}" in
  warmup_3user)
    IS_WARMUP_STAGE=1
    ARM="${TAU2_ARM_NAME:-${WARMUP_ARM}}"
    PRESET_OVRS=(
      "seed=${WARMUP_SEED}"
      "total_train_epochs=${WARMUP_EPOCHS}"
      "total_train_steps=${WARMUP_STEPS}"
      "num_critic_only_steps=${WARMUP_STEPS}"
      "critic_head_bias_init=${WARMUP_BIAS_INIT}"
      "user_grad_cosine_freq=0"
    )
    ;;
  3user_ensemble)
    ARM="${TAU2_ARM_NAME:-${MAIN_ARM}}"
    PRESET_OVRS=(
      "seed=${MAIN_SEED}"
      "total_train_epochs=${MAIN_EPOCHS}"
      "num_critic_only_steps=0"
      "user_grad_cosine_freq=${GRAD_COS_FREQ}"
    )
    WARMUP_DIR="${STUDY_ROOT}/${WARMUP_ARM}"
    WARMUP_CRITIC="$(resolve_latest_critic_ckpt "${WARMUP_DIR}")"
    WARMUP_MEM="${WARMUP_DIR}/user_memory_state.json"
    if [[ "${IS_CHECK_CONFIG}" -eq 0 && "${MODE}" == "formal" ]]; then
      if [[ -z "${WARMUP_CRITIC}" || ! -d "${WARMUP_CRITIC}" ]]; then
        echo "ERROR: Missing Stage-A τ² VAPO Critic checkpoint under ${WARMUP_DIR} (run 'warmup_3user' first)." >&2
        exit 1
      fi
      if [[ ( "${TAU2_VAPO_CRITIC_INPUT}" == "memory" || "${TAU2_VAPO_CRITIC_INPUT}" == "memory_scenario" ) && ! -s "${WARMUP_MEM}" ]]; then
        echo "ERROR: Missing user_memory_state.json under ${WARMUP_DIR} for --critic-input ${TAU2_VAPO_CRITIC_INPUT}." >&2
        exit 1
      fi
    fi
    if [[ -n "${WARMUP_CRITIC}" && -d "${WARMUP_CRITIC}" ]]; then
      PRESET_OVRS+=("critic.path=${WARMUP_CRITIC}")
    fi
    if [[ "${TAU2_VAPO_CRITIC_INPUT}" == "memory" || "${TAU2_VAPO_CRITIC_INPUT}" == "memory_scenario" ]]; then
      PRESET_OVRS+=("user_memory_init_path=${WARMUP_MEM}")
    fi
    if [[ "${TAU2_VAPO_NO_CENTER}" -eq 1 ]]; then
      PRESET_OVRS+=("+actor.center_advantages=false")
    fi
    if [[ "${TAU2_VAPO_LOSS_AGG}" != "none" ]]; then
      PRESET_OVRS+=(
        "user_loss_agg_mode=${TAU2_VAPO_LOSS_AGG}"
        "user_turn_min_tokens=${TAU2_VAPO_TURN_MIN_TOKENS}"
      )
    fi
    ;;
esac

if [[ "${TAU2_VAPO_CRITIC_INPUT}" == "memory" ]]; then
  PRESET_OVRS+=(
    "critic_user_memory=true"
    "critic_user_scenario=false"
    "user_memory_enabled=true"
  )
elif [[ "${TAU2_VAPO_CRITIC_INPUT}" == "memory_scenario" ]]; then
  PRESET_OVRS+=(
    "critic_user_memory=true"
    "critic_user_scenario=true"
    "user_memory_enabled=true"
  )
elif [[ "${TAU2_VAPO_CRITIC_INPUT}" == "scenario" ]]; then
  PRESET_OVRS+=(
    "critic_user_memory=false"
    "critic_user_scenario=true"
  )
fi

MODE_OVRS=()
case "${MODE}" in
  smoke)
    MODE_OVRS=(
      "experiment_mode=qualification"
      "evaluator.eval_before_train=false"
      "total_train_epochs=1"
      "total_train_steps=2"
      "saver.freq_steps=2"
      "recover.freq_steps=2"
      "evaluator.freq_steps=2"
    )
    if [[ "${IS_WARMUP_STAGE}" -eq 1 ]]; then
      MODE_OVRS+=("num_critic_only_steps=2")
    fi
    ;;
  formal)
    if [[ "${IS_WARMUP_STAGE}" -eq 1 ]]; then
      MODE_OVRS=(
        "experiment_mode=formal"
        "evaluator.eval_before_train=false"
        "saver.freq_steps=${WARMUP_STEPS}"
        "recover.freq_steps=${WARMUP_STEPS}"
        "evaluator.freq_steps=${WARMUP_STEPS}"
      )
      CRITIC_CHECKPOINT_KEEP=1
    else
      MODE_OVRS=(
        "experiment_mode=formal"
        "evaluator.eval_before_train=false"
        "saver.freq_steps=${CHECKPOINT_EVERY}"
        "recover.freq_steps=${CHECKPOINT_EVERY}"
        "evaluator.freq_steps=${CHECKPOINT_EVERY}"
      )
    fi
    ;;
esac

RUN_ROOT="${STUDY_ROOT}/${ARM}"
mkdir -p "${RUN_ROOT}/launch"

export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1
export TAU2_RUN_ROOT="${RUN_ROOT}"
export TAU2_TRIAL_NAME="${ARM}"
export TAU2_USER_KEY_NAME="${TAU2_USER_KEY_NAME:-TAU2_LOCAL_USER_API_KEY}"
export CUDA_VISIBLE_DEVICES="${TAU2_TRAIN_GPUS:-2,3,4,5}"
export AREAL_PORT_RANGE="${AREAL_PORT_RANGE:-10000:29999}"
export TAU2_ACTOR_PATH="${TAU2_ACTOR_PATH:-${DEFAULT_ACTOR_PATH}}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export LITELLM_LOCAL_MODEL_COST_MAP=True

PYTHON_BIN="${AREAL_PYTHON:-${REPO_ROOT}/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi
CONFIG_PATH="${REPO_ROOT}/examples/tau2/config_tau2_vapo.yaml"

CMD=(
  "${PYTHON_BIN}" "${REPO_ROOT}/examples/tau2/train.py"
  --config "${CONFIG_PATH}"
  "trial_name=${ARM}"
  "cluster.fileroot=${RUN_ROOT}"
  "cluster.n_gpus_per_node=${TAU2_AREAL_GPUS:-4}"
  "rollout.backend=${TAU2_VAPO_ROLLOUT_BACKEND:-sglang:d1p1t1}"
  "actor.backend=${TAU2_VAPO_ACTOR_BACKEND:-fsdp:d3p1t1}"
  "offline_eval_only=${OFFLINE_EVAL_ONLY}"
  "train_task_packs=[${TAU2_AREAL_PACK}]"
  "samples_per_task_per_epoch=${TAU2_SAMPLES_PER_TASK:-1}"
  "sglang.disable_radix_cache=${TAU2_ROLLOUT_DISABLE_RADIX_CACHE:-false}"
  "${TRAIN_DOMAINS_OVR}"
  "${EVAL_DOMAINS_OVR}"
  "${ECONFIG_DOMAIN_OVR}"
  "${PRESET_OVRS[@]}"
  "${MODE_OVRS[@]}"
  "${MODEL_OVRS[@]}"
  "${PASSTHROUGH[@]}"
)

if [[ "${IS_CHECK_CONFIG}" -eq 1 ]]; then
  exec "${CMD[@]}"
fi

: "${SAO_ARTIFACT_ROOT:?Set SAO_ARTIFACT_ROOT to the existing runtime/cache root}"
: "${HF_HUB_CACHE:?Set HF_HUB_CACHE to the cache containing the pinned actor}"
: "${TAU2_DATA_DIR:?Set TAU2_DATA_DIR to the pinned official tau2 data directory}"

_cu13_root=""
for _cand in \
  "${SGLANG_STACK:-/root/phai-data/lgx/sglang-b300}/venv/lib/python3.12/site-packages/nvidia/cu13" \
  "${REPO_ROOT}/.venv/lib/python3.12/site-packages/nvidia/cu13" \
  "/root/phai-data/zjy/sglang-qwen38/venv/lib/python3.12/site-packages/nvidia/cu13"; do
  if [[ -d "${_cand}/include" && -f "${_cand}/lib/libcudart.so.13" ]]; then
    _cu13_root="${_cand}"
    break
  fi
done
if [[ -n "${_cu13_root}" && -z "${NVCC_PREPEND_FLAGS:-}" ]]; then
  _cu13_inc="${_cu13_root}/include"
  _cu13_lib="${_cu13_root}/lib"
  export NVCC_PREPEND_FLAGS="-Xcompiler -idirafter,${_cu13_inc}/cccl -Xcompiler -idirafter,${_cu13_inc}"
  mkdir -p "${SAO_ARTIFACT_ROOT}/env/cuda-lib"
  ln -sfn "${_cu13_lib}/libcudart.so.13" "${SAO_ARTIFACT_ROOT}/env/cuda-lib/libcudart.so"
  export LIBRARY_PATH="${SAO_ARTIFACT_ROOT}/env/cuda-lib:/usr/lib/x86_64-linux-gnu:${_cu13_lib}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
fi

# shellcheck source=../sao/runtime_env.sh
source "${REPO_ROOT}/scripts/sao/runtime_env.sh"
export WANDB_MODE="${TAU2_WANDB_MODE:-offline}"

# Supports both CUDA 13 (B300: nvidia/cu13/lib/libcudart.so.13) and CUDA 12
# (H200: nvidia/cuda_runtime/lib/libcudart.so.12).
TMS_CUDA_RUNTIME_LIB="$(
  "${PYTHON_BIN}" -c '
import os, sysconfig
p = sysconfig.get_path("purelib")
for d, f in (
    (p + "/nvidia/cu13/lib", "libcudart.so.13"),
    (p + "/nvidia/cuda_runtime/lib", "libcudart.so.12"),
    ("/usr/local/cuda/lib64", "libcudart.so.13"),
    ("/usr/local/cuda/lib64", "libcudart.so.12"),
):
    if os.path.isfile(os.path.join(d, f)):
        print(d)
        break
'
)"
if [[ -z "${TMS_CUDA_RUNTIME_LIB}" ]]; then
  printf 'TMS CUDA runtime library (libcudart.so.13 or libcudart.so.12) is missing from venv and /usr/local/cuda/lib64\n' >&2
  exit 2
fi
export LD_LIBRARY_PATH="${TMS_CUDA_RUNTIME_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="$(cd -- "$(dirname -- "${PYTHON_BIN}")" && pwd)${PATH:+:${PATH}}"

load_user_llm_key() {
  local file="${TAU2_USER_ENV_FILE:-${TAU2_DEEPSEEK_ENV_FILE:-}}"
  local name="${TAU2_USER_KEY_NAME:-DEEPSEEK_API_KEY}"
  if [[ -z "${file}" ]]; then
    printf 'Set TAU2_USER_ENV_FILE (or TAU2_DEEPSEEK_ENV_FILE) for tool-use episodes\n' >&2
    exit 2
  fi
  if [[ ! -f "${file}" ]]; then
    printf 'User LLM environment file does not exist: %s\n' "${file}" >&2
    exit 2
  fi
  if [[ "$(stat -c '%a' "${file}")" != "600" ]]; then
    printf 'User LLM environment file must have mode 0600: %s\n' "${file}" >&2
    exit 2
  fi
  set -a
  # shellcheck disable=SC1090
  source "${file}"
  set +a
  if [[ -z "${!name:-}" ]]; then
    printf '%s is missing from %s\n' "${name}" "${file}" >&2
    exit 2
  fi
}
load_user_llm_key

ulimit -n 65536 2>/dev/null || true
LOG_FILE="${RUN_ROOT}/launch/$(date -u +%Y%m%dT%H%M%SZ).log"

prune_old_critic_checkpoints_once() {
  local run_dir="$1"
  local keep_n="$2"
  "${PYTHON_BIN}" - "${run_dir}" "${keep_n}" <<'PY'
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

run_root = Path(sys.argv[1])
keep_n = max(1, int(sys.argv[2]))
ckpt_root = run_root / "checkpoints"
if not ckpt_root.is_dir():
    sys.exit(0)

step_re = re.compile(r"^epoch(\d+)epochstep(\d+)globalstep(\d+)$")
for critic_dir in sorted(ckpt_root.rglob("critic")):
    if not critic_dir.is_dir():
        continue
    completed: list[tuple[int, Path]] = []
    for child in critic_dir.iterdir():
        if not child.is_dir():
            continue
        m = step_re.match(child.name)
        if m is None or not (child / "config.json").is_file():
            continue
        has_weights = (child / "model.safetensors.index.json").is_file() or any(
            p.is_file() and p.stat().st_size > 0 for p in child.glob("*.safetensors")
        )
        if has_weights:
            completed.append((int(m.group(3)), child))
    completed.sort(key=lambda item: item[0])
    if len(completed) <= keep_n:
        continue
    for _, old_dir in completed[:-keep_n]:
        shutil.rmtree(old_dir, ignore_errors=True)
        print(f"[tau2-vapo-critic-pruner] Pruned intermediate critic checkpoint: {old_dir}", flush=True)
PY
}

CRITIC_PRUNER_PID=""
stop_pruner() {
  if [[ -n "${CRITIC_PRUNER_PID}" ]]; then
    local cpid="${CRITIC_PRUNER_PID}"
    CRITIC_PRUNER_PID=""
    kill "${cpid}" 2>/dev/null || true
    wait "${cpid}" 2>/dev/null || true
  fi
}
trap stop_pruner EXIT INT TERM

if [[ "${IS_WARMUP_STAGE}" -eq 0 && "${CRITIC_CHECKPOINT_KEEP}" -lt "${CHECKPOINT_KEEP}" ]]; then
  (
    while :; do
      sleep 60
      prune_old_critic_checkpoints_once "${RUN_ROOT}" "${CRITIC_CHECKPOINT_KEEP}" \
        || echo "[tau2-vapo-critic-pruner] prune returned non-zero; continuing"
    done
  ) >>"${LOG_FILE}" 2>&1 &
  CRITIC_PRUNER_PID=$!
fi

printf '=== τ² VAPO arm=%s preset=%s domain=%s mode=%s ===\n' "${ARM}" "${PRESET}" "${DOMAIN}" "${MODE}"
printf '    run_root : %s\n' "${RUN_ROOT}"
printf '    log_file : %s\n' "${LOG_FILE}"
printf '    gpus     : %s\n' "${CUDA_VISIBLE_DEVICES}"

set +e
"${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
STATUS="${PIPESTATUS[0]}"
set -e

stop_pruner

if [[ "${STATUS}" -eq 0 ]]; then
  if [[ "${IS_WARMUP_STAGE}" -eq 1 ]]; then
    WARM_CRITIC_CKPT="$(resolve_latest_critic_ckpt "${RUN_ROOT}")"
    if [[ -z "${WARM_CRITIC_CKPT}" || ! -d "${WARM_CRITIC_CKPT}" ]]; then
      echo "ERROR: Stage-A τ² VAPO warmup exited 0 but saved no Critic checkpoint under ${RUN_ROOT}/checkpoints" >&2
      exit 1
    fi
    while IFS= read -r -d '' ddir; do
      rm -rf -- "${ddir}"
      printf 'warmup %s: removed frozen-actor copy %s\n' "${ARM}" "${ddir}" | tee -a "${LOG_FILE}"
    done < <(find "${RUN_ROOT}/checkpoints" -mindepth 1 -type d -name default -print0 2>/dev/null)
  elif [[ "${CRITIC_CHECKPOINT_KEEP}" -lt "${CHECKPOINT_KEEP}" ]]; then
    prune_old_critic_checkpoints_once "${RUN_ROOT}" "${CRITIC_CHECKPOINT_KEEP}" >>"${LOG_FILE}" 2>&1 || true
  fi

  if [[ -d "${RUN_ROOT}/checkpoints" ]]; then
    freed=0
    while IFS= read -r -d '' rdir; do
      sz="$(du -sm "${rdir}" 2>/dev/null | cut -f1 || echo 0)"
      freed=$((freed + ${sz:-0}))
      rm -rf -- "${rdir}"
    done < <(find "${RUN_ROOT}/checkpoints" -mindepth 1 -type d -name recover_checkpoint -print0 2>/dev/null)
    printf 'arm %s: freed %d MiB of recover_checkpoint state after clean exit\n' "${ARM}" "${freed}" | tee -a "${LOG_FILE}"
  fi
fi

exit "${STATUS}"
