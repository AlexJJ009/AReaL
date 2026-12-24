#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Shared B300 hardware verification, pueue queue dispatch, port-offset, and
# workspace/checkpoint root resolution primitives.

B300_WORKSPACE_ROOT="${AREAL_WORKSPACE_ROOT:-/root/phai-data/lgx}"
B300_PPO_RUNS_ROOT="${PPO_RUNS_ROOT:-${B300_WORKSPACE_ROOT%/}/ppo-runs}"
B300_EVAL_RUNS_ROOT="${EVAL_RUNS_ROOT:-${B300_WORKSPACE_ROOT%/}/eval-runs}"
B300_MODELS_ROOT="${AREAL_MODELS_ROOT:-${B300_WORKSPACE_ROOT%/}/models}"
B300_DATASETS_ROOT="${AREAL_DATASETS_ROOT:-${B300_WORKSPACE_ROOT%/}/datasets}"
B300_SGLANG_STACK="${SGLANG_B300_STACK:-${B300_WORKSPACE_ROOT%/}/sglang-b300}"

# Fail-closed GPU card check: verifies physical GPU model / compute capability / VRAM.
# Usage: b300_verify_card <auto|b300|h200> [gpu_ids_csv]
b300_verify_card() {
  local want="${1:-auto}"
  local gpu_ids="${2:-}"
  local smi_bin="${NVIDIA_SMI_BIN:-nvidia-smi}"
  if ! command -v "${smi_bin}" >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found (cannot verify --card ${want})" >&2
    return 1
  fi
  local query_args=(--query-gpu=index,name,memory.total,compute_cap --format=csv,noheader,nounits)
  if [[ -n "${gpu_ids}" ]]; then
    query_args+=(-i "${gpu_ids}")
  fi
  local rows
  rows="$("${smi_bin}" "${query_args[@]}")" || {
    echo "ERROR: nvidia-smi query failed for gpu_ids='${gpu_ids}'" >&2
    return 1
  }
  [[ -n "${rows}" ]] || { echo "ERROR: nvidia-smi returned no GPUs" >&2; return 1; }

  local detected=""
  while IFS=',' read -r idx name mem_mib cap; do
    name="$(echo "${name}" | xargs)"
    mem_mib="$(echo "${mem_mib}" | xargs)"
    cap="$(echo "${cap}" | xargs)"
    local card_kind="other"
    if [[ "${name}" == *B300* || "${name}" == *B200* ]] || awk -v c="${cap}" -v m="${mem_mib}" 'BEGIN{exit !(c+0 >= 10.0 && m+0 >= 240000)}'; then
      card_kind="b300"
    elif [[ "${name}" == *H200* || "${name}" == *H100* ]] || awk -v c="${cap}" -v m="${mem_mib}" 'BEGIN{exit !(c+0 >= 9.0 && c+0 < 10.0 && m+0 >= 130000)}'; then
      card_kind="h200"
    fi
    if [[ "${want}" != "auto" && "${card_kind}" != "${want}" ]]; then
      echo "ERROR: GPU ${idx} is '${name}' (cap=${cap}, ${mem_mib} MiB -> ${card_kind}), does not match requested --card ${want}" >&2
      return 1
    fi
    detected="${card_kind}"
  done <<< "${rows}"
  printf '%s' "${detected}"
}

# Fail-closed check that target GPUs are idle (< max_used_mib) before launching a job.
# Prevents accidental VRAM collisions across overlapping pueue groups (e.g. g0 vs g01).
b300_require_gpus_idle() {
  local gpu_ids="$1"
  local max_used_mib="${2:-${B300_MAX_OCCUPIED_MIB:-8192}}"
  local wait_secs="${B300_GPU_IDLE_WAIT_SECS:-30}"
  if [[ "${B300_SKIP_GPU_IDLE_CHECK:-0}" == "1" ]]; then
    return 0
  fi
  local smi_bin="${NVIDIA_SMI_BIN:-nvidia-smi}"
  local deadline=$((SECONDS + wait_secs))
  while true; do
    local rows
    rows="$("${smi_bin}" -i "${gpu_ids}" --query-gpu=index,memory.used --format=csv,noheader,nounits)" || return 1
    local busy=0
    local busy_msg=""
    while IFS=',' read -r idx used_mib; do
      idx="$(echo "${idx}" | xargs)"
      used_mib="$(echo "${used_mib}" | xargs)"
      if (( used_mib > max_used_mib )); then
        busy_msg+="GPU ${idx}: ${used_mib} MiB (> ${max_used_mib} MiB); "
        busy=1
      fi
    done <<< "${rows}"
    if (( busy == 0 )); then
      return 0
    fi
    if (( SECONDS >= deadline )); then
      echo "ERROR: Target GPUs still occupied after ${wait_secs}s (${busy_msg% }). Aborting to prevent VRAM collision (set B300_SKIP_GPU_IDLE_CHECK=1 to override)." >&2
      return 1
    fi
    sleep 2
  done
}

# Map GPU ID CSV (e.g. "1", "0,1", "2,3", "0,1,2,3") to canonical pueue group name.
b300_default_pueue_group() {
  local gpu_ids="$1"
  local compact
  compact="${gpu_ids//,/}"
  case "${compact}" in
    0|1|2|3|4|5|6|7|01|23|45|67|0123|4567) printf 'g%s' "${compact}" ;;
    01234567) printf 'g_all' ;;
    *) printf 'g%s' "${compact}" ;;
  esac
}

# Ensure a pueue group exists (1 parallel job per GPU slice to prevent VRAM collision).
b300_ensure_pueue_group() {
  local grp="$1"
  if ! pueue group 2>/dev/null | grep -qF "Group \"${grp}\""; then
    pueue group add "${grp}" >/dev/null
    pueue parallel 1 -g "${grp}" >/dev/null
  fi
}

# Compute collision-free port offsets for a GPU slice based on its first GPU index.
# Sets: B300_PORT_OFFSET, B300_GW_27B_PORT, B300_GW_3_4B_PORT, B300_GW_35_4B_PORT,
#       B300_SGL_27B_PORT, B300_SGL_3_4B_PORT, B300_SGL_35_4B_PORT, B300_AREAL_PORT_RANGE
b300_compute_ports() {
  local gpu_ids="$1"
  local first_gpu="${gpu_ids%%,*}"
  if ! [[ "${first_gpu}" =~ ^[0-9]+$ ]]; then
    first_gpu=0
  fi
  B300_PORT_OFFSET=$(( first_gpu * 100 ))
  B300_GW_27B_PORT=$(( 23000 + B300_PORT_OFFSET ))
  B300_GW_3_4B_PORT=$(( 23001 + B300_PORT_OFFSET ))
  B300_GW_35_4B_PORT=$(( 23002 + B300_PORT_OFFSET ))
  B300_SGL_27B_PORT=$(( 30000 + B300_PORT_OFFSET ))
  B300_SGL_3_4B_PORT=$(( 30001 + B300_PORT_OFFSET ))
  B300_SGL_35_4B_PORT=$(( 30002 + B300_PORT_OFFSET ))
  local p_lo=$(( 10000 + first_gpu * 1500 ))
  local p_hi=$(( p_lo + 1499 ))
  B300_AREAL_PORT_RANGE="${p_lo}:${p_hi}"
}

# Resolve local model path under $B300_MODELS_ROOT (preferred) or HF spec fallback.
b300_resolve_actor_path() {
  local model_family="$1"
  case "${model_family}" in
    qwen3-4b|4b)
      if [[ -d "${B300_MODELS_ROOT}/Qwen3-4B-Instruct-2507" ]]; then
        printf '%s' "${B300_MODELS_ROOT}/Qwen3-4B-Instruct-2507"
      else
        printf '%s' "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
      fi
      ;;
    qwen3-8b|8b)
      if [[ -d "${B300_MODELS_ROOT}/Qwen3-8B" ]]; then
        printf '%s' "${B300_MODELS_ROOT}/Qwen3-8B"
      else
        printf '%s' "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"
      fi
      ;;
    *)
      echo "ERROR: Unsupported actor model '${model_family}' (expected qwen3-4b|qwen3-8b)" >&2
      return 2
      ;;
  esac
}
