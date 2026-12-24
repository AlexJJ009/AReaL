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

# Wait until target GPUs are idle (< max_used_mib) before launching a job.
# Prevents VRAM collisions across overlapping pueue groups (e.g. g0 vs g01 or g2 vs g23).
# wait_secs=0 (default) waits indefinitely ("没排到就继续排队"); wait_secs>0 fails after timeout.
b300_require_gpus_idle() {
  local gpu_ids="$1"
  local max_used_mib="${2:-${B300_MAX_OCCUPIED_MIB:-8192}}"
  local wait_secs="${3:-${B300_GPU_IDLE_WAIT_SECS:-0}}"
  if [[ "${B300_SKIP_GPU_IDLE_CHECK:-0}" == "1" ]]; then
    return 0
  fi
  local smi_bin="${NVIDIA_SMI_BIN:-nvidia-smi}"
  local start_s="${SECONDS}"
  local last_log_s=-60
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
    local elapsed=$((SECONDS - start_s))
    if (( wait_secs > 0 && elapsed >= wait_secs )); then
      echo "ERROR: Target GPUs still occupied after ${wait_secs}s (${busy_msg% }). Aborting to prevent VRAM collision (set B300_SKIP_GPU_IDLE_CHECK=1 to override)." >&2
      return 1
    fi
    if (( elapsed - last_log_s >= 60 )); then
      echo "[gpu-queue] Waiting for target GPUs (${gpu_ids}) to become free (${busy_msg% }; elapsed=${elapsed}s)..." >&2
      last_log_s="${elapsed}"
    fi
    sleep "$( (( elapsed < 30 )) && echo 3 || echo 15 )"
  done
}

# Auto-select the best GPU slice (idle first, otherwise shortest overlapping pueue queue)
# for a requested GPU count (1|2|3|4) on an 8-GPU node.
b300_auto_select_gpu_ids() {
  local num_gpus="$1"
  local max_used_mib="${B300_MAX_OCCUPIED_MIB:-8192}"
  python3 - "${num_gpus}" "${max_used_mib}" <<'PY'
import json
import re
import subprocess
import sys

num_gpus = int(sys.argv[1])
max_used_mib = int(sys.argv[2])

candidates_map = {
    1: ["0", "1", "2", "3", "4", "5", "6", "7"],
    2: ["0,1", "2,3", "4,5", "6,7"],
    3: ["0,1,2", "4,5,6"],
    4: ["0,1,2,3", "4,5,6,7"],
}
candidates = candidates_map.get(num_gpus)
if not candidates:
    print(f"ERROR: unsupported --gpus {num_gpus} for auto selection", file=sys.stderr)
    sys.exit(2)

# Parse live nvidia-smi memory usage per GPU
occupied_gpus: set[int] = set()
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=10,
    )
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            if int(parts[1]) > max_used_mib:
                occupied_gpus.add(int(parts[0]))
except Exception:
    pass

# Map pueue group name -> physical GPU set
def group_to_gpus(grp: str) -> set[int]:
    if grp == "g_all":
        return set(range(8))
    m = re.fullmatch(r"g([0-7]+)", grp)
    if m:
        return {int(ch) for ch in m.group(1)}
    return set()

# Parse live pueue status --json for active/queued tasks per group
active_by_gpu: dict[int, int] = {i: 0 for i in range(8)}
active_by_group: dict[str, int] = {}
try:
    raw = subprocess.check_output(
        ["pueue", "status", "--json"],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=10,
    )
    data = json.loads(raw)
    for task in data.get("tasks", {}).values():
        status = task.get("status")
        if isinstance(status, dict) and "Done" in status:
            continue
        if isinstance(status, str) and status == "Done":
            continue
        grp = str(task.get("group", ""))
        gset = group_to_gpus(grp)
        if not gset:
            continue
        active_by_group[grp] = active_by_group.get(grp, 0) + 1
        for g in gset:
            active_by_gpu[g] = active_by_gpu.get(g, 0) + 1
except Exception:
    pass

best_cand = None
best_score = None
for idx, cand in enumerate(candidates):
    glist = [int(x) for x in cand.split(",")]
    grp_name = "g" + "".join(str(x) for x in glist)
    overlap_load = max(active_by_gpu.get(g, 0) for g in glist)
    total_overlap = sum(active_by_gpu.get(g, 0) for g in glist)
    grp_load = active_by_group.get(grp_name, 0)
    occ_cnt = sum(1 for g in glist if g in occupied_gpus)
    score = (overlap_load, occ_cnt, grp_load, total_overlap, idx)
    if best_score is None or score < best_score:
        best_score = score
        best_cand = cand

print(best_cand)
PY
}

# Recursively terminate all descendant processes of a job shell and wait for them
# to exit so GPU VRAM is guaranteed to be released on exit, failure, or `pueue kill`.
b300_release_descendants() {
  local root_pid="$1"
  local wait_secs="${2:-12}"
  python3 - "${root_pid}" "${wait_secs}" <<'PY' 2>/dev/null || true
import os
import signal
import sys
import time

root_pid = int(sys.argv[1])
wait_secs = float(sys.argv[2])
my_pid = os.getpid()


def get_descendants(pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        p = int(entry)
        try:
            with open(f"/proc/{p}/stat", "r", encoding="utf-8", errors="ignore") as f:
                s = f.read()
            rparen = s.rfind(")")
            if rparen == -1:
                continue
            fields = s[rparen + 2 :].split()
            ppid = int(fields[1])
            children.setdefault(ppid, []).append(p)
        except OSError:
            continue
    out: list[int] = []
    stack = list(children.get(pid, []))
    while stack:
        cur = stack.pop()
        if cur == my_pid:
            continue
        out.append(cur)
        stack.extend(children.get(cur, []))
    return out


desc = get_descendants(root_pid)
if not desc:
    sys.exit(0)
for p in desc:
    try:
        os.kill(p, signal.SIGTERM)
    except OSError:
        pass
deadline = time.monotonic() + wait_secs
while time.monotonic() < deadline:
    alive = []
    for p in get_descendants(root_pid):
        try:
            os.kill(p, 0)
            alive.append(p)
        except OSError:
            pass
    if not alive:
        sys.exit(0)
    time.sleep(0.5)
for p in get_descendants(root_pid):
    try:
        os.kill(p, signal.SIGKILL)
    except OSError:
        pass
time.sleep(1.0)
PY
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
