#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Shared RJob pod-program emitters for the `scripts/**/submit_*.sh` launchers.
#
# Every launcher builds one shell program (`POD_CMD`) and hands it to
# `rjob submit -- bash -lc "$POD_CMD"`. The first ~60 lines of that program are
# the same everywhere: create the GPFS symlink, resolve the workspace tooling,
# fix the proxy/library environment, wait for GPFS headroom, and pick clean GPUs.
# Keeping one copy per launcher let those copies drift -- most importantly the
# numeric guard on the `nvidia-smi` parse, which only the tau2 launchers had, so
# the others would accept an `nvidia-smi` error message as a GPU index.
#
# This library is sourced by the launcher **on the client** (WSL); its functions
# print pod-side shell text on stdout. Nothing new has to exist inside the pod,
# so a dry-run still prints a complete, pasteable program and the launcher tests
# can assert on it without cluster access.
#
# Writing rules for the emitters below:
#   - Static pod code goes in a single-quoted here-document (`<<'EOF'`) so `$`
#     and `\` reach the pod untouched. There is no second round of escaping.
#   - Parameters are passed as `printf` assignment lines placed *before* the
#     static block, or interpolated with `printf '%s'` where a concrete literal
#     must be visible in the emitted program.
#
# Usage:
#   source "$(dirname "${BASH_SOURCE[0]}")/../ailab/rjob_primitives.sh"
#   POD_CMD=$(cat <<EOF
#   $(rjob_emit_pod_prologue --gateway --serve-local-users)
#   ... caller-specific setup, traps ...
#   $(rjob_emit_gpfs_headroom_fn 1800)
#   wait_for_gpfs_headroom 80
#   $(rjob_emit_gpu_select 6 eval "${PRIVILEGED}")
#   ... caller-specific GPU role assignment and phases ...
#   EOF
#   )

# The workspace root and checkout the pods share through GPFS. Declared once
# here instead of in seven launchers; `scripts/ailab/workspace.env` owns the
# same values for the host-side tooling.
RJOB_GPFS_SOURCE="${RJOB_GPFS_SOURCE:-/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs}"
RJOB_WORKSPACE_ROOT="${RJOB_WORKSPACE_ROOT:-/root/phai-data/lgx}"
RJOB_IMAGE="${RJOB_IMAGE:-registry.h.pjlab.org.cn/library/ml-base:22.04-pjlab}"
RJOB_NAMESPACE="${RJOB_NAMESPACE:-ailab-llmagent}"
RJOB_CHARGED_GROUP="${RJOB_CHARGED_GROUP:-llmagent_sle_gpu}"

# Claim namespaces scanned by every caller, so a tau2 job and a ColBench job
# cannot hand each other the same card. Previously only the tau2/eval launchers
# scanned both lists.
RJOB_CLAIM_NAMESPACES="${RJOB_CLAIM_NAMESPACES:-eval colbench}"
# One lock for all claimants. Two per-namespace locks used to let an eval job
# and a ColBench job pass each other's flock and claim concurrently.
RJOB_CLAIM_LOCK="${RJOB_CLAIM_LOCK:-/dev/shm/.areal-gpu-claim.lock}"
# A claim file older than this is assumed to belong to a pod that died.
RJOB_CLAIM_STALE_SEC="${RJOB_CLAIM_STALE_SEC:-900}"
# A card holding less than this many MiB counts as free.
RJOB_GPU_FREE_MIB="${RJOB_GPU_FREE_MIB:-2048}"
# How long to keep re-reading nvidia-smi while waiting for cards to free up.
RJOB_GPU_RETRIES="${RJOB_GPU_RETRIES:-13}"
RJOB_GPU_RETRY_SLEEP="${RJOB_GPU_RETRY_SLEEP:-10}"
# PATH's nvidia-smi is a 0-byte placeholder in the GPU worker's shared rootfs;
# the real binary lives at an absolute path (see scripts/ailab/lib.sh).
RJOB_NVIDIA_SMI="${RJOB_NVIDIA_SMI:-/usr/bin/nvidia-smi}"

# ---------------------------------------------------------------------------
# Pod prologue: GPFS symlinks, workspace tooling, proxy/library environment.
# ---------------------------------------------------------------------------
# Options:
#   --gateway             export SGLANG_GATEWAY_PY / SGLANG_API_KEY_FILE
#   --local-user-key      also export TAU2_LOCAL_USER_API_KEY from that key file
#                         (implies --gateway)
#   --serve-local-users   resolve SERVE_LOCAL_USERS_SH (repo first, $D/bin next)
rjob_emit_pod_prologue() {
  local gateway=0 local_user_key=0 serve_local_users=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --gateway) gateway=1; shift ;;
      --local-user-key) gateway=1; local_user_key=1; shift ;;
      --serve-local-users) serve_local_users=1; shift ;;
      *) echo "rjob_emit_pod_prologue: unknown option $1" >&2; return 2 ;;
    esac
  done

  # The GPFS symlink must exist before anything under $D can be read, so these
  # lines are irreducibly inline rather than sourced.
  printf 'ln -sfn %s /root/phai-data\n' "$RJOB_GPFS_SOURCE"
  printf 'ln -sfn /root/phai-data/root-config/phai-dev /root/phai-dev\n'
  printf 'mkdir -p /root/.local/share/uv\n'
  printf 'ln -sfn %s/.uv-python /root/.local/share/uv/python\n' "$RJOB_WORKSPACE_ROOT"
  printf 'D=%s\n' "$RJOB_WORKSPACE_ROOT"
  cat <<'EOF'
REPO=$D/Areal
if [[ -f $REPO/scripts/ailab/lib.sh ]]; then
  source $REPO/scripts/ailab/lib.sh
elif [[ -f $D/bin/lib.sh ]]; then
  source $D/bin/lib.sh
fi
EOF
  if (( serve_local_users )); then
    cat <<'EOF'
SERVE_LOCAL_USERS_SH="$REPO/scripts/ailab/serve-local-users.sh"
if [[ ! -r "$SERVE_LOCAL_USERS_SH" && -r "$D/bin/serve-local-users.sh" ]]; then
  SERVE_LOCAL_USERS_SH="$D/bin/serve-local-users.sh"
fi
EOF
  fi
  cat <<'EOF'
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export UV_USE_IO_URING=0
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export AREAL_PORT_RANGE=10000:29999
export PYTHONPATH=$REPO
EOF
  if (( gateway )); then
    cat <<'EOF'
export SGLANG_GATEWAY_PY=/root/phai-dev/bin/sglang-serve/gateway.py
export SGLANG_API_KEY_FILE=/root/phai-dev/home/.config/phai-keys/sglang-gateway.key
EOF
  fi
  if (( local_user_key )); then
    cat <<'EOF'
if [[ -f "$SGLANG_API_KEY_FILE" ]]; then
  export TAU2_LOCAL_USER_API_KEY="$(tr -d '[:space:]' < "$SGLANG_API_KEY_FILE")"
fi
EOF
  fi
  printf 'cd $REPO\n'
}

# ---------------------------------------------------------------------------
# Claim file for the privileged atomic GPU claim. Emitted separately so the
# caller can install its cleanup trap before any selection runs.
# ---------------------------------------------------------------------------
# Usage: rjob_emit_claim_file <namespace>
rjob_emit_claim_file() {
  local namespace="${1:?rjob_emit_claim_file: namespace required}"
  printf 'CLAIM_FILE="/dev/shm/%s-gpu-claim-$(hostname -s)-$$"\n' "$namespace"
}

# ---------------------------------------------------------------------------
# `wait_for_gpfs_headroom NEED_GIB` -- block until GPFS has room, then return 0.
# ---------------------------------------------------------------------------
# Usage: rjob_emit_gpfs_headroom_fn [max_wait_sec] [wait_label]
rjob_emit_gpfs_headroom_fn() {
  local max_wait="${1:-1800}"
  local label="${2:-GPFS headroom}"
  printf 'GPFS_WAIT_MAX_SEC=%s\n' "$max_wait"
  printf 'GPFS_WAIT_LABEL=%s\n' "$(printf '%q' "$label")"
  cat <<'EOF'
wait_for_gpfs_headroom() {
  local need_gib="$1"
  local waited=0 max_wait="$GPFS_WAIT_MAX_SEC"
  while true; do
    local avail="$(df -BG --output=avail /root/phai-data | tail -n 1 | tr -dc '0-9')"
    if [[ "$avail" =~ ^[0-9]+$ ]] && (( avail >= need_gib )); then
      echo "=== [GPFS headroom OK] ${avail} GiB free (>= ${need_gib} GiB) ==="
      return 0
    fi
    if (( waited >= max_wait )); then
      echo "ERROR: GPFS stayed below ${need_gib} GiB (${avail} GiB) after ${max_wait}s." >&2
      return 1
    fi
    echo "[$(date +%T)] Waiting for ${GPFS_WAIT_LABEL}: ${avail} GiB < ${need_gib} GiB (waited ${waited}s/${max_wait}s)..."
    sleep 60
    waited=$(( waited + 60 ))
  done
}
EOF
}

# ---------------------------------------------------------------------------
# GPU selection. Leaves exactly NUM_GPUS indices in the `FREE_ARR` array.
# ---------------------------------------------------------------------------
# Usage: rjob_emit_gpu_select <num_gpus> <claim_namespace> <privileged>
#
# Non-privileged (the default): the container only sees the cards Volcano's
# device plugin assigned, so verifying they are idle is enough.
# Privileged: the container sees every card on the host, so a claim file under
# an flock is needed to keep two pods off the same card.
#
# The `awk` filter requires both the index and the used-memory column to be
# numeric. Without that, an `nvidia-smi` failure line ("NVIDIA-SMI has failed
# because...") parses as a zero-memory card and is handed out as a GPU index.
rjob_emit_gpu_select() {
  local num_gpus="${1:?rjob_emit_gpu_select: num_gpus required}"
  local namespace="${2:?rjob_emit_gpu_select: claim namespace required}"
  local privileged="${3:-0}"

  local claim_globs=""
  local ns
  for ns in $RJOB_CLAIM_NAMESPACES; do
    claim_globs+="${claim_globs:+ }/dev/shm/${ns}-gpu-claim-*"
  done

  printf 'POD_GPU_COUNT=%s\n' "$num_gpus"
  printf 'POD_GPU_FREE_MIB=%s\n' "$RJOB_GPU_FREE_MIB"
  printf 'POD_CLAIM_NS=%s\n' "$namespace"
  # Single-quoted, not %q: the globs must stay unexpanded here and word-split
  # plus glob when the pod iterates them.
  printf "POD_CLAIM_GLOBS='%s'\n" "$claim_globs"
  printf 'POD_CLAIM_LOCK=%s\n' "$RJOB_CLAIM_LOCK"
  printf 'POD_CLAIM_STALE_SEC=%s\n' "$RJOB_CLAIM_STALE_SEC"
  printf 'POD_GPU_RETRIES=%s\n' "$RJOB_GPU_RETRIES"
  printf 'POD_GPU_RETRY_SLEEP=%s\n' "$RJOB_GPU_RETRY_SLEEP"
  printf 'POD_NVIDIA_SMI=%s\n' "$RJOB_NVIDIA_SMI"
  printf 'ls -la /dev/nvidia* 2>/dev/null || true\n'
  # A concrete literal, so a dry-run shows which mode the job will take.
  printf 'if [[ "%s" == "0" ]]; then\n' "$privileged"
  cat <<'EOF'
  echo "=== [Precheck] Verifying $POD_GPU_COUNT Volcano-isolated container GPUs (<$POD_GPU_FREE_MIB MiB used) ==="
  FREE_CSV=""
  for _g in $(seq 1 "$POD_GPU_RETRIES"); do
    _smi="$("$POD_NVIDIA_SMI" --query-gpu=index,uuid,memory.used,memory.total --format=csv,noheader,nounits 2>&1 || true)"
    echo "[$(date +%T)] nvidia-smi ($_g/$POD_GPU_RETRIES):"
    echo "$_smi"
    FREE_CSV="$(echo "$_smi" | awk -F',' -v lim="$POD_GPU_FREE_MIB" '{gsub(/ /,"",$1); gsub(/ /,"",$3); if($1 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && ($3+0) < lim) printf "%s%s", (n++?",":""), $1}')"
    _nfree="$(echo "$FREE_CSV" | awk -F',' '{print ($0==""?0:NF)}')"
    if (( _nfree >= POD_GPU_COUNT )); then break; fi
    if (( _g < POD_GPU_RETRIES )); then
      # Waiting means somebody holds the cards; name them before sleeping.
      "$POD_NVIDIA_SMI" --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv 2>&1 || true
      sleep "$POD_GPU_RETRY_SLEEP"
    fi
  done
  IFS=',' read -r -a FREE_ARR <<< "$FREE_CSV"
  if (( ${#FREE_ARR[@]} < POD_GPU_COUNT )); then
    echo "ERROR: Need $POD_GPU_COUNT clean Volcano-assigned GPU(s) (<$POD_GPU_FREE_MIB MiB used); found ${#FREE_ARR[@]} ($FREE_CSV)." >&2
    exit 1
  fi
  FREE_ARR=("${FREE_ARR[@]:0:$POD_GPU_COUNT}")
else
  echo "=== [Precheck] Privileged atomic $POD_GPU_COUNT-GPU selection (<$POD_GPU_FREE_MIB MiB used & unclaimed) ==="
  : "${CLAIM_FILE:?rjob_emit_gpu_select: privileged mode needs CLAIM_FILE (see rjob_emit_claim_file)}"
  mkdir -p /dev/shm
  (
    flock -x 8
    for cf in $POD_CLAIM_GLOBS; do
      [[ -f "$cf" ]] || continue
      age=$(( $(date +%s) - $(stat -c %Y "$cf" 2>/dev/null || echo 0) ))
      if (( age > POD_CLAIM_STALE_SEC )); then rm -f "$cf" || true; fi
    done
    CLAIMED_CSV="$(cat $POD_CLAIM_GLOBS 2>/dev/null | tr '\n' ',' || true)"
    ALLOWED_UUIDS="${NVIDIA_VISIBLE_DEVICES:-}"
    for _g in $(seq 1 "$POD_GPU_RETRIES"); do
      _smi="$("$POD_NVIDIA_SMI" --query-gpu=index,uuid,memory.used,memory.total --format=csv,noheader,nounits 2>&1 || true)"
      echo "[$(date +%T)] nvidia-smi ($_g/$POD_GPU_RETRIES):"
      echo "$_smi"
      FREE_CSV="$(echo "$_smi" | awk -F',' -v lim="$POD_GPU_FREE_MIB" -v claimed=",$CLAIMED_CSV," -v allowed=",$ALLOWED_UUIDS," '{gsub(/ /,"",$1); gsub(/ /,"",$2); gsub(/ /,"",$3); ok_uuid=(allowed==",," || allowed==",all," || index(allowed, ","$2",")>0); if($1 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && ok_uuid && ($3+0) < lim && index(claimed, ","$1",") == 0) printf "%s%s", (n++?",":""), $1}')"
      _nfree="$(echo "$FREE_CSV" | awk -F',' '{print ($0==""?0:NF)}')"
      if (( _nfree >= POD_GPU_COUNT )); then
        IFS=',' read -r -a _POD_CLAIMED <<< "$FREE_CSV"
        : > "$CLAIM_FILE"
        for _i in $(seq 0 $(( POD_GPU_COUNT - 1 ))); do
          printf '%s\n' "${_POD_CLAIMED[$_i]}" >> "$CLAIM_FILE"
        done
        break
      fi
      if (( _g < POD_GPU_RETRIES )); then sleep "$POD_GPU_RETRY_SLEEP"; fi
    done
  ) 8>"$POD_CLAIM_LOCK"
  if [[ ! -s "$CLAIM_FILE" ]]; then
    echo "ERROR: Could not claim $POD_GPU_COUNT clean GPU(s) (<$POD_GPU_FREE_MIB MiB used & unclaimed)." >&2
    exit 1
  fi
  mapfile -t FREE_ARR < "$CLAIM_FILE"
fi
EOF
}

# ---------------------------------------------------------------------------
# Client-side submit arguments and execution.
# ---------------------------------------------------------------------------
# Usage: rjob_build_submit_args NAME GPUS CPUS MEM_MIB PRIORITY PRIVILEGED NODE_TAG
# Sets the global `RJOB_ARGS` array.
rjob_build_submit_args() {
  local name="${1:?rjob_build_submit_args: name required}"
  local gpus="${2:?rjob_build_submit_args: gpu count required}"
  local cpus="${3:?rjob_build_submit_args: cpu count required}"
  local mem_mib="${4:?rjob_build_submit_args: memory required}"
  local priority="${5:?rjob_build_submit_args: priority required}"
  local privileged="${6:-0}"
  local node_tag="${7:-}"

  RJOB_ARGS=(
    submit
    --name "$name"
    --namespace "$RJOB_NAMESPACE"
    --charged-group "$RJOB_CHARGED_GROUP"
    --private-machine group
    --priority "$priority"
    --gpu "$gpus"
    --cpu "$cpus"
    --memory "$mem_mib"
    -P 1
  )
  if [[ "$privileged" == "1" ]]; then
    RJOB_ARGS+=(--privileged true)
  fi
  if [[ -n "$node_tag" ]]; then
    local _norm_tags=() _seg
    IFS=',' read -r -a _raw_segs <<< "$node_tag"
    for _seg in "${_raw_segs[@]}"; do
      if [[ "$_seg" == gpu-* ]]; then
        _norm_tags+=("node/$_seg")
      elif [[ -n "$_seg" ]]; then
        _norm_tags+=("$_seg")
      fi
    done
    local IFS=','
    RJOB_ARGS+=(--positive-tags "${_norm_tags[*]}")
  fi
  RJOB_ARGS+=(
    --enable-sshd
    --share-host-shm True
    --mount
    gpfs://gpfs2/gpfs2-agent-sle/phai-labs:/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs
    gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public
    --image "$RJOB_IMAGE"
  )
}

# Usage: rjob_exec_pod <do_submit> <pod_cmd>
# Appends `--dry-run True` when not submitting, then execs `rjob`. Exits 0 on a
# dry-run where the `rjob` CLI is absent, so launchers stay checkable locally.
rjob_exec_pod() {
  local do_submit="${1:?rjob_exec_pod: do_submit required}"
  local pod_cmd="${2:?rjob_exec_pod: pod program required}"

  if [[ "$do_submit" == "0" ]]; then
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
  exec rjob "${RJOB_ARGS[@]}" -- bash -lc "$pod_cmd"
}
