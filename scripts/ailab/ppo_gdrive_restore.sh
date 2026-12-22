#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Restore archived PPO Actor (`default/`) and/or Critic (`critic/`) checkpoints from
# Google Drive (`gdrive:research/multi-user-ppo/runs`) back to GPFS, verify via
# `rclone check` + archived SHA256 checksums, and clear `.ARCHIVED_*.txt` breadcrumbs.
#
# Usage:
#   ppo_gdrive_restore.sh --list
#   ppo_gdrive_restore.sh <rel_path_under_ppo_runs>
#   ppo_gdrive_restore.sh --arm <study/arm> --step <step_num> [--with-critic]
#   ppo_gdrive_restore.sh --restore-warmup <study/warmup_arm> --step <warmup_steps>
set -euo pipefail

GD_BIN="${GD_BIN:-}"
if [[ -z "${GD_BIN}" ]]; then
  if [[ -x "/usr/local/bin/gd" ]]; then
    GD_BIN="/usr/local/bin/gd"
  elif [[ -x "${HOME}/.local/bin/gd" ]]; then
    GD_BIN="${HOME}/.local/bin/gd"
  else
    GD_BIN="gd"
  fi
fi

# GPU worker pods have no direct internet egress; route rclone/gd through AREAL_EGRESS_PROXY if unset.
if [[ -z "${HTTPS_PROXY:-}${https_proxy:-}" && -n "${AREAL_EGRESS_PROXY:-}" ]]; then
  export HTTP_PROXY="${AREAL_EGRESS_PROXY}"
  export HTTPS_PROXY="${AREAL_EGRESS_PROXY}"
fi

GPFS_ROOT="${GPFS_ROOT:-/mnt/shared-storage-gpfs2/gpfs2-agent-sle/phai-labs}"
LOCAL_ROOT="${LOCAL_ROOT:-${GPFS_ROOT}/lgx/ppo-runs}"
REMOTE_ROOT="${REMOTE_ROOT:-research/multi-user-ppo/runs}"
STATE_DIR="${STATE_DIR:-${LOCAL_ROOT%/}/_gdrive_archive}"

restore_one_rel() {
  local rel="${1#/}"
  local dst="${LOCAL_ROOT%/}/${rel}"
  local src="${REMOTE_ROOT%/}/${rel}"
  local parent
  parent="$(dirname "${dst}")"
  local step_name
  step_name="$(basename "${dst}")"
  local breadcrumb="${parent}/.ARCHIVED_${step_name}.txt"
  local safe_id
  safe_id="$(echo "${rel}" | tr '/' '__')"

  local existed_before=0
  [[ -d "${dst}" ]] && existed_before=1
  if ! command -v "${GD_BIN}" >/dev/null 2>&1; then
    echo "[$(date -Is)] WARN: ${GD_BIN} not found on PATH; cannot restore gdrive:${src} inside this host/pod" >&2
    return 127
  fi
  mkdir -p "${dst}"
  echo "[$(date -Is)] Downloading gdrive:${src} -> ${dst}"
  if ! "${GD_BIN}" get "${src}" "${dst}" --stats 30s --stats-one-line --progress=false; then
    if [[ "${existed_before}" -eq 0 ]]; then
      rmdir "${dst}" 2>/dev/null || true
    fi
    return 1
  fi

  echo "[$(date -Is)] Verifying via rclone check (size + Drive MD5)"
  "${GD_BIN}" rclone check "${dst}" "gdrive:${src}" --one-way --checkers 8

  local sha_file="${STATE_DIR}/checksums/${safe_id}.sha256"
  if [[ ! -f "${sha_file}" ]]; then
    mkdir -p "${STATE_DIR}/checksums"
    "${GD_BIN}" get "${REMOTE_ROOT}/_manifests/checksums/${safe_id}.sha256" "${STATE_DIR}/checksums" --progress=false --stats=0 || true
  fi
  if [[ -f "${sha_file}" ]]; then
    echo "[$(date -Is)] Verifying SHA256SUMS"
    (cd "${dst}" && sha256sum -c "${sha_file}")
  fi

  rm -f -- "${breadcrumb}"
  echo "[$(date -Is)] RESTORED OK: ${dst}"
}

if [[ $# -lt 1 || "${1:-}" == "--list" ]]; then
  if [[ -f "${STATE_DIR}/moved.tsv" ]]; then
    cat "${STATE_DIR}/moved.tsv"
  else
    "${GD_BIN}" rclone cat "gdrive:${REMOTE_ROOT}/_manifests/moved.tsv"
  fi
  exit 0
fi

if [[ "${1:-}" == "--restore-warmup" ]]; then
  ARM_REL=""
  STEP_NUM=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --restore-warmup)
        ARM_REL="${2#/}"
        shift 2
        ;;
      --step)
        STEP_NUM="$2"
        shift 2
        ;;
      *)
        echo "Unknown arg: $1" >&2
        exit 2
        ;;
    esac
  done
  if [[ -z "${ARM_REL}" || -z "${STEP_NUM}" ]]; then
    echo "Usage: $0 --restore-warmup <study/warmup_arm> --step <warmup_steps>" >&2
    exit 2
  fi
  GLOBAL_STEP=$(( STEP_NUM - 1 ))
  ARM_DIR="${LOCAL_ROOT%/}/${ARM_REL}"
  if find "${ARM_DIR}/checkpoints" -type d -path "*/critic/*globalstep${GLOBAL_STEP}" 2>/dev/null | grep -q .; then
    echo "Warmup critic already present on GPFS: ${ARM_DIR} (globalstep${GLOBAL_STEP})"
    exit 0
  fi
  FOUND_ANY=0
  while IFS= read -r bc; do
    [[ -n "${bc}" ]] || continue
    cname="${bc##*/.ARCHIVED_}"
    cname="${cname%.txt}"
    parent_dir="$(dirname "${bc}")"
    rel_dir="${parent_dir#"${LOCAL_ROOT%/}/"}/${cname}"
    restore_one_rel "${rel_dir}"
    FOUND_ANY=1
  done < <(find "${ARM_DIR}/checkpoints" -type f -path "*/critic/.ARCHIVED_*globalstep${GLOBAL_STEP}.txt" 2>/dev/null)
  if [[ "${FOUND_ANY}" -eq 0 && -f "${STATE_DIR}/moved.tsv" ]]; then
    while IFS=$'\t' read -r _ts _act rel_path _rest; do
      if [[ "${rel_path}" == "${ARM_REL}/checkpoints/"*"/critic/"*"globalstep${GLOBAL_STEP}" ]]; then
        restore_one_rel "${rel_path}"
        FOUND_ANY=1
      fi
    done < "${STATE_DIR}/moved.tsv"
  fi
  if [[ "${FOUND_ANY}" -eq 0 ]]; then
    echo "No archived warmup critic found on Google Drive for ${ARM_REL} step=${STEP_NUM} (globalstep${GLOBAL_STEP})" >&2
    exit 1
  fi
  if [[ ! -s "${ARM_DIR}/user_memory_state.json" ]]; then
    "${GD_BIN}" get "${REMOTE_ROOT%/}/${ARM_REL}/user_memory_state.json" "${ARM_DIR}" --progress=false --stats=0 2>/dev/null || true
  fi
  exit 0
fi

if [[ "${1:-}" == "--arm" ]]; then
  ARM_REL=""
  STEP_NUM=""
  WITH_CRITIC=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --arm)
        ARM_REL="${2#/}"
        shift 2
        ;;
      --step)
        STEP_NUM="$2"
        shift 2
        ;;
      --with-critic)
        WITH_CRITIC=1
        shift
        ;;
      *)
        echo "Unknown arg: $1" >&2
        exit 2
        ;;
    esac
  done
  if [[ -z "${ARM_REL}" || -z "${STEP_NUM}" ]]; then
    echo "Usage: $0 --arm <study/arm> --step <step_num> [--with-critic]" >&2
    exit 2
  fi
  GLOBAL_STEP=$(( STEP_NUM - 1 ))
  ROLES=("default")
  if [[ "${WITH_CRITIC}" -eq 1 ]]; then
    ROLES+=("critic")
  fi
  ARM_DIR="${LOCAL_ROOT%/}/${ARM_REL}"
  FOUND_ANY=0
  for role in "${ROLES[@]}"; do
    while IFS= read -r bc; do
      [[ -n "${bc}" ]] || continue
      cname="${bc##*/.ARCHIVED_}"
      cname="${cname%.txt}"
      parent_dir="$(dirname "${bc}")"
      rel_dir="${parent_dir#"${LOCAL_ROOT%/}/"}/${cname}"
      restore_one_rel "${rel_dir}"
      FOUND_ANY=1
    done < <(find "${ARM_DIR}/checkpoints" -type f -path "*/${role}/.ARCHIVED_*globalstep${GLOBAL_STEP}.txt" 2>/dev/null)
  done
  if [[ "${FOUND_ANY}" -eq 0 ]]; then
    echo "No archived breadcrumb found for arm=${ARM_REL} step=${STEP_NUM} (globalstep${GLOBAL_STEP})" >&2
    exit 1
  fi
  exit 0
fi

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,10p' "$0"
  exit 0
fi

restore_one_rel "$1"
