#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Deterministic cluster-side RJob handoff watcher.
#
# Polls a running training arm until its target globalstep checkpoint (Actor +
# optional Critic + completed evidence JSON) has safely landed and settled, then
# verifies the replacement RJob is alive in queue before stopping the old RJob
# and confirming the replacement transitions to Starting/Running.
#
# Usage:
#   watch_handoff_rjob.sh \
#     --run-root /path/to/arm \
#     [--ready-mode ckpt|unseen] [--target-globalstep 159] \
#     --old-job <old-rjob-name> \
#     --new-job <new-rjob-name> \
#     [--cleanup-empty-next-arm /path/to/next-arm] \
#     [--poll-sec 20] [--settle-sec 45] [--namespace ailab-llmagent] \
#     [--no-require-critic] [--once] [--dry-run]
set -euo pipefail

RUN_ROOT=""
READY_MODE="ckpt"
TARGET_GLOBALSTEP=""
OLD_JOB=""
NEW_JOB=""
CLEANUP_EMPTY_NEXT_ARM=""
POLL_SEC=20
SETTLE_SEC=45
NAMESPACE="ailab-llmagent"
REQUIRE_CRITIC=1
RUN_ONCE=0
DRY_RUN=0
RJOB_BIN="${RJOB_BIN:-rjob}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root)
      RUN_ROOT="$2"
      shift 2
      ;;
    --ready-mode)
      READY_MODE="$2"
      shift 2
      ;;
    --target-globalstep)
      TARGET_GLOBALSTEP="$2"
      shift 2
      ;;
    --old-job)
      OLD_JOB="$2"
      shift 2
      ;;
    --new-job)
      NEW_JOB="$2"
      shift 2
      ;;
    --cleanup-empty-next-arm)
      CLEANUP_EMPTY_NEXT_ARM="$2"
      shift 2
      ;;
    --poll-sec)
      POLL_SEC="$2"
      shift 2
      ;;
    --settle-sec)
      SETTLE_SEC="$2"
      shift 2
      ;;
    --namespace)
      NAMESPACE="$2"
      shift 2
      ;;
    --no-require-critic)
      REQUIRE_CRITIC=0
      shift
      ;;
    --once)
      RUN_ONCE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${RUN_ROOT}" || -z "${OLD_JOB}" || -z "${NEW_JOB}" ]]; then
  echo "ERROR: --run-root, --old-job, and --new-job are required." >&2
  exit 2
fi
if [[ "${READY_MODE}" == "ckpt" && -z "${TARGET_GLOBALSTEP}" ]]; then
  echo "ERROR: --target-globalstep is required when --ready-mode ckpt." >&2
  exit 2
fi
if [[ "${READY_MODE}" != "ckpt" && "${READY_MODE}" != "unseen" ]]; then
  echo "ERROR: --ready-mode must be ckpt|unseen (got ${READY_MODE})." >&2
  exit 2
fi

if [[ -f /etc/profile.d/ssh-init.sh ]]; then
  set +u
  # shellcheck disable=SC1091
  source /etc/profile.d/ssh-init.sh 2>/dev/null || true
  set -u
fi

log() {
  printf '[%s] [handoff-watcher] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

get_rjob_phase() {
  local jname="$1"
  local out
  if ! out=$("${RJOB_BIN}" get --namespace "${NAMESPACE}" "${jname}" 2>&1); then
    echo "NOT_FOUND"
    return 0
  fi
  python3 - "${out}" <<'PY'
import re, sys
text = sys.argv[1]
m = re.search(r"rjob\s+\S+.*?:\s*([A-Za-z]+)", text)
print(m.group(1) if m else "UNKNOWN")
PY
}

check_target_ready() {
  if [[ "${READY_MODE}" == "unseen" ]]; then
    python3 - "${RUN_ROOT}" "${SETTLE_SEC}" <<'PY'
import json, sys, time
from pathlib import Path

run_root = Path(sys.argv[1])
settle_sec = float(sys.argv[2])
summary_path = run_root / "unseen_eval_summary.json"
complete = False
age = -1.0
done_ckpts = 0
if summary_path.is_file():
    try:
        rec = json.loads(summary_path.read_text(encoding="utf-8"))
        complete = bool(rec.get("complete"))
        done_ckpts = sum(
            1
            for c in (rec.get("checkpoints") or [])
            if c.get("completed_users") == c.get("total_users")
            and int(c.get("total_users") or 0) > 0
        )
        age = max(0.0, time.time() - summary_path.stat().st_mtime)
    except Exception:
        pass
ready = complete and age >= settle_sec
print(f"ready={int(ready)} unseen_complete={int(complete)} done_ckpts={done_ckpts} age={age:.1f}s")
sys.exit(0 if ready else 1)
PY
    return $?
  fi
  python3 - "${RUN_ROOT}" "${TARGET_GLOBALSTEP}" "${REQUIRE_CRITIC}" "${SETTLE_SEC}" <<'PY'
import json, sys, time
from pathlib import Path

run_root = Path(sys.argv[1])
target_gs = int(sys.argv[2])
require_critic = int(sys.argv[3]) == 1
settle_sec = float(sys.argv[4])

ckpt_root = run_root / "checkpoints"
actor_ok = False
critic_ok = not require_critic
if ckpt_root.is_dir():
    for cfg in ckpt_root.rglob(f"*globalstep{target_gs}/config.json"):
        role = cfg.parent.parent.name
        if role == "default":
            actor_ok = True
        elif role == "critic":
            critic_ok = True

ev_file = run_root / "evidence" / "online-eval" / f"globalstep{target_gs:05d}.json"
ev_ok = False
ev_age = -1.0
if ev_file.is_file():
    try:
        rec = json.loads(ev_file.read_text(encoding="utf-8"))
        if rec.get("status") == "completed":
            ev_ok = True
            ev_age = max(0.0, time.time() - ev_file.stat().st_mtime)
    except Exception:
        pass

recover_present = ckpt_root.is_dir() and any(ckpt_root.rglob("recover_checkpoint"))
settled = ev_ok and ((not recover_present) or ev_age >= settle_sec)
ready = actor_ok and critic_ok and settled

print(
    f"ready={int(ready)} actor={int(actor_ok)} critic={int(critic_ok)} "
    f"ev={int(ev_ok)} ev_age={ev_age:.1f}s recover_present={int(recover_present)}"
)
sys.exit(0 if ready else 1)
PY
}

log "Started: mode=${READY_MODE} run_root=${RUN_ROOT} target_gs=${TARGET_GLOBALSTEP:-n/a} old=${OLD_JOB} new=${NEW_JOB} poll=${POLL_SEC}s settle=${SETTLE_SEC}s dry_run=${DRY_RUN}"

while true; do
  old_phase="$(get_rjob_phase "${OLD_JOB}")"
  new_phase="$(get_rjob_phase "${NEW_JOB}")"

  if [[ "${old_phase}" == "Stopped" || "${old_phase}" == "Succeeded" || "${old_phase}" == "Failed" || "${old_phase}" == "NOT_FOUND" ]]; then
    log "Old job ${OLD_JOB} is already terminal (${old_phase}); new job ${NEW_JOB}=${new_phase}. Exiting."
    exit 0
  fi

  status_line=""
  if status_line="$(check_target_ready)"; then
    log "Target globalstep${TARGET_GLOBALSTEP} READY (${status_line}); old=${old_phase}, new=${new_phase}"
    case "${new_phase}" in
      Inqueue|Pending|Starting|Creating|Running) ;;
      *)
        log "ERROR: Replacement job ${NEW_JOB} is NOT active/queued (phase=${new_phase}); refusing to stop ${OLD_JOB}."
        exit 1
        ;;
    esac

    if [[ "${DRY_RUN}" -eq 1 ]]; then
      log "[DRY-RUN] Would stop ${OLD_JOB} and hand off to ${NEW_JOB}."
      exit 0
    fi

    log "Stopping old job ${OLD_JOB}..."
    "${RJOB_BIN}" stop --namespace "${NAMESPACE}" "${OLD_JOB}"

    # Wait for old job to stop and new job to claim the freed GPUs.
    deadline=$(( SECONDS + 180 ))
    while (( SECONDS < deadline )); do
      old_p="$(get_rjob_phase "${OLD_JOB}")"
      new_p="$(get_rjob_phase "${NEW_JOB}")"
      log "Handoff check: old=${old_p}, new=${new_p}"
      if [[ "${old_p}" == "Stopped" || "${old_p}" == "Succeeded" || "${old_p}" == "Failed" ]]; then
        if [[ -n "${CLEANUP_EMPTY_NEXT_ARM}" && -d "${CLEANUP_EMPTY_NEXT_ARM}" ]]; then
          if ! find "${CLEANUP_EMPTY_NEXT_ARM}/checkpoints" -type d -name "epoch*globalstep*" 2>/dev/null | grep -q .; then
            log "Removing partial empty next-arm dir ${CLEANUP_EMPTY_NEXT_ARM} (0 checkpoints saved)"
            rm -rf "${CLEANUP_EMPTY_NEXT_ARM}"
          fi
        fi
        if [[ "${new_p}" == "Starting" || "${new_p}" == "Running" ]]; then
          log "HANDOFF COMPLETE: ${OLD_JOB}=${old_p}, ${NEW_JOB}=${new_p}."
          exit 0
        fi
      fi
      sleep 5
    done
    log "WARNING: Timed out waiting 180s for ${NEW_JOB} to enter Starting/Running (old=$(get_rjob_phase "${OLD_JOB}"), new=$(get_rjob_phase "${NEW_JOB}"))."
    exit 0
  else
    log "Waiting (${status_line}; old=${old_phase}, new=${new_phase})"
    if [[ "${RUN_ONCE}" -eq 1 ]]; then
      exit 0
    fi
    sleep "${POLL_SEC}"
  fi
done
